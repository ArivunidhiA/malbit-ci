#[cfg(not(target_os = "windows"))]
fn main() {
    eprintln!("malbit-audio-capture is only supported on Windows");
    std::process::exit(2);
}

#[cfg(target_os = "windows")]
fn main() {
    match windows_capture::run() {
        Ok(0) => {}
        Ok(code) => std::process::exit(code),
        Err(error) => {
            eprintln!("MALBIT_ERR 40 {error:#}");
            std::process::exit(40);
        }
    }
}

#[cfg(target_os = "windows")]
mod windows_capture {
    use anyhow::{bail, Context, Result};
    use malbit_windows_runtime::{
        capture_cancelled_before_start, capture_eos_ack_matches, capture_ready_marker,
        connect_capture_transport, drain_replies, initial_capture_flags, pack_protocol_v3,
        parse_capture_args, select_capture_device, BandlimitedResampler, BoundedQueue, CaptureArgs,
        CaptureGaps, Fill, GapCounts, OUTPUT_RATE, PROTOCOL_FLAG_DISCONTINUITY, SIDECAR_TOKEN_ENV,
        WINDOWS_CAPTURE_CANCELLED_BEFORE_START_EXIT_CODE,
    };
    use serde_json::json;
    use std::collections::VecDeque;
    use std::env;
    use std::io::{BufRead, Write};
    use std::slice;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};
    use tungstenite::stream::MaybeTlsStream;
    use tungstenite::Message;
    use windows::Win32::Foundation::CloseHandle;
    use windows::Win32::Media::Audio::{
        eCapture, eCommunications, eConsole, eRender, IAudioCaptureClient, IAudioClient, IMMDevice,
        IMMDeviceEnumerator, MMDeviceEnumerator, AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY,
        AUDCLNT_BUFFERFLAGS_SILENT, AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR, AUDCLNT_SHAREMODE_SHARED,
        AUDCLNT_STREAMFLAGS_EVENTCALLBACK, AUDCLNT_STREAMFLAGS_LOOPBACK, DEVICE_STATE_ACTIVE,
        WAVEFORMATEX, WAVEFORMATEXTENSIBLE,
    };
    use windows::Win32::Media::KernelStreaming::WAVE_FORMAT_EXTENSIBLE;
    use windows::Win32::Media::Multimedia::{
        KSDATAFORMAT_SUBTYPE_IEEE_FLOAT, WAVE_FORMAT_IEEE_FLOAT,
    };
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoTaskMemFree, CLSCTX_ALL, COINIT_MULTITHREADED,
        STGM_READ,
    };
    use windows::Win32::System::Performance::{QueryPerformanceCounter, QueryPerformanceFrequency};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    fn microphone_name(device: &IMMDevice) -> Result<String> {
        use windows::Win32::Devices::FunctionDiscovery::PKEY_Device_FriendlyName;
        use windows::Win32::System::Com::StructuredStorage::{
            PropVariantClear, PropVariantToStringAlloc,
        };
        let properties = unsafe { device.OpenPropertyStore(STGM_READ)? };
        let mut value = unsafe { properties.GetValue(&PKEY_Device_FriendlyName)? };
        let text = unsafe { PropVariantToStringAlloc(&value) };
        let cleared = unsafe { PropVariantClear(&mut value) };
        let text = text?;
        let name = unsafe { text.to_string() };
        unsafe { CoTaskMemFree(Some(text.0.cast())) };
        cleared?;
        Ok(name?)
    }

    fn selected_microphone(enumerator: &IMMDeviceEnumerator, name: &str) -> Result<IMMDevice> {
        let endpoints = unsafe { enumerator.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE)? };
        let count = unsafe { endpoints.GetCount()? };
        let mut devices = Vec::new();
        let mut names = Vec::new();
        for index in 0..count {
            let device = unsafe { endpoints.Item(index)? };
            names.push(microphone_name(&device)?);
            devices.push(device);
        }
        let index = select_capture_device(&names, name).map_err(anyhow::Error::msg)?;
        Ok(devices.swap_remove(index))
    }

    const FLAG_SILENT: u32 = 1;
    const FLAG_DISCONTINUITY: u32 = PROTOCOL_FLAG_DISCONTINUITY;
    const FLAG_TIMESTAMP_ERROR: u32 = 1 << 2;
    // Normalize WASAPI callbacks to 40 ms sidecar handoffs. 40 ms is within
    // the native capture contract while halving WebSocket/Python dispatches
    // compared with the former 20 ms frames. The callback thread only pushes
    // into this bounded queue and never waits for networking.
    const HANDOFF_SAMPLES: usize = 640;
    // The longest silence fill (10 min, CaptureGaps) plus 10 s of live audio.
    const QUEUE_CHUNKS: usize = 15_250;

    #[derive(Debug)]
    struct Packet {
        pcm: Vec<i16>,
        qpc_100ns: u64,
        device_position: u64,
        start_sample: u64,
        native_rate: u32,
        flags: u32,
    }

    /// Turns captured and added audio into the sidecar's 40 ms frames.
    struct Handoff {
        resampler: BandlimitedResampler,
        pending: VecDeque<i16>,
        output_sample: u64,
        started_100ns: u64,
        origin_qpc: Option<u64>,
        device_position: u64,
        native_rate: u32,
        flags: u32,
    }

    impl Handoff {
        fn push(&mut self, pcm: Vec<i16>, queue: &BoundedQueue<Packet>) {
            let samples = pcm.len() as u64;
            let packet = Packet {
                pcm,
                qpc_100ns: self.origin_qpc.unwrap_or(self.started_100ns)
                    + self.output_sample * 10_000_000 / OUTPUT_RATE as u64,
                device_position: self.device_position,
                start_sample: self.output_sample,
                native_rate: self.native_rate,
                flags: self.flags,
            };
            self.output_sample += samples;
            if queue.push_latest(packet) {
                self.flags |= FLAG_DISCONTINUITY;
            } else {
                self.flags = 0;
            }
        }

        fn keep(&mut self, converted: Vec<f32>) {
            self.pending.extend(
                converted
                    .into_iter()
                    .map(|value| (value.clamp(-1.0, 1.0) * 32767.0).round() as i16),
            );
        }

        fn feed(&mut self, mono: &[f32], queue: &BoundedQueue<Packet>) -> Result<()> {
            let converted = self.resampler.process(mono).map_err(anyhow::Error::msg)?;
            self.keep(converted);
            self.emit(queue);
            Ok(())
        }

        fn emit(&mut self, queue: &BoundedQueue<Packet>) {
            while self.pending.len() >= HANDOFF_SAMPLES {
                let pcm: Vec<i16> = self.pending.drain(..HANDOFF_SAMPLES).collect();
                self.push(pcm, queue);
            }
        }

        fn silence(&mut self, fill: Fill, queue: &BoundedQueue<Packet>) -> Result<()> {
            if fill == Fill::default() {
                return Ok(());
            }
            // The stamps must still say when the audio happened.
            self.origin_qpc =
                Some(self.origin_qpc.unwrap_or(self.started_100ns) + fill.skipped_100ns);
            self.flags |= FLAG_SILENT;
            // The first 5 s flush what the resampler holds. The rest is zeros at
            // the output too, and resampling minutes of it would stall capture.
            let first = fill.silence_frames.min(self.native_rate as usize * 5);
            self.feed(&vec![0.0; first], queue)?;
            let mut rest = (fill.silence_frames - first) as u64 * OUTPUT_RATE as u64
                / u64::from(self.native_rate);
            while rest > 0 {
                let step = rest.min(u64::from(OUTPUT_RATE));
                self.pending.extend(std::iter::repeat(0i16).take(step as usize));
                self.emit(queue);
                rest -= step;
            }
            Ok(())
        }

        fn finish(&mut self, queue: &BoundedQueue<Packet>) -> Result<()> {
            let tail = self.resampler.finish().map_err(anyhow::Error::msg)?;
            self.keep(tail);
            // Do not discard the final sub-40 ms remainder when Stop lands between
            // normal 640-sample transport batches. It is authoritative session
            // audio and must reach the EOS sample count.
            if !self.pending.is_empty() {
                let pcm: Vec<i16> = self.pending.drain(..).collect();
                self.push(pcm, queue);
            }
            Ok(())
        }
    }

    /// The clock WASAPI stamps packets with, in 100 ns units.
    fn now_100ns() -> Result<u64> {
        let (mut ticks, mut frequency) = (0i64, 0i64);
        unsafe {
            QueryPerformanceCounter(&mut ticks)?;
            QueryPerformanceFrequency(&mut frequency)?;
        }
        Ok((ticks as u128 * 10_000_000 / frequency as u128) as u64)
    }

    fn args() -> Result<CaptureArgs> {
        let values: Vec<String> = env::args().collect();
        parse_capture_args(&values, env::var(SIDECAR_TOKEN_ENV).ok()).map_err(anyhow::Error::msg)
    }

    fn f32_mono(
        data: *const u8,
        frames: usize,
        format: &WAVEFORMATEX,
        extensible_float: bool,
        silent: bool,
    ) -> Result<Vec<f32>> {
        let channels = format.nChannels as usize;
        if channels == 0 {
            bail!("audio endpoint reported zero channels");
        }
        if silent {
            return Ok(vec![0.0; frames]);
        }
        let bits = format.wBitsPerSample as usize;
        let stride = format.nBlockAlign as usize;
        let bytes = unsafe { slice::from_raw_parts(data, frames * stride) };
        let is_float = format.wFormatTag as u32 == WAVE_FORMAT_IEEE_FLOAT || extensible_float;
        let mut output = Vec::with_capacity(frames);
        for frame in 0..frames {
            let base = frame * stride;
            let mut sum = 0.0f32;
            for channel in 0..channels {
                let offset = base + channel * (bits / 8);
                let value = if is_float && bits == 32 {
                    f32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
                } else if bits == 16 {
                    i16::from_le_bytes(bytes[offset..offset + 2].try_into().unwrap()) as f32
                        / 32768.0
                } else if bits == 24 {
                    let raw = (bytes[offset] as i32)
                        | ((bytes[offset + 1] as i32) << 8)
                        | ((bytes[offset + 2] as i32) << 16);
                    ((raw << 8) >> 8) as f32 / 8_388_608.0
                } else if bits == 32 {
                    i32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap()) as f32
                        / 2_147_483_648.0
                } else {
                    bail!("unsupported WASAPI sample format: {bits} bits");
                };
                sum += value;
            }
            output.push((sum / channels as f32).clamp(-1.0, 1.0));
        }
        Ok(output)
    }

    pub fn run() -> Result<i32> {
        let args = args()?;
        let running = Arc::new(AtomicBool::new(true));
        let signal = running.clone();
        ctrlc::set_handler(move || signal.store(false, Ordering::SeqCst))?;
        let stdin_signal = running.clone();
        let stop_requested = Arc::new(AtomicBool::new(false));
        let stdin_stop = stop_requested.clone();
        thread::spawn(move || {
            let input = std::io::stdin();
            for line in input.lock().lines().map_while(Result::ok) {
                if line.trim().eq_ignore_ascii_case("stop") {
                    stdin_stop.store(true, Ordering::SeqCst);
                    stdin_signal.store(false, Ordering::SeqCst);
                    break;
                }
            }
        });
        let queue = Arc::new(BoundedQueue::<Packet>::new(QUEUE_CHUNKS));
        let network_queue = queue.clone();
        let gap_counts = Arc::new(std::sync::OnceLock::<GapCounts>::new());
        let network_gap_counts = gap_counts.clone();
        let network_args = args.clone();
        let network_running = running.clone();
        let network_stop = stop_requested.clone();
        let device_ready = Arc::new(AtomicBool::new(false));
        let network_device_ready = device_ready.clone();
        // Capture is deliberately armed by the sidecar only after the matching
        // durable session and its channel pipelines are recording.  This closes
        // two startup races: losing the first packets before `start`, and
        // accidentally selecting single-channel routing while the second helper
        // is still connecting.
        let capture_armed = Arc::new(AtomicBool::new(false));
        let network_armed = capture_armed.clone();
        let network = thread::spawn(move || -> Result<()> {
            let result =
                (|| -> Result<()> {
                    let mut socket = connect_capture_transport(network_args.port, Duration::from_secs(3))
                        .context("connect sidecar WebSocket")?;
                    socket.send(Message::Text(
                        json!({
                            "type": "auth", "token": network_args.token,
                        })
                        .to_string()
                        .into(),
                    ))?;
                    let session_id = network_args.session.to_string();
                    socket.send(Message::Text(
                        json!({
                            "type": "hello", "source": network_args.source, "proto": 3,
                            "clock": "wasapi-qpc-100ns", "pcm": "s16le",
                            "sample_rate": OUTPUT_RATE, "channels": 1,
                            "session_id": session_id,
                            "stream_epoch": network_args.stream_epoch,
                            "capabilities": {
                                "backend": "wasapi",
                                "device_id": network_args.protocol_device_id(),
                                "loopback": network_args.source == "system",
                                "discontinuity_reporting": true,
                                "timestamp_domain": "wasapi-qpc-100ns",
                            },
                        })
                        .to_string()
                        .into(),
                    ))?;
                    socket.flush()?;

                    match socket.get_mut() {
                        MaybeTlsStream::Plain(stream) => {
                            stream.set_read_timeout(Some(Duration::from_millis(250)))?;
                        }
                        _ => bail!("capture transport unexpectedly left loopback plaintext"),
                    }
                    let arm_deadline = Instant::now() + Duration::from_secs(30);
                    let mut hello_acknowledged = false;
                    while network_running.load(Ordering::SeqCst) && Instant::now() < arm_deadline {
                        match socket.read() {
                            Ok(Message::Text(raw)) => {
                                let value: serde_json::Value = serde_json::from_str(raw.as_ref())?;
                                if value.get("type").and_then(|item| item.as_str())
                                    == Some("capture_hello_ack")
                                    && value.get("session_id").and_then(|item| item.as_str())
                                        == Some(session_id.as_str())
                                    && value.get("source").and_then(|item| item.as_str())
                                        == Some(network_args.source.as_str())
                                {
                                    hello_acknowledged = true;
                                    // Tauri waits for this line before returning
                                    // the start IPC call. The server ack proves
                                    // that this channel is already registered.
                                    println!("{}", capture_ready_marker(
                                        &network_args.source,
                                        network_args.session,
                                        network_args.stream_epoch,
                                    ));
                                    std::io::stdout().flush()?;
                                } else if value.get("type").and_then(|item| item.as_str())
                                    == Some("capture_start")
                                    && value.get("session_id").and_then(|item| item.as_str())
                                        == Some(session_id.as_str())
                                {
                                    network_armed.store(true, Ordering::SeqCst);
                                    break;
                                }
                            }
                            Ok(Message::Ping(payload)) => socket.send(Message::Pong(payload))?,
                            Ok(Message::Close(_)) => break,
                            Ok(_) => {}
                            Err(tungstenite::Error::Io(error))
                                if matches!(
                                    error.kind(),
                                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                                ) => {}
                            Err(error) => return Err(error.into()),
                        }
                        if hello_acknowledged && network_armed.load(Ordering::SeqCst) {
                            break;
                        }
                    }
                    if capture_cancelled_before_start(
                        network_stop.load(Ordering::SeqCst),
                        network_armed.load(Ordering::SeqCst),
                    ) {
                        let _ = socket.close(None);
                        return Ok(());
                    }
                    if !hello_acknowledged {
                        bail!("sidecar did not acknowledge the capture hello");
                    }
                    if !network_armed.load(Ordering::SeqCst) {
                        bail!("sidecar did not authorize capture for session {session_id}");
                    }
                    let device_deadline = Instant::now() + Duration::from_secs(30);
                    while network_running.load(Ordering::SeqCst)
                        && !network_device_ready.load(Ordering::SeqCst)
                        && Instant::now() < device_deadline
                    {
                        thread::sleep(Duration::from_millis(10));
                    }
                    if !network_device_ready.load(Ordering::SeqCst) {
                        bail!("WASAPI device did not become ready after capture authorization");
                    }
                    socket.send(Message::Text(
                        json!({
                            "type": "capture_started",
                            "session_id": session_id,
                            "source": network_args.source,
                            "stream_epoch": network_args.stream_epoch,
                        })
                        .to_string()
                        .into(),
                    ))?;
                    socket.flush()?;
                    let source_id = if network_args.source == "mic" { 1 } else { 2 };
                    let mut sequence = 0u64;
                    let mut last_sample = 0u64;
                    while let Some(packet) = network_queue.pop() {
                        let bytes = pack_protocol_v3(
                            &packet.pcm,
                            source_id,
                            *network_args.session.as_bytes(),
                            network_args.stream_epoch,
                            sequence,
                            packet.qpc_100ns,
                            packet.device_position,
                            packet.start_sample,
                            packet.native_rate,
                            packet.flags,
                        );
                        socket.send(Message::Binary(bytes.into()))?;
                        drain_replies(&mut socket).map_err(anyhow::Error::msg)?;
                        sequence += 1;
                        last_sample = packet.start_sample + packet.pcm.len() as u64;
                    }
                    let eos_nonce = uuid::Uuid::new_v4().to_string();
                    let mut eos = json!({
                        "type": "audio_eos", "session_id": session_id,
                        "source": network_args.source, "stream_epoch": network_args.stream_epoch,
                        "sequence": sequence, "final_sample_count": last_sample,
                        "dropped_chunks": network_queue.dropped(),
                        "eos_nonce": eos_nonce,
                    });
                    if let Some(counts) = network_gap_counts.get() {
                        eos["lost_ms"] = json!(counts.lost_100ns / 10_000);
                        eos["largest_lost_ms"] = json!(counts.largest_lost_100ns / 10_000);
                        eos["quiet_ms"] = json!(counts.quiet_100ns / 10_000);
                    }
                    socket.send(Message::Text(eos.to_string().into()))?;
                    socket.flush()?;
                    match socket.get_mut() {
                        MaybeTlsStream::Plain(stream) => {
                            stream.set_read_timeout(Some(Duration::from_millis(250)))?;
                        }
                        _ => bail!("capture transport unexpectedly left loopback plaintext"),
                    }
                    // The sidecar replies after its queued audio and the durable save:
                    // 3.2 s was measured with speech decoding on a 6 GB laptop, past the
                    // contract's 3 s. All audio is already sent; a real loss still fails.
                    let ack_deadline = Instant::now() + Duration::from_secs(10);
                    let mut acknowledged = false;
                    while Instant::now() < ack_deadline {
                        match socket.read() {
                            Ok(Message::Text(raw)) => {
                                let value: serde_json::Value = serde_json::from_str(raw.as_ref())?;
                                if capture_eos_ack_matches(
                                    &value, &session_id, &network_args.source,
                                    last_sample, Some(&eos_nonce),
                                ) {
                                    acknowledged = true;
                                    break;
                                }
                            }
                            Ok(Message::Ping(payload)) => socket.send(Message::Pong(payload))?,
                            Ok(Message::Close(_)) => break,
                            Ok(_) => {}
                            Err(tungstenite::Error::Io(error))
                                if matches!(
                                    error.kind(),
                                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                                ) => {}
                            Err(error) => return Err(error.into()),
                        }
                    }
                    if !acknowledged {
                        bail!("sidecar did not acknowledge durable audio EOS");
                    }
                    let _ = socket.close(None);
                    Ok(())
                })();
            if result.is_err() {
                // A broken authenticated transport must stop capture promptly;
                // otherwise the real-time queue would silently overwrite audio
                // while the helper still appeared alive to the supervisor.
                network_running.store(false, Ordering::SeqCst);
            }
            result
        });

        // No hardware or producer exists until the authenticated connection
        // receives this session's authorization. Cancellation here is distinct
        // from a durable EOS and cannot be reported as successful capture.
        let arm_deadline = Instant::now() + Duration::from_secs(30);
        while running.load(Ordering::SeqCst)
            && !capture_armed.load(Ordering::SeqCst)
            && Instant::now() < arm_deadline
        {
            thread::sleep(Duration::from_millis(10));
        }
        if !capture_armed.load(Ordering::SeqCst) {
            running.store(false, Ordering::SeqCst);
            queue.close();
            let settled = network.join()
                .map_err(|_| anyhow::anyhow!("network thread panicked"))?;
            settled?;
            if capture_cancelled_before_start(
                stop_requested.load(Ordering::SeqCst),
                capture_armed.load(Ordering::SeqCst),
            ) {
                return Ok(WINDOWS_CAPTURE_CANCELLED_BEFORE_START_EXIT_CODE);
            }
            bail!("capture was not authorized by the matching durable session");
        }

        unsafe { CoInitializeEx(None, COINIT_MULTITHREADED).ok()? };
        let enumerator: IMMDeviceEnumerator =
            unsafe { CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)? };
        let flow = if args.source == "system" {
            eRender
        } else {
            eCapture
        };
        let role = if args.source == "system" {
            eConsole
        } else {
            eCommunications
        };
        let device = match args.device.as_deref() {
            Some(name) => selected_microphone(&enumerator, name)?,
            None => unsafe { enumerator.GetDefaultAudioEndpoint(flow, role)? },
        };
        let client: IAudioClient = unsafe { device.Activate(CLSCTX_ALL, None)? };
        let mix_ptr = unsafe { client.GetMixFormat()? };
        if mix_ptr.is_null() {
            bail!("WASAPI returned a null mix format");
        }
        let format = unsafe { *mix_ptr };
        let extensible_float = if format.wFormatTag as u32 == WAVE_FORMAT_EXTENSIBLE {
            let extended = mix_ptr.cast::<WAVEFORMATEXTENSIBLE>();
            let sub_format = unsafe { std::ptr::addr_of!((*extended).SubFormat).read_unaligned() };
            sub_format == KSDATAFORMAT_SUBTYPE_IEEE_FLOAT
        } else {
            false
        };
        let mut stream_flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK;
        if args.source == "system" {
            stream_flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
        }
        unsafe {
            client.Initialize(AUDCLNT_SHAREMODE_SHARED, stream_flags, 0, 0, mix_ptr, None)?;
        }
        unsafe { CoTaskMemFree(Some(mix_ptr.cast())) };
        let event = unsafe { CreateEventW(None, false, false, None)? };
        unsafe { client.SetEventHandle(event)? };
        let capture: IAudioCaptureClient = unsafe { client.GetService()? };
        device_ready.store(true, Ordering::SeqCst);
        unsafe { client.Start()? };

        let started_100ns = now_100ns()?;
        let mut gaps = CaptureGaps::new(args.source == "system", format.nSamplesPerSec, started_100ns);
        let mut out = Handoff {
            resampler: BandlimitedResampler::new(format.nSamplesPerSec)
                .map_err(anyhow::Error::msg)?,
            pending: VecDeque::new(),
            output_sample: 0,
            started_100ns,
            origin_qpc: None,
            device_position: 0,
            native_rate: format.nSamplesPerSec,
            // A coordinator respawn always has a new epoch and an unknowable gap
            // from the prior process. Make its first frame explicitly
            // discontinuous even if WASAPI does not set its backend flag.
            flags: initial_capture_flags(args.stream_epoch),
        };
        while running.load(Ordering::SeqCst) {
            // Not skipped on a timeout: the computer lane has no packets while
            // nothing plays, and the quiet is filled below.
            let _ = unsafe { WaitForSingleObject(event, 250) };
            while unsafe { capture.GetNextPacketSize()? } > 0 {
                let mut data = std::ptr::null_mut();
                let mut frames = 0u32;
                let mut flags = 0u32;
                let mut device_position = 0u64;
                let mut qpc = 0u64;
                unsafe {
                    capture.GetBuffer(
                        &mut data,
                        &mut frames,
                        &mut flags,
                        Some(&mut device_position),
                        Some(&mut qpc),
                    )?;
                }
                let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0;
                let mono = f32_mono(data, frames as usize, &format, extensible_float, silent)?;
                unsafe { capture.ReleaseBuffer(frames)? };

                let discontinuity =
                    flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY.0 as u32 != 0;
                let bad_stamp = flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR.0 as u32 != 0;
                let stamp = (!bad_stamp).then_some(qpc);
                out.silence(gaps.packet(stamp, frames, discontinuity), &queue)?;
                if let Some(stamp) = stamp {
                    let elapsed = out.output_sample * 10_000_000 / OUTPUT_RATE as u64;
                    out.origin_qpc.get_or_insert(stamp.saturating_sub(elapsed));
                }
                out.device_position = device_position;
                if silent {
                    out.flags |= FLAG_SILENT;
                }
                if discontinuity {
                    out.flags |= FLAG_DISCONTINUITY;
                }
                if bad_stamp {
                    out.flags |= FLAG_TIMESTAMP_ERROR;
                }
                out.feed(&mono, &queue)?;
            }
            out.silence(gaps.idle(now_100ns()?), &queue)?;
        }
        unsafe { client.Stop()? };
        out.silence(gaps.finish(now_100ns()?), &queue)?;
        out.finish(&queue)?;
        // Set before the queue closes, so the end-of-audio message carries them.
        let _ = gap_counts.set(gaps.counts);
        eprintln!(
            "MALBIT_GAPS source={} lost_ms={} largest_lost_ms={} quiet_ms={}",
            args.source,
            gaps.counts.lost_100ns / 10_000,
            gaps.counts.largest_lost_100ns / 10_000,
            gaps.counts.quiet_100ns / 10_000,
        );
        unsafe { CloseHandle(event)? };
        queue.close();
        network
            .join()
            .map_err(|_| anyhow::anyhow!("network thread panicked"))??;
        if queue.dropped() > 0 {
            bail!("capture transport dropped {} chunks", queue.dropped());
        }
        Ok(0)
    }
}
