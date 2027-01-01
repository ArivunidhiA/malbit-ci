use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};

use rubato::{
    calculate_cutoff, Resampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};
use uuid::Uuid;

pub const WINDOWS_HARDWARE_AUTHORITY: &str = "windows_native_dxgi_v1";

/// Stable PCI vendor classification used by the native DXGI inventory.
///
/// Names are deliberately not parsed: localized/driver-controlled adapter
/// descriptions are display text, not a production hardware authority.
pub fn pci_vendor_name(vendor_id: u32) -> &'static str {
    match vendor_id {
        0x10DE => "nvidia",
        0x1002 | 0x1022 => "amd",
        0x8086 => "intel",
        0x1414 => "microsoft",
        _ => "unknown",
    }
}

pub const OUTPUT_RATE: u32 = 16_000;
/// Protocol-v3 frame flag declaring that the frame begins a new, discontinuous
/// capture timeline. A helper respawn always uses a strictly newer epoch, so
/// its first authoritative frame must carry this bit even when WASAPI itself
/// did not report `AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY`.
pub const PROTOCOL_FLAG_DISCONTINUITY: u32 = 1 << 1;
pub const PROTOCOL_MAGIC: &[u8; 4] = b"MBT3";
pub const PROTOCOL_HEADER_BYTES: u16 = 80;
pub const SIDECAR_TOKEN_ENV: &str = "MALBIT_SIDECAR_TOKEN";
pub const WINDOWS_CAPTURE_READY_CAPABILITY: &str = "capture_v3_network_owned_stop_v1";
pub const WINDOWS_CAPTURE_CANCELLED_BEFORE_START_EXIT_CODE: i32 = 24;

/// Only used before constructing any producer or hardware resources, after the
/// network owner has settled so authorization cannot race this classification.
pub fn capture_cancelled_before_start(stop_requested: bool, capture_authorized: bool) -> bool {
    stop_requested && !capture_authorized
}

/// Open only the native loopback transport, bounding stalled handshake reads
/// and capture/EOS writes before any authenticated capture can be armed.
pub fn connect_capture_transport(
    port: u16,
    timeout: std::time::Duration,
) -> anyhow::Result<tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<std::net::TcpStream>>>
{
    use std::net::{SocketAddr, TcpStream};
    use tungstenite::{client::IntoClientRequest, stream::MaybeTlsStream};

    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let stream = TcpStream::connect_timeout(&address, timeout)?;
    stream.set_nodelay(true)?;
    stream.set_read_timeout(Some(timeout))?;
    stream.set_write_timeout(Some(timeout))?;
    let mut request = format!("ws://127.0.0.1:{port}").into_client_request()?;
    request.headers_mut().insert(
        "Origin",
        tungstenite::http::HeaderValue::from_static("tauri://localhost"),
    );
    tungstenite::client(request, MaybeTlsStream::Plain(stream))
        .map(|(socket, _)| socket)
        .map_err(|error| anyhow::anyhow!(error.to_string()))
}

/// Read and discard the sidecar's replies (one ACK per frame). Left unread they
/// fill the socket, the sidecar gives up replying, and the EOS ACK that confirms
/// Stop is never sent.
pub fn drain_replies(
    socket: &mut tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<std::net::TcpStream>>,
) -> Result<(), String> {
    fn nonblocking(
        socket: &tungstenite::WebSocket<tungstenite::stream::MaybeTlsStream<std::net::TcpStream>>,
        on: bool,
    ) -> Result<(), String> {
        match socket.get_ref() {
            tungstenite::stream::MaybeTlsStream::Plain(stream) => {
                stream.set_nonblocking(on).map_err(|error| error.to_string())
            }
            _ => Err("capture transport unexpectedly left loopback plaintext".into()),
        }
    }
    nonblocking(socket, true)?;
    let drained = loop {
        match socket.read() {
            Ok(_) => {}
            Err(tungstenite::Error::Io(error)) if error.kind() == std::io::ErrorKind::WouldBlock => {
                break Ok(());
            }
            Err(error) => break Err(error.to_string()),
        }
    };
    // Sends stay blocking: a half-written frame must never be abandoned.
    nonblocking(socket, false)?;
    drained
}

/// The nonce is supplied only after this connection successfully flushes EOS.
/// Its fresh, unannounced value prevents buffered earlier replies from sealing
/// the current stop. Legacy nonce-free replies cannot confirm owned stop.
pub fn capture_eos_ack_matches(
    value: &serde_json::Value,
    session: &str,
    source: &str,
    final_count: u64,
    emitted_nonce: Option<&str>,
) -> bool {
    let Some(nonce) = emitted_nonce else { return false; };
    if !Uuid::parse_str(nonce).is_ok_and(|parsed| parsed.to_string() == nonce) {
        return false;
    }
    if !value.as_object().is_some_and(|fields| fields.len() == 5) {
        return false;
    }
    value.get("type").and_then(|value| value.as_str()) == Some("audio_eos_ack")
        && value.get("session_id").and_then(|value| value.as_str()) == Some(session)
        && value.get("source").and_then(|value| value.as_str()) == Some(source)
        && value.get("final_sample_count").and_then(|value| value.as_u64()) == Some(final_count)
        && value.get("eos_nonce").and_then(|value| value.as_str()) == Some(nonce)
}

/// Exact stdout readiness marker consumed by the Rust/Tauri supervisor.
/// Windows does not yet own the macOS helper-spool implementation, so its
/// capability is deliberately distinct rather than falsely advertising
/// durable_spool_v1.
pub fn capture_ready_marker(source: &str, session: Uuid, stream_epoch: u64) -> String {
    format!(
        "MALBIT_READY {source} {session} {stream_epoch} {WINDOWS_CAPTURE_READY_CAPABILITY}"
    )
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CaptureArgs {
    pub source: String,
    pub device: Option<String>,
    pub port: u16,
    pub token: String,
    pub session: Uuid,
    pub stream_epoch: u64,
}

impl CaptureArgs {
    /// Bind reconnects to the same requested endpoint, including a literal name of "default".
    pub fn protocol_device_id(&self) -> String {
        match &self.device {
            Some(name) => format!("selected:{name}"),
            None => "default".into(),
        }
    }
}

/// A requested microphone must identify exactly one active native endpoint.
/// Never silently replace a missing or ambiguous input with the default.
pub fn select_capture_device(names: &[String], requested: &str) -> Result<usize, String> {
    let mut matches = names
        .iter()
        .enumerate()
        .filter(|(_, name)| name.as_str() == requested);
    let index = matches
        .next()
        .ok_or("selected microphone is unavailable")?
        .0;
    if matches.next().is_some() {
        return Err("selected microphone name is ambiguous".into());
    }
    Ok(index)
}

/// Parse the shared Windows mic/system capture contract.
///
/// The authentication token is intentionally supplied separately from the
/// argument vector so callers cannot accidentally restore the legacy
/// `--token <secret>` interface and expose it in process listings.
pub fn parse_capture_args(
    values: &[String],
    environment_token: Option<String>,
) -> Result<CaptureArgs, String> {
    if values
        .iter()
        .any(|value| value == "--token" || value.starts_with("--token="))
    {
        return Err(format!(
            "--token is not supported; set {SIDECAR_TOKEN_ENV} in the child environment"
        ));
    }

    let value = |name: &str| -> Result<String, String> {
        let index = values
            .iter()
            .position(|item| item == name)
            .ok_or_else(|| format!("missing {name}"))?;
        values
            .get(index + 1)
            .cloned()
            .ok_or_else(|| format!("missing value for {name}"))
    };

    let source = value("--source")?;
    if source != "mic" && source != "system" {
        return Err("--source must be mic or system".into());
    }
    if values.iter().any(|value| value.starts_with("--device=")) {
        return Err("--device requires a separate microphone name".into());
    }
    let device = if values.iter().any(|value| value == "--device") {
        if source != "mic" || values.iter().filter(|value| *value == "--device").count() != 1 {
            return Err("--device requires one microphone name".into());
        }
        let device = value("--device")?;
        if device.trim().is_empty() || device.starts_with("--") {
            return Err("--device requires a nonempty microphone name".into());
        }
        Some(device)
    } else {
        None
    };
    let token = environment_token
        .filter(|token| !token.is_empty())
        .ok_or_else(|| format!("missing or empty {SIDECAR_TOKEN_ENV}"))?;

    Ok(CaptureArgs {
        source,
        device,
        port: value("--port")?
            .parse()
            .map_err(|error| format!("invalid --port: {error}"))?,
        token,
        session: Uuid::parse_str(&value("--session-id")?)
            .map_err(|error| format!("invalid --session-id: {error}"))?,
        stream_epoch: value("--stream-epoch")?
            .parse()
            .map_err(|error| format!("invalid --stream-epoch: {error}"))?,
    })
}

/// Streaming, band-limited mono resampling for the authoritative ASR path.
///
/// WASAPI normally exposes 44.1/48 kHz endpoint audio while Whisper expects
/// 16 kHz. A linear interpolator aliases everything above the 8 kHz output
/// Nyquist limit back into the speech band. This wrapper uses rubato's
/// windowed-sinc anti-alias filter, hides its startup delay, and flushes the
/// filter tail at EOS so sample counts and utterance boundaries stay stable.
pub struct BandlimitedResampler {
    input_rate: u32,
    inner: Option<SincFixedIn<f32>>,
    pending: VecDeque<f32>,
    delay_remaining: usize,
    total_input: u64,
    total_output: u64,
    finished: bool,
}

impl BandlimitedResampler {
    pub fn new(input_rate: u32) -> Result<Self, String> {
        if input_rate == 0 {
            return Err("input sample rate must be positive".into());
        }
        let (inner, delay_remaining) = if input_rate == OUTPUT_RATE {
            (None, 0)
        } else {
            const SINC_LENGTH: usize = 128;
            let window = WindowFunction::Blackman2;
            let parameters = SincInterpolationParameters {
                sinc_len: SINC_LENGTH,
                f_cutoff: calculate_cutoff::<f32>(SINC_LENGTH, window),
                oversampling_factor: 128,
                interpolation: SincInterpolationType::Linear,
                window,
            };
            // Roughly 10 ms keeps capture latency bounded while remaining
            // large enough for efficient SIMD sinc processing.
            let chunk_size = (input_rate as usize / 100).max(64);
            let resampler = SincFixedIn::<f32>::new(
                OUTPUT_RATE as f64 / input_rate as f64,
                1.0,
                parameters,
                chunk_size,
                1,
            )
            .map_err(|error| format!("construct band-limited resampler: {error}"))?;
            let delay = resampler.output_delay();
            (Some(resampler), delay)
        };
        Ok(Self {
            input_rate,
            inner,
            pending: VecDeque::new(),
            delay_remaining,
            total_input: 0,
            total_output: 0,
            finished: false,
        })
    }

    fn append_filtered(&mut self, samples: &[f32], output: &mut Vec<f32>) {
        let skip = self.delay_remaining.min(samples.len());
        self.delay_remaining -= skip;
        output.extend_from_slice(&samples[skip..]);
        self.total_output = self
            .total_output
            .saturating_add((samples.len() - skip) as u64);
    }

    fn process_full_chunks(&mut self) -> Result<Vec<f32>, String> {
        let mut output = Vec::new();
        loop {
            let Some(resampler) = self.inner.as_ref() else {
                break;
            };
            let needed = resampler.input_frames_next();
            if self.pending.len() < needed {
                break;
            }
            let channel: Vec<f32> = self.pending.drain(..needed).collect();
            let channels = [channel];
            let converted = self
                .inner
                .as_mut()
                .expect("resampler checked above")
                .process(&channels, None)
                .map_err(|error| format!("resample capture chunk: {error}"))?;
            self.append_filtered(&converted[0], &mut output);
        }
        Ok(output)
    }

    pub fn process(&mut self, input: &[f32]) -> Result<Vec<f32>, String> {
        if self.finished {
            return Err("resampler received audio after EOS".into());
        }
        if input.is_empty() {
            return Ok(Vec::new());
        }
        self.total_input = self.total_input.saturating_add(input.len() as u64);
        if self.inner.is_none() {
            self.total_output = self.total_output.saturating_add(input.len() as u64);
            return Ok(input.to_vec());
        }
        self.pending.extend(input.iter().copied());
        self.process_full_chunks()
    }

    pub fn finish(&mut self) -> Result<Vec<f32>, String> {
        if self.finished {
            return Ok(Vec::new());
        }
        self.finished = true;
        if self.inner.is_none() {
            return Ok(Vec::new());
        }
        let mut output = self.process_full_chunks()?;
        if !self.pending.is_empty() {
            let remaining: Vec<f32> = self.pending.drain(..).collect();
            let channels = [remaining];
            let converted = self
                .inner
                .as_mut()
                .expect("resampler exists")
                .process_partial(Some(&channels), None)
                .map_err(|error| format!("flush final capture samples: {error}"))?;
            self.append_filtered(&converted[0], &mut output);
        }

        let expected = self
            .total_input
            .saturating_mul(OUTPUT_RATE as u64)
            .saturating_add(self.input_rate as u64 / 2)
            / self.input_rate as u64;
        // Push zero-padded chunks only until the delayed real tail has emerged.
        // The exact expected length below discards the padding itself.
        for _ in 0..4 {
            if self.total_output >= expected {
                break;
            }
            let converted = self
                .inner
                .as_mut()
                .expect("resampler exists")
                .process_partial::<Vec<f32>>(None, None)
                .map_err(|error| format!("flush resampler delay: {error}"))?;
            self.append_filtered(&converted[0], &mut output);
        }
        if self.total_output < expected {
            return Err(format!(
                "resampler tail was incomplete: expected {expected}, got {}",
                self.total_output
            ));
        }
        let excess = self.total_output.saturating_sub(expected) as usize;
        if excess > output.len() {
            return Err("resampler produced an invalid output length".into());
        }
        output.truncate(output.len() - excess);
        self.total_output = expected;
        Ok(output)
    }
}

#[derive(Debug)]
pub struct BoundedQueue<T> {
    capacity: usize,
    inner: Mutex<QueueState<T>>,
    ready: Condvar,
}

#[derive(Debug)]
struct QueueState<T> {
    values: VecDeque<T>,
    closed: bool,
    dropped: u64,
}

impl<T> BoundedQueue<T> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0);
        Self {
            capacity,
            inner: Mutex::new(QueueState {
                values: VecDeque::with_capacity(capacity),
                closed: false,
                dropped: 0,
            }),
            ready: Condvar::new(),
        }
    }

    pub fn push_latest(&self, value: T) -> bool {
        let mut state = self.inner.lock().expect("queue lock poisoned");
        if state.closed {
            return false;
        }
        let dropped = if state.values.len() == self.capacity {
            state.values.pop_front();
            state.dropped += 1;
            true
        } else {
            false
        };
        state.values.push_back(value);
        self.ready.notify_one();
        dropped
    }

    pub fn pop(&self) -> Option<T> {
        let mut state = self.inner.lock().expect("queue lock poisoned");
        while state.values.is_empty() && !state.closed {
            state = self.ready.wait(state).expect("queue lock poisoned");
        }
        state.values.pop_front()
    }

    pub fn close(&self) {
        let mut state = self.inner.lock().expect("queue lock poisoned");
        state.closed = true;
        self.ready.notify_all();
    }

    pub fn dropped(&self) -> u64 {
        self.inner.lock().expect("queue lock poisoned").dropped
    }
}

pub fn pack_protocol_v3(
    pcm: &[i16],
    source_id: u8,
    session: [u8; 16],
    stream_epoch: u64,
    sequence: u64,
    qpc_100ns: u64,
    device_position: u64,
    start_sample: u64,
    native_rate: u32,
    flags: u32,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(PROTOCOL_HEADER_BYTES as usize + pcm.len() * 2);
    bytes.extend_from_slice(PROTOCOL_MAGIC);
    bytes.push(3);
    bytes.push(source_id);
    bytes.extend_from_slice(&PROTOCOL_HEADER_BYTES.to_le_bytes());
    bytes.extend_from_slice(&session);
    for value in [
        stream_epoch,
        sequence,
        qpc_100ns,
        device_position,
        start_sample,
    ] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for value in [native_rate, OUTPUT_RATE, pcm.len() as u32, flags] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    for sample in pcm {
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

/// Initial protocol flags for a capture-helper process.
///
/// Epoch zero is the initial helper for a session. Every later epoch is a
/// coordinator-authorized restart and therefore represents an unknowable
/// sample gap between processes. Declaring that boundary on the first frame
/// makes the gap durable in the sidecar journal instead of relying on a
/// backend-specific device-discontinuity notification.
pub fn initial_capture_flags(stream_epoch: u64) -> u32 {
    if stream_epoch == 0 {
        0
    } else {
        PROTOCOL_FLAG_DISCONTINUITY
    }
}

/// Longest silence added for one hole; the transport queue must hold it. The
/// saved audio is placed by sample count, so a shorter fill would leave all later
/// audio too early. Beyond this (a suspended laptop) only the timestamps move on.
pub const MAX_FILL_100NS: u64 = 6_000_000_000;
/// Longest silence added at Stop, where nothing follows it.
pub const MAX_STOP_FILL_100NS: u64 = 50_000_000;
/// Shared-mode WASAPI delivers 10 ms packets, and the stamps of two neighbours
/// differ from the packet length by far less than one period. Five periods is
/// above that jitter and shorter than a spoken syllable.
pub const GAP_THRESHOLD_100NS: u64 = 500_000;
/// The quiet computer lane is filled this far behind now, so that silence does
/// not run into a packet still on its way.
pub const SILENCE_LAG_100NS: u64 = 2_000_000;
const HNS_PER_SECOND: u64 = 10_000_000;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct GapCounts {
    pub lost_100ns: u64,
    pub largest_lost_100ns: u64,
    pub quiet_100ns: u64,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Fill {
    /// Native-rate frames of silence to append.
    pub silence_frames: usize,
    /// Time too long to fill; the caller moves its timestamps on by it.
    pub skipped_100ns: u64,
}

/// Places captured audio in real time from packet stamps. A gap is measured
/// from the previous packet, never from the first, so that clock drift over a
/// long meeting adds no silence.
pub struct CaptureGaps {
    computer_lane: bool,
    native_rate: u64,
    /// Where the previous packet ended, or where the stream started.
    next_due_100ns: u64,
    /// How much of the gap since then is already covered.
    filled_100ns: u64,
    heard: bool,
    pub counts: GapCounts,
}

impl CaptureGaps {
    pub fn new(computer_lane: bool, native_rate: u32, start_100ns: u64) -> Self {
        Self {
            computer_lane,
            native_rate: u64::from(native_rate),
            next_due_100ns: start_100ns,
            filled_100ns: 0,
            heard: false,
            counts: GapCounts::default(),
        }
    }

    /// A packet arrived; add the returned silence before it. `stamp` is None
    /// when Windows flags it as wrong.
    pub fn packet(&mut self, stamp: Option<u64>, frames: u32, discontinuity: bool) -> Fill {
        let length = u64::from(frames) * HNS_PER_SECOND / self.native_rate;
        let mut fill = Fill::default();
        match stamp {
            Some(stamp) => {
                let gap = stamp.saturating_sub(self.next_due_100ns);
                if gap > GAP_THRESHOLD_100NS || self.filled_100ns > 0 {
                    fill = self.cover(gap, MAX_FILL_100NS);
                    // The computer lane has no packets while nothing plays, so
                    // only a flagged gap between two packets is lost audio.
                    let lost = !self.computer_lane || (discontinuity && self.heard);
                    // Opening a microphone, above all Bluetooth, can take over a
                    // second; that wait is not lost audio.
                    if self.computer_lane || self.heard {
                        self.count(gap.max(self.filled_100ns), lost);
                    }
                }
                self.next_due_100ns = stamp + length;
                self.heard = true;
            }
            None => self.next_due_100ns += self.filled_100ns + length,
        }
        self.filled_100ns = 0;
        fill
    }

    /// No packet is waiting. Fill the quiet computer lane in real time; this
    /// also works when nothing has played since the start.
    pub fn idle(&mut self, now_100ns: u64) -> Fill {
        let behind = now_100ns
            .saturating_sub(SILENCE_LAG_100NS)
            .saturating_sub(self.next_due_100ns);
        if !self.computer_lane || behind <= self.filled_100ns.max(GAP_THRESHOLD_100NS) {
            return Fill::default();
        }
        self.cover(behind, MAX_FILL_100NS)
    }

    /// Stop: cover and count what is still missing up to now.
    pub fn finish(&mut self, now_100ns: u64) -> Fill {
        let gap = now_100ns.saturating_sub(self.next_due_100ns);
        if gap <= GAP_THRESHOLD_100NS && self.filled_100ns == 0 {
            return Fill::default();
        }
        let fill = self.cover(gap, MAX_STOP_FILL_100NS);
        self.count(gap.max(self.filled_100ns), !self.computer_lane);
        self.next_due_100ns = now_100ns;
        self.filled_100ns = 0;
        fill
    }

    fn cover(&mut self, gap: u64, limit: u64) -> Fill {
        let missing = gap.saturating_sub(self.filled_100ns);
        let silence = missing.min(limit);
        let rate = self.native_rate;
        // Cumulative, so that many short steps add no rounding error.
        let frames = |time: u64| time * rate / HNS_PER_SECOND;
        let silence_frames = frames(self.filled_100ns + silence) - frames(self.filled_100ns);
        self.filled_100ns += missing;
        Fill { silence_frames: silence_frames as usize, skipped_100ns: missing - silence }
    }

    fn count(&mut self, gap: u64, lost: bool) {
        if lost {
            self.counts.lost_100ns += gap;
            self.counts.largest_lost_100ns = self.counts.largest_lost_100ns.max(gap);
        } else {
            self.counts.quiet_100ns += gap;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_uncorrelated_eos_ack_cannot_confirm_owned_stop() {
        let ack = serde_json::json!({"type":"audio_eos_ack", "session_id":"synthetic", "source":"mic", "final_sample_count":0});
        assert!(!capture_eos_ack_matches(&ack, "synthetic", "mic", 0, Some("123e4567-e89b-42d3-a456-426614174000")));
    }

    #[test]
    fn eos_ack_requires_exact_emitted_sample_count_and_connection_identity() {
        let nonce = Some("123e4567-e89b-42d3-a456-426614174000");
        let ack = serde_json::json!({"type":"audio_eos_ack", "session_id":"synthetic", "source":"mic", "final_sample_count":17, "eos_nonce":nonce.unwrap()});
        assert!(capture_eos_ack_matches(&ack, "synthetic", "mic", 17, nonce));
        assert!(!capture_eos_ack_matches(&ack, "synthetic", "mic", 18, nonce));
        assert!(!capture_eos_ack_matches(&ack, "other", "mic", 17, nonce));
        assert!(!capture_eos_ack_matches(&ack, "synthetic", "system", 17, nonce));
        for invalid in [serde_json::Value::Null, serde_json::json!(true), serde_json::json!(-1), serde_json::json!(17.0), serde_json::json!(17.5), serde_json::json!("17")] {
            let mut bad = ack.clone();
            bad["final_sample_count"] = invalid;
            assert!(!capture_eos_ack_matches(&bad, "synthetic", "mic", 17, nonce));
        }
    }

    #[test]
    fn eos_ack_requires_current_emitted_canonical_nonce_even_for_zero_frames() {
        let nonce = "123e4567-e89b-42d3-a456-426614174000";
        for count in [0, 641] {
            let ack = serde_json::json!({"type":"audio_eos_ack", "session_id":"synthetic", "source":"system", "final_sample_count":count, "eos_nonce":nonce});
            assert!(capture_eos_ack_matches(&ack, "synthetic", "system", count, Some(nonce)));
            assert!(!capture_eos_ack_matches(&ack, "synthetic", "system", count, None));
            assert!(!capture_eos_ack_matches(&ack, "synthetic", "system", count, Some("123e4567-e89b-42d3-a456-426614174001")));
            for invalid in [serde_json::Value::Null, serde_json::json!(true), serde_json::json!("123E4567-E89B-42D3-A456-426614174000"), serde_json::json!("123e4567e89b42d3a456426614174000"), serde_json::json!("stale")] {
                let mut bad = ack.clone();
                bad["eos_nonce"] = invalid;
                assert!(!capture_eos_ack_matches(&bad, "synthetic", "system", count, Some(nonce)));
            }
            assert!(!capture_eos_ack_matches(&ack, "synthetic", "system", count, Some("123E4567-E89B-42D3-A456-426614174000")));
            let mut extra = ack.clone();
            extra["stream_epoch"] = serde_json::json!(1);
            assert!(!capture_eos_ack_matches(&extra, "synthetic", "system", count, Some(nonce)));
        }
    }

    #[test]
    fn prestart_cancellation_requires_explicit_stop_and_no_authorization() {
        assert!(capture_cancelled_before_start(true, false));
        assert!(!capture_cancelled_before_start(false, false));
        assert!(!capture_cancelled_before_start(true, true));
        assert!(!capture_cancelled_before_start(false, true));
    }

    #[test]
    fn protocol_header_has_declared_shape() {
        // Byte-for-byte cross-language agreement is exercised from the sole
        // versioned fixture by tests/capture_protocol_v3_golden.rs.
        let frame = pack_protocol_v3(&[1, -2], 1, [7; 16], 2, 3, 4, 5, 6, 48_000, 8);
        assert_eq!(&frame[..4], b"MBT3");
        assert_eq!(frame[4], 3);
        assert_eq!(u16::from_le_bytes([frame[6], frame[7]]), 80);
        assert_eq!(frame.len(), 84);
    }

    #[test]
    fn every_restart_epoch_starts_with_explicit_discontinuity() {
        assert_eq!(initial_capture_flags(0), 0);
        assert_eq!(initial_capture_flags(1), PROTOCOL_FLAG_DISCONTINUITY);
        assert_eq!(initial_capture_flags(u64::MAX), PROTOCOL_FLAG_DISCONTINUITY);
    }

    #[test]
    fn windows_readiness_marker_binds_complete_launch_identity_and_capability() {
        let session = Uuid::parse_str("123e4567-e89b-12d3-a456-426614174000").unwrap();
        assert_eq!(
            capture_ready_marker("system", session, 7),
            "MALBIT_READY system 123e4567-e89b-12d3-a456-426614174000 7 capture_v3_network_owned_stop_v1"
        );
    }

    #[test]
    fn restarted_helper_first_frame_carries_discontinuity_on_wire() {
        let flags = initial_capture_flags(7);
        let frame = pack_protocol_v3(&[1, -2], 1, [7; 16], 7, 0, 4, 5, 0, 48_000, flags);
        assert_eq!(
            u32::from_le_bytes(frame[76..80].try_into().unwrap()),
            PROTOCOL_FLAG_DISCONTINUITY
        );
    }

    #[test]
    fn bounded_queue_drops_only_oldest_and_reports_it() {
        let queue = BoundedQueue::new(2);
        assert!(!queue.push_latest(1));
        assert!(!queue.push_latest(2));
        assert!(queue.push_latest(3));
        assert_eq!(queue.pop(), Some(2));
        assert_eq!(queue.pop(), Some(3));
        assert_eq!(queue.dropped(), 1);
        queue.close();
        assert_eq!(queue.pop(), None);
    }

    fn capture_values(source: &str) -> Vec<String> {
        vec![
            "malbit-audio-capture.exe".into(),
            "--port".into(),
            "8765".into(),
            "--source".into(),
            source.into(),
            "--session-id".into(),
            "123e4567-e89b-12d3-a456-426614174000".into(),
            "--stream-epoch".into(),
            "7".into(),
        ]
    }

    #[test]
    fn capture_parser_reads_mic_and_system_tokens_only_from_environment_contract() {
        for source in ["mic", "system"] {
            let parsed =
                parse_capture_args(&capture_values(source), Some("environment-secret".into()))
                    .unwrap();
            assert_eq!(parsed.source, source);
            assert_eq!(parsed.port, 8765);
            assert_eq!(parsed.token, "environment-secret");
            assert_eq!(
                parsed.session,
                Uuid::parse_str("123e4567-e89b-12d3-a456-426614174000").unwrap()
            );
            assert_eq!(parsed.stream_epoch, 7);
        }
    }

    #[test]
    fn capture_parser_fails_closed_without_nonempty_environment_token() {
        let values = capture_values("mic");
        for token in [None, Some(String::new())] {
            let error = parse_capture_args(&values, token).unwrap_err();
            assert!(
                error.contains(SIDECAR_TOKEN_ENV),
                "unexpected error: {error}"
            );
        }
    }

    #[test]
    fn capture_parser_rejects_legacy_argv_token_even_when_environment_is_valid() {
        let mut values = capture_values("system");
        values.extend(["--token".into(), "argv-secret".into()]);
        let error = parse_capture_args(&values, Some("environment-secret".into())).unwrap_err();
        assert!(error.contains("--token"), "unexpected error: {error}");
        assert!(
            !error.contains("argv-secret"),
            "secret leaked in error: {error}"
        );
    }

    #[test]
    fn pci_vendor_authority_uses_ids_not_adapter_names() {
        assert_eq!(pci_vendor_name(0x10DE), "nvidia");
        assert_eq!(pci_vendor_name(0x1002), "amd");
        assert_eq!(pci_vendor_name(0x8086), "intel");
        assert_eq!(pci_vendor_name(0x1414), "microsoft");
        assert_eq!(pci_vendor_name(0xFFFF), "unknown");
    }

    #[test]
    fn resampler_is_continuous_across_packet_boundaries() {
        let input: Vec<f32> = (0..480).map(|index| index as f32 / 480.0).collect();
        let mut one = BandlimitedResampler::new(48_000).unwrap();
        let mut all = one.process(&input).unwrap();
        all.extend(one.finish().unwrap());
        let mut split = BandlimitedResampler::new(48_000).unwrap();
        let mut pieces = split.process(&input[..173]).unwrap();
        pieces.extend(split.process(&input[173..391]).unwrap());
        pieces.extend(split.process(&input[391..]).unwrap());
        pieces.extend(split.finish().unwrap());
        assert_eq!(all.len(), 160);
        assert_eq!(all.len(), pieces.len());
        for (left, right) in all.iter().zip(pieces.iter()) {
            assert!((left - right).abs() < 1e-6);
        }
    }

    #[test]
    fn resampler_suppresses_out_of_band_aliases() {
        let signal = |frequency: f32| -> Vec<f32> {
            (0..48_000)
                .map(|index| {
                    (2.0 * std::f32::consts::PI * frequency * index as f32 / 48_000.0).sin()
                })
                .collect()
        };
        let rms = |values: &[f32]| -> f32 {
            (values.iter().map(|value| value * value).sum::<f32>() / values.len() as f32).sqrt()
        };
        let convert = |input: Vec<f32>| {
            let mut resampler = BandlimitedResampler::new(48_000).unwrap();
            let mut output = Vec::new();
            for chunk in input.chunks(317) {
                output.extend(resampler.process(chunk).unwrap());
            }
            output.extend(resampler.finish().unwrap());
            output
        };
        let passband = convert(signal(1_000.0));
        let rejected = convert(signal(12_000.0));
        assert_eq!(passband.len(), 16_000);
        assert!(rms(&passband[100..]) > 0.65);
        assert!(rms(&rejected[100..]) < 0.02);
    }

    const MILLI: u64 = 10_000;
    const SECOND: u64 = 1_000 * MILLI;

    #[test]
    fn five_quiet_minutes_keep_the_next_speech_at_the_right_time() {
        let mut gaps = CaptureGaps::new(true, 48_000, 0);
        let mut added = 0u64;
        for tick in 1..=1_200u64 {
            let now = tick * 250 * MILLI;
            added += gaps.idle(now).silence_frames as u64;
            assert!(added * SECOND / 48_000 <= now - SILENCE_LAG_100NS);
        }
        added += gaps.packet(Some(300 * SECOND), 480, false).silence_frames as u64;
        assert_eq!(added, 300 * 48_000);
        assert_eq!(gaps.counts, GapCounts { quiet_100ns: 300 * SECOND, ..Default::default() });
    }

    #[test]
    fn a_meeting_with_nothing_playing_is_all_quiet() {
        let mut gaps = CaptureGaps::new(true, 48_000, 0);
        let mut added = 0u64;
        for tick in 1..=2_400u64 {
            added += gaps.idle(tick * 250 * MILLI).silence_frames as u64;
        }
        added += gaps.finish(600 * SECOND).silence_frames as u64;
        assert_eq!(added, 600 * 48_000);
        assert_eq!(gaps.counts, GapCounts { quiet_100ns: 600 * SECOND, ..Default::default() });
    }

    #[test]
    fn a_microphone_dropout_is_filled_and_counted_as_lost() {
        let mut gaps = CaptureGaps::new(false, 48_000, 0);
        assert_eq!(gaps.packet(Some(0), 480, false), Fill::default());
        assert_eq!(gaps.packet(Some(10 * MILLI), 480, false), Fill::default());
        assert_eq!(gaps.idle(5 * SECOND), Fill::default());
        let fill = gaps.packet(Some(220 * MILLI), 480, false);
        assert_eq!(fill, Fill { silence_frames: 9_600, skipped_100ns: 0 });
        assert_eq!(
            gaps.counts,
            GapCounts { lost_100ns: 200 * MILLI, largest_lost_100ns: 200 * MILLI, quiet_100ns: 0 }
        );
    }

    #[test]
    fn jitter_and_an_hour_of_clock_drift_insert_nothing() {
        for computer_lane in [false, true] {
            let mut gaps = CaptureGaps::new(computer_lane, 48_000, 0);
            for index in 0..360_000u64 {
                // 10 ms packets, a device clock 100 ppm slow, up to 4 ms jitter.
                let stamp = index * 10 * MILLI + index * 10 + (index % 5) * MILLI;
                assert_eq!(gaps.packet(Some(stamp), 480, false), Fill::default());
                assert_eq!(gaps.idle(stamp + 12 * MILLI), Fill::default());
            }
            assert_eq!(gaps.counts, GapCounts::default());
        }
    }

    #[test]
    fn a_bad_time_stamp_is_ignored() {
        let mut gaps = CaptureGaps::new(false, 48_000, 0);
        assert_eq!(gaps.packet(Some(0), 480, false), Fill::default());
        assert_eq!(gaps.packet(None, 480, false), Fill::default());
        assert_eq!(gaps.packet(Some(20 * MILLI), 480, false), Fill::default());
        assert_eq!(gaps.counts, GapCounts::default());
    }

    #[test]
    fn the_computer_lane_counts_only_a_flagged_gap_as_lost() {
        let mut gaps = CaptureGaps::new(true, 48_000, 0);
        // Flagged, but nothing preceded it: quiet since the start.
        gaps.packet(Some(5 * SECOND), 480, true);
        gaps.packet(Some(6 * SECOND + 10 * MILLI), 480, true);
        gaps.packet(Some(8 * SECOND), 480, false);
        assert_eq!(gaps.counts.lost_100ns, SECOND);
        assert_eq!(gaps.counts.quiet_100ns, 5 * SECOND + 1_980 * MILLI);
    }

    #[test]
    fn a_microphone_that_stops_delivering_is_lost_until_stop() {
        let mut gaps = CaptureGaps::new(false, 48_000, 0);
        gaps.packet(Some(0), 480, false);
        let fill = gaps.finish(60 * SECOND);
        assert_eq!(fill.silence_frames, 5 * 48_000);
        assert_eq!(fill.skipped_100ns, 60 * SECOND - 10 * MILLI - MAX_STOP_FILL_100NS);
        assert_eq!(gaps.counts.lost_100ns, 60 * SECOND - 10 * MILLI);
    }

    #[test]
    fn a_slow_microphone_start_is_filled_but_not_lost() {
        let mut gaps = CaptureGaps::new(false, 48_000, 0);
        assert_eq!(gaps.packet(Some(2 * SECOND), 480, false).silence_frames, 2 * 48_000);
        assert_eq!(gaps.counts, GapCounts::default());
        // A microphone that never delivers at all is still lost audio.
        let mut silent = CaptureGaps::new(false, 48_000, 0);
        silent.finish(60 * SECOND);
        assert_eq!(silent.counts.lost_100ns, 60 * SECOND);
    }

    #[test]
    fn a_long_hole_is_filled_up_to_ten_minutes() {
        let mut gaps = CaptureGaps::new(false, 48_000, 0);
        gaps.packet(Some(0), 480, false);
        let fill = gaps.packet(Some(480 * SECOND), 480, false);
        assert_eq!(fill.silence_frames as u64, (480 * SECOND - 10 * MILLI) * 48 / 10_000);
        assert_eq!(fill.skipped_100ns, 0);
        let fill = gaps.packet(Some(1_680 * SECOND), 480, false);
        assert_eq!(fill.silence_frames, 600 * 48_000);
        assert_eq!(fill.skipped_100ns, 600 * SECOND - 10 * MILLI);
    }
}
