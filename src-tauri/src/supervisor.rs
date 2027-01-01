//! Process spawn/restart/recovery: the sidecar, the app-owned Ollama
//! instance, the Windows whisper.cpp helper, and the mic/system-audio/
//! screen-names capture helpers. Every long-lived child process this app
//! owns is spawned, supervised, and shut down from here.

use std::collections::VecDeque;
use std::fs::{File, OpenOptions};
#[cfg(target_os = "windows")]
use std::io::Write as _;
use std::io::{Read as _, Seek as _};
use std::net::SocketAddr;
#[cfg(unix)]
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest as _, Sha256};
use tauri::{AppHandle, Emitter};

#[path = "capture_slot_admission.rs"]
mod capture_slot_admission;
#[path = "sidecar_launch.rs"]
mod sidecar_launch;
use crate::capture_owned_stop::{
    admit_stop_poll, apply_stop_result, OwnedStop, StopIdentity, StopProgress, StopWriter,
    STOP_BUDGET,
};
use capture_slot_admission::{replacement_slot_available, with_current_slot};
use sidecar_launch::{
    configure_development_hf_cache, development_ollama_models, launcher_contract_satisfiable,
};

use crate::incident_log::{record_capture_incident, CaptureIncident};
use crate::model_install::{active_artifact_path, active_model_artifact};
use crate::paths::{
    application_support_dir, audiocap_bin, base_glossary_dir_for, bundle_resources_dir,
    executable_file_name, mic_capture_bin, recordings_dir, screen_names_bin, sidecar_helper_bin,
    sidecar_port, sidecar_source, SIDECAR_TOKEN_ENV,
};
use crate::platform;
use crate::platform::power::PowerEvent;
use crate::policy::{
    admit_production_runtime_spawn, production_models_ready_for, runtime_profile, RuntimeProfile,
    RuntimeSpawnPath,
};
use crate::runtime_authority::{
    load_verified_bootstrap_authority, load_verified_runtime_authority,
};
#[cfg(any(target_os = "macos", all(test, unix)))]
#[path = "ollama_payload_hold.rs"]
mod ollama_payload_hold;
#[cfg(any(target_os = "macos", all(test, unix)))]
use ollama_payload_hold::AdmittedOllamaPayload;
#[cfg(target_os = "macos")]
#[path = "ollama_request_broker.rs"]
mod ollama_request_broker;
#[cfg(target_os = "macos")]
#[path = "ollama_startup_owned.rs"]
mod ollama_startup_owned;
#[cfg(target_os = "macos")]
pub(crate) use ollama_request_broker::OllamaBroker;

pub(crate) struct SidecarSpawnOptions<'a> {
    pub(crate) token: &'a str,
    pub(crate) ollama_port: u16,
    pub(crate) ollama_broker_socket: Option<&'a Path>,
    pub(crate) whisper_port: u16,
    pub(crate) profile_id: Option<&'a str>,
    pub(crate) asr_artifact: &'a str,
    pub(crate) translation_artifact: &'a str,
    pub(crate) spawn_path: RuntimeSpawnPath,
}

pub(crate) struct SidecarSupervisorOptions {
    pub(crate) child_arc: Arc<Mutex<Option<Child>>>,
    pub(crate) shutting_down: Arc<AtomicBool>,
    pub(crate) permanent_failure: Arc<AtomicBool>,
    pub(crate) token: String,
    pub(crate) ollama_port: u16,
    pub(crate) ollama_broker_socket: Option<PathBuf>,
    pub(crate) whisper_port: u16,
    #[cfg(target_os = "windows")]
    pub(crate) whisper_runtime_ready: Arc<AtomicBool>,
    pub(crate) profile_id: Option<String>,
    pub(crate) asr_artifact: String,
    pub(crate) translation_artifact: String,
    pub(crate) mic_sup: CaptureSupervision,
    pub(crate) system_sup: CaptureSupervision,
}

// Keep the verified inputs in the same slot as the original process.
// Failed startup and cancellation are not evidence that the server exited.
pub(crate) struct WhisperChild {
    pub(crate) process: Child,
    #[cfg(any(windows, test))]
    _inputs: [platform::held_handles::HeldInput; 2],
}

#[cfg(any(windows, test))]
impl WhisperChild {
    fn spawn(
        command: &mut Command,
        inputs: [platform::held_handles::HeldInput; 2],
    ) -> std::io::Result<Self> {
        Ok(Self {
            process: command.spawn()?,
            _inputs: inputs,
        })
    }
}

pub(crate) struct WhisperSpawnOptions<'a> {
    pub(crate) child_arc: &'a Arc<Mutex<Option<WhisperChild>>>,
    pub(crate) ready: &'a AtomicBool,
    pub(crate) shutting_down: &'a AtomicBool,
    pub(crate) port: u16,
    pub(crate) asr_artifact: &'a str,
    pub(crate) runtime_artifact: &'a str,
    pub(crate) profile_id: Option<&'a str>,
    pub(crate) translation_artifact: &'a str,
    pub(crate) spawn_path: RuntimeSpawnPath,
}

pub(crate) struct WhisperSupervisorOptions {
    pub(crate) child_arc: Arc<Mutex<Option<WhisperChild>>>,
    pub(crate) ready: Arc<AtomicBool>,
    pub(crate) shutting_down: Arc<AtomicBool>,
    pub(crate) port: u16,
    pub(crate) profile_id: Option<String>,
    pub(crate) asr_artifact: String,
    pub(crate) translation_artifact: String,
    pub(crate) runtime_artifact: String,
}

pub(crate) struct OllamaManagerOptions {
    pub(crate) app: AppHandle,
    pub(crate) child_arc: Arc<Mutex<Option<Child>>>,
    pub(crate) binary_missing: Arc<AtomicBool>,
    pub(crate) shutting_down: Arc<AtomicBool>,
    pub(crate) port: u16,
    pub(crate) profile_id: Option<String>,
    pub(crate) asr_artifact: String,
    pub(crate) translation_artifact: String,
    pub(crate) restart_signal: PathBuf,
}

pub(crate) struct CaptureSupervisorOptions {
    pub(crate) app: AppHandle,
    pub(crate) token: String,
    pub(crate) port: u16,
    pub(crate) mic_child: Arc<Mutex<Option<Child>>>,
    pub(crate) mic_sup: CaptureSupervision,
    pub(crate) system_child: Arc<Mutex<Option<Child>>>,
    pub(crate) system_sup: CaptureSupervision,
    pub(crate) shutting_down: Arc<AtomicBool>,
}

// Supervision tuning: how often we poll the child, and the backoff bounds used
// when respawning after a crash so we never enter a hot crash loop.
const SUPERVISE_POLL: Duration = Duration::from_millis(500);
const RESPAWN_BACKOFF_MIN: Duration = Duration::from_millis(500);
const RESPAWN_BACKOFF_MAX: Duration = Duration::from_secs(10);

// Quit may recover unfinished transcript polishing from retained raw audio.
// Capture EOS and explicit Save-and-close remain separate admission gates.
#[cfg(not(target_os = "windows"))]
const RETIRE_GRACE: Duration = Duration::from_millis(300);
#[cfg(not(target_os = "windows"))]
const RETIRE_FORCE: Duration = Duration::from_millis(200);
#[cfg(target_os = "windows")]
const RETIRE_GRACE: Duration = Duration::from_secs(11);
#[cfg(target_os = "windows")]
const RETIRE_FORCE: Duration = Duration::from_secs(11);
const SHUTDOWN_TRANSPORT_BUDGET: Duration = Duration::from_millis(100);
// Existing stale-listener reclamation is outside app-owned Quit retirement.
const GRACEFUL_WAIT: Duration = Duration::from_secs(11);

// U8 (meeting-upgrade-plan): capture-binary (mic_capture / system_audio_capture)
// crash supervision. A capture helper that exits while the user still wants to
// record is restarted forever (owner decision 2026-12-16: nothing gives up
// while recording). Only the delay grows: 500 ms doubling to a 30 s ceiling.
const CAPTURE_RESTART_BACKOFF_START: Duration = Duration::from_millis(500);
const CAPTURE_RESTART_BACKOFF_CEILING: Duration = Duration::from_secs(30);
const CAPTURE_RESTART_JITTER_PERCENT: u128 = 20;
const CAPTURE_SUPERVISE_POLL: Duration = Duration::from_millis(500);
const CAPTURE_WAKE_SETTLE: Duration = Duration::from_millis(1500);
const CAPTURE_SPOOL_OPTION: &str = "--spool-path";
#[cfg(any(not(target_os = "windows"), test))]
const PURGE_TOMBSTONE_DB_ENV: &str = "MALBIT_PURGE_TOMBSTONE_DB";
#[cfg(any(not(target_os = "windows"), test))]
const PURGE_LOCK_DIRECTORY: &str = "purge-locks";
#[cfg(any(not(target_os = "windows"), test))]
const PURGE_TOMBSTONE_DIRECTORY: &str = "purge-tombstones";
#[cfg(target_os = "windows")]
const CAPTURE_HELPER_READY_CAPABILITY: &str = "capture_v3_network_owned_stop_v1";
#[cfg(not(target_os = "windows"))]
const CAPTURE_HELPER_READY_CAPABILITY: &str = "capture_v3_durable_spool_owned_stop_v1";

// C6 fixup (SONNET_FIXUP_PLAN_2026-07-08.md): without this, a capture binary
// that hit a couple of transient blips early in a long meeting (Bluetooth mic
// hiccup, brief CoreAudio glitch) would permanently burn restart budget it
// never gets back — so a THIRD, unrelated blip near the end of a 2-hour
// meeting hits "exhausted restarts" and kills the whole capture, even though
// the process has otherwise been healthy for hours. After this many
// consecutive seconds with no exit, the crash streak resets to zero so the
// next blip restarts after the shortest delay again.
const CAPTURE_RESTART_REPLENISH_AFTER: Duration = Duration::from_secs(600);

// Device/default-device and AVAudioEngine reconfiguration exits are ordinary
// environmental churn, not process crashes. They keep a separate rolling
// count (never the crash streak) that only paces the backoff, so Bluetooth
// flapping cannot hot-loop; it never stops the restarts.
const CAPTURE_ENVIRONMENTAL_RESTART_WINDOW: Duration = Duration::from_secs(60 * 60);

// App-owned Ollama lifecycle. Each launch selects a private loopback port and
// passes it directly to the sidecar; an unrelated system Ollama is never used.
const OLLAMA_CONNECT_TIMEOUT: Duration = Duration::from_millis(500);
const OLLAMA_BOOT_TIMEOUT: Duration = Duration::from_secs(15);
const OLLAMA_BOOT_POLL: Duration = Duration::from_millis(500);
const OLLAMA_SUPERVISE_POLL: Duration = Duration::from_secs(2);

// 1 initial spawn + 3 respawns per BURST — not per app lifetime. Mirrors
// CAPTURE_RESTART_REPLENISH_AFTER's reasoning: a child that stayed up this
// long earned a fresh budget, and an exhausted burst backs off and re-arms
// instead of abandoning supervision until the next app launch. 2026-08-24: a
// launch-time 4-strike burnout permanently killed the managed Ollama, which
// left an entire real meeting untranslated behind a sticky "model
// unavailable" banner — a meeting app's translation lane must self-heal.
const OLLAMA_MAX_SPAWNS: u32 = 4;
const OLLAMA_SPAWN_REPLENISH_AFTER: Duration = Duration::from_secs(60);
const OLLAMA_GIVEUP_BACKOFF: Duration = Duration::from_secs(60);

// Hard live cap for logs/ollama-runtime.log. Ollama writes through app-owned
// pipe drainers so the file cannot grow without bound during a long-lived
// process (truncating only at the next spawn is too late for an hours-long
// meeting).
const OLLAMA_LOG_MAX_BYTES: u64 = 512 * 1024;
/// llama-server keeps finished prompts in RAM, up to 8192 MiB by default; one long
/// Windows run grew it to 2.7 GB and hit its memory headroom stop.
#[cfg(windows)]
const OLLAMA_PROMPT_CACHE_MIB: &str = "256";
// Loading takes 9-11 s on the RTX 4050 laptop; with the CPU and memory full it
// missed 20 s four times in a row, which leaves the app without speech to text.
#[cfg(target_os = "windows")]
const WHISPER_BOOT_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum CapturePowerPhase {
    #[default]
    Awake,
    Sleeping,
    SettlingUntil(Instant),
}

impl CapturePowerPhase {
    fn update(self, event: PowerEvent, now: Instant) -> Self {
        match (self, event) {
            (Self::Sleeping, PowerEvent::DidWake) => Self::SettlingUntil(now + CAPTURE_WAKE_SETTLE),
            (_, PowerEvent::WillSleep) => Self::Sleeping,
            _ => self,
        }
    }

    fn ready_to_resume(self, now: Instant) -> bool {
        matches!(self, Self::SettlingUntil(deadline) if now >= deadline)
    }
}

// U8 (meeting-upgrade-plan): per-capture-helper crash-supervision state.
// `should_run` records USER INTENT ("start" was called, "stop" wasn't yet) so
// the supervisor thread can tell an unexpected crash (respawn it) apart from
// an intentional stop (do nothing). `last_err` is filled by a stderr-reader
// thread parsing this binary's "MALBIT_ERR <code> <reason>" line (U9) so a
// terminal failure can be reported with a real reason, not a bare exit code.
// `last_device` remembers mic_capture's `--device` argument (if any) so a
// crash-restart targets the same device instead of silently falling back to
// default input.
#[derive(Clone)]
pub(crate) struct CaptureSupervision {
    pub(crate) should_run: Arc<AtomicBool>,
    // Early intent fence plus exact retained attempt, always inspected under
    // the child-slot lock before Start/supervisor may poll or replace it.
    pub(crate) stop_requested: Arc<AtomicBool>,
    pub(crate) stop_attempt: Arc<Mutex<Option<OwnedStop>>>,
    pub(crate) stop_operation: Arc<Mutex<()>>,
    exit_pending: Arc<AtomicBool>,
    // R3 (2026-08-26): distinguishes the normal start_* race (intent is true
    // just before the child slot is filled) from a respawn attempt that could
    // not create a child at all. Without this bit, the latter becomes a
    // permanent `should_run=true, child=None` state that every later poll
    // mistakes for the former, so no second retry or terminal alert occurs.
    pub(crate) respawn_pending: Arc<AtomicBool>,
    /// Consecutive crash restarts since the last healthy stretch. Only paces the
    /// backoff; it is never a budget and nothing is refused when it is large.
    pub(crate) consecutive_crashes: Arc<Mutex<u32>>,
    pub(crate) last_err: Arc<Mutex<Option<(i32, String)>>>,
    pub(crate) last_device: Arc<Mutex<Option<String>>>,
    // Protocol-v3 capture helpers bind every frame to the session created by
    // the UI/Rust coordinator. Kept for crash-respawn so a helper can never
    // resume into a later session accidentally.
    pub(crate) last_session_id: Arc<Mutex<Option<String>>>,
    pub(crate) stream_epoch: Arc<Mutex<u64>>,
    // C6 fixup: when the currently-running child was last (re)spawned, so the
    // supervisor can tell "healthy for CAPTURE_RESTART_REPLENISH_AFTER" apart
    // from "just started" and reset the crash streak. None while nothing
    // has been spawned yet.
    pub(crate) healthy_since: Arc<Mutex<Option<Instant>>>,
    // Rolling timestamps for helper-local MALBIT_ERR 9/10 exits. Kept apart
    // from `consecutive_crashes` so expected device churn cannot lengthen crash backoff.
    environmental_restart_times: Arc<Mutex<VecDeque<Instant>>>,
    power: Arc<Mutex<CapturePowerPhase>>,
    resume_after_power: Arc<AtomicBool>,
    worker: Arc<OnceLock<std::thread::Thread>>,
}

impl CaptureSupervision {
    pub(crate) fn new() -> Self {
        Self {
            should_run: Arc::new(AtomicBool::new(false)),
            stop_requested: Arc::new(AtomicBool::new(false)),
            stop_attempt: Arc::new(Mutex::new(None)),
            stop_operation: Arc::new(Mutex::new(())),
            exit_pending: Arc::new(AtomicBool::new(false)),
            respawn_pending: Arc::new(AtomicBool::new(false)),
            consecutive_crashes: Arc::new(Mutex::new(0)),
            last_err: Arc::new(Mutex::new(None)),
            last_device: Arc::new(Mutex::new(None)),
            last_session_id: Arc::new(Mutex::new(None)),
            stream_epoch: Arc::new(Mutex::new(0)),
            healthy_since: Arc::new(Mutex::new(None)),
            environmental_restart_times: Arc::new(Mutex::new(VecDeque::new())),
            power: Arc::new(Mutex::new(CapturePowerPhase::Awake)),
            resume_after_power: Arc::new(AtomicBool::new(false)),
            worker: Arc::new(OnceLock::new()),
        }
    }

    pub(crate) fn with_exit_pending(mut self, pending: Arc<AtomicBool>) -> Self {
        self.exit_pending = pending;
        self
    }
}

#[derive(Default)]
pub(crate) struct CaptureCloseAdmission {
    pub(crate) generation: u64,
    pub(crate) confirming: bool,
    pub(crate) accepted: bool,
    pub(crate) session_id: Option<String>,
}
pub(crate) const MAX_CLOSE_GENERATION: u64 = 9_007_199_254_740_991;

pub(crate) static SPEECH_NOT_INCLUDED: AtomicBool = AtomicBool::new(false);

pub(crate) struct SidecarState {
    // The session token is shared with the frontend (via get_sidecar_config) and
    // reused by the supervisor on respawn, so a fresh sidecar accepts the
    // already-connected client without a new handshake/token.
    pub(crate) token: String,
    pub(crate) port: u16,
    pub(crate) child: Arc<Mutex<Option<Child>>>,
    pub(crate) shutting_down: Arc<AtomicBool>,
    // Opt-in driverless system-audio capture helper (online-meeting source, and
    // meeting mode's dual capture since U1). Streams to the same sidecar over WS.
    pub(crate) audiocap: Arc<Mutex<Option<Child>>>,
    // Native default-mic capture helper (Presentation and Meeting modes).
    // Replaces the browser's getUserMedia, which is granted at every OS/WebKit
    // permission gate but never actually activates a CoreAudio capture session
    // on this build (see audiocap/mic_capture.swift for the full explanation).
    pub(crate) mic_capture: Arc<Mutex<Option<Child>>>,
    pub(crate) mic_sup: CaptureSupervision,
    pub(crate) system_sup: CaptureSupervision,
    // V30 (Meeting Plan V2): screen-OCR speaker-name helper (`screen-names`).
    // Optional companion to system-audio capture,
    // deliberately UNsupervised — a crash in experimental OCR code idles the
    // name feature but must never touch live meeting audio.
    pub(crate) screen_names: Arc<Mutex<Option<Child>>>,
    pub(crate) names_sup: CaptureSupervision,
    pub(crate) capture_exit_pending: Arc<AtomicBool>,
    pub(crate) capture_close: Mutex<CaptureCloseAdmission>,
    // Latest backend-admitted Start UUID survives native Stop clearing lane
    // identities. Close binds this UUID to its own prompt generation.
    pub(crate) capture_session: Mutex<Option<String>>,
}

/// Called only while holding the actual child slot, before any poll/reap.
pub(crate) fn capture_start_not_stopping(sup: &CaptureSupervision) -> Result<(), String> {
    // A completed lane stays closed until the ENTIRE selected transaction
    // releases its guard. This try-lock cannot deadlock Stop (which holds the
    // operation first and only try-locks the actual child slot).
    let _operation = sup
        .stop_operation
        .try_lock()
        .map_err(|_| "capture Stop transaction in progress; retry required")?;
    if sup.exit_pending.load(Ordering::SeqCst)
        || sup.stop_requested.load(Ordering::SeqCst)
        || sup
            .stop_attempt
            .try_lock()
            .map_err(|_| "capture stop state busy")?
            .is_some()
    {
        return Err("capture stop/recovery pending; retry Stop before starting".into());
    }
    if *sup
        .power
        .try_lock()
        .map_err(|_| "capture power transition busy")?
        != CapturePowerPhase::Awake
    {
        return Err("capture is paused for system sleep or device recovery".into());
    }
    Ok(())
}

pub(crate) fn capture_power_event(state: &SidecarState, event: PowerEvent) {
    let now = Instant::now();
    for supervision in [&state.mic_sup, &state.system_sup] {
        if let Ok(mut phase) = supervision.power.lock() {
            *phase = phase.update(event, now);
        }
        if let Some(worker) = supervision.worker.get() {
            worker.unpark();
        }
    }
}

/// Explicit cancel/window-close-error rollback only. Hold all lane operations
/// and actual Start slots while reopening admission; never clear unresolved
/// Stop custody. Live capture without a Stop reservation may continue when the
/// user cancels the original Save-and-close prompt.
pub(crate) fn reserve_capture_close(state: &SidecarState) -> Result<(), String> {
    // Short metadata serialization only. Child/operation locks below use
    // try_lock; observers and native control never run under capture_close.
    let mut close = state
        .capture_close
        .lock()
        .map_err(|_| "close admission poisoned")?;
    // Invalidate an old displayed Cancel BEFORE observing state or doing any
    // work for a newer native close request. Accepted/confirming callbacks are
    // continuations of the same reservation, not newly displayed prompts.
    if !close.confirming && !close.accepted {
        close.generation = close
            .generation
            .checked_add(1)
            .filter(|generation| *generation <= MAX_CLOSE_GENERATION)
            .ok_or_else(|| "close generation exhausted".to_string())?;
    }
    state.capture_exit_pending.store(true, Ordering::SeqCst);
    Ok(())
}

pub(crate) fn cancel_capture_close(
    state: &SidecarState,
    generation: u64,
    on_cancel: impl FnOnce(),
) -> Result<(), String> {
    let mut close = state
        .capture_close
        .lock()
        .map_err(|_| "close admission poisoned")?;
    if generation == 0
        || close.generation != generation
        || close.confirming
        || close.accepted
        || !state.capture_exit_pending.load(Ordering::SeqCst)
    {
        return Err("stale close generation or confirmation in progress".into());
    }
    let mut operations = Vec::new();
    for sup in [&state.mic_sup, &state.system_sup, &state.names_sup] {
        operations.push(
            sup.stop_operation
                .try_lock()
                .map_err(|_| "native Stop still in progress; retry required")?,
        );
    }
    let _mic = state
        .mic_capture
        .try_lock()
        .map_err(|_| "capture slot busy")?;
    let _system = state.audiocap.try_lock().map_err(|_| "capture slot busy")?;
    let _names = state
        .screen_names
        .try_lock()
        .map_err(|_| "capture slot busy")?;
    for sup in [&state.mic_sup, &state.system_sup, &state.names_sup] {
        if sup.stop_requested.load(Ordering::SeqCst)
            || sup
                .stop_attempt
                .try_lock()
                .map_err(|_| "capture stop state busy")?
                .is_some()
        {
            return Err(
                "native Stop recovery is unresolved; retry Stop before cancelling close".into(),
            );
        }
    }
    state.capture_exit_pending.store(false, Ordering::SeqCst);
    close.session_id = None;
    on_cancel(); // atomics only; no observer/IPC callback under this lock
    Ok(())
}

fn poll_owned_capture_stop(
    slot: &Arc<Mutex<Option<Child>>>,
    sup: &CaptureSupervision,
    expected_session: Option<&str>,
    started: Instant,
    preserve_session: bool,
) -> Result<StopProgress, String> {
    if started.elapsed() > STOP_BUDGET {
        return Err("capture stop timed out; retry required (custody retained)".into());
    }
    let mut slot = slot
        .try_lock()
        .map_err(|_| "capture slot busy; retry Stop (custody retained)")?;
    let mut session = sup
        .last_session_id
        .try_lock()
        .map_err(|_| "capture identity busy")?;
    if expected_session.is_some_and(|expected| session.as_deref() != Some(expected)) {
        return Ok(StopProgress::Complete); // stale abort cannot stop a newer session
    }
    if !preserve_session {
        sup.stop_requested.store(true, Ordering::SeqCst);
        sup.should_run.store(false, Ordering::SeqCst);
        sup.respawn_pending.store(false, Ordering::SeqCst);
        sup.resume_after_power.store(false, Ordering::SeqCst);
    }
    let mut attempt = sup
        .stop_attempt
        .try_lock()
        .map_err(|_| "capture stop attempt busy")?;
    let Some(child) = slot.as_mut() else {
        if attempt.is_some() {
            return Err("capture stop lost original slot; recovery required".into());
        }
        if !preserve_session {
            *session = None;
        }
        sup.stop_requested.store(false, Ordering::SeqCst);
        return Ok(StopProgress::Complete);
    };
    let identity = StopIdentity {
        child_id: child.id(), // comparison only, never a signal/lookup authority
        session: session.clone(),
        epoch: *sup
            .stream_epoch
            .try_lock()
            .map_err(|_| "capture epoch busy")?,
    };
    if attempt.is_none() {
        let mut owned = OwnedStop {
            identity: identity.clone(),
            writer: None,
            error: None,
        };
        // Nonblocking on Unix, and a single retained writer on Windows. No
        // synchronous write/flush ever runs on this IPC/exit caller.
        #[cfg(unix)]
        if let Some(pipe) = child.stdin.as_ref() {
            use std::os::fd::AsRawFd as _;
            let fd = pipe.as_raw_fd();
            // SAFETY: borrowed live app-owned pipe; no PID/process operation.
            let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
            if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0
            {
                owned.error =
                    Some("capture stop pipe nonblocking setup failed; custody retained".into());
            }
        }
        if owned.error.is_none() {
            match child.stdin.take() {
                Some(stdin) => owned.writer = Some(StopWriter::start(stdin)),
                None => {
                    owned.error = Some(
                        "capture helper has no admitted owned stop pipe; custody retained".into(),
                    )
                }
            }
        }
        *attempt = Some(owned);
    }
    let owned = attempt.as_mut().expect("owned stop installed");
    let control = match &owned.error {
        Some(error) => Some(Err(error.clone())),
        None => owned.writer.as_mut().and_then(StopWriter::poll),
    };
    let result = admit_stop_poll(
        &owned.identity,
        &identity,
        started.elapsed().as_nanos(),
        STOP_BUDGET.as_nanos(),
        control,
        || {
            child
                .try_wait()
                .map(|status| status.map(|status| status.code().unwrap_or(-1)))
                .map_err(|error| format!("capture stop poll failed: {error}; custody retained"))
        },
    );
    let result = if started.elapsed() > STOP_BUDGET {
        Err("capture stop timed out; retry required (custody retained)".into())
    } else {
        result
    };
    let progress = apply_stop_result(&mut slot, &mut attempt, result)?;
    if matches!(
        progress,
        StopProgress::Complete | StopProgress::CancelledBeforeStart
    ) {
        // Release only exact settled control + clean EOS0 or source-proven
        // empty-before-start24. Neither disposition claims the session sealed.
        if !preserve_session {
            *session = None;
        }
        if let Ok(mut healthy) = sup.healthy_since.try_lock() {
            *healthy = None;
        }
        sup.stop_requested.store(false, Ordering::SeqCst);
    }
    Ok(progress)
}

/// All selected channels begin before waiting and share one platform Stop deadline.
/// A failed lane does not prevent control delivery to the other lanes. No
/// generic sidecar/model shutdown semantics are used by this capture boundary.
pub(crate) fn stop_owned_captures(
    state: &SidecarState,
    mic: bool,
    system: bool,
    expected_session: Option<&str>,
) -> Result<(), String> {
    stop_capture_lanes(
        [
            (mic, &state.mic_capture, &state.mic_sup),
            (system, &state.audiocap, &state.system_sup),
            (system, &state.screen_names, &state.names_sup),
        ],
        expected_session,
    )
}

type CaptureStopLane<'a> = (bool, &'a Arc<Mutex<Option<Child>>>, &'a CaptureSupervision);

fn stop_capture_lanes(
    lanes: [CaptureStopLane<'_>; 3],
    expected_session: Option<&str>,
) -> Result<(), String> {
    stop_capture_lanes_before(lanes, expected_session, Instant::now() + STOP_BUDGET)
}

pub(crate) fn stop_owned_captures_before(
    state: &SidecarState,
    deadline: Instant,
) -> Result<(), String> {
    stop_capture_lanes_before(
        [
            (true, &state.mic_capture, &state.mic_sup),
            (true, &state.audiocap, &state.system_sup),
            (true, &state.screen_names, &state.names_sup),
        ],
        None,
        deadline,
    )
}

fn stop_capture_lanes_before(
    lanes: [CaptureStopLane<'_>; 3],
    expected_session: Option<&str>,
    deadline: Instant,
) -> Result<(), String> {
    let started = Instant::now();
    let deadline = deadline.min(started + STOP_BUDGET);
    if started >= deadline {
        return Err("capture stop deadline; custody retained".into());
    }
    // One caller per lane for its complete deadline. Parallel mic/system IPC
    // remains supported; duplicate/all-lane Stop cannot continue polling after
    // another caller released the original child and a new Start installed B.
    let mut operations = Vec::new();
    for (selected, _, sup) in lanes {
        if selected {
            operations.push(
                sup.stop_operation
                    .try_lock()
                    .map_err(|_| "capture Stop already in progress; retry required")?,
            );
        }
    }
    if expected_session.is_none() {
        for (selected, _, sup) in lanes {
            if selected {
                sup.stop_requested.store(true, Ordering::SeqCst);
                sup.should_run.store(false, Ordering::SeqCst);
            }
        }
    }
    let mut finished = lanes.map(|(selected, _, _)| !selected);
    let mut errors: [Option<String>; 3] = [None, None, None];
    loop {
        for (index, (selected, slot, sup)) in lanes.iter().enumerate() {
            if !selected || finished[index] {
                continue;
            }
            match poll_owned_capture_stop(slot, sup, expected_session, started, false) {
                Ok(StopProgress::Complete | StopProgress::CancelledBeforeStart) => {
                    finished[index] = true
                }
                Ok(StopProgress::Pending) => {}
                Err(error) => {
                    errors[index] = Some(error);
                    finished[index] = true;
                }
            }
        }
        if finished.iter().all(|finished| *finished) {
            break;
        }
        if Instant::now() >= deadline {
            for (index, done) in finished.iter().enumerate() {
                if !done {
                    errors[index] =
                        Some("capture stop timed out; retry required (custody retained)".into());
                }
            }
            break;
        }
        std::thread::sleep(
            Duration::from_millis(5).min(deadline.saturating_duration_since(Instant::now())),
        );
    }
    match errors.into_iter().flatten().next() {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

pub(crate) enum SidecarSpawnOutcome {
    Spawned(Child),
    CustodyRetained(Child),
    RetryableFailure,
    PermanentFailure(&'static str),
}

/// Convert a typed spawn result into the owned child slot while latching and
/// durably recording a permanent configuration failure exactly once.
pub(crate) fn accept_sidecar_spawn_outcome(
    outcome: SidecarSpawnOutcome,
    permanent_failure: &AtomicBool,
) -> Option<Child> {
    accept_sidecar_spawn_outcome_with(outcome, permanent_failure, record_capture_incident)
}

fn accept_sidecar_spawn_outcome_with<F>(
    outcome: SidecarSpawnOutcome,
    permanent_failure: &AtomicBool,
    record: F,
) -> Option<Child>
where
    F: FnOnce(CaptureIncident),
{
    match outcome {
        SidecarSpawnOutcome::Spawned(child) => Some(child),
        SidecarSpawnOutcome::CustodyRetained(child) => {
            permanent_failure.store(true, Ordering::SeqCst);
            Some(child)
        }
        SidecarSpawnOutcome::RetryableFailure => None,
        SidecarSpawnOutcome::PermanentFailure(reason) => {
            // A Windows release without the speech package: the UI says so instead of waiting.
            if cfg!(target_os = "windows") && reason == "bundled-sidecar-tooling-missing" {
                SPEECH_NOT_INCLUDED.store(true, Ordering::SeqCst);
            }
            if permanent_failure
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                record(
                    CaptureIncident::new("sidecar_start", "permanent_failure")
                        .source("sidecar")
                        .error(-1, reason),
                );
            }
            None
        }
    }
}

/// The private Ollama instance owned by this app. A process without this child
/// handle is never adopted or managed.
pub(crate) struct OllamaState {
    pub(crate) child: Arc<Mutex<Option<Child>>>,
    pub(crate) binary_missing: Arc<AtomicBool>,
    pub(crate) port: u16,
    #[cfg(target_os = "macos")]
    pub(crate) broker: Option<Arc<OllamaBroker>>,
}

pub(crate) struct WhisperState {
    pub(crate) child: Arc<Mutex<Option<WhisperChild>>>,
    pub(crate) ready: Arc<AtomicBool>,
    pub(crate) shutting_down: Arc<AtomicBool>,
    pub(crate) port: u16,
}

fn clear_strict_child_environment(command: &mut Command) {
    command.env_clear();
    #[cfg(target_os = "windows")]
    if let Some(system_root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", system_root);
    }
}

// U9 (meeting-upgrade-plan): both capture binaries print one machine-parsable
// "MALBIT_ERR <code> <reason>" line to stderr on every fatal exit. This reader
// thread tees every stderr line to our own stderr (unchanged debuggability)
// and additionally captures the last MALBIT_ERR line into `last_err` so the
// supervisor (U8) can report a real reason, not just an exit code.
fn spawn_stderr_reader(
    stderr: std::process::ChildStderr,
    prefix: &'static str,
    last_err: Arc<Mutex<Option<(i32, String)>>>,
) {
    use std::io::BufRead as _;
    std::thread::spawn(move || {
        let reader = std::io::BufReader::new(stderr);
        for line in reader.lines().map_while(Result::ok) {
            eprintln!("[{prefix}] {line}");
            if let Some(rest) = line.split("MALBIT_ERR ").nth(1) {
                let mut parts = rest.splitn(2, ' ');
                if let (Some(code_str), Some(reason)) = (parts.next(), parts.next()) {
                    if let Ok(code) = code_str.parse::<i32>() {
                        if let Ok(mut guard) = last_err.lock() {
                            *guard = Some((code, reason.trim().to_string()));
                        }
                    }
                }
            }
        }
    });
}

/// Protocol-v3 capture helpers announce when their authenticated
/// WebSocket hello has reached the sidecar. Waiting for that announcement
/// makes the frontend's subsequent `start` command a deterministic barrier:
/// every requested channel is already registered, while WASAPI itself remains
/// paused until the sidecar authorizes the durable session. The Swift helpers
/// emit the same marker. Requiring it on macOS is also the compatibility gate
/// that prevents a newly rebuilt checkout helper from running under an older
/// installed shell: a helper that exits before its authenticated hello (for
/// example because its required spool launch contract is missing) makes the
/// start command fail before the HUD can claim a meeting is pending.
fn capture_helper_ready_marker(
    source: &str,
    session_id: &str,
    stream_epoch: u64,
    capability: &str,
) -> Result<String, String> {
    if source != "mic" && source != "system" {
        return Err("capture readiness source must be mic or system".into());
    }
    uuid::Uuid::parse_str(session_id)
        .map_err(|error| format!("invalid capture readiness session ID: {error}"))?;
    if capability.is_empty() || capability.chars().any(char::is_whitespace) {
        return Err("capture readiness capability must be one non-empty token".into());
    }
    Ok(format!(
        "MALBIT_READY {source} {session_id} {stream_epoch} {capability}"
    ))
}

fn await_capture_helper_ready(
    child: &mut Child,
    prefix: &'static str,
    source: &str,
    session_id: &str,
    stream_epoch: u64,
    capability: &str,
) -> Result<(), String> {
    let expected = capture_helper_ready_marker(source, session_id, stream_epoch, capability)?;
    await_helper_ready_marker(child, prefix, expected)
}

fn await_helper_ready_marker(
    child: &mut Child,
    prefix: &'static str,
    expected: String,
) -> Result<(), String> {
    use std::io::BufRead as _;
    use std::sync::mpsc;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| format!("{prefix} readiness pipe is unavailable"))?;
    let (sender, receiver) = mpsc::sync_channel(1);
    std::thread::spawn(move || {
        let reader = std::io::BufReader::new(stdout);
        let mut reported = false;
        for line in reader.lines().map_while(Result::ok) {
            println!("[{prefix}] {line}");
            if !reported
                && (line.starts_with("MALBIT_READY")
                    || line.starts_with("MALBIT_SCREEN_NAMES_READY"))
            {
                reported = true;
                let result = if line == expected {
                    Ok(())
                } else {
                    Err(format!(
                        "{prefix} reported an incompatible capture readiness marker"
                    ))
                };
                let _ = sender.send(result);
            }
        }
    });
    match receiver.recv_timeout(Duration::from_secs(5)) {
        Ok(result) => result,
        Err(mpsc::RecvTimeoutError::Timeout) => Err(format!(
            "{prefix} did not complete its authenticated sidecar hello"
        )),
        Err(mpsc::RecvTimeoutError::Disconnected) => Err(format!(
            "{prefix} exited before reporting compatible capture readiness"
        )),
    }
}

#[cfg(not(target_os = "windows"))]
fn configure_microphone_settings(command: &mut Command, config: &crate::config::MalbitConfig) {
    if config.aec_enabled {
        command.arg("--vpio");
    }
}

/// Configure the one Windows capture binary used for both microphone and
/// system-loopback capture. Authentication is environment-only by contract:
/// the token must never enter the child argument vector.
#[cfg(any(target_os = "windows", test))]
fn configure_windows_capture_command(
    command: &mut Command,
    token: &str,
    port: u16,
    source: &str,
    session_id: &str,
    stream_epoch: u64,
) -> Result<(), String> {
    if token.is_empty() {
        return Err(format!("{SIDECAR_TOKEN_ENV} is empty"));
    }
    if source != "mic" && source != "system" {
        return Err("capture source must be mic or system".into());
    }
    uuid::Uuid::parse_str(session_id)
        .map_err(|error| format!("invalid capture session ID: {error}"))?;

    command
        .arg("--port")
        .arg(port.to_string())
        .arg("--source")
        .arg(source)
        .arg("--session-id")
        .arg(session_id)
        .arg("--stream-epoch")
        .arg(stream_epoch.to_string())
        .env(SIDECAR_TOKEN_ENV, token);
    Ok(())
}

/// Configure the macOS mic-capture/system-audio-capture Swift helpers'
/// launch: port, token (env-only, never argv — SEC-03), and, when available,
/// the protocol-v3 session identity. Pulled out of spawn_mic_capture/
/// spawn_audiocap so both share one launch contract and it stays unit-
/// testable without depending on a locally built audiocap/mic-capture or
/// audiocap/system-audio-capture binary existing (those two functions return
/// early — before ever touching argv — when the binary is absent).
///
/// `session_id`/`stream_epoch` mirror the Windows helper's `--session-id`/
/// `--stream-epoch` (configure_windows_capture_command above): the Swift
/// helper's protocol-v3 hello must declare the SAME session UUID the
/// frontend's own `start` message sends the sidecar directly, or the
/// sidecar's `capture_start` authorization (matched by session_id) never
/// reaches it and the helper times out waiting for authorization. Absent
/// only for a manual/dev invocation with no session_id, which
/// parseCaptureSessionArgs (capture_protocol_v3.swift) tolerates by minting
/// its own session UUID.
#[cfg(any(not(target_os = "windows"), test))]
fn configure_macos_capture_command(
    command: &mut Command,
    token: &str,
    port: u16,
    source: &str,
    session_id: Option<&str>,
    stream_epoch: u64,
    recordings_base: &Path,
) -> Result<(), String> {
    let lifecycle_root = purge_lifecycle_root()?;
    configure_macos_capture_command_in(
        command,
        token,
        port,
        source,
        session_id,
        stream_epoch,
        recordings_base,
        &lifecycle_root,
    )
}

#[cfg(any(not(target_os = "windows"), test))]
#[allow(clippy::too_many_arguments)]
fn configure_macos_capture_command_in(
    command: &mut Command,
    token: &str,
    port: u16,
    source: &str,
    session_id: Option<&str>,
    stream_epoch: u64,
    recordings_base: &Path,
    lifecycle_root: &Path,
) -> Result<(), String> {
    if token.is_empty() {
        return Err(format!("{SIDECAR_TOKEN_ENV} is empty"));
    }
    if source != "mic" && source != "system" {
        return Err("capture source must be mic or system".into());
    }
    command
        .arg("--port")
        .arg(port.to_string())
        .arg("--owned-stop-pipe")
        .stdin(Stdio::piped())
        .env(SIDECAR_TOKEN_ENV, token);
    if let Some(session_id) = session_id {
        uuid::Uuid::parse_str(session_id)
            .map_err(|error| format!("invalid capture session ID: {error}"))?;
        // AU-28: acquire the shared lifecycle fence before touching the
        // recordings tree. A separate inherited descriptor holds the same
        // open file description across exec, independently of Stop stdin
        // and parent lifetime. A purge owns the same
        // bucket exclusively and can neither overlap this mkdir nor race a
        // later helper restart into a deleted session.
        let lifecycle_lock = acquire_capture_lifecycle_lock_in(lifecycle_root, session_id)?;
        let spool_path =
            prepare_macos_capture_spool_path(recordings_base, session_id, source, stream_epoch)?;
        #[cfg(unix)]
        inherit_capture_lifecycle_lock(command, lifecycle_lock)?;
        #[cfg(not(unix))]
        drop(lifecycle_lock); // This macOS configuration is test-only on Windows.
        command
            .arg("--session-id")
            .arg(session_id)
            .arg("--stream-epoch")
            .arg(stream_epoch.to_string())
            .arg(CAPTURE_SPOOL_OPTION)
            .arg(spool_path);
    }
    Ok(())
}

#[cfg(unix)]
fn inherit_capture_lifecycle_lock(command: &mut Command, lock: File) -> Result<(), String> {
    use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
    use std::os::unix::process::CommandExt as _;

    // Reserve a descriptor above stdio before Command allocates its pipes.
    // CLOEXEC stays set in the parent, including during unrelated spawns.
    let fd = unsafe { libc::fcntl(lock.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 3) };
    if fd < 0 {
        return Err(format!(
            "could not duplicate capture lifecycle lock: {}",
            std::io::Error::last_os_error()
        ));
    }
    let inherited = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: the owned descriptor keeps its number reserved until Command is
    // dropped. After fork only async-signal-safe fcntl calls and errno capture
    // occur; no allocation, locks, logging, or destructors run in this callback.
    // Production constructs a fresh Command per spawn and drops it on return;
    // retaining/reusing Command would retain this parent's lock copy too.
    unsafe {
        command.pre_exec(move || {
            let fd = inherited.as_raw_fd();
            let flags = libc::fcntl(fd, libc::F_GETFD);
            if flags < 0 || libc::fcntl(fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) < 0 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    Ok(())
}

/// Resolve the lifecycle namespace shared with sidecar/session_lifecycle.py.
/// The test-only DB override is interpreted as an absolute path by Python, so
/// normalize a relative Rust value against the current directory as well.
#[cfg(any(not(target_os = "windows"), test))]
fn purge_lifecycle_root() -> Result<PathBuf, String> {
    purge_lifecycle_root_in(
        runtime_profile(),
        || std::env::var_os(PURGE_TOMBSTONE_DB_ENV).map(PathBuf::from),
        application_support_dir,
    )
}

#[cfg(unix)]
pub(crate) fn hold_recovery_session_lifecycle(session_id: &str) -> Result<File, String> {
    acquire_capture_lifecycle_lock_in(&purge_lifecycle_root()?, session_id)
}

#[cfg(any(not(target_os = "windows"), test))]
fn purge_lifecycle_root_in(
    profile: RuntimeProfile,
    override_path: impl FnOnce() -> Option<PathBuf>,
    support_dir: impl FnOnce() -> Option<PathBuf>,
) -> Result<PathBuf, String> {
    // Strict sidecar startup clears the inherited environment. Native capture
    // must use the same lifecycle directory, including when an override was
    // present in the desktop process's environment.
    if let Some(configured) = (profile == RuntimeProfile::Development)
        .then(override_path)
        .flatten()
    {
        let absolute = if configured.is_absolute() {
            configured
        } else {
            std::env::current_dir()
                .map_err(|error| format!("could not resolve purge lifecycle directory: {error}"))?
                .join(configured)
        };
        return absolute
            .parent()
            .map(Path::to_path_buf)
            .ok_or_else(|| "purge tombstone database has no parent directory".to_string());
    }
    support_dir().ok_or_else(|| "could not resolve purge lifecycle directory".to_string())
}

#[cfg(any(not(target_os = "windows"), test))]
fn capture_lifecycle_identity(session_id: &str) -> String {
    format!("{:x}", Sha256::digest(session_id.as_bytes()))
}

#[cfg(any(not(target_os = "windows"), test))]
fn inspect_lifecycle_directory(
    path: &Path,
    label: &str,
    require_private_mode: bool,
) -> Result<bool, String> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(format!("could not inspect {label}: {error}")),
    };
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(format!("{label} is not a real directory"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if metadata.uid() != unsafe { libc::geteuid() } {
            return Err(format!("{label} is not owned by the current user"));
        }
        if require_private_mode && metadata.mode() & 0o077 != 0 {
            return Err(format!("{label} is not private"));
        }
    }
    Ok(true)
}

/// Take the native capture producer side of AU-28's cross-process fence.
///
/// Ordering is the safety property: create/open the bounded hash-bucket lock,
/// take a non-blocking shared flock, then inspect the exact full-hash marker.
/// No session directory or helper spool exists before all three steps pass.
/// Any marker entry (including a symlink or malformed/non-regular object) is
/// conservative evidence that the session identity is permanently retired.
#[cfg(any(not(target_os = "windows"), test))]
fn acquire_capture_lifecycle_lock_in(
    lifecycle_root: &Path,
    session_id: &str,
) -> Result<File, String> {
    uuid::Uuid::parse_str(session_id)
        .map_err(|error| format!("invalid capture session ID: {error}"))?;
    let identity = capture_lifecycle_identity(session_id);
    std::fs::create_dir_all(lifecycle_root)
        .map_err(|error| format!("could not create capture lifecycle root: {error}"))?;
    if !inspect_lifecycle_directory(lifecycle_root, "capture lifecycle root", false)? {
        return Err("capture lifecycle root disappeared".to_string());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(lifecycle_root, std::fs::Permissions::from_mode(0o700))
            .map_err(|error| format!("could not secure capture lifecycle root: {error}"))?;
    }
    if !inspect_lifecycle_directory(lifecycle_root, "capture lifecycle root", true)? {
        return Err("capture lifecycle root disappeared".to_string());
    }
    let lock_dir = lifecycle_root.join(PURGE_LOCK_DIRECTORY);
    std::fs::create_dir_all(&lock_dir)
        .map_err(|error| format!("could not create capture lifecycle lock directory: {error}"))?;
    if !inspect_lifecycle_directory(&lock_dir, "capture lifecycle lock directory", false)? {
        return Err("capture lifecycle lock directory disappeared".to_string());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&lock_dir, std::fs::Permissions::from_mode(0o700)).map_err(
            |error| format!("could not secure capture lifecycle lock directory: {error}"),
        )?;
    }
    if !inspect_lifecycle_directory(&lock_dir, "capture lifecycle lock directory", true)? {
        return Err("capture lifecycle lock directory disappeared".to_string());
    }

    let lock_path = lock_dir.join(format!("{}.lock", &identity[..3]));
    let mut options = OpenOptions::new();
    options.create(true).read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .mode(0o600)
            .custom_flags(libc::O_NONBLOCK | libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let lock = options
        .open(&lock_path)
        .map_err(|error| format!("could not open capture lifecycle lock: {error}"))?;

    #[cfg(unix)]
    {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};
        let metadata = lock
            .metadata()
            .map_err(|error| format!("could not inspect capture lifecycle lock: {error}"))?;
        if !metadata.file_type().is_file() || metadata.nlink() != 1 {
            return Err("capture lifecycle lock is not a private regular file".to_string());
        }
        if metadata.uid() != unsafe { libc::geteuid() } {
            return Err("capture lifecycle lock is not owned by the current user".to_string());
        }
        lock.set_permissions(std::fs::Permissions::from_mode(0o600))
            .map_err(|error| format!("could not secure capture lifecycle lock: {error}"))?;
        let secured = lock
            .metadata()
            .map_err(|error| format!("could not re-inspect capture lifecycle lock: {error}"))?;
        if !secured.file_type().is_file()
            || secured.nlink() != 1
            || secured.uid() != unsafe { libc::geteuid() }
            || secured.mode() & 0o077 != 0
        {
            return Err("capture lifecycle lock lost its private authority".to_string());
        }
        let result = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_SH | libc::LOCK_NB) };
        if result != 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() == Some(libc::EACCES)
                || error.raw_os_error() == Some(libc::EAGAIN)
            {
                return Err("capture session is being purged".to_string());
            }
            return Err(format!("could not lock capture lifecycle bucket: {error}"));
        }
    }

    let marker_root = lifecycle_root.join(PURGE_TOMBSTONE_DIRECTORY);
    if !inspect_lifecycle_directory(&marker_root, "purge tombstone directory", true)? {
        return Ok(lock);
    }
    let marker_bucket = marker_root.join(&identity[..3]);
    if !inspect_lifecycle_directory(&marker_bucket, "purge tombstone bucket", true)? {
        return Ok(lock);
    }
    let marker = marker_bucket.join(format!("{identity}.tombstone"));
    match std::fs::symlink_metadata(&marker) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(lock),
        Ok(_) => Err("capture session was permanently purged".to_string()),
        Err(error) => Err(format!(
            "could not inspect capture session purge marker: {error}"
        )),
    }
}

/// Create the only directory tree the native helper may use for an epoch.
/// Artifact files themselves are deliberately left for the helper's
/// O_EXCL/O_NOFOLLOW opens, so a reused epoch can never be overwritten.
#[cfg(any(not(target_os = "windows"), test))]
fn prepare_macos_capture_spool_path(
    base: &Path,
    session_id: &str,
    source: &str,
    stream_epoch: u64,
) -> Result<PathBuf, String> {
    uuid::Uuid::parse_str(session_id)
        .map_err(|error| format!("invalid capture session ID: {error}"))?;
    if source != "mic" && source != "system" {
        return Err("capture source must be mic or system".into());
    }
    std::fs::create_dir_all(base)
        .map_err(|error| format!("could not create recordings directory: {error}"))?;
    let session_dir = base.join(session_id);
    let spool_dir = session_dir.join("helper-spool");
    for directory in [&session_dir, &spool_dir] {
        match std::fs::symlink_metadata(directory) {
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
                return Err(format!(
                    "capture spool directory is not a real directory: {}",
                    directory.display()
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                std::fs::create_dir(directory).map_err(|create_error| {
                    format!(
                        "could not create capture spool directory {}: {create_error}",
                        directory.display()
                    )
                })?;
            }
            Err(error) => {
                return Err(format!(
                    "could not inspect capture spool directory {}: {error}",
                    directory.display()
                ));
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(directory, std::fs::Permissions::from_mode(0o700)).map_err(
                |error| {
                    format!(
                        "could not secure capture spool directory {}: {error}",
                        directory.display()
                    )
                },
            )?;
        }
    }
    let path = spool_dir.join(format!("{source}-epoch-{stream_epoch}.pcm"));
    for candidate in [
        path.clone(),
        PathBuf::from(format!("{}.frames", path.display())),
        PathBuf::from(format!("{}.ledger.json", path.display())),
    ] {
        match std::fs::symlink_metadata(&candidate) {
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) => {
                return Err(format!(
                    "capture spool epoch already exists: {}",
                    candidate.display()
                ));
            }
            Err(error) => {
                return Err(format!(
                    "could not inspect capture spool epoch {}: {error}",
                    candidate.display()
                ));
            }
        }
    }
    Ok(path)
}

pub(crate) fn spawn_audiocap(
    token: &str,
    port: u16,
    session_id: Option<&str>,
    stream_epoch: u64,
    last_err: Arc<Mutex<Option<(i32, String)>>>,
) -> Option<Child> {
    let Some(session_id) = session_id else {
        eprintln!("[tauri] system capture requires a supervisor-issued session ID");
        return None;
    };
    let _recordings = match recordings_dir() {
        Ok(root) => root,
        Err(error) => {
            eprintln!("[tauri] system capture recordings root refused: {error}");
            if let Ok(mut slot) = last_err.lock() {
                *slot = Some((-2, error));
            }
            return None;
        }
    };
    let bin = audiocap_bin();
    if !bin.exists() {
        eprintln!(
            "[tauri] audiocap binary not found at {bin:?}; build audiocap/ (see audiocap/build.sh)"
        );
        return None;
    }
    let mut cmd = platform::audio::helper_command(platform::audio::AudioChannel::System, &bin);
    #[cfg(target_os = "windows")]
    {
        if let Err(error) = configure_windows_capture_command(
            &mut cmd,
            token,
            port,
            "system",
            session_id,
            stream_epoch,
        ) {
            eprintln!("[tauri] invalid system capture launch: {error}");
            return None;
        }
        cmd.stdin(Stdio::piped());
    }
    #[cfg(not(target_os = "windows"))]
    if let Err(error) = configure_macos_capture_command(
        &mut cmd,
        token,
        port,
        "system",
        Some(session_id),
        stream_epoch,
        &_recordings,
    ) {
        eprintln!("[tauri] invalid system capture launch: {error}");
        return None;
    }
    // Every protocol-v3 helper emits one authenticated MALBIT_READY marker.
    // Keep stdout private to this readiness gate on both macOS and Windows.
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    platform::prepare_child(&mut cmd);
    match cmd.spawn() {
        Ok(mut child) => {
            if let Err(error) = platform::contain_child(&child) {
                eprintln!("[tauri] failed to contain system capture child: {error}");
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            println!("[tauri] system-audio capture spawned (pid {})", child.id());
            if let Some(stderr) = child.stderr.take() {
                spawn_stderr_reader(stderr, "audiocap", last_err);
            }
            if let Err(error) = await_capture_helper_ready(
                &mut child,
                "audiocap",
                "system",
                session_id,
                stream_epoch,
                CAPTURE_HELPER_READY_CAPABILITY,
            ) {
                eprintln!("[tauri] {error}");
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Some(child)
        }
        Err(e) => {
            eprintln!("[tauri] failed to spawn audiocap: {e}");
            None
        }
    }
}

pub(crate) fn spawn_screen_names(
    token: &str,
    port: u16,
    last_err: Arc<Mutex<Option<(i32, String)>>>,
) -> Option<Child> {
    let bin = screen_names_bin();
    if !bin.exists() {
        eprintln!("[tauri] screen-names binary not found at {bin:?}; build audiocap/ (see audiocap/build.sh)");
        return None;
    }
    let mut cmd = Command::new(&bin);
    // 2026-07-26 (audit SEC-03): env, not argv -- argv is trivially
    // recoverable by any same-uid process via `ps`/`ps aux`; env vars need
    // /proc/<pid>/environ or an entitled process-info API. Not a hard
    // security boundary (see docs/CONTRACTS.md) but a real, free hardening.
    cmd.arg("--port")
        .arg(port.to_string())
        .arg("--owned-stop-pipe")
        .env("MALBIT_SIDECAR_TOKEN", token);
    cmd.stdin(Stdio::piped());
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    platform::prepare_child(&mut cmd);
    match cmd.spawn() {
        Ok(mut child) => {
            if let Err(error) = platform::contain_child(&child) {
                eprintln!("[tauri] failed to contain screen helper child: {error}");
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            println!("[tauri] screen-names helper spawned (pid {})", child.id());
            if let Some(stderr) = child.stderr.take() {
                spawn_stderr_reader(stderr, "screennames", last_err);
            }
            if let Err(error) = await_helper_ready_marker(
                &mut child,
                "screennames",
                "MALBIT_SCREEN_NAMES_READY owned_stop_v1".into(),
            ) {
                eprintln!("[tauri] {error}");
                // Existing pre-admission startup cleanup, not a successful Stop.
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Some(child)
        }
        Err(e) => {
            eprintln!("[tauri] failed to spawn screen-names: {e}");
            None
        }
    }
}

pub(crate) fn spawn_mic_capture(
    token: &str,
    port: u16,
    device: Option<&str>,
    session_id: Option<&str>,
    stream_epoch: u64,
    last_err: Arc<Mutex<Option<(i32, String)>>>,
) -> Option<Child> {
    let Some(session_id) = session_id else {
        eprintln!("[tauri] microphone capture requires a supervisor-issued session ID");
        return None;
    };
    let _recordings = match recordings_dir() {
        Ok(root) => root,
        Err(error) => {
            eprintln!("[tauri] microphone capture recordings root refused: {error}");
            if let Ok(mut slot) = last_err.lock() {
                *slot = Some((-2, error));
            }
            return None;
        }
    };
    let bin = mic_capture_bin();
    if !bin.exists() {
        eprintln!("[tauri] mic-capture binary not found at {bin:?}; build audiocap/ (see audiocap/build.sh)");
        return None;
    }
    let mut cmd = platform::audio::helper_command(platform::audio::AudioChannel::Mic, &bin);
    #[cfg(feature = "isolated-replay")]
    if crate::acceptance_file_capture() {
        let input = application_support_dir()?.join("acceptance.wav");
        if !input.is_file() {
            eprintln!("[tauri] Acceptance input is missing");
            return None;
        }
        cmd.arg("--acceptance-file").arg(input);
    }
    #[cfg(target_os = "windows")]
    {
        if let Err(error) = configure_windows_capture_command(
            &mut cmd,
            token,
            port,
            "mic",
            session_id,
            stream_epoch,
        ) {
            eprintln!("[tauri] invalid mic capture launch: {error}");
            return None;
        }
        cmd.stdin(Stdio::piped());
    }
    #[cfg(not(target_os = "windows"))]
    if let Err(error) = configure_macos_capture_command(
        &mut cmd,
        token,
        port,
        "mic",
        Some(session_id),
        stream_epoch,
        &_recordings,
    ) {
        eprintln!("[tauri] invalid mic capture launch: {error}");
        return None;
    }
    #[cfg(not(target_os = "windows"))]
    configure_microphone_settings(&mut cmd, &crate::paths::typed_config());
    // Meeting mode's fallback path (BlackHole etc.) passes its selected input
    // device's name so the helper captures that instead of the system
    // default; absent for Presentation mode and Meeting mode's dual-capture
    // path (U1), which both want the default (physical) input.
    if let Some(d) = device {
        cmd.arg("--device").arg(d);
    }
    // See spawn_audiocap: readiness is a cross-platform protocol contract,
    // not a Windows-only process detail.
    cmd.stdout(Stdio::piped());
    cmd.stderr(Stdio::piped());
    platform::prepare_child(&mut cmd);
    match cmd.spawn() {
        Ok(mut child) => {
            if let Err(error) = platform::contain_child(&child) {
                eprintln!("[tauri] failed to contain mic capture child: {error}");
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            println!("[tauri] mic capture spawned (pid {})", child.id());
            if let Some(stderr) = child.stderr.take() {
                spawn_stderr_reader(stderr, "miccap", last_err);
            }
            if let Err(error) = await_capture_helper_ready(
                &mut child,
                "miccap",
                "mic",
                session_id,
                stream_epoch,
                CAPTURE_HELPER_READY_CAPABILITY,
            ) {
                eprintln!("[tauri] {error}");
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            Some(child)
        }
        Err(e) => {
            eprintln!("[tauri] failed to spawn mic-capture: {e}");
            None
        }
    }
}

fn selected_sidecar_generation(
    dir: &Path,
    provenance: crate::paths::SidecarProvenance,
) -> Result<PathBuf, String> {
    base_glossary_dir_for(dir, provenance)
}

fn direct_sidecar_command(python: &Path, main: &Path, use_prod_data: bool) -> Command {
    let mut command = Command::new(python);
    command.arg("-B").arg(main);
    if use_prod_data {
        command.arg("--use-prod-data");
    }
    command
}

pub(crate) fn spawn_sidecar(
    options: SidecarSpawnOptions<'_>,
    #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
    ollama_broker: Option<&Arc<OllamaBroker>>,
) -> SidecarSpawnOutcome {
    let SidecarSpawnOptions {
        token,
        ollama_port,
        ollama_broker_socket,
        whisper_port: _whisper_port,
        profile_id,
        asr_artifact,
        translation_artifact,
        spawn_path,
    } = options;

    #[cfg(all(target_os = "macos", not(feature = "owned-ollama-control-candidate")))]
    let broker_missing = ollama_broker_socket.is_none();
    #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
    let broker_missing = ollama_broker.is_none();
    #[cfg(target_os = "macos")]
    if runtime_profile() == RuntimeProfile::Strict && broker_missing {
        return SidecarSpawnOutcome::PermanentFailure("owned-ollama-broker-missing");
    }
    // Resolve and validate the selected generation before any policy/model or
    // tooling-existence check. A relative override, the strict-build missing
    // sentinel, a link escape, or a missing sibling glossary cannot heal by
    // respawning, so classifying it as retryable would create an endless loop.
    let (dir, provenance) = sidecar_source();
    let glossary_dir = match selected_sidecar_generation(&dir, provenance) {
        Ok(path) => path,
        Err(error) => {
            eprintln!("[tauri] refusing sidecar with invalid generation layout: {error}");
            return SidecarSpawnOutcome::PermanentFailure("sidecar-generation-layout-invalid");
        }
    };
    if let Err(error) = admit_production_runtime_spawn(
        spawn_path,
        profile_id,
        asr_artifact,
        translation_artifact,
        None,
    ) {
        eprintln!("[tauri] {error}");
        return SidecarSpawnOutcome::RetryableFailure;
    }
    // R-24 (F-02): a strict runtime profile refuses a sidecar resolved from a
    // mutable checkout. Checked at every spawn, not once at boot, so a policy
    // that turns the strict profile on takes effect on the next supervisor
    // respawn rather than requiring a relaunch to become enforceable.
    if let Err(error) = crate::policy::ensure_immutable_runtime() {
        eprintln!("[tauri] sidecar start refused: {error}");
        return SidecarSpawnOutcome::RetryableFailure;
    }
    if provenance == crate::paths::SidecarProvenance::DevCheckout {
        println!(
            "[tauri] DEV MODE: sidecar resolved from a mutable checkout at {}; \
             this installation is not a reproducible artifact",
            dir.display()
        );
    }
    let launcher = bundle_resources_dir().and_then(|root| {
        if cfg!(target_os = "macos") {
            root.parent().map(|contents| {
                contents
                    .join("MacOS")
                    .join(executable_file_name("malbit-sidecar-launcher"))
            })
        } else {
            Some(
                root.join("helpers")
                    .join(executable_file_name("malbit-sidecar-launcher")),
            )
        }
    });
    let bundled_python = bundle_resources_dir().map(|root| {
        if cfg!(target_os = "windows") {
            root.join("runtime/python/python.exe")
        } else {
            root.join("runtime/python/bin/python3")
        }
    });
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    if !launcher.as_ref().is_some_and(|path| path.is_file())
        || !bundled_python.as_ref().is_some_and(|path| path.is_file())
    {
        eprintln!("[tauri] signed bundled sidecar launcher/runtime is missing; refusing a development fallback");
        return SidecarSpawnOutcome::PermanentFailure("bundled-sidecar-tooling-missing");
    }
    // The launcher requires the strict broker. A bundled development runtime
    // owns its Python directly; staging assets must not opt it into strict launch.
    let bundled_python = bundled_python.filter(|path| path.is_file());
    let bundled_sidecar_main = bundle_resources_dir()
        .map(|root| root.join("sidecar").join("main.py"))
        .filter(|path| path.is_file());
    let launcher_contract_satisfiable = launcher_contract_satisfiable(
        runtime_profile() == RuntimeProfile::Strict,
        bundled_python.as_deref(),
        bundled_sidecar_main.as_deref(),
    );
    let python = bundled_python.unwrap_or_else(|| {
        if cfg!(target_os = "windows") {
            dir.join(".venv312/Scripts/python.exe")
        } else {
            dir.join(".venv312/bin/python")
        }
    });
    let main = dir.join("main.py");
    if !python.exists() || !main.exists() {
        eprintln!("[tauri] sidecar not found in {dir:?}; start it manually or set MALBIT_SIDECAR_DIR in config.json");
        return SidecarSpawnOutcome::PermanentFailure("selected-sidecar-tooling-missing");
    }
    let usable_launcher = launcher
        .filter(|path| path.is_file())
        .filter(|_| launcher_contract_satisfiable);
    let mut cmd = if let Some(path) = usable_launcher {
        Command::new(path)
    } else {
        if launcher_contract_satisfiable {
            eprintln!("[tauri] bundled runtime is staged but the sidecar launcher is missing; using the interpreter directly");
        }
        direct_sidecar_command(&python, &main, crate::paths::development_uses_prod_data())
    };
    if crate::policy::runtime_profile() == crate::policy::RuntimeProfile::Strict {
        // A denylist of MALBIT_* names still left PATH, PYTHONPATH, HOME,
        // native-loader variables and future library-specific controls under
        // the caller's authority.  Strict production starts from no inherited
        // environment; every value below is then supplied by this process from
        // an authenticated path, signed authority, or a closed literal.
        clear_strict_child_environment(&mut cmd);
    }
    let strict_authority = if runtime_profile() == RuntimeProfile::Strict {
        let Some(profile) = profile_id else {
            return SidecarSpawnOutcome::RetryableFailure;
        };
        let authority = load_verified_runtime_authority(profile);
        match authority {
            Ok(report) => Some(report),
            Err(error) => {
                eprintln!("[tauri] fresh sidecar runtime authority refused: {error}");
                return SidecarSpawnOutcome::RetryableFailure;
            }
        }
    } else {
        None
    };
    let strict_asr = strict_authority
        .as_ref()
        .and_then(|r| r.artifact("asr-model"));
    let strict_translation = strict_authority
        .as_ref()
        .and_then(|r| r.artifact("translation-model"));
    if strict_authority.is_some() && (strict_asr.is_none() || strict_translation.is_none()) {
        return SidecarSpawnOutcome::RetryableFailure;
    }
    let asr_digest = strict_asr
        .map(|row| row.sha256.clone())
        .or_else(|| {
            active_model_artifact(asr_artifact).and_then(|artifact| {
                artifact
                    .get("sha256")
                    .and_then(|value| value.as_str())
                    .map(str::to_string)
            })
        })
        .unwrap_or_else(|| "missing".into());
    let llm_digest = strict_translation
        .map(|row| row.sha256.clone())
        .or_else(|| {
            active_model_artifact(translation_artifact).and_then(|artifact| {
                artifact
                    .get("sha256")
                    .and_then(|value| value.as_str())
                    .map(str::to_string)
            })
        })
        .unwrap_or_else(|| "missing".into());
    let llm_model = strict_translation
        .map(|row| row.runtime_name.clone())
        .or_else(|| {
            active_model_artifact(translation_artifact).and_then(|artifact| {
                artifact
                    .get("runtime_name")
                    .and_then(|value| value.as_str())
                    .map(str::to_string)
            })
        })
        .unwrap_or_else(|| "qwen3:8b".into());
    cmd.current_dir(&dir)
        .env_remove("MALBIT_SIDECAR_TOKEN")
        .env_remove("MALBIT_WS_PORT")
        .env_remove("MALBIT_OLLAMA_HOST")
        .env_remove("MALBIT_APPLICATION_SUPPORT_DIR")
        .env_remove("MALBIT_RESOURCE_DIR")
        .env_remove("MALBIT_GLOSSARY_DIR")
        .env_remove("MALBIT_REQUIRE_MODEL_INTEGRITY")
        .env_remove("MALBIT_STT_MODEL")
        .env_remove("MALBIT_WHISPER_MODEL_DIGEST")
        .env_remove("MALBIT_QWEN_MODEL_DIGEST")
        .env_remove("MALBIT_TRANSLATION_MODEL")
        .env("PYTHONUNBUFFERED", "1");
    let speech_draft = sidecar_helper_bin("speech-draft");
    let resource_monitor = sidecar_helper_bin(if cfg!(target_os = "windows") {
        "malbit-resource-monitor"
    } else {
        "resource-monitor"
    });
    let active_whisper = strict_asr
        .map(|row| row.path.clone())
        .or_else(|| active_artifact_path(asr_artifact))
        .unwrap_or_default();
    let development_recordings_dir = if runtime_profile() == RuntimeProfile::Development {
        match recordings_dir() {
            Ok(path) => Some(crate::startup_context::process_path(&path)),
            Err(error) => {
                eprintln!("[tauri] development recordings directory refused: {error}");
                return SidecarSpawnOutcome::PermanentFailure("recordings-directory-unavailable");
            }
        }
    } else {
        None
    };
    cmd.env_remove("MALBIT_RECORDINGS_DIR");
    let build_identity = crate::build_identity::support_build_identity();
    cmd.env(
        crate::startup_context::ENVIRONMENT_NAME,
        crate::startup_context::environment(
            crate::startup_context::StartupPaths {
                speech_draft_bin: Some(&speech_draft),
                resource_monitor_bin: Some(&resource_monitor),
                ollama_restart_signal: ollama_restart_signal_path(token).as_deref(),
                ollama_broker_socket,
                resource_dir: bundle_resources_dir().as_deref(),
                base_glossary_dir: Some(&glossary_dir),
            },
            Some(crate::startup_context::StartupTransport {
                ws_port: sidecar_port(),
                ollama_port,
                sidecar_token: token,
                recordings_dir: development_recordings_dir,
                application_support_dir: application_support_dir()
                    .as_deref()
                    .map(crate::startup_context::process_path),
            }),
            Some(crate::startup_context::StartupModels {
                asr_backend: if cfg!(target_os = "windows") {
                    Some(crate::startup_context::StartupAsrBackend::WhisperCpp)
                } else if runtime_profile() == RuntimeProfile::Strict {
                    Some(crate::startup_context::StartupAsrBackend::MlxWhisper)
                } else {
                    None
                },
                asr_digest: &asr_digest,
                asr_model: active_whisper
                    .is_dir()
                    .then(|| crate::startup_context::process_path(&active_whisper)),
                llm_digest: &llm_digest,
                llm_model: &llm_model,
            }),
            build_identity
                .source_fingerprint_sha256
                .or(build_identity.commit),
        ),
    );
    #[cfg(target_os = "windows")]
    cmd.env(
        "MALBIT_WHISPER_CPP_ENDPOINT",
        format!("http://127.0.0.1:{_whisper_port}/inference"),
    );
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        cmd.env_remove(proxy);
    }
    #[cfg(target_os = "macos")]
    if runtime_profile() == RuntimeProfile::Strict {
        cmd.env("MALBIT_OLLAMA_BROKER_CONTROL_FD", "pathname");
    }
    cmd.env("NO_PROXY", "127.0.0.1,localhost,::1")
        .env("no_proxy", "127.0.0.1,localhost,::1")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("OLLAMA_NO_CLOUD", "1");
    if runtime_profile() == RuntimeProfile::Strict {
        cmd.env("MALBIT_PRODUCTION", "1");
    } else if provenance == crate::paths::SidecarProvenance::Bundled {
        let _ = configure_development_hf_cache(
            &mut cmd,
            false,
            bundle_resources_dir().as_deref(),
            &dir,
        );
    }
    #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
    let broker_control = if let Some(broker) = ollama_broker {
        match OllamaBroker::prepare_control(&mut cmd) {
            Ok(control) => Some((broker, control)),
            Err(_) => {
                return SidecarSpawnOutcome::PermanentFailure("owned-ollama-control-unavailable")
            }
        }
    } else {
        None
    };
    platform::prepare_child(&mut cmd);
    match cmd.spawn() {
        Ok(child) => {
            // Drop the parent's copy of every inherited command descriptor.
            drop(cmd);
            if let Err(error) = platform::contain_child(&child) {
                eprintln!("[tauri] failed to contain sidecar child: {error}");
                return SidecarSpawnOutcome::CustodyRetained(child);
            }
            #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
            if let Some((broker, channel)) = broker_control {
                if broker.bind_sidecar_control(channel, &child).is_err() {
                    return SidecarSpawnOutcome::CustodyRetained(child);
                }
            }
            println!("[tauri] sidecar spawned (pid {})", child.id());
            SidecarSpawnOutcome::Spawned(child)
        }
        Err(e) => {
            eprintln!("[tauri] failed to spawn sidecar: {e}");
            SidecarSpawnOutcome::RetryableFailure
        }
    }
}

/// Retire an app-owned child only after its original terminal wait and the
/// complete prepared process group have closed. Unknown custody is an error.
struct OwnedChildRetirement<'a> {
    child: &'a mut Child,
}

impl crate::sidecar_retirement::Operations for OwnedChildRetirement<'_> {
    fn terminal(&mut self) -> Result<bool, String> {
        platform::try_wait_owned_tree(self.child)
            .map(|status| status.is_some())
            .map_err(|error| format!("owned child original wait failed; custody retained: {error}"))
    }
    fn group_empty(&mut self) -> bool {
        #[cfg(unix)]
        {
            !platform::child_tree_alive(self.child)
        }
        #[cfg(not(unix))]
        {
            true
        } // Direct-child evidence only; not a Windows job-empty proof.
    }
    fn request_shutdown(&mut self) -> Result<(), String> {
        Err("owned child has no graceful stop transport".into())
    }
    fn signal(&mut self, force: bool) -> Result<(), String> {
        platform::contain_child(self.child)?;
        #[cfg(unix)]
        {
            platform::signal_child_tree(self.child, force)
        }
        #[cfg(not(unix))]
        {
            let _ = force;
            self.child.kill().map_err(|error| error.to_string())
        }
    }
}

fn owned_child_complete(child: &mut Child) -> Result<bool, String> {
    crate::sidecar_retirement::complete(&mut OwnedChildRetirement { child })
}

pub(crate) fn shutdown_child_before(child: &mut Child, deadline: Instant) -> Result<(), String> {
    if Instant::now() >= deadline {
        return Err("owned retirement deadline; custody retained".into());
    }
    let force = RETIRE_FORCE.min(deadline.saturating_duration_since(Instant::now()));
    let graceful = (Instant::now() + RETIRE_GRACE).min(deadline - force);
    crate::sidecar_retirement::retire_before(
        &mut OwnedChildRetirement { child },
        graceful,
        deadline,
    )
}

pub(crate) fn shutdown_sidecar_child_before(
    child: &mut Child,
    token: &str,
    port: u16,
    deadline: Instant,
) -> Result<(), String> {
    if Instant::now() >= deadline {
        return Err("sidecar retirement deadline; custody retained".into());
    }
    let force = RETIRE_FORCE.min(deadline.saturating_duration_since(Instant::now()));
    let graceful = (Instant::now() + RETIRE_GRACE).min(deadline - force);
    crate::sidecar_retirement::retire_before(
        &mut SidecarRetirement {
            child,
            token,
            port,
            deadline: Some(deadline),
        },
        graceful,
        deadline,
    )
}

pub(crate) fn shutdown_child(child: &mut Child) -> Result<(), String> {
    #[cfg(unix)]
    {
        crate::sidecar_retirement::retire_bounded(
            &mut OwnedChildRetirement { child },
            RETIRE_GRACE,
            RETIRE_FORCE,
        )
    }
    #[cfg(not(unix))]
    {
        #[cfg(target_os = "windows")]
        if let Some(mut input) = child.stdin.take() {
            writeln!(input, "stop")
                .and_then(|_| input.flush())
                .map_err(|error| format!("owned child stop request failed: {error}"))?;
            drop(input);
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline {
                match child.try_wait().map_err(|error| {
                    format!("owned child original wait failed; custody retained: {error}")
                })? {
                    Some(_) => return Ok(()),
                    None => std::thread::sleep(Duration::from_millis(25)),
                }
            }
        }
        child
            .kill()
            .map_err(|error| format!("owned child force failed; custody retained: {error}"))?;
        child.wait().map_err(|error| {
            format!("owned child original wait failed; custody retained: {error}")
        })?;
        Ok(())
    }
}

#[cfg(test)]
fn request_sidecar_shutdown(token: &str, port: u16) -> Result<(), String> {
    request_sidecar_shutdown_before(token, port, Instant::now() + SHUTDOWN_TRANSPORT_BUDGET)
}

fn request_sidecar_shutdown_before(
    token: &str,
    port: u16,
    deadline: Instant,
) -> Result<(), String> {
    use tungstenite::client::IntoClientRequest as _;
    use tungstenite::Message;

    let url = format!("ws://127.0.0.1:{port}");
    let mut request = url
        .into_client_request()
        .map_err(|error| error.to_string())?;
    request.headers_mut().insert(
        "Origin",
        "tauri://localhost"
            .parse()
            .map_err(|error| format!("origin: {error}"))?,
    );
    let deadline = deadline.min(Instant::now() + SHUTDOWN_TRANSPORT_BUDGET);
    if Instant::now() >= deadline {
        return Err("shutdown transport deadline".into());
    }
    let stream = std::net::TcpStream::connect_timeout(
        &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|error| error.to_string())?;
    stream
        .set_nonblocking(true)
        .map_err(|error| error.to_string())?;
    let mut handshake = tungstenite::client(request, stream);
    let mut socket = loop {
        match handshake {
            Ok((socket, _)) => break socket,
            Err(tungstenite::HandshakeError::Interrupted(pending)) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
                handshake = pending.handshake();
            }
            Err(error) => return Err(format!("shutdown transport unavailable: {error}")),
        }
    };

    socket
        .send(Message::Text(crate::supervisor_auth_command(token).into()))
        .map_err(|error| error.to_string())?;
    socket
        .send(Message::Text(
            crate::supervisor_shutdown_command(RETIRE_GRACE.as_millis()).into(),
        ))
        .map_err(|error| error.to_string())?;
    socket.flush().map_err(|error| error.to_string())
}

/// MX.003c -- ask the sidecar's `export_policy.py` to classify+audit a
/// destination BEFORE the caller writes a single byte there. `session_id`
/// is omitted (not empty-stringed) when the artifact belongs to no meeting,
/// so the sidecar applies its own SESSION_NONE sentinel rather than this
/// side inventing one. Same connect pattern as `request_sidecar_shutdown`,
/// but this one waits for and reads the reply -- the ONLY WS round trip the
/// Rust side makes; the sidecar's broadcast to every OTHER connected client
/// (including this app's own open window) is deliberately ignored on the
/// frontend (`export_refused` is a no-op in transcriptSlice.ts) so the
/// refusal this function returns is not shown twice.
pub(crate) fn authorize_export(
    token: &str,
    port: u16,
    path: &str,
    artifact: &str,
    session_id: Option<&str>,
) -> Result<(), String> {
    use tungstenite::client::IntoClientRequest as _;
    use tungstenite::{stream::MaybeTlsStream, Message};

    let url = format!("ws://127.0.0.1:{port}");
    let mut request = url
        .into_client_request()
        .map_err(|error| error.to_string())?;
    request.headers_mut().insert(
        "Origin",
        "tauri://localhost"
            .parse()
            .map_err(|error| format!("origin: {error}"))?,
    );
    let (mut socket, _) = tungstenite::connect(request).map_err(|error| error.to_string())?;
    if let MaybeTlsStream::Plain(tcp) = socket.get_mut() {
        let _ = tcp.set_read_timeout(Some(Duration::from_secs(5)));
    }
    socket
        .send(Message::Text(crate::supervisor_auth_command(token).into()))
        .map_err(|error| error.to_string())?;
    socket
        .send(Message::Text(
            crate::supervisor_export_authorize_command(path, artifact, session_id).into(),
        ))
        .map_err(|error| error.to_string())?;

    loop {
        let message = socket
            .read()
            .map_err(|error| format!("export authorization check failed: {error}"))?;
        let text = match message {
            Message::Text(text) => text,
            Message::Close(_) => {
                return Err("sidecar closed the connection during export authorization".into());
            }
            _ => continue, // a ping, or a frame kind this exchange never sends
        };
        let reply: serde_json::Value = serde_json::from_str(&text)
            .map_err(|error| format!("unreadable export authorization reply: {error}"))?;
        let reply = crate::decode_supervisor_reply(reply)
            .map_err(|error| format!("invalid export authorization reply: {error}"))?;
        match reply {
            crate::SupervisorReply::ExportAuthorized => return Ok(()),
            crate::SupervisorReply::Error { error } => {
                return Err(error.unwrap_or_else(|| {
                    "that destination was refused by the export policy".to_string()
                }));
            }
            // An unrelated broadcast (health/metrics/a live meeting) raced
            // this request on the same connection -- keep waiting for ours.
            crate::SupervisorReply::Other => continue,
        }
    }
}

struct SidecarRetirement<'a> {
    child: &'a mut Child,
    token: &'a str,
    port: u16,
    deadline: Option<Instant>,
}

impl crate::sidecar_retirement::Operations for SidecarRetirement<'_> {
    fn terminal(&mut self) -> Result<bool, String> {
        platform::try_wait_owned_tree(self.child)
            .map(|status| status.is_some())
            .map_err(|error| format!("sidecar original wait failed; custody retained: {error}"))
    }
    fn group_empty(&mut self) -> bool {
        #[cfg(unix)]
        {
            !platform::child_tree_alive(self.child)
        }
        #[cfg(not(unix))]
        {
            true
        } // Direct-child evidence only; not a Windows job-empty proof.
    }
    fn request_shutdown(&mut self) -> Result<(), String> {
        request_sidecar_shutdown_before(
            self.token,
            self.port,
            self.deadline
                .unwrap_or_else(|| Instant::now() + SHUTDOWN_TRANSPORT_BUDGET),
        )
    }
    fn signal(&mut self, force: bool) -> Result<(), String> {
        platform::contain_child(self.child)?;
        #[cfg(unix)]
        {
            platform::signal_child_tree(self.child, force)
        }
        #[cfg(not(unix))]
        {
            let _ = force;
            self.child.kill().map_err(|error| error.to_string())
        }
    }
}

pub(crate) fn shutdown_sidecar_child(
    child: &mut Child,
    token: &str,
    port: u16,
) -> Result<(), String> {
    crate::sidecar_retirement::retire_bounded(
        &mut SidecarRetirement {
            child,
            token,
            port,
            deadline: None,
        },
        RETIRE_GRACE,
        RETIRE_FORCE,
    )
}

/// Take a managed child out of its slot (if any) and stop it.
pub(crate) fn take_and_stop(child_arc: &Arc<Mutex<Option<Child>>>) {
    // A panic while storing/supervising a child poisons the mutex, not the
    // process handle. Cleanup must recover ownership from the poisoned guard;
    // silently returning here leaks the very child this slot exists to own.
    let mut guard = match child_arc.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    if let Err(error) = crate::sidecar_retirement::retire_slot(&mut *guard, shutdown_child) {
        eprintln!("[tauri] owned child custody retained: {error}");
    }
}

// ---------------------------------------------------------------------------
// Stale-sidecar port reclaim (2026-08-23)
//
// A sidecar started by a dev/QA shell on 2026-08-20 outlived its shell by
// three days while LISTENing on the fixed WebSocket port. Every launch of the
// installed app then found the port occupied, refused to spawn its own
// sidecar (correct — an unowned listener has no launch token), and silently
// looped forever, while captures routed through the stale process were
// TCC-denied under a dead terminal session's identity even though System
// Settings showed Malbit as allowed. The refusal was right; the *forever*
// was not. A listener that (a) is one of our own sidecar entry points by
// command line, (b) belongs to our uid, and (c) has been reparented to
// launchd (ppid 1 — its launcher is dead, so no supervisor or user is behind
// it) is provably abandoned debris, and reclaiming the port from it is
// strictly safer than shadow-boxing it. Anything else — a live-parented dev
// sidecar someone is intentionally running, or an unrelated process — is
// still refused, but now with a recorded incident instead of silence.
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum ListenerVerdict {
    /// Our own sidecar, our uid, parent dead: safe to terminate and reclaim.
    KillableOrphan,
    /// Our own sidecar but its parent is alive (e.g. a foreground dev run):
    /// leave it alone.
    LiveMalbitSidecar,
    /// Not identifiable as ours (or not our uid): never touch it.
    Foreign,
}

/// Does `ps -o command=` output identify one of our own sidecar entry points?
/// (The checkout-venv path always runs `... sidecar/main.py`; the packaged
/// path runs the `malbit-sidecar-launcher` binary.)
pub(crate) fn is_malbit_sidecar_command(command: &str) -> bool {
    // Token-suffix matching, not substring: "vim sidecar/main.py.orig" or a
    // test binary named malbit_lib-* must never classify as our sidecar.
    // (A path containing spaces still works: its final whitespace-split token
    // ends with the marker, e.g. ".../App/sidecar/main.py".)
    command.split_whitespace().any(|token| {
        token.ends_with("sidecar/main.py")
            || token.ends_with("sidecar\\main.py")
            || token.ends_with("malbit-sidecar-launcher")
    })
}

/// Pure decision so the safety boundary is unit-testable: only a
/// same-uid, provably-orphaned Malbit sidecar may ever be terminated.
pub(crate) fn listener_verdict(
    command: &str,
    same_uid: bool,
    ppid: Option<i32>,
) -> ListenerVerdict {
    if !is_malbit_sidecar_command(command) || !same_uid {
        return ListenerVerdict::Foreign;
    }
    match ppid {
        Some(1) => ListenerVerdict::KillableOrphan,
        _ => ListenerVerdict::LiveMalbitSidecar,
    }
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum PortReclaim {
    Reclaimed,
    RefusedLiveMalbitSidecar,
    RefusedForeign,
    ProbeFailed,
}

#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub(crate) enum OllamaListenerVerdict {
    UnownedOrphan,
    LiveOllama,
    Foreign,
}

/// Exact `ollama serve` process shape only. Substrings such as an editor open
/// on `ollama serve.notes` or a wrapper with "ollama" in its name never pass.
pub(crate) fn is_ollama_serve_command(command: &str) -> bool {
    let tokens = command.split_whitespace().collect::<Vec<_>>();
    let Some(executable) = tokens.first() else {
        return false;
    };
    let basename = executable.rsplit(['/', '\\']).next().unwrap_or("");
    matches!(basename, "ollama" | "ollama.exe") && tokens.get(1) == Some(&"serve")
}

pub(crate) fn ollama_listener_verdict(
    command: &str,
    same_uid: bool,
    ppid: Option<i32>,
) -> OllamaListenerVerdict {
    if !is_ollama_serve_command(command) || !same_uid {
        return OllamaListenerVerdict::Foreign;
    }
    if ppid == Some(1) {
        OllamaListenerVerdict::UnownedOrphan
    } else {
        OllamaListenerVerdict::LiveOllama
    }
}

/// Identify the listener on `port` and, if (and only if) it is a provably
/// orphaned Malbit sidecar of our own uid, terminate it and wait for the port
/// to free. Everything else is refused untouched.
#[cfg(target_os = "macos")]
pub(crate) fn reclaim_orphaned_sidecar_listener(port: u16) -> PortReclaim {
    use crate::platform::ipc::{listener_pid_on_port, process_field};

    let Some(pid) = listener_pid_on_port(port) else {
        return PortReclaim::ProbeFailed;
    };
    let Some(command) = process_field(pid, "command") else {
        return PortReclaim::ProbeFailed;
    };
    let same_uid = process_field(pid, "uid")
        .and_then(|value| value.parse::<u32>().ok())
        .map(|uid| uid == unsafe { libc::getuid() })
        .unwrap_or(false);
    let ppid = process_field(pid, "ppid").and_then(|value| value.parse::<i32>().ok());
    match listener_verdict(&command, same_uid, ppid) {
        ListenerVerdict::Foreign => return PortReclaim::RefusedForeign,
        ListenerVerdict::LiveMalbitSidecar => return PortReclaim::RefusedLiveMalbitSidecar,
        ListenerVerdict::KillableOrphan => {}
    }
    eprintln!(
        "[tauri] reclaiming sidecar port {port} from orphaned sidecar pid {pid} \
         (parent dead; command: {})",
        command.trim()
    );
    // SIGTERM first so the orphan's graceful path can flush; SIGKILL only if
    // the port is still held after the same grace we give our own child.
    unsafe {
        libc::kill(pid, libc::SIGTERM);
    }
    let deadline = Instant::now() + GRACEFUL_WAIT;
    while Instant::now() < deadline {
        if !crate::paths::port_in_use(port) {
            return PortReclaim::Reclaimed;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    unsafe {
        libc::kill(pid, libc::SIGKILL);
    }
    let hard_deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < hard_deadline {
        if !crate::paths::port_in_use(port) {
            return PortReclaim::Reclaimed;
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    PortReclaim::ProbeFailed
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn reclaim_orphaned_sidecar_listener(_port: u16) -> PortReclaim {
    // No reclaim off macOS yet: keep the conservative refuse-only behavior.
    PortReclaim::ProbeFailed
}

/// Inspect an unowned listener without signalling it. A command line, uid and
/// parent PID do not establish that Malbit owns an orphaned Ollama process.
/// Recovery of our own runtime stays with the retained original Child handle.
#[cfg(target_os = "macos")]
pub(crate) fn inspect_ollama_listener(port: u16) -> OllamaListenerVerdict {
    use crate::platform::ipc::{listener_pid_on_port, process_field};

    let Some(pid) = listener_pid_on_port(port) else {
        return OllamaListenerVerdict::Foreign;
    };
    let Some(command) = process_field(pid, "command") else {
        return OllamaListenerVerdict::Foreign;
    };
    let same_uid = process_field(pid, "uid")
        .and_then(|value| value.parse::<u32>().ok())
        .map(|uid| uid == unsafe { libc::getuid() })
        .unwrap_or(false);
    let ppid = process_field(pid, "ppid").and_then(|value| value.parse::<i32>().ok());
    ollama_listener_verdict(&command, same_uid, ppid)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn inspect_ollama_listener(_port: u16) -> OllamaListenerVerdict {
    OllamaListenerVerdict::Foreign
}

#[cfg(any(target_os = "windows", test))]
fn windows_sidecar_asr_ready(ready: &AtomicBool, reachable: impl FnOnce() -> bool) -> bool {
    ready.load(Ordering::SeqCst) && reachable()
}

/// Background supervisor: watches the sidecar child and respawns it (with the
/// same token) if it exits while the app is still running.
pub(crate) fn spawn_supervisor(
    options: SidecarSupervisorOptions,
    #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
    ollama_broker: Option<Arc<OllamaBroker>>,
) {
    let SidecarSupervisorOptions {
        child_arc,
        shutting_down,
        permanent_failure,
        token,
        ollama_port,
        ollama_broker_socket,
        whisper_port,
        #[cfg(target_os = "windows")]
        whisper_runtime_ready,
        profile_id,
        asr_artifact,
        translation_artifact,
        mic_sup,
        system_sup,
    } = options;

    std::thread::spawn(move || {
        let mut backoff = RESPAWN_BACKOFF_MIN;
        let mut recovery_pending = false;
        // One incident per continuous conflict, not one per 500ms poll.
        let mut port_conflict_reported = false;
        #[cfg(target_os = "windows")]
        let windows_asr_ready = || {
            windows_sidecar_asr_ready(&whisper_runtime_ready, || {
                crate::paths::port_in_use(whisper_port)
            })
        };
        loop {
            std::thread::sleep(SUPERVISE_POLL);
            if shutting_down.load(Ordering::SeqCst) || permanent_failure.load(Ordering::SeqCst) {
                return;
            }

            if !production_models_ready_for(&asr_artifact, &translation_artifact) {
                continue;
            }
            #[cfg(target_os = "windows")]
            if !windows_asr_ready() {
                continue;
            }

            // Determine whether we need to (re)spawn: either our child exited,
            // or startup was deferred while prerequisites were unavailable.
            let needs_spawn = {
                let mut guard = match child_arc.lock() {
                    Ok(g) => g,
                    Err(_) => continue,
                };
                match guard.as_mut() {
                    Some(child) => match platform::try_wait_owned_tree(child) {
                        Ok(Some(status)) => {
                            // Descendants were signalled while the original
                            // wait anchor still pinned process-group identity.
                            if platform::child_tree_alive(child) {
                                eprintln!("[tauri] sidecar descendants remain or are unknown; respawn refused");
                                continue;
                            }
                            eprintln!("[tauri] sidecar exited ({status}); scheduling respawn");
                            let (exit_code, exit_reason) = process_exit_evidence(&status);
                            let active_session = active_capture_session(&mic_sup, &system_sup);
                            record_capture_incident(
                                CaptureIncident::new("sidecar_exit", "restart_scheduled")
                                    .source("sidecar")
                                    .session(active_session.as_deref())
                                    .error(exit_code, &exit_reason),
                            );
                            recovery_pending = true;
                            *guard = None;
                            true
                        }
                        Ok(None) => false, // healthy
                        Err(e) => {
                            eprintln!("[tauri] try_wait failed: {e}");
                            false
                        }
                    },
                    None => true,
                }
            };

            if !needs_spawn {
                backoff = RESPAWN_BACKOFF_MIN; // healthy → reset backoff
                continue;
            }

            // Never adopt an unowned listener. It does not possess this app
            // launch's token, so reporting it as healthy would be misleading.
            // But if the listener is a provably orphaned Malbit sidecar
            // (ours by command line and uid, parent dead), reclaim the port
            // from it instead of refusing forever — the 2026-08-23 incident
            // was three days of exactly that silent forever.
            if crate::paths::port_in_use(sidecar_port()) {
                match reclaim_orphaned_sidecar_listener(sidecar_port()) {
                    PortReclaim::Reclaimed => {
                        record_capture_incident(
                            CaptureIncident::new(
                                "sidecar_port_conflict",
                                "reclaimed_stale_listener",
                            )
                            .source("sidecar")
                            .error(0, "orphaned-sidecar-terminated"),
                        );
                        port_conflict_reported = false;
                        // fall through: the port is ours to bind now
                    }
                    verdict => {
                        eprintln!(
                            "[tauri] private sidecar port is occupied by an unowned process \
                             ({verdict:?}); refusing attachment"
                        );
                        if !port_conflict_reported {
                            record_capture_incident(
                                CaptureIncident::new("sidecar_port_conflict", "refused_attachment")
                                    .source("sidecar")
                                    .error(
                                        -1,
                                        match verdict {
                                            PortReclaim::RefusedLiveMalbitSidecar => {
                                                "live-malbit-sidecar-holds-port"
                                            }
                                            PortReclaim::RefusedForeign => {
                                                "foreign-process-holds-port"
                                            }
                                            _ => "port-listener-probe-failed",
                                        },
                                    ),
                            );
                            port_conflict_reported = true;
                        }
                        continue;
                    }
                }
            } else {
                port_conflict_reported = false;
            }

            // Backoff before respawning to avoid a tight crash loop.
            let mut waited = Duration::ZERO;
            while waited < backoff {
                if shutting_down.load(Ordering::SeqCst) {
                    return;
                }
                std::thread::sleep(SUPERVISE_POLL.min(backoff - waited));
                waited += SUPERVISE_POLL;
            }
            backoff = (backoff * 2).min(RESPAWN_BACKOFF_MAX);

            if shutting_down.load(Ordering::SeqCst) {
                return;
            }

            // The Whisper supervisor may have cleared readiness during backoff.
            #[cfg(target_os = "windows")]
            if !windows_asr_ready() {
                continue;
            }

            // Reuse the SAME token so the frontend (which already has it) stays
            // authenticated against the fresh sidecar.
            // Own the publication slot BEFORE acquiring another Child. Poison
            // is not permission to drop a freshly spawned process handle.
            let mut guard = match child_arc.lock() {
                Ok(guard) => guard,
                Err(poisoned) => {
                    permanent_failure.store(true, Ordering::SeqCst);
                    drop(poisoned.into_inner());
                    return;
                }
            };
            if guard.is_some() || shutting_down.load(Ordering::SeqCst) {
                continue;
            }
            let outcome = spawn_sidecar(
                SidecarSpawnOptions {
                    token: &token,
                    ollama_port,
                    ollama_broker_socket: ollama_broker_socket.as_deref(),
                    whisper_port,
                    profile_id: profile_id.as_deref(),
                    asr_artifact: &asr_artifact,
                    translation_artifact: &translation_artifact,
                    spawn_path: RuntimeSpawnPath::SupervisorSidecar,
                },
                #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
                ollama_broker.as_ref(),
            );
            if let Some(new_child) =
                accept_sidecar_spawn_outcome(outcome, permanent_failure.as_ref())
            {
                *guard = Some(new_child);
                if permanent_failure.load(Ordering::SeqCst) {
                    return;
                }
                println!("[tauri] sidecar respawned");
                if recovery_pending {
                    record_capture_incident(
                        CaptureIncident::new("sidecar_recovery", "recovered")
                            .source("sidecar")
                            .error(0, "sidecar-respawned"),
                    );
                    recovery_pending = false;
                }
            } else if permanent_failure.load(Ordering::SeqCst) {
                return;
            } else if recovery_pending {
                record_capture_incident(
                    CaptureIncident::new("sidecar_recovery", "respawn_failed")
                        .source("sidecar")
                        .error(-1, "sidecar-respawn-failed"),
                );
            }
        }
    });
}

/// Content-free exit evidence for the incident ledger. `ExitStatus::code()`
/// is None for a Unix signal, which previously collapsed the 24-Aug SIGKILL
/// into an unexplained -1. Preserve the signal as both a negative code and a
/// canonical reason token; never persist stderr or meeting text here.
fn process_exit_evidence(status: &ExitStatus) -> (i32, String) {
    #[cfg(unix)]
    if let Some(signal) = status.signal() {
        return (-signal, format!("sidecar-signal-{signal}"));
    }
    let code = status.code().unwrap_or(-1);
    (code, format!("sidecar-exit-code-{code}"))
}

/// Associate a sidecar death with the meeting whose native helpers are still
/// expected to run. Conflicting identities are deliberately omitted rather
/// than guessing across a stop/start race.
fn active_capture_session(
    mic_sup: &CaptureSupervision,
    system_sup: &CaptureSupervision,
) -> Option<String> {
    let active_id = |sup: &CaptureSupervision| {
        if !sup.should_run.load(Ordering::SeqCst) {
            return None;
        }
        sup.last_session_id
            .lock()
            .ok()
            .and_then(|value| value.clone())
    };
    match (active_id(mic_sup), active_id(system_sup)) {
        (Some(mic), Some(system)) if mic == system => Some(mic),
        (Some(mic), None) => Some(mic),
        (None, Some(system)) => Some(system),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Ollama lifecycle
// ---------------------------------------------------------------------------

/// Is anything serving the (pinned, localhost-only) Ollama address? A plain TCP
/// probe keeps this dependency-free; the sidecar does the real HTTP talking.
pub(crate) fn ollama_reachable(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    crate::network_guard::connect_timeout(&addr, OLLAMA_CONNECT_TIMEOUT).is_ok()
}

fn wait_for_ollama_poll(shutting_down: &AtomicBool) -> bool {
    let deadline = Instant::now() + OLLAMA_SUPERVISE_POLL;
    loop {
        if shutting_down.load(Ordering::SeqCst) {
            return false;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return true;
        }
        std::thread::sleep(remaining.min(Duration::from_millis(200)));
    }
}

#[cfg(target_os = "macos")]
pub(crate) fn owned_ollama_startup_ready(
    child: &mut Child,
    daemon: &Path,
    runner: &Path,
    port: u16,
    stopping: &AtomicBool,
) -> bool {
    ollama_startup_owned::ready(child, daemon, runner, port, stopping)
}

pub(crate) fn ollama_restart_signal_path(token: &str) -> Option<PathBuf> {
    ollama_restart_signal_path_in(&application_support_dir()?, token)
}

fn ollama_restart_signal_path_in(root: &Path, token: &str) -> Option<PathBuf> {
    // `token` is generated by us as a UUID for every app launch. Keep a
    // defensive filename check so this helper can never become a path escape.
    if token.is_empty()
        || !token
            .chars()
            .all(|character| character.is_ascii_hexdigit() || character == '-')
    {
        return None;
    }
    Some(
        root.join("runtime")
            .join(format!("ollama-restart-{token}.request")),
    )
}

/// Spawn budget to carry into the next spawn once the app-owned child has left
/// its slot, whether it exited by itself or the sidecar asked for a recycle.
/// A child that stayed up past OLLAMA_SPAWN_REPLENISH_AFTER earns a fresh
/// burst; rapid churn still runs the budget down and hits the give-up backoff.
fn ollama_spawn_budget_after_retirement(spawns_left: u32, lived: Option<Duration>) -> u32 {
    match lived {
        Some(lived) if lived >= OLLAMA_SPAWN_REPLENISH_AFTER => OLLAMA_MAX_SPAWNS,
        _ => spawns_left,
    }
}

fn consume_ollama_restart_signal(path: &Path) -> bool {
    match std::fs::remove_file(path) {
        Ok(()) => true,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
        Err(error) => {
            eprintln!("[tauri] cannot consume Ollama restart request: {error}");
            false
        }
    }
}

/// One-line, content-free account of why the app-owned Ollama is being stopped
/// or respawned, e.g. `marker consumed (the sidecar asked for a restart);
/// child had run 812.4 s`. Without it the runtime log shows a respawn with no
/// requester or reason.
fn ollama_lifecycle_line(event: &str, lived: Option<Duration>) -> String {
    match lived {
        Some(lived) => format!(
            "----- [tauri] ollama lifecycle: {event}; child had run {:.1} s -----\n",
            lived.as_secs_f64()
        ),
        None => format!("----- [tauri] ollama lifecycle: {event} -----\n"),
    }
}

/// Write the lifecycle line to the Ollama runtime log (best effort, never
/// blocks) and to the app's stderr.
fn log_ollama_lifecycle(event: &str, lived: Option<Duration>) {
    let line = ollama_lifecycle_line(event, lived);
    eprint!("{line}");
    if let Some(sender) = ollama_runtime_log() {
        let _ = sender.try_send(line.into_bytes());
    }
}

/// Locate Ollama. Release builds accept only the pinned bundled binary;
/// development builds retain local discovery for contributor convenience.
pub(crate) fn find_ollama_bin() -> Option<PathBuf> {
    if let Some(path) =
        bundle_resources_dir().map(|root| root.join("ollama").join(executable_file_name("ollama")))
    {
        if path.is_file() {
            return Some(path);
        }
    }
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    return None;
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        let locator = if cfg!(target_os = "windows") {
            "where.exe"
        } else {
            "which"
        };
        if let Ok(out) = platform::no_console_window(&mut Command::new(locator))
            .arg(executable_file_name("ollama"))
            .output()
        {
            if out.status.success() {
                let path = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !path.is_empty() {
                    let pb = PathBuf::from(path);
                    if pb.is_file() {
                        return Some(pb);
                    }
                }
            }
        }
        if cfg!(target_os = "windows") {
            let local = std::env::var_os("LOCALAPPDATA").map(PathBuf::from);
            return local
                .map(|root| root.join("Programs/Ollama/ollama.exe"))
                .filter(|path| path.is_file());
        }
        [
            "/opt/homebrew/bin/ollama",
            "/usr/local/bin/ollama",
            "/Applications/Ollama.app/Contents/Resources/ollama",
        ]
        .iter()
        .map(PathBuf::from)
        .find(|path| path.is_file())
    }
}

const OLLAMA_LOG_TRUNCATION_MARKER: &[u8] =
    b"----- [tauri] earlier ollama runtime log truncated at live size cap -----\n";
const OLLAMA_LOG_QUEUE_CHUNKS: usize = 256;

/// A fail-soft, live-bounded sink. The child is connected to pipe drainers,
/// which use a bounded non-blocking channel to this sole disk writer. A slow
/// or failed diagnostic disk can therefore never deadlock the translation
/// runtime; at worst log chunks are deliberately dropped.
struct BoundedRuntimeLog {
    file: std::fs::File,
    len: u64,
    max_bytes: u64,
    disabled: bool,
    /// Bytes handed to the filesystem, so tests can bound write amplification.
    #[cfg(test)]
    written: u64,
}

impl BoundedRuntimeLog {
    fn open(path: &Path, max_bytes: u64) -> std::io::Result<Self> {
        if max_bytes == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "runtime log cap must be positive",
            ));
        }
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)?;
        let mut len = file.metadata()?.len();
        if len > max_bytes {
            file.set_len(0)?;
            len = 0;
        }
        std::io::Seek::seek(&mut file, std::io::SeekFrom::End(0))?;
        Ok(Self {
            file,
            len,
            max_bytes,
            disabled: false,
            #[cfg(test)]
            written: 0,
        })
    }

    fn append(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        if bytes.is_empty() || self.disabled {
            return Ok(());
        }
        let result = self.append_inner(bytes);
        if result.is_err() {
            // Never let a failed diagnostic sink block Ollama by abandoning
            // its stdout/stderr pipe. Future chunks are deliberately drained
            // and discarded without retrying a known-bad file descriptor.
            self.disabled = true;
        }
        result
    }

    fn write_all(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        #[cfg(test)]
        {
            self.written += bytes.len() as u64;
        }
        std::io::Write::write_all(&mut self.file, bytes)
    }

    fn append_inner(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        let bytes_len = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
        if self.len.saturating_add(bytes_len) > self.max_bytes {
            let max = usize::try_from(self.max_bytes).unwrap_or(usize::MAX);
            // Tiny synthetic caps should retain diagnostics rather than a
            // truncated marker. Production's 512 KiB cap keeps the complete
            // marker and reserves the rest for the newest contiguous tail.
            let marker_len = if max > OLLAMA_LOG_TRUNCATION_MARKER.len() {
                OLLAMA_LOG_TRUNCATION_MARKER.len()
            } else {
                0
            };
            let payload_budget = max.saturating_sub(marker_len);
            let incoming_start = bytes.len().saturating_sub(payload_budget);
            let incoming = &bytes[incoming_start..];
            // Keep at most half the payload as prior context so the next
            // rewrite is ~cap/2 fresh bytes away. Filling to the cap made
            // every small append rewrite the whole file (2.1 GB in 100 min).
            let prior_budget = (payload_budget / 2).saturating_sub(incoming.len());
            let prior_keep = prior_budget.min(usize::try_from(self.len).unwrap_or(usize::MAX));
            let mut prior_tail = vec![0_u8; prior_keep];
            if prior_keep > 0 {
                let start = self
                    .len
                    .saturating_sub(u64::try_from(prior_keep).unwrap_or(self.len));
                std::io::Seek::seek(&mut self.file, std::io::SeekFrom::Start(start))?;
                std::io::Read::read_exact(&mut self.file, &mut prior_tail)?;
            }
            self.file.set_len(0)?;
            std::io::Seek::seek(&mut self.file, std::io::SeekFrom::Start(0))?;
            self.write_all(&OLLAMA_LOG_TRUNCATION_MARKER[..marker_len])?;
            self.write_all(&prior_tail)?;
            self.write_all(incoming)?;
            self.len = u64::try_from(marker_len + prior_tail.len() + incoming.len())
                .unwrap_or(self.max_bytes);
            debug_assert!(self.len <= self.max_bytes);
            return Ok(());
        }

        self.write_all(bytes)?;
        self.len = self.len.saturating_add(bytes_len);
        debug_assert!(self.len <= self.max_bytes);
        Ok(())
    }
}

static OLLAMA_RUNTIME_LOG_SENDER: std::sync::OnceLock<
    Option<std::sync::mpsc::SyncSender<Vec<u8>>>,
> = std::sync::OnceLock::new();

fn spawn_ollama_log_writer(
    mut sink: BoundedRuntimeLog,
) -> std::io::Result<(
    std::sync::mpsc::SyncSender<Vec<u8>>,
    std::thread::JoinHandle<()>,
)> {
    let (sender, receiver) = std::sync::mpsc::sync_channel::<Vec<u8>>(OLLAMA_LOG_QUEUE_CHUNKS);
    let handle = std::thread::Builder::new()
        .name("malbit-ollama-log-writer".to_string())
        .spawn(move || {
            while let Ok(bytes) = receiver.recv() {
                if let Err(error) = sink.append(&bytes) {
                    eprintln!("[tauri] disabling Ollama runtime log sink: {error}");
                }
            }
        })?;
    Ok((sender, handle))
}

fn initialize_ollama_runtime_log() -> Option<std::sync::mpsc::SyncSender<Vec<u8>>> {
    let dir = application_support_dir()?.join("logs");
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join("ollama-runtime.log");
    let sink = BoundedRuntimeLog::open(&path, OLLAMA_LOG_MAX_BYTES).ok()?;
    let (sender, _writer) = spawn_ollama_log_writer(sink).ok()?;
    // Dropping JoinHandle deliberately detaches the sole writer. The sender
    // held in OnceLock keeps it alive for the app process; process teardown
    // closes the channel and the writer exits after draining accepted chunks.
    Some(sender)
}

fn ollama_runtime_log() -> Option<std::sync::mpsc::SyncSender<Vec<u8>>> {
    OLLAMA_RUNTIME_LOG_SENDER
        .get_or_init(initialize_ollama_runtime_log)
        .clone()
}

fn drain_ollama_log_pipe<R>(
    mut reader: R,
    sender: std::sync::mpsc::SyncSender<Vec<u8>>,
) -> Option<std::thread::JoinHandle<()>>
where
    R: std::io::Read + Send + 'static,
{
    std::thread::Builder::new()
        .name("malbit-ollama-log-drain".to_string())
        .spawn(move || {
            let mut buffer = [0_u8; 8192];
            let mut logging_connected = true;
            loop {
                match std::io::Read::read(&mut reader, &mut buffer) {
                    Ok(0) => break,
                    Ok(count) => {
                        if logging_connected {
                            match sender.try_send(buffer[..count].to_vec()) {
                                Ok(()) => {}
                                // A slow or stuck disk writer may lose
                                // diagnostics, but it can never backpressure
                                // the child process into a translation outage.
                                Err(std::sync::mpsc::TrySendError::Full(_)) => {}
                                Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
                                    logging_connected = false;
                                }
                            }
                        }
                    }
                    Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(_) => break,
                }
            }
        })
        .ok()
}

/// A held executable generation.  The handle prevents an admitted inode from
/// disappearing unnoticed; `reverify_name` also proves that the path handed
/// to the OS still names those exact bytes immediately before every spawn.
struct AdmittedOllamaExecutable {
    path: PathBuf,
    handle: File,
    sha256: String,
    bytes: u64,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ModelTreeEntry {
    relative: PathBuf,
    is_dir: bool,
    bytes: u64,
    modified: Option<std::time::SystemTime>,
    sha256: Option<String>,
    #[cfg(unix)]
    device: u64,
    #[cfg(unix)]
    inode: u64,
    #[cfg(unix)]
    mode: u32,
    #[cfg(unix)]
    links: u64,
    #[cfg(unix)]
    changed: (i64, i64),
}

struct AdmittedModelDirectory {
    root: PathBuf,
    root_handle: File,
    root_identity: ModelTreeEntry,
    snapshot: Vec<ModelTreeEntry>,
    tree_sha256: String,
}

impl AdmittedModelDirectory {
    fn entry(
        relative: &Path,
        metadata: &std::fs::Metadata,
        sha256: Option<String>,
    ) -> ModelTreeEntry {
        #[cfg(unix)]
        use std::os::unix::fs::MetadataExt as _;
        ModelTreeEntry {
            relative: relative.to_path_buf(),
            is_dir: metadata.is_dir(),
            bytes: metadata.len(),
            modified: metadata.modified().ok(),
            sha256,
            #[cfg(unix)]
            device: metadata.dev(),
            #[cfg(unix)]
            inode: metadata.ino(),
            #[cfg(unix)]
            mode: metadata.mode(),
            #[cfg(unix)]
            links: metadata.nlink(),
            #[cfg(unix)]
            changed: (metadata.ctime(), metadata.ctime_nsec()),
        }
    }

    fn snapshot(root: &Path) -> Result<(Vec<ModelTreeEntry>, String), String> {
        fn walk(
            root: &Path,
            relative: &Path,
            rows: &mut Vec<ModelTreeEntry>,
        ) -> Result<(), String> {
            let path = root.join(relative);
            let before = std::fs::symlink_metadata(&path)
                .map_err(|error| format!("inspect authority model tree: {error}"))?;
            if before.file_type().is_symlink() || (!before.is_dir() && !before.is_file()) {
                return Err("authority model tree contains a link or special file".into());
            }
            #[cfg(unix)]
            use std::os::unix::fs::MetadataExt as _;
            #[cfg(unix)]
            if before.is_file() && before.nlink() != 1 {
                return Err("authority model tree contains a hard-linked file".into());
            }
            let expected = AdmittedModelDirectory::entry(relative, &before, None);
            if before.is_dir() {
                let mut names = std::fs::read_dir(&path)
                    .map_err(|error| format!("read authority model tree: {error}"))?
                    .map(|entry| entry.map(|value| value.file_name()))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| format!("read authority model member: {error}"))?;
                names.sort();
                for name in &names {
                    walk(root, &relative.join(name), rows)?;
                }
                let after = std::fs::symlink_metadata(&path)
                    .map_err(|error| format!("reinspect authority model directory: {error}"))?;
                if AdmittedModelDirectory::entry(relative, &after, None) != expected {
                    return Err(
                        "authority model directory changed during cryptographic snapshot".into(),
                    );
                }
                let mut after_names = std::fs::read_dir(&path)
                    .map_err(|error| format!("reread authority model directory: {error}"))?
                    .map(|entry| entry.map(|value| value.file_name()))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|error| format!("reread authority model member: {error}"))?;
                after_names.sort();
                if after_names != names {
                    return Err(
                        "authority model membership changed during cryptographic snapshot".into(),
                    );
                }
                rows.push(expected);
            } else {
                let mut options = OpenOptions::new();
                options.read(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt as _;
                    options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
                }
                let mut handle = options
                    .open(&path)
                    .map_err(|error| format!("hold authority model member: {error}"))?;
                let opened = handle
                    .metadata()
                    .map_err(|error| format!("inspect held authority model member: {error}"))?;
                if AdmittedModelDirectory::entry(relative, &opened, None) != expected {
                    return Err("authority model member path changed before held hash".into());
                }
                let mut hasher = Sha256::new();
                let mut buffer = [0_u8; 128 * 1024];
                loop {
                    let count = handle
                        .read(&mut buffer)
                        .map_err(|error| format!("hash authority model member: {error}"))?;
                    if count == 0 {
                        break;
                    }
                    hasher.update(&buffer[..count]);
                }
                let digest = format!("{:x}", hasher.finalize());
                let held_after = handle
                    .metadata()
                    .map_err(|error| format!("reinspect held authority model member: {error}"))?;
                let named_after = std::fs::symlink_metadata(&path)
                    .map_err(|error| format!("reinspect named authority model member: {error}"))?;
                if AdmittedModelDirectory::entry(relative, &held_after, None) != expected
                    || AdmittedModelDirectory::entry(relative, &named_after, None) != expected
                {
                    return Err("authority model member changed during held hash".into());
                }
                rows.push(AdmittedModelDirectory::entry(
                    relative,
                    &held_after,
                    Some(digest),
                ));
            }
            Ok(())
        }
        let mut rows = Vec::new();
        walk(root, Path::new(""), &mut rows)?;
        rows.sort_by(|left, right| left.relative.cmp(&right.relative));
        let mut tree = Sha256::new();
        for row in rows.iter().filter(|row| !row.is_dir) {
            let relative = row
                .relative
                .to_str()
                .ok_or_else(|| "authority model member path is not UTF-8".to_string())?;
            let digest = row
                .sha256
                .as_deref()
                .ok_or_else(|| "authority model member digest is absent".to_string())?;
            tree.update((relative.len() as u64).to_le_bytes());
            tree.update(relative.as_bytes());
            tree.update(row.bytes.to_le_bytes());
            tree.update(digest.as_bytes());
        }
        Ok((rows, format!("{:x}", tree.finalize())))
    }

    fn open(root: &Path) -> Result<Self, String> {
        let metadata = std::fs::symlink_metadata(root)
            .map_err(|error| format!("authority model directory is unavailable: {error}"))?;
        if !metadata.is_dir() || metadata.file_type().is_symlink() {
            return Err("authority translation model is not an exact directory".into());
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let handle = options
            .open(root)
            .map_err(|error| format!("hold authority model directory: {error}"))?;
        let held_root = handle
            .metadata()
            .map_err(|error| format!("inspect held authority model directory: {error}"))?;
        let root_identity = Self::entry(Path::new(""), &metadata, None);
        if Self::entry(Path::new(""), &held_root, None) != root_identity {
            return Err("authority model root changed while opening held descriptor".into());
        }
        let (snapshot, tree_sha256) = Self::snapshot(root)?;
        if snapshot
            .iter()
            .find(|row| row.relative.as_os_str().is_empty())
            != Some(&root_identity)
        {
            return Err("authority model root changed during cryptographic snapshot".into());
        }
        Ok(Self {
            root: root.to_path_buf(),
            root_handle: handle,
            root_identity,
            snapshot,
            tree_sha256,
        })
    }

    fn reverify(&self) -> Result<(), String> {
        if Self::entry(
            Path::new(""),
            &self
                .root_handle
                .metadata()
                .map_err(|error| format!("reinspect held authority model root: {error}"))?,
            None,
        ) != self.root_identity
        {
            return Err("held authority translation model root changed before spawn".into());
        }
        let (current, tree_sha256) = Self::snapshot(&self.root)?;
        if current != self.snapshot || tree_sha256 != self.tree_sha256 {
            return Err("authority translation model tree changed before spawn".into());
        }
        Ok(())
    }
}

impl AdmittedOllamaExecutable {
    fn hash_exact(handle: &mut impl std::io::Read, expected_bytes: u64) -> Result<String, String> {
        let limit = expected_bytes
            .checked_add(1)
            .ok_or("Ollama input byte limit overflow")?;
        let mut bounded = handle.take(limit);
        let mut observed_bytes = 0_u64;
        let mut hasher = Sha256::new();
        let mut buffer = [0_u8; 128 * 1024];
        loop {
            let count = bounded
                .read(&mut buffer)
                .map_err(|error| format!("hash bounded Ollama input: {error}"))?;
            if count == 0 {
                break;
            }
            observed_bytes += count as u64;
            if observed_bytes > expected_bytes {
                return Err("Ollama input grew during bounded hash".into());
            }
            hasher.update(&buffer[..count]);
        }
        if observed_bytes != expected_bytes {
            return Err("Ollama input shortened during bounded hash".into());
        }
        Ok(format!("{:x}", hasher.finalize()))
    }

    fn open(path: &Path, expected_sha256: &str, expected_bytes: u64) -> Result<Self, String> {
        let named = std::fs::symlink_metadata(path)
            .map_err(|error| format!("bundled Ollama executable is unavailable: {error}"))?;
        #[cfg(unix)]
        use std::os::unix::fs::{MetadataExt as _, OpenOptionsExt as _};
        #[cfg(unix)]
        let links = named.nlink();
        #[cfg(not(unix))]
        let links = 1;
        if !named.is_file() || named.file_type().is_symlink() || links != 1 {
            return Err(
                "bundled Ollama executable is not an exact regular single-link file".into(),
            );
        }
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            #[cfg(any(
                target_os = "macos",
                target_os = "ios",
                target_os = "freebsd",
                target_os = "netbsd",
                target_os = "openbsd",
                target_os = "dragonfly"
            ))]
            const NOFOLLOW: i32 = 0x0000_0100;
            #[cfg(any(target_os = "linux", target_os = "android"))]
            const NOFOLLOW: i32 = 0o0_400_000;
            options.custom_flags(NOFOLLOW);
        }
        let mut handle = options
            .open(path)
            .map_err(|error| format!("open bundled Ollama executable: {error}"))?;
        let opened = handle
            .metadata()
            .map_err(|error| format!("inspect bundled Ollama executable: {error}"))?;
        if !opened.is_file() || opened.len() != expected_bytes {
            return Err(
                "bundled Ollama executable size changed after authority verification".into(),
            );
        }
        let observed = Self::hash_exact(&mut handle, expected_bytes)?;
        if observed != expected_sha256 {
            return Err("bundled Ollama executable digest differs from fresh authority".into());
        }
        handle
            .rewind()
            .map_err(|error| format!("rewind bundled Ollama executable: {error}"))?;
        Ok(Self {
            path: path.to_path_buf(),
            handle,
            sha256: observed,
            bytes: expected_bytes,
            #[cfg(unix)]
            device: opened.dev(),
            #[cfg(unix)]
            inode: opened.ino(),
        })
    }

    fn reverify_name(&mut self) -> Result<(), String> {
        let held = self
            .handle
            .metadata()
            .map_err(|error| format!("reinspect held Ollama executable: {error}"))?;
        if held.len() != self.bytes {
            return Err("held Ollama executable changed before spawn".into());
        }
        let named = std::fs::symlink_metadata(&self.path)
            .map_err(|error| format!("reinspect named Ollama executable: {error}"))?;
        if !named.is_file() || named.file_type().is_symlink() || named.len() != self.bytes {
            return Err("named Ollama executable changed before spawn".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            if held.dev() != self.device
                || held.ino() != self.inode
                || named.dev() != self.device
                || named.ino() != self.inode
                || named.nlink() != 1
            {
                return Err("Ollama executable path no longer names the admitted inode".into());
            }
        }
        // Re-open without following the final component, bind that opened
        // descriptor to the held inode, and hash that exact generation. This
        // closes the metadata/open race inside the final verifier (macOS still
        // has an unavoidable final path walk in Command::spawn; see the
        // fail-closed Windows branch and final report).
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut named_file = options
            .open(&self.path)
            .map_err(|error| format!("reopen named Ollama executable: {error}"))?;
        let opened = named_file
            .metadata()
            .map_err(|error| format!("reinspect reopened Ollama executable: {error}"))?;
        if !opened.is_file() || opened.len() != self.bytes {
            return Err("reopened Ollama executable changed before spawn".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            if opened.dev() != self.device || opened.ino() != self.inode || opened.nlink() != 1 {
                return Err("reopened Ollama executable is not the admitted inode".into());
            }
        }
        if Self::hash_exact(&mut named_file, self.bytes)? != self.sha256 {
            return Err("Ollama executable bytes changed before spawn".into());
        }
        let final_named = std::fs::symlink_metadata(&self.path)
            .map_err(|error| format!("final inspect named Ollama executable: {error}"))?;
        if !final_named.is_file()
            || final_named.file_type().is_symlink()
            || final_named.len() != self.bytes
        {
            return Err("named Ollama executable changed during final verification".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt as _;
            if final_named.dev() != self.device
                || final_named.ino() != self.inode
                || final_named.nlink() != 1
            {
                return Err("Ollama executable path changed during final verification".into());
            }
        }
        Ok(())
    }
}

enum OllamaSpawn {
    Started(Child),
    Retained(Child),
}

fn retire_failed_ollama_spawn(mut child: Child) -> Option<OllamaSpawn> {
    match shutdown_child(&mut child) {
        Ok(()) => None,
        Err(error) => {
            eprintln!("[tauri] failed Ollama spawn custody retained: {error}");
            Some(OllamaSpawn::Retained(child))
        }
    }
}

#[cfg(target_os = "macos")]
fn prepare_ollama_child_fds(command: &mut Command) -> std::io::Result<()> {
    use std::os::unix::process::CommandExt;

    let mut limit = 0_i32;
    let mut limit_size = std::mem::size_of_val(&limit);
    if unsafe {
        libc::sysctlbyname(
            c"kern.maxfilesperproc".as_ptr(),
            (&mut limit as *mut i32).cast(),
            &mut limit_size,
            std::ptr::null_mut(),
            0,
        )
    } != 0
    {
        return Err(std::io::Error::last_os_error());
    }
    if limit_size != std::mem::size_of_val(&limit) || !(3..=1_048_576).contains(&limit) {
        return Err(std::io::Error::from_raw_os_error(libc::EOVERFLOW));
    }

    // New descriptors are below the kernel allocation limit. Also keep any
    // higher numbers that were already open when that limit was lowered.
    let mut descriptors = [libc::proc_fdinfo {
        proc_fd: -1,
        proc_fdtype: 0,
    }; 4096];
    let capacity = std::mem::size_of_val(&descriptors) as i32;
    let bytes = unsafe {
        libc::proc_pidinfo(
            libc::getpid(),
            libc::PROC_PIDLISTFDS,
            0,
            descriptors.as_mut_ptr().cast(),
            capacity,
        )
    };
    let row_size = std::mem::size_of::<libc::proc_fdinfo>() as i32;
    if bytes <= 0 || bytes >= capacity || bytes % row_size != 0 {
        return Err(std::io::Error::from_raw_os_error(libc::EOVERFLOW));
    }
    let high_fds: Vec<_> = descriptors[..(bytes / row_size) as usize]
        .iter()
        .map(|entry| entry.proc_fd)
        .filter(|&fd| fd >= limit)
        .collect();

    // This hook runs after std::Command installs stdio. It only calls the
    // async-signal-safe fcntl and leaves Rust's exec-error pipe usable until
    // exec. The parent retains its original descriptors and flags.
    unsafe {
        command.pre_exec(move || {
            for fd in (3..limit).chain(high_fds.iter().copied()) {
                let flags = libc::fcntl(fd, libc::F_GETFD);
                if flags < 0 {
                    let error = std::io::Error::last_os_error();
                    if error.raw_os_error() == Some(libc::EBADF) {
                        continue;
                    }
                    return Err(error);
                }
                if flags & libc::FD_CLOEXEC == 0
                    && libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) < 0
                {
                    return Err(std::io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    Ok(())
}

fn ollama_supervisor_environment(command: &mut Command, port: u16) {
    command
        .env("OLLAMA_HOST", format!("127.0.0.1:{port}"))
        .env("OLLAMA_NUM_PARALLEL", "2")
        .env("OLLAMA_FLASH_ATTENTION", "1")
        .env("OLLAMA_KV_CACHE_TYPE", "q8_0")
        .env("OLLAMA_CONTEXT_LENGTH", "4096")
        .env("OLLAMA_KEEP_ALIVE", "10m")
        .env("OLLAMA_MAX_LOADED_MODELS", "1")
        .env("OLLAMA_NO_CLOUD", "1");
    // Ollama's llama-server inherits this; only the child Malbit starts gets it.
    #[cfg(windows)]
    command.env("LLAMA_ARG_CACHE_RAM", OLLAMA_PROMPT_CACHE_MIB);
}

fn spawn_ollama(
    bin: &Path,
    port: u16,
    profile_id: Option<&str>,
    asr_artifact: &str,
    translation_artifact: &str,
    spawn_path: RuntimeSpawnPath,
) -> Option<OllamaSpawn> {
    if !ollama_spawn_boundary_supported(runtime_profile(), cfg!(target_os = "windows")) {
        // CreateProcessW accepts a path, not an already-verified executable
        // handle. Until the native launcher can prove a non-reparse,
        // ACL-immutable path at the CreateProcess boundary, strict Windows
        // must not claim the held-handle guarantee implemented by the model
        // verifier. Development remains available; production fails closed.
        eprintln!("[tauri] strict Windows Ollama launch requires native held-handle/ACL authority");
        return None;
    }
    let ordinary_admission = admit_production_runtime_spawn(
        spawn_path,
        profile_id,
        asr_artifact,
        translation_artifact,
        None,
    );
    #[cfg(target_os = "macos")]
    let mut strict_payload = None;
    let (strict_models, strict_executable, strict_model_hold) =
        if runtime_profile() == RuntimeProfile::Strict {
            let profile = profile_id?;
            let report = load_verified_runtime_authority(profile).ok()?;
            let asr = report.artifact("asr-model")?;
            let translation = report.artifact("translation-model")?;
            if asr.id != asr_artifact || translation.id != translation_artifact {
                return None;
            }
            if ordinary_admission.is_err() {
                // Signed bootstrap admission can start the isolated Ollama child
                // needed to measure a freshly signed/certified bootstrap profile.
                let bootstrap = load_verified_bootstrap_authority().ok()?;
                if bootstrap.profile_id != profile
                    || bootstrap.asr_artifact_id != asr_artifact
                    || bootstrap.translation_artifact_id != translation_artifact
                {
                    return None;
                }
            }
            let executable = AdmittedOllamaExecutable::open(
                &report.ollama_executable.path,
                &report.ollama_executable.sha256,
                report.ollama_executable.bytes,
            )
            .ok()?;
            #[cfg(target_os = "macos")]
            {
                strict_payload = Some(
                    AdmittedOllamaPayload::open(
                        &bundle_resources_dir()?,
                        env!("MALBIT_BUILD_MACOS_RUNTIME_INPUTS_SHA256"),
                    )
                    .ok()?,
                );
            }
            let model_hold = AdmittedModelDirectory::open(&translation.path).ok()?;
            // The first authority pass supplies the exact paths to hold. A
            // same-user writer could still replace a model between that
            // subprocess exiting and our handles/snapshot opening, so repeat
            // the complete signed byte verification *after* the holds exist.
            // Equality also binds the pointer generation, artifact tuple and
            // executable descriptor across both observations. The final
            // handle/name and tree rechecks below cover changes after this
            // second authority pass and immediately before Command::spawn.
            if load_verified_runtime_authority(profile).ok().as_ref() != Some(&report) {
                eprintln!(
                    "[tauri] strict Ollama authority changed while establishing use-boundary holds"
                );
                return None;
            }
            (
                Some(translation.path.clone()),
                Some(executable),
                Some(model_hold),
            )
        } else {
            if let Err(error) = ordinary_admission {
                eprintln!("[tauri] {error}");
                return None;
            }
            (None, None, None)
        };
    // `ollama serve` is chatty and its logs aren't ours — keep the app console
    // clean, but keep the child's output on disk (bounded) so a child that
    // exits at spawn leaves a diagnosable trace. OLLAMA_HOST is pinned to
    // localhost so a stray user env var can never make our child bind a
    // network-visible interface (no-egress invariant) or a port the sidecar
    // isn't looking at.
    let executable_path = strict_executable
        .as_ref()
        .map(|value| value.path.as_path())
        .unwrap_or(bin);
    let mut command = Command::new(executable_path);
    if runtime_profile() == RuntimeProfile::Strict {
        command.env_clear();
        #[cfg(target_os = "windows")]
        if let Some(system_root) = std::env::var_os("SystemRoot") {
            command.env("SystemRoot", system_root);
        }
    }
    ollama_supervisor_environment(&mut command, port);
    command.arg("serve").stdin(Stdio::null());
    let runtime_log = ollama_runtime_log();
    if let Some(sender) = runtime_log.as_ref() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|elapsed| elapsed.as_secs())
            .unwrap_or(0);
        let header = format!(
            "----- [tauri] spawning ollama serve on 127.0.0.1:{port} (unix {now}, {spawn_path:?}) -----\n"
        );
        let _ = sender.try_send(header.into_bytes());
    }
    if runtime_log.is_some() {
        command.stdout(Stdio::piped()).stderr(Stdio::piped());
    } else {
        command.stdout(Stdio::null()).stderr(Stdio::null());
    }
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        command.env_remove(proxy);
    }
    command.env_remove("OLLAMA_API_KEY");
    command
        .env("NO_PROXY", "127.0.0.1,localhost,::1")
        .env("no_proxy", "127.0.0.1,localhost,::1")
        .env("OLLAMA_NO_CLOUD", "1");
    if let Some(path) = strict_models {
        command.env("OLLAMA_MODELS", path);
    } else {
        let development_support = if crate::paths::development_uses_prod_data() {
            crate::paths::development_default_support_dir()
        } else {
            application_support_dir()
        };
        match development_ollama_models(
            runtime_profile() == RuntimeProfile::Strict,
            bundle_resources_dir().as_deref(),
            executable_path,
            &sidecar_source().0,
            development_support.as_deref(),
        ) {
            Ok(Some(path)) => {
                command.env("OLLAMA_MODELS", path);
            }
            Ok(None) => {}
            Err(error) => {
                eprintln!("[tauri] {error}");
                return None;
            }
        }
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    let _ = translation_artifact;
    platform::prepare_child(&mut command);
    #[cfg(target_os = "macos")]
    if let Err(error) = prepare_ollama_child_fds(&mut command) {
        eprintln!("[tauri] Ollama descriptor isolation refused launch: {error}");
        return None;
    }
    let mut strict_executable = strict_executable;
    if let Some(admitted) = strict_executable.as_mut() {
        if let Err(error) = admitted.reverify_name() {
            eprintln!("[tauri] strict Ollama use-boundary refusal: {error}");
            return None;
        }
    }
    if let Some(model) = strict_model_hold.as_ref() {
        if let Err(error) = model.reverify() {
            eprintln!("[tauri] strict Ollama model use-boundary refusal: {error}");
            return None;
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(payload) = strict_payload.as_mut() {
        if let Err(error) = payload.reverify() {
            eprintln!("[tauri] strict Ollama payload use-boundary refusal: {error}");
            return None;
        }
    }
    match command.spawn() {
        Ok(mut child) => {
            if let Err(error) = platform::contain_child(&child) {
                eprintln!("[tauri] failed to contain Ollama child: {error}");
                record_capture_incident(
                    CaptureIncident::new("ollama_spawn", "failed")
                        .source("ollama")
                        .error(-1, "ollama-containment-failed"),
                );
                return retire_failed_ollama_spawn(child);
            }
            if let Some(sender) = runtime_log {
                let stdout = child.stdout.take();
                let stderr = child.stderr.take();
                let stdout_drain =
                    stdout.and_then(|pipe| drain_ollama_log_pipe(pipe, sender.clone()));
                let stderr_drain = stderr.and_then(|pipe| drain_ollama_log_pipe(pipe, sender));
                if stdout_drain.is_none() || stderr_drain.is_none() {
                    // A piped child without both drainers can block forever
                    // once either OS pipe fills. Never publish such a child as
                    // healthy. Retire it, or retain its original custody when
                    // signal/wait/group closure cannot be established.
                    return retire_failed_ollama_spawn(child);
                }
            }
            println!("[tauri] ollama spawned (pid {})", child.id());
            Some(OllamaSpawn::Started(child))
        }
        Err(e) => {
            eprintln!("[tauri] failed to spawn ollama from {bin:?}: {e}");
            record_capture_incident(
                CaptureIncident::new("ollama_spawn", "failed")
                    .source("ollama")
                    .error(-1, "ollama-process-spawn-failed"),
            );
            None
        }
    }
}

fn ollama_spawn_boundary_supported(profile: RuntimeProfile, windows: bool) -> bool {
    profile != RuntimeProfile::Strict || !windows
}

#[cfg(target_os = "windows")]
fn windows_whisper_boundary_supported(profile: RuntimeProfile) -> bool {
    profile != RuntimeProfile::Strict
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn retire_whisper_for_exit(state: &WhisperState) -> platform::ipc::WhisperRetirement {
    use crate::platform::ipc::retire_whisper_slot;

    retire_whisper_slot(
        &state.child,
        &state.ready,
        &state.shutting_down,
        |child| child.process.try_wait().map(|status| status.is_some()),
        |child| child.process.kill(),
    )
}

// Registration owns the empty slot across process creation only. Readiness
// never holds this guard across sleeps or the startup deadline.
#[cfg(any(target_os = "windows", test))]
fn register_whisper_child<C>(
    slot: &Mutex<Option<C>>,
    ready: &AtomicBool,
    shutting_down: &AtomicBool,
    spawn: impl FnOnce() -> std::io::Result<C>,
) -> Result<(), String> {
    let mut guard = slot
        .lock()
        .map_err(|_| "Windows whisper slot poisoned; spawn refused")?;
    if guard.is_some() || shutting_down.load(Ordering::SeqCst) {
        return Err("Windows whisper slot occupied or shutdown pending; spawn refused".into());
    }
    ready.store(false, Ordering::SeqCst);
    *guard = Some(spawn().map_err(|error| error.to_string())?);
    Ok(())
}

#[cfg(any(target_os = "windows", test))]
fn observe_whisper_start<C>(
    slot: &Mutex<Option<C>>,
    ready: &AtomicBool,
    shutting_down: &AtomicBool,
    observe: impl FnOnce(&mut C) -> Result<bool, String>,
) -> Result<Option<bool>, String> {
    ready.store(false, Ordering::SeqCst);
    let mut guard = match slot.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => return Ok(None),
        Err(std::sync::TryLockError::Poisoned(_)) => {
            return Err("Windows whisper slot poisoned; original retained".into())
        }
    };
    if shutting_down.load(Ordering::SeqCst) {
        return Err("Windows whisper startup cancelled by shutdown".into());
    }
    let child = guard
        .as_mut()
        .ok_or("Windows whisper original removed during startup")?;
    let observed_ready = observe(child)?;
    if shutting_down.load(Ordering::SeqCst) {
        return Err("Windows whisper shutdown superseded readiness".into());
    }
    ready.store(observed_ready, Ordering::SeqCst);
    Ok(Some(observed_ready))
}

/// A whisper-server binary and ASR model, each pinned by size and SHA-256.
#[cfg(any(target_os = "windows", test))]
struct WhisperPair {
    binary: PathBuf,
    binary_bytes: u64,
    binary_sha256: String,
    model: PathBuf,
    model_bytes: u64,
    model_sha256: String,
}

#[cfg(any(target_os = "windows", test))]
fn hold_pinned_file(path: &Path, bytes: u64, sha256: &str) -> Option<platform::held_handles::HeldInput> {
    let mut held = platform::held_handles::open_input(path)?;
    if held.file.metadata().ok()?.len() != bytes
        || AdmittedOllamaExecutable::hash_exact(&mut held.file, bytes).ok()? != sha256
    {
        return None;
    }
    Some(held)
}

#[cfg(any(target_os = "windows", test))]
fn hold_whisper_pair(pair: &WhisperPair) -> Option<[platform::held_handles::HeldInput; 2]> {
    Some([
        hold_pinned_file(&pair.binary, pair.binary_bytes, &pair.binary_sha256)?,
        hold_pinned_file(&pair.model, pair.model_bytes, &pair.model_sha256)?,
    ])
}

/// TEMPORARY, Development only (owner's laptop): the local config may name a
/// whisper-server and model by absolute path with a pinned size and SHA-256
/// (`dev_whisper_server_path`/`_size`/`_sha256`, same for `dev_whisper_model_*`).
/// `Ok(None)` means the config names neither, so the signed authority applies.
#[cfg(any(target_os = "windows", test))]
fn parse_dev_whisper_pair(config: &serde_json::Value) -> Result<Option<WhisperPair>, String> {
    const KEYS: [&str; 6] = [
        "dev_whisper_server_path",
        "dev_whisper_server_size",
        "dev_whisper_server_sha256",
        "dev_whisper_model_path",
        "dev_whisper_model_size",
        "dev_whisper_model_sha256",
    ];
    if KEYS.iter().all(|key| config.get(key).is_none()) {
        return Ok(None);
    }
    let incomplete = |key: &str| format!("development whisper pair is incomplete or invalid: {key}");
    let path = |key: &str| -> Result<PathBuf, String> {
        let path = PathBuf::from(
            config
                .get(key)
                .and_then(serde_json::Value::as_str)
                .ok_or_else(|| incomplete(key))?,
        );
        let plain = path
            .components()
            .all(|part| !matches!(part, std::path::Component::ParentDir | std::path::Component::CurDir));
        if path.is_absolute() && plain {
            Ok(path)
        } else {
            Err(incomplete(key))
        }
    };
    let size = |key: &str| -> Result<u64, String> {
        config
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .filter(|bytes| *bytes > 0)
            .ok_or_else(|| incomplete(key))
    };
    let sha = |key: &str| -> Result<String, String> {
        config
            .get(key)
            .and_then(serde_json::Value::as_str)
            .map(str::to_ascii_lowercase)
            .filter(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .ok_or_else(|| incomplete(key))
    };
    Ok(Some(WhisperPair {
        binary: path(KEYS[0])?,
        binary_bytes: size(KEYS[1])?,
        binary_sha256: sha(KEYS[2])?,
        model: path(KEYS[3])?,
        model_bytes: size(KEYS[4])?,
        model_sha256: sha(KEYS[5])?,
    }))
}

/// Strict (and anything but Development) always uses the signed authority and
/// never reads the local config. Development uses a pinned pair only when the
/// config names one; a half-named or malformed pair is refused, not ignored.
#[cfg(any(target_os = "windows", test))]
fn resolve_whisper_pair(
    profile: RuntimeProfile,
    development_config: impl FnOnce() -> Option<serde_json::Value>,
    signed: impl FnOnce() -> Option<WhisperPair>,
) -> Option<WhisperPair> {
    if profile != RuntimeProfile::Development {
        return signed();
    }
    let Some(config) = development_config() else {
        return signed();
    };
    match parse_dev_whisper_pair(&config) {
        Ok(Some(pair)) => {
            eprintln!("[tauri] development pinned whisper pair in use");
            Some(pair)
        }
        Ok(None) => signed(),
        Err(error) => {
            eprintln!("[tauri] {error}");
            None
        }
    }
}

#[cfg(target_os = "windows")]
fn dev_whisper_config() -> Option<serde_json::Value> {
    let raw = std::fs::read_to_string(crate::paths::hud_config_path()?).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(test)]
mod dev_whisper_pair_tests {
    use super::*;
    use serde_json::json;
    use std::cell::Cell;

    struct Fixture {
        root: PathBuf,
        config: serde_json::Value,
    }

    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!("malbit-devwhisper-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir_all(&root).unwrap();
            let server = root.join("whisper-server.exe");
            let model = root.join("ggml-large-v3-turbo.bin");
            std::fs::write(&server, b"MZ-synthetic-server").unwrap();
            std::fs::write(&model, b"ggml-synthetic-model").unwrap();
            let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
            let config = json!({
                "dev_whisper_server_path": server,
                "dev_whisper_server_size": 19,
                "dev_whisper_server_sha256": sha(b"MZ-synthetic-server"),
                "dev_whisper_model_path": model,
                "dev_whisper_model_size": 20,
                "dev_whisper_model_sha256": sha(b"ggml-synthetic-model").to_ascii_uppercase(),
            });
            Self { root, config }
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    fn signed_pair() -> WhisperPair {
        WhisperPair {
            binary: PathBuf::from("/signed/whisper-server"),
            binary_bytes: 1,
            binary_sha256: "0".repeat(64),
            model: PathBuf::from("/signed/model.bin"),
            model_bytes: 1,
            model_sha256: "0".repeat(64),
        }
    }

    #[test]
    fn whisper_slot_retains_verified_inputs_until_terminal_observation() {
        use crate::platform::ipc::{retire_whisper_slot, WhisperRetirement};

        let fixture = Fixture::new();
        let pair = parse_dev_whisper_pair(&fixture.config).unwrap().unwrap();
        let slot = Mutex::new(None);
        let ready = AtomicBool::new(false);
        let shutdown = AtomicBool::new(false);
        let inputs = hold_whisper_pair(&pair).unwrap();
        // A harmless process exercises the actual spawn and registration path.
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command.arg("--list").stdout(std::process::Stdio::null());
        register_whisper_child(&slot, &ready, &shutdown, || {
            WhisperChild::spawn(&mut command, inputs)
        })
        .unwrap();
        assert!(matches!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| Err(std::io::ErrorKind::Other.into()),
                |_| panic!("unknown wait must not signal")
            ),
            WhisperRetirement::Pending(_)
        ));
        {
            let mut guard = slot.lock().unwrap();
            let child = guard.as_mut().unwrap();
            assert_eq!(
                child._inputs[0].file.metadata().unwrap().len(),
                pair.binary_bytes
            );
            assert_eq!(
                child._inputs[1].file.metadata().unwrap().len(),
                pair.model_bytes
            );
            #[cfg(windows)]
            assert!(std::fs::OpenOptions::new()
                .write(true)
                .open(&pair.model)
                .is_err());
            assert!(child.process.wait().unwrap().success());
        }
        assert_eq!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |child| child.process.try_wait().map(|exit| exit.is_some()),
                |_| panic!("terminal child must not be signaled")
            ),
            WhisperRetirement::Retired
        );
        assert!(slot.lock().unwrap().is_none());
        std::fs::OpenOptions::new()
            .write(true)
            .open(&pair.model)
            .unwrap();
    }

    #[cfg(windows)]
    #[test]
    #[ignore = "invoked as a bounded child fixture by the native custody test"]
    fn pinned_whisper_child_waits_for_parent_eof() {
        use std::io::{Read as _, Write as _};

        println!("\npinned-whisper-child-ready");
        std::io::stdout().flush().unwrap();
        assert_eq!(std::io::stdin().read(&mut [0_u8; 1]).unwrap(), 0);
    }

    #[cfg(windows)]
    #[test]
    fn initial_and_restarted_whisper_child_own_the_same_verified_handles_until_exit() {
        use std::io::{BufRead, BufReader};
        use std::os::windows::io::AsRawHandle;

        let fixture = Fixture::new();
        let mut pair = parse_dev_whisper_pair(&fixture.config).unwrap().unwrap();
        pair.binary = fixture.root.join("pinned-whisper-child.exe");
        pair.binary_bytes = std::fs::copy(std::env::current_exe().unwrap(), &pair.binary).unwrap();
        pair.binary_sha256 = AdmittedOllamaExecutable::hash_exact(
            &mut std::fs::File::open(&pair.binary).unwrap(),
            pair.binary_bytes,
        )
        .unwrap();
        let slot = Mutex::new(None);
        let ready = AtomicBool::new(false);
        let shutdown = AtomicBool::new(false);
        let files = [&pair.binary, &pair.model];

        for _ in 0..2 {
            for path in files {
                std::fs::OpenOptions::new().write(true).open(path).unwrap();
            }
            let inputs = hold_whisper_pair(&pair).unwrap();
            let verified_handles = inputs.each_ref().map(|input| input.file.as_raw_handle());
            let mut command = Command::new(&pair.binary);
            command
                .args([
                    "--ignored",
                    "--exact",
                    "supervisor::dev_whisper_pair_tests::pinned_whisper_child_waits_for_parent_eof",
                    "--nocapture",
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped());
            register_whisper_child(&slot, &ready, &shutdown, || {
                WhisperChild::spawn(&mut command, inputs)
            })
            .unwrap();

            let mut guard = slot.lock().unwrap();
            let child = guard.as_mut().unwrap();
            assert_eq!(
                child._inputs.each_ref().map(|input| input.file.as_raw_handle()),
                verified_handles,
            );
            let output = child.process.stdout.take().unwrap();
            let (acknowledged, receiver) = std::sync::mpsc::channel();
            let watcher = std::thread::spawn(move || {
                let mut reader = BufReader::new(output);
                let started = (&mut reader)
                    .lines()
                    .map_while(Result::ok)
                    .any(|line| line == "pinned-whisper-child-ready");
                let _ = acknowledged.send(started);
                let _ = std::io::copy(&mut reader, &mut std::io::sink());
            });
            assert_eq!(receiver.recv_timeout(Duration::from_secs(30)), Ok(true));
            assert!(!whisper_restart_after_wait(child.process.try_wait()).unwrap());
            for path in files {
                let error = std::fs::OpenOptions::new().write(true).open(path).unwrap_err();
                assert_eq!(error.raw_os_error(), Some(32), "{path:?}");
            }
            drop(child.process.stdin.take());
            assert!(child.process.wait().unwrap().success());
            watcher.join().unwrap();
            assert!(whisper_restart_after_wait(child.process.try_wait()).unwrap());
            *guard = None;
        }
        for path in files {
            std::fs::OpenOptions::new().write(true).open(path).unwrap();
        }
    }

    #[test]
    fn windows_sidecar_requires_owned_whisper_readiness_and_a_reachable_port() {
        let ready = AtomicBool::new(false);
        assert!(!windows_sidecar_asr_ready(&ready, || true));
        ready.store(true, Ordering::SeqCst);
        assert!(!windows_sidecar_asr_ready(&ready, || false));
        assert!(windows_sidecar_asr_ready(&ready, || true));
        ready.store(false, Ordering::SeqCst);
        assert!(!windows_sidecar_asr_ready(&ready, || panic!("unready runtime probed")));
    }

    #[test]
    fn pinned_pair_is_accepted_and_rehash_refuses_one_changed_byte() {
        let fixture = Fixture::new();
        let pair = parse_dev_whisper_pair(&fixture.config).unwrap().unwrap();
        assert!(hold_whisper_pair(&pair).is_some());
        let mut bytes = std::fs::read(&pair.model).unwrap();
        bytes[0] ^= 1;
        std::fs::write(&pair.model, &bytes).unwrap();
        assert!(hold_whisper_pair(&pair).is_none(), "same size, one flipped byte");
        std::fs::write(&pair.model, b"ggml-synthetic-model").unwrap();
        assert!(hold_whisper_pair(&pair).is_some());
        std::fs::write(&pair.binary, b"MZ-synthetic-serverX").unwrap();
        assert!(hold_whisper_pair(&pair).is_none(), "size change");
    }

    #[test]
    fn pinned_pair_refuses_a_second_name_for_the_model() {
        let fixture = Fixture::new();
        let pair = parse_dev_whisper_pair(&fixture.config).unwrap().unwrap();
        std::fs::hard_link(&pair.model, fixture.root.join("second.bin")).unwrap();
        assert!(hold_whisper_pair(&pair).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn pinned_pair_refuses_a_symlinked_file() {
        let fixture = Fixture::new();
        let pair = parse_dev_whisper_pair(&fixture.config).unwrap().unwrap();
        let link = fixture.root.join("link.bin");
        std::os::unix::fs::symlink(&pair.model, &link).unwrap();
        assert!(hold_pinned_file(&link, pair.model_bytes, &pair.model_sha256).is_none());
    }

    #[test]
    fn config_naming_nothing_is_not_a_pair_and_a_partial_or_bad_pair_is_an_error() {
        assert!(parse_dev_whisper_pair(&json!({"hud_opacity": 0.9})).unwrap().is_none());
        let fixture = Fixture::new();
        for key in [
            "dev_whisper_server_path",
            "dev_whisper_server_size",
            "dev_whisper_server_sha256",
            "dev_whisper_model_path",
            "dev_whisper_model_size",
            "dev_whisper_model_sha256",
        ] {
            let mut config = fixture.config.clone();
            config.as_object_mut().unwrap().remove(key);
            assert!(parse_dev_whisper_pair(&config).is_err(), "{key} missing");
        }
        for (key, bad) in [
            ("dev_whisper_server_path", json!("relative/whisper-server.exe")),
            ("dev_whisper_model_path", json!("/a/../b/model.bin")),
            ("dev_whisper_model_size", json!(0)),
            ("dev_whisper_model_size", json!("20")),
            ("dev_whisper_model_sha256", json!("abc")),
            ("dev_whisper_server_sha256", json!("g".repeat(64))),
        ] {
            let mut config = fixture.config.clone();
            config[key] = bad;
            assert!(parse_dev_whisper_pair(&config).is_err(), "{key} invalid");
        }
    }

    #[test]
    fn development_starts_the_pinned_pair_without_the_signed_authority() {
        let fixture = Fixture::new();
        let signed_called = Cell::new(false);
        let pair = resolve_whisper_pair(
            RuntimeProfile::Development,
            || Some(fixture.config.clone()),
            || {
                signed_called.set(true);
                Some(signed_pair())
            },
        )
        .unwrap();
        assert!(!signed_called.get());
        assert!(hold_whisper_pair(&pair).is_some());
    }

    #[test]
    fn development_refuses_a_malformed_pair_instead_of_falling_back() {
        let fixture = Fixture::new();
        let mut config = fixture.config.clone();
        config.as_object_mut().unwrap().remove("dev_whisper_model_sha256");
        let signed_called = Cell::new(false);
        assert!(resolve_whisper_pair(
            RuntimeProfile::Development,
            || Some(config),
            || {
                signed_called.set(true);
                Some(signed_pair())
            },
        )
        .is_none());
        assert!(!signed_called.get());
    }

    #[test]
    fn development_without_a_pinned_pair_uses_the_signed_authority() {
        for config in [None, Some(json!({"hud_opacity": 0.9}))] {
            let pair = resolve_whisper_pair(RuntimeProfile::Development, || config, || {
                Some(signed_pair())
            });
            assert_eq!(pair.unwrap().binary, PathBuf::from("/signed/whisper-server"));
        }
    }

    #[test]
    fn strict_ignores_the_dev_pair_and_still_refuses_without_signed_manifests() {
        let fixture = Fixture::new();
        let config_read = Cell::new(false);
        let pair = resolve_whisper_pair(
            RuntimeProfile::Strict,
            || {
                config_read.set(true);
                Some(fixture.config.clone())
            },
            || None,
        );
        assert!(pair.is_none());
        assert!(!config_read.get(), "Strict never reads the local config");
        let signed = resolve_whisper_pair(
            RuntimeProfile::Strict,
            || Some(fixture.config.clone()),
            || Some(signed_pair()),
        )
        .unwrap();
        assert_eq!(signed.model, PathBuf::from("/signed/model.bin"));
    }
}

#[cfg(target_os = "windows")]
pub(crate) fn spawn_whisper_server(options: WhisperSpawnOptions<'_>) -> Option<()> {
    let WhisperSpawnOptions {
        child_arc,
        ready,
        shutting_down,
        port,
        asr_artifact,
        runtime_artifact,
        profile_id,
        translation_artifact,
        spawn_path,
    } = options;

    if !windows_whisper_boundary_supported(runtime_profile()) {
        eprintln!("[tauri] strict Windows whisper.cpp launch is release-disabled until native held-handle/CreateProcess and model-consumption authority exists");
        return None;
    }
    if let Err(error) = admit_production_runtime_spawn(
        spawn_path,
        profile_id,
        asr_artifact,
        translation_artifact,
        Some(runtime_artifact),
    ) {
        let bootstrap_ok = runtime_profile() == RuntimeProfile::Strict
            && profile_id.is_some_and(|profile| {
                load_verified_bootstrap_authority()
                    .ok()
                    .is_some_and(|bootstrap| {
                        bootstrap.profile_id == profile
                            && bootstrap.asr_artifact_id == asr_artifact
                            && bootstrap.translation_artifact_id == translation_artifact
                    })
            });
        if !bootstrap_ok {
            eprintln!("[tauri] {error}");
            return None;
        }
    }
    if runtime_artifact.is_empty()
        || !runtime_artifact
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '-' | '_'))
    {
        eprintln!("[tauri] Windows ASR runtime artifact ID is unsafe");
        return None;
    }
    let pair = resolve_whisper_pair(runtime_profile(), dev_whisper_config, || {
        let Some(profile) = profile_id else {
            eprintln!("[tauri] Windows ASR authority: no hardware profile selected");
            return None;
        };
        let authority = match load_verified_runtime_authority(profile) {
            Ok(authority) => authority,
            Err(error) => {
                eprintln!("[tauri] Windows ASR runtime authority could not be loaded: {error}");
                return None;
            }
        };
        let model_row = authority.artifact("asr-model")?;
        if model_row.id != asr_artifact || !model_row.path.is_file() {
            eprintln!("[tauri] Windows ASR authority is not an exact model file");
            return None;
        }
        let Some(helper) = authority
            .runtime_helpers
            .iter()
            .find(|row| row.id == runtime_artifact)
        else {
            eprintln!("[tauri] Windows ASR authority has no runtime helper {runtime_artifact}");
            return None;
        };
        let relative = Path::new(&helper.destination);
        if relative.is_absolute()
            || relative
                .components()
                .any(|part| !matches!(part, std::path::Component::Normal(_)))
        {
            return None;
        }
        Some(WhisperPair {
            binary: bundle_resources_dir()?.join(relative),
            binary_bytes: helper.bytes,
            binary_sha256: helper.sha256.clone(),
            model: model_row.path.clone(),
            model_bytes: model_row.bytes,
            model_sha256: model_row.sha256.clone(),
        })
    })?;
    if crate::paths::port_in_use(port) {
        eprintln!("[tauri] whisper.cpp private port is occupied");
        return None;
    }
    let model = pair.model.clone();
    let mut command = Command::new(&pair.binary);
    command.env_clear();
    if let Some(system_root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", system_root);
    }
    let cores = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(4);
    let threads = (cores / 2).clamp(2, 6);
    command
        .args(["--host", "127.0.0.1", "--port"])
        .arg(port.to_string())
        .arg("--model")
        .arg(model)
        .arg("--threads")
        .arg(threads.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for proxy in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ] {
        command.env_remove(proxy);
    }
    command.env("NO_PROXY", "127.0.0.1,localhost,::1");
    platform::prepare_child(&mut command);
    // Initial launch and every supervisor restart traverse this use boundary.
    // Verify both pinned files after command construction and retain those
    // same handles in the original child slot.
    let Some(inputs) = hold_whisper_pair(&pair) else {
        eprintln!("[tauri] whisper.cpp runtime/model failed pinned-byte verification");
        return None;
    };
    if let Err(error) = register_whisper_child(child_arc, ready, shutting_down, || {
        WhisperChild::spawn(&mut command, inputs)
    }) {
        eprintln!("[tauri] Windows whisper registration refused: {error}");
        return None;
    }
    // This is the sole startup/replacement writer. Shutdown may remove this
    // original between observations but cannot replace it; no detached waiter
    // may publish readiness for a later generation.
    let deadline = Instant::now() + WHISPER_BOOT_TIMEOUT;
    let mut contained = false;
    while Instant::now() < deadline {
        // Keep even the endpoint probe outside the shared Child guard.
        let endpoint = SocketAddr::from(([127, 0, 0, 1], port));
        let port_ready =
            crate::network_guard::connect_timeout(&endpoint, Duration::from_millis(50)).is_ok();
        match observe_whisper_start(child_arc, ready, shutting_down, |child| {
            if !contained {
                platform::contain_child(&child.process)?;
                contained = true;
            }
            match child.process.try_wait() {
                Ok(None) => Ok(port_ready),
                Ok(Some(_)) => Err("Windows whisper original exited during startup".into()),
                Err(error) => Err(format!("Windows whisper startup liveness unknown: {error}")),
            }
        }) {
            Ok(Some(true)) => {
                println!("[tauri] whisper.cpp ready on private port {port}");
                return Some(());
            }
            Ok(_) => std::thread::sleep(Duration::from_millis(200)),
            Err(error) => {
                eprintln!("[tauri] {error}; original remains registered, readiness refused");
                break;
            }
        }
    }
    ready.store(false, Ordering::SeqCst);
    // Never wait() while holding the shared slot. Request cancellation only
    // after a successful original live poll; supervisor retains/reaps it later.
    if let Ok(mut guard) = child_arc.try_lock() {
        if let Some(child) = guard.as_mut() {
            if matches!(child.process.try_wait(), Ok(None)) {
                if let Err(error) = child.process.kill() {
                    eprintln!(
                        "[tauri] Windows whisper startup cancel failed; original retained: {error}"
                    );
                }
            }
        }
    }
    eprintln!("[tauri] whisper.cpp startup ended without readiness; original retained pending terminal observation");
    None
}

#[cfg(not(target_os = "windows"))]
pub(crate) fn spawn_whisper_server(_options: WhisperSpawnOptions<'_>) -> Option<()> {
    let WhisperSpawnOptions {
        child_arc: _child_arc,
        ready: _ready,
        shutting_down: _shutting_down,
        port: _port,
        asr_artifact: _asr_artifact,
        runtime_artifact: _runtime_artifact,
        profile_id: _profile_id,
        translation_artifact: _translation_artifact,
        spawn_path: _spawn_path,
    } = _options;

    None
}

#[cfg(any(target_os = "windows", test))]
fn whisper_restart_after_wait(
    wait: std::io::Result<Option<std::process::ExitStatus>>,
) -> std::io::Result<bool> {
    wait.map(|status| status.is_some())
}

#[cfg(any(target_os = "windows", test))]
fn cancel_unready_whisper_child<C>(
    child: &mut C,
    ready: bool,
    cancel: impl FnOnce(&mut C) -> std::io::Result<()>,
) -> std::io::Result<bool> {
    if ready {
        return Ok(false);
    }
    cancel(child)?;
    Ok(true) // Request only: the original remains owned until terminal wait.
}

#[cfg(target_os = "windows")]
pub(crate) fn spawn_whisper_supervisor(options: WhisperSupervisorOptions) {
    let WhisperSupervisorOptions {
        child_arc,
        ready,
        shutting_down,
        port,
        profile_id,
        asr_artifact,
        translation_artifact,
        runtime_artifact,
    } = options;

    if !windows_whisper_boundary_supported(runtime_profile()) {
        eprintln!("[tauri] strict Windows whisper supervisor is release-disabled");
        return;
    }
    std::thread::spawn(move || {
        while !models_ready_for_runtime(profile_id.as_deref(), &asr_artifact, &translation_artifact)
        {
            if shutting_down.load(Ordering::SeqCst) {
                return;
            }
            std::thread::sleep(Duration::from_secs(2));
        }
        let mut remaining = 3u8;
        let mut wait_error_reported = false;
        let mut cancel_error_reported = false;
        loop {
            std::thread::sleep(Duration::from_secs(2));
            if shutting_down.load(Ordering::SeqCst) {
                return;
            }
            let needs_spawn = child_arc
                .lock()
                .ok()
                .map(|mut guard| match guard.as_mut() {
                    Some(child) => {
                        match whisper_restart_after_wait(child.process.try_wait()) {
                            Ok(false) => {
                                wait_error_reported = false;
                                // Startup/readiness runs synchronously in this
                                // sole replacement writer. A live unready
                                // original is failed/abandoned, not still booting.
                                // Retry even if the first cleanup found slot busy.
                                if let Err(error) = cancel_unready_whisper_child(
                                    child, ready.load(Ordering::SeqCst), |child| child.process.kill()) {
                                    if !cancel_error_reported {
                                        eprintln!("[tauri] Windows whisper cancellation pending; original retained: {error}");
                                    }
                                    cancel_error_reported = true;
                                } else {
                                    cancel_error_reported = false;
                                }
                                false
                            }
                            Ok(true) => {
                                wait_error_reported = false;
                                ready.store(false, Ordering::SeqCst);
                                *guard = None;
                                true
                            }
                            Err(error) => {
                                ready.store(false, Ordering::SeqCst);
                                if !wait_error_reported {
                                    eprintln!("[tauri] Windows whisper liveness unknown; original child retained, restart refused: {error}");
                                }
                                wait_error_reported = true;
                                false
                            }
                        }
                    }
                    None => {
                        ready.store(false, Ordering::SeqCst);
                        true
                    }
                })
                .unwrap_or(false);
            if !needs_spawn {
                if ready.load(Ordering::SeqCst) {
                    remaining = 3;
                }
                continue;
            }
            if remaining == 0 {
                return;
            }
            remaining -= 1;
            let _ = spawn_whisper_server(WhisperSpawnOptions {
                child_arc: &child_arc,
                ready: &ready,
                shutting_down: &shutting_down,
                port,
                asr_artifact: &asr_artifact,
                runtime_artifact: &runtime_artifact,
                profile_id: profile_id.as_deref(),
                translation_artifact: &translation_artifact,
                spawn_path: RuntimeSpawnPath::WindowsWhisperRestart,
            });
        }
    });
}

#[cfg(not(target_os = "windows"))]
pub(crate) fn spawn_whisper_supervisor(_options: WhisperSupervisorOptions) {
    let WhisperSupervisorOptions {
        child_arc: _child_arc,
        ready: _ready,
        shutting_down: _shutting_down,
        port: _port,
        profile_id: _profile_id,
        asr_artifact: _asr_artifact,
        translation_artifact: _translation_artifact,
        runtime_artifact: _runtime_artifact,
    } = _options;
}

/// Manage the app-owned Ollama process:
///   - refuse an occupied private endpoint rather than adopting it;
///   - run the bundled binary as a managed child,
///     waiting up to OLLAMA_BOOT_TIMEOUT for the API to come up;
///   - if our child dies, respawn with a bounded budget (no crash loops);
///   - if no binary exists, don't crash: flag it for `ollama_status` and emit
///     `ollama-missing` (re-emitted periodically — at boot the frontend usually
///     isn't listening yet).
pub(crate) fn spawn_ollama_manager(
    options: OllamaManagerOptions,
    #[cfg(target_os = "macos")] broker: Option<Arc<OllamaBroker>>,
) {
    let OllamaManagerOptions {
        app,
        child_arc,
        binary_missing,
        shutting_down,
        port,
        profile_id,
        asr_artifact,
        translation_artifact,
        restart_signal,
    } = options;

    std::thread::spawn(move || {
        let mut port_conflict_reported = false;
        while !models_ready_for_runtime(profile_id.as_deref(), &asr_artifact, &translation_artifact)
        {
            if shutting_down.load(Ordering::SeqCst) {
                return;
            }
            let _ = app.emit(
                "models-required",
                "Verified speech and translation models must be installed.",
            );
            std::thread::sleep(Duration::from_secs(2));
        }
        // Never adopt an unowned process on our private port — but don't
        // abandon supervision either: wait for the squatter to clear, then
        // spawn our own child (a permanent `return` here left translation
        // dead for the whole app run with a single log line).
        // The default-off cold-Ready preview can already own a live child at
        // this point. That exact retained handle is ours, not a listener to
        // reject as foreign; every other pre-existing listener remains on the
        // fail-closed conflict path below.
        let mut preview_child_owned = child_arc
            .lock()
            .ok()
            .and_then(|mut owner| {
                owner
                    .as_mut()
                    .map(|child| !matches!(child.try_wait(), Ok(Some(_))))
            })
            .unwrap_or(false);
        while !preview_child_owned && ollama_reachable(port) {
            if !port_conflict_reported {
                let verdict = inspect_ollama_listener(port);
                eprintln!(
                    "[tauri] private Ollama port {port} occupied ({verdict:?}); refusing adoption"
                );
                record_capture_incident(
                    CaptureIncident::new("ollama_port_conflict", "refused_attachment")
                        .source("ollama")
                        .error(
                            -1,
                            match verdict {
                                OllamaListenerVerdict::LiveOllama => "live-ollama-holds-port",
                                OllamaListenerVerdict::UnownedOrphan => {
                                    "unowned-orphaned-ollama-holds-port"
                                }
                                _ => "foreign-process-holds-port",
                            },
                        ),
                );
                let _ = app.emit(
                    "ollama-missing",
                    "Malbit's private translation port is occupied. Translation will resume automatically when it is safe to start the managed engine.",
                );
                port_conflict_reported = true;
            }
            if !wait_for_ollama_poll(&shutting_down) {
                return;
            }
            preview_child_owned = child_arc
                .lock()
                .ok()
                .and_then(|mut owner| {
                    owner
                        .as_mut()
                        .map(|child| !matches!(child.try_wait(), Ok(Some(_))))
                })
                .unwrap_or(false);
        }
        // `bin` is only reassigned by the retry loop below when discovery
        // finds it (never left None past that point), so the loop's exit path
        // into the rest of this function always has a real binary in hand.
        let bin = match find_ollama_bin() {
            Some(bin) => bin,
            None => {
                binary_missing.store(true, Ordering::SeqCst);
                eprintln!("[tauri] app-owned Ollama runtime is missing");
                loop {
                    let _ = app.emit(
                        "ollama-missing",
                        "Malbit's bundled translation runtime is missing. Reinstall this signed build.",
                    );
                    // 30s between reminders, responsive to shutdown.
                    for _ in 0..60 {
                        if shutting_down.load(Ordering::SeqCst) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                    }
                    // Also retry discovery: the user may have installed Ollama
                    // (e.g. `brew install ollama`) without running `ollama
                    // serve` themselves. Development builds may discover that
                    // executable, but Malbit still launches, contains and owns
                    // the child on its private random endpoint. A separately
                    // running server is never adopted.
                    if let Some(found) = find_ollama_bin() {
                        println!("[tauri] ollama binary appeared at {found:?}; launching an app-owned child");
                        binary_missing.store(false, Ordering::SeqCst);
                        break found;
                    }
                }
            }
        };

        if preview_child_owned {
            println!("[tauri] supervising early app-owned Ollama from {bin:?}");
        } else {
            println!("[tauri] ollama not running; starting our own from {bin:?}");
        }
        let mut spawns_left = OLLAMA_MAX_SPAWNS;
        let mut next_spawn_path = RuntimeSpawnPath::InitialOllama;
        // When the most recent spawn happened, so a child that stayed up past
        // OLLAMA_SPAWN_REPLENISH_AFTER re-arms the full burst budget on exit
        // (long-healthy children must not inherit strikes from launch-time
        // flakiness hours earlier).
        let mut last_spawn: Option<Instant> = None;
        let mut first_poll = true;
        loop {
            // Pace every retry, including refusal paths that use continue.
            // All custody guards from the previous iteration have dropped.
            if !first_poll && !wait_for_ollama_poll(&shutting_down) {
                return;
            }
            first_poll = false;
            if shutting_down.load(Ordering::SeqCst) {
                return;
            }

            if consume_ollama_restart_signal(&restart_signal) {
                log_ollama_lifecycle(
                    "restart marker consumed (the sidecar asked for a restart; \
                     its stderr line [ollama-restart] gives the reason)",
                    last_spawn.map(|at| at.elapsed()),
                );
                #[cfg(target_os = "macos")]
                let _broker_gate = match broker.as_ref().map(|b| b.retirement_gate()).transpose() {
                    Ok(gate) => gate,
                    Err(error) => {
                        eprintln!("[tauri] Ollama broker recycle refused: {error}");
                        continue;
                    }
                };
                // The request does not contain a PID and the endpoint is not
                // consulted: only the exact child handle this app spawned can
                // be terminated. Descendants are included by shutdown_child's
                // process-group/job-object containment.
                let mut guard = match child_arc.lock() {
                    Ok(guard) => guard,
                    Err(error) => {
                        eprintln!(
                            "[tauri] Ollama restart request could not lock owned child: {error}"
                        );
                        continue;
                    }
                };
                if guard.is_some() {
                    log_ollama_lifecycle(
                        "recycling app-owned Ollama on the sidecar's request",
                        last_spawn.map(|at| at.elapsed()),
                    );
                    if let Err(error) =
                        crate::sidecar_retirement::retire_slot(&mut *guard, shutdown_child)
                    {
                        eprintln!("[tauri] Ollama recycle refused; custody retained: {error}");
                        continue;
                    }
                    let _ = app.emit("ollama-restarting", ());
                    spawns_left = ollama_spawn_budget_after_retirement(
                        spawns_left,
                        last_spawn.map(|at| at.elapsed()),
                    );
                    next_spawn_path = RuntimeSpawnPath::OllamaRecycle;
                }
            }

            let child_alive = {
                #[cfg(target_os = "macos")]
                let _broker_gate = match broker.as_ref().map(|b| b.owner_gate()).transpose() {
                    Ok(gate) => gate,
                    Err(error) => {
                        eprintln!("[tauri] Ollama broker observation refused: {error}");
                        continue;
                    }
                };
                // Mirror spawn_supervisor's recovery policy: a poisoned lock
                // (only possible if some other code panicked while holding it)
                // is not treated as fatal here. Returning on Err would silently
                // and PERMANENTLY stop all Ollama supervision for the rest of
                // the app's lifetime — translation would just stop working with
                // no error surfaced anywhere. Log it and keep polling instead;
                // if the poisoning is transient-looking there is nothing better
                // to do than retry, and if it recurs the log at least says why.
                let mut guard = match child_arc.lock() {
                    Ok(g) => g,
                    Err(e) => {
                        eprintln!("[tauri] ollama child lock poisoned: {e}; retrying");
                        continue;
                    }
                };
                match guard.as_mut() {
                    Some(child) => match owned_child_complete(child) {
                        Ok(true) => {
                            #[cfg(target_os = "macos")]
                            if let Some(broker) = broker.as_ref() {
                                if let Err(error) = broker.cancel_generation() {
                                    eprintln!("[tauri] Ollama broker generation retained: {error}");
                                    continue;
                                }
                            }
                            let status = platform::try_wait_owned_tree(child)
                                .ok()
                                .flatten()
                                .map(|status| status.to_string())
                                .unwrap_or_else(|| "status unavailable".to_string());
                            log_ollama_lifecycle(
                                &format!(
                                    "managed ollama exited on its own ({status}); original and \
                                     process group closed; respawning"
                                ),
                                last_spawn.map(|at| at.elapsed()),
                            );
                            spawns_left = ollama_spawn_budget_after_retirement(
                                spawns_left,
                                last_spawn.map(|at| at.elapsed()),
                            );
                            *guard = None;
                            next_spawn_path = RuntimeSpawnPath::OllamaRecovery;
                            false
                        }
                        Ok(false) => true,
                        // Unknown wait/group closure retains the original slot.
                        Err(error) => {
                            eprintln!("[tauri] managed Ollama custody retained: {error}");
                            true
                        }
                    },
                    None => false,
                }
            };

            if !child_alive {
                if ollama_reachable(port) {
                    // The endpoint is private. If a process exists without our
                    // child handle, fail closed rather than adopting it — but
                    // KEEP SUPERVISING: transient squatters (e.g. a stray
                    // outbound socket that briefly claimed this port) clear on
                    // their own, and returning here would silently end all
                    // Ollama supervision for the rest of the app's lifetime.
                    if !port_conflict_reported {
                        let verdict = inspect_ollama_listener(port);
                        eprintln!("[tauri] private Ollama endpoint occupied ({verdict:?}); watching without adoption");
                        record_capture_incident(
                            CaptureIncident::new("ollama_port_conflict", "refused_attachment")
                                .source("ollama")
                                .error(
                                    -1,
                                    match verdict {
                                        OllamaListenerVerdict::LiveOllama => {
                                            "live-ollama-holds-port"
                                        }
                                        OllamaListenerVerdict::UnownedOrphan => {
                                            "unowned-orphaned-ollama-holds-port"
                                        }
                                        _ => "foreign-process-holds-port",
                                    },
                                ),
                        );
                        port_conflict_reported = true;
                    }
                    continue;
                }
                if spawns_left == 0 {
                    eprintln!(
                        "[tauri] ollama keeps exiting; backing off {OLLAMA_GIVEUP_BACKOFF:?} \
                         after {OLLAMA_MAX_SPAWNS} rapid attempts (see logs/ollama-runtime.log)"
                    );
                    let _ = app.emit(
                        "ollama-missing",
                        "Malbit's translation runtime keeps stopping. Malbit will keep retrying automatically; translations resume as soon as it stays up.",
                    );
                    // Back off, then re-arm a fresh burst instead of giving up
                    // for the rest of the app run (2026-08-24 incident).
                    let mut waited = Duration::ZERO;
                    while waited < OLLAMA_GIVEUP_BACKOFF {
                        if shutting_down.load(Ordering::SeqCst) {
                            return;
                        }
                        std::thread::sleep(Duration::from_millis(500));
                        waited += Duration::from_millis(500);
                    }
                    spawns_left = OLLAMA_MAX_SPAWNS;
                    continue;
                }
                // Exit cleanup uses this same lock. Reserve it across spawn
                // and publication so cleanup cannot observe an empty slot in
                // the lifetime of a newly created original Child.
                let spawned = {
                    #[cfg(target_os = "macos")]
                    let _broker_gate = match broker.as_ref().map(|b| b.owner_gate()).transpose() {
                        Ok(gate) => gate,
                        Err(error) => {
                            eprintln!("[tauri] Ollama broker spawn refused: {error}");
                            continue;
                        }
                    };
                    let mut owner = match child_arc.lock() {
                        Ok(owner) => owner,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    if shutting_down.load(Ordering::SeqCst) {
                        return;
                    }
                    if owner.is_some() {
                        continue;
                    }
                    spawns_left -= 1;
                    if let Some(spawned) = spawn_ollama(
                        &bin,
                        port,
                        profile_id.as_deref(),
                        &asr_artifact,
                        &translation_artifact,
                        next_spawn_path,
                    ) {
                        match spawned {
                            OllamaSpawn::Started(child) => {
                                *owner = Some(child);
                                #[cfg(target_os = "macos")]
                                if let Some(broker) = broker.as_ref() {
                                    if let Err(error) = broker.resume_generation() {
                                        eprintln!(
                                            "[tauri] Ollama broker generation refused: {error}"
                                        );
                                        return;
                                    }
                                }
                                true
                            }
                            OllamaSpawn::Retained(child) => {
                                *owner = Some(child);
                                false
                            }
                        }
                    } else {
                        false
                    }
                };
                if spawned {
                    last_spawn = Some(Instant::now());
                    // Wait for the API to come up (model server startup takes a moment).
                    let deadline = Instant::now() + OLLAMA_BOOT_TIMEOUT;
                    let mut up = false;
                    while Instant::now() < deadline {
                        if shutting_down.load(Ordering::SeqCst) {
                            return;
                        }
                        let ready = crate::platform::ipc::ollama_boot_endpoint_ready(
                            &child_arc,
                            &bin,
                            port,
                            &shutting_down,
                            ollama_reachable,
                        );
                        if ready {
                            up = true;
                            break;
                        }
                        std::thread::sleep(OLLAMA_BOOT_POLL);
                    }
                    if up {
                        port_conflict_reported = false;
                        println!("[tauri] ollama is up");
                        let _ = app.emit("ollama-ready", ());
                    } else {
                        eprintln!("[tauri] ollama not reachable after {OLLAMA_BOOT_TIMEOUT:?}; still watching");
                        record_capture_incident(
                            CaptureIncident::new("ollama_boot", "timeout")
                                .source("ollama")
                                .error(-1, "ollama-private-endpoint-not-ready"),
                        );
                    }
                }
                next_spawn_path = RuntimeSpawnPath::OllamaRecovery;
            }
        }
    });
}

pub(crate) fn models_ready_for_runtime(
    profile_id: Option<&str>,
    asr_artifact: &str,
    translation_artifact: &str,
) -> bool {
    if production_models_ready_for(asr_artifact, translation_artifact) {
        return true;
    }
    if runtime_profile() != RuntimeProfile::Strict {
        return false;
    }
    let Some(profile_id) = profile_id else {
        return false;
    };
    let Ok(bootstrap) = load_verified_bootstrap_authority() else {
        return false;
    };
    if bootstrap.profile_id != profile_id
        || bootstrap.asr_artifact_id != asr_artifact
        || bootstrap.translation_artifact_id != translation_artifact
    {
        return false;
    }
    let Ok(active) = load_verified_runtime_authority(profile_id) else {
        return false;
    };
    active
        .artifact("asr-model")
        .is_some_and(|row| row.id == asr_artifact)
        && active
            .artifact("translation-model")
            .is_some_and(|row| row.id == translation_artifact)
}

pub(crate) fn do_restart_sidecar(
    child_arc: &Arc<Mutex<Option<Child>>>,
    token: &str,
    port: u16,
) -> Result<(), String> {
    // Hold the lock across the ENTIRE shutdown, not just the `.take()`: the
    // supervisor thread polls this same mutex every SUPERVISE_POLL and treats
    // "slot empty + port free" as "respawn now". shutdown_child's SIGTERM can
    // close the sidecar's listening socket well before the process fully exits
    // (the sidecar has no SIGTERM handler, so the OS tears the socket down
    // immediately), so if we released the lock before shutdown_child returned,
    // the supervisor could observe that exact window and spawn a SECOND sidecar
    // while the first is still mid-shutdown — two processes briefly racing for
    // port 8765. Keeping the guard alive blocks the supervisor's lock() until
    // the old child is confirmed dead and the slot is put back to None.
    let mut guard = child_arc.lock().map_err(|_| "sidecar lock".to_string())?;
    match guard.as_mut() {
        Some(_) => {
            // Stop it; the supervisor respawns with the SAME token, so the
            // frontend's existing credentials keep working.
            crate::sidecar_retirement::retire_slot(&mut *guard, |child| {
                shutdown_sidecar_child(child, token, port)
            })
        }
        None => {
            if crate::paths::port_in_use(port) {
                Err("the running sidecar was started outside the app (or a restart is already in progress); restart it from where it was launched".into())
            } else {
                Ok(()) // nothing running; the supervisor will spawn one shortly
            }
        }
    }
}

#[derive(serde::Serialize, Clone)]
struct CaptureEvent {
    kind: &'static str,
    session_id: Option<String>,
    code: i32,
    reason: String,
}

/// Emitted for every unexpected helper exit, before any replacement helper
/// can produce audio. This covers macOS protocol-v2 helpers as well as Windows
/// protocol-v3 helpers, so a device/default-device change can never create an
/// invisible gap at the app-coordinator boundary.
#[derive(serde::Serialize, Clone, Debug, PartialEq, Eq)]
struct CaptureDiscontinuityEvent {
    kind: &'static str,
    session_id: Option<String>,
    previous_stream_epoch: u64,
    next_stream_epoch: Option<u64>,
    code: i32,
    reason: String,
}

fn capture_identity_matches(supervision: &CaptureSupervision, expected: &Option<String>) -> bool {
    supervision
        .last_session_id
        .lock()
        .ok()
        .and_then(|value| value.clone())
        == *expected
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CaptureRestartReservation {
    Stale,
    // Item 98/31 (WP-C7): a permission denial is neither a crash (the
    // 3-restart budget) nor environmental churn (9|10's rolling hourly cap)
    // -- it will never resolve by retrying, so it gets its own terminal
    // classification that spends nothing before giving up. See
    // `is_permission_denial_capture_exit`.
    PermissionDenied {
        previous_stream_epoch: u64,
    },
    StreamEpochExhausted,
    Reserved {
        attempt: u32,
        previous_stream_epoch: u64,
        stream_epoch: u64,
    },
}

/// Reserve every piece of mutable restart state for one exact session.
///
/// The caller must hold the corresponding capture child-slot lock. Start and
/// abort take that lock before changing `last_session_id`, restart budget, or
/// stream epoch, so this turns the three formerly separate mutations into one
/// admission boundary. In particular, an exit from A cannot increment B's
/// epoch or clear B's `should_run` after Stop A + Start B wins the race.
#[cfg(test)]
fn reserve_capture_restart(
    supervision: &CaptureSupervision,
    expected: &Option<String>,
) -> CaptureRestartReservation {
    // -1 is the "no real exit code" sentinel used by callers outside the
    // exit-handling path; it never matches any permission-denial code, so the
    // reason is irrelevant here.
    reserve_capture_restart_for_exit(supervision, expected, -1, "", Instant::now())
}

/// Codes 9 (device/default-device churn) and 10 (AVAudioEngine reconfiguration,
/// and the pre-sleep seal) are ordinary environmental churn: they use the
/// separate rolling hourly bound above instead of the three crash attempts.
///
/// Everything else — including the system-audio stall watchdog's 11
/// (`capture-callback-stalled`) and 12 (`capture-output-stalled`) — consumes
/// crash budget. Stated plainly because it is harsher than a single supervised
/// restart (M-08 caveat, 2026-08-14): a PERSISTENT stall, where each fresh
/// helper wedges again after its five-second budget, spends all three attempts
/// in roughly twenty seconds and then permanently kills that capture channel
/// for the meeting — `should_run` is cleared and `capture-failed` is emitted.
/// `CAPTURE_RESTART_REPLENISH_AFTER` (ten consecutive healthy minutes) never
/// fires in that state, so the budget never comes back.
///
/// That is the intended trade, not an oversight: moving 11/12 into the
/// environmental class would let a permanently wedged ScreenCaptureKit stream
/// respawn twelve times an hour while still capturing nothing. Failing loudly
/// after three attempts is the honest signal. The open question is only whether
/// display sleep / screen lock actually produces that shape, which needs the
/// physical campaign (M-11) — see the comment on `startCaptureWatchdog` in
/// audiocap/system_audio_capture.swift.
fn is_environmental_capture_exit(code: i32) -> bool {
    matches!(code, 9 | 10)
}

/// Item 98/31 (WP-C7): exit code 4 means two unrelated things depending on
/// which capture helper emitted it. On the system-audio helper
/// (`audiocap/system_audio_capture.swift:158`), `fail(4, "capture-start-failed")`
/// means denied Screen Recording TCC permission -- retrying can never fix
/// this. On the mic helper (`audiocap/mic_capture.swift:422`), the SAME code 4
/// means `"converter-build-failed"`, an unrelated (and plausibly transient)
/// AVAudioConverter construction failure that legitimately belongs in the
/// ordinary crash-budget path. Before this function existed, both were
/// indistinguishable to `is_environmental_capture_exit` (neither is 9 or 10),
/// so a permission denial burned the whole 3-restart crash budget in ~3.5s
/// before the user found out what was actually wrong.
///
/// Two complementary signals feed this:
/// - Dedicated, unambiguous preflight codes emitted BEFORE a helper attempts
///   anything that could also fail with a legacy code: 13
///   (`mic-permission-preflight-denied`, `audiocap/mic_capture.swift`, checks
///   the public `AVCaptureDevice.authorizationStatus` API -- live today) and
///   14 (`system-audio-permission-preflight-denied`, reserved for WP-C6's
///   Core Audio process-tap migration -- macOS has no silent preflight for
///   Screen Recording on the current ScreenCaptureKit path, so no helper
///   emits 14 yet; it is defined here so the classification is already
///   correct the day WP-C6 ships).
/// - A defense-in-depth reason-string match on the pre-existing, still
///   genuinely ambiguous code 4: matched ONLY when paired with
///   `"capture-start-failed"` (the system helper's exact, unique reason
///   string), which is what actually fires on the SCK path today and covers
///   races a preflight cannot (e.g. permission revoked mid-session). The
///   mic helper's `"converter-build-failed"` reason for the same code 4 is
///   deliberately excluded, so the two helpers stay genuinely disambiguated.
fn is_permission_denial_capture_exit(code: i32, reason: &str) -> bool {
    matches!(code, 13 | 14) || (code == 4 && reason == "capture-start-failed")
}

fn take_capture_error(supervision: &CaptureSupervision, process_exit_code: i32) -> (i32, String) {
    supervision
        .last_err
        .lock()
        .ok()
        .and_then(|mut error| error.take())
        .unwrap_or((
            process_exit_code,
            "process-exited-without-malbit-err".to_string(),
        ))
}

pub(crate) fn take_capture_start_error(supervision: &CaptureSupervision) -> (i32, String) {
    supervision
        .last_err
        .lock()
        .ok()
        .and_then(|mut error| error.take())
        .unwrap_or((-1, "capture-helper-start-failed".to_string()))
}

pub(crate) fn incident_capture_reason(code: i32, helper_reason: &str) -> &str {
    // Windows wraps an anyhow chain after MALBIT_ERR 40. That free-form text
    // may contain endpoint names or OS details, so the durable schema keeps a
    // useful canonical category while the fixed UI mapping supplies action.
    if code == 40 {
        "windows-capture-runtime-failed"
    } else {
        helper_reason
    }
}

#[cfg(test)]
fn reserve_capture_restart_for_exit(
    supervision: &CaptureSupervision,
    expected: &Option<String>,
    exit_code: i32,
    reason: &str,
    now: Instant,
) -> CaptureRestartReservation {
    reserve_capture_retry(supervision, expected, exit_code, reason, now, false)
}

fn reserve_capture_retry(
    supervision: &CaptureSupervision,
    expected: &Option<String>,
    exit_code: i32,
    reason: &str,
    now: Instant,
    resume_after_sleep: bool,
) -> CaptureRestartReservation {
    let identity = match supervision.last_session_id.lock() {
        Ok(identity) => identity,
        Err(_) => return CaptureRestartReservation::Stale,
    };
    if *identity != *expected {
        return CaptureRestartReservation::Stale;
    }
    if !supervision.should_run.load(Ordering::SeqCst) {
        return CaptureRestartReservation::Stale;
    }

    let mut stream_epoch = match supervision.stream_epoch.lock() {
        Ok(stream_epoch) => stream_epoch,
        Err(_) => return CaptureRestartReservation::Stale,
    };
    let Some(next_stream_epoch) = stream_epoch.checked_add(1) else {
        supervision.should_run.store(false, Ordering::SeqCst);
        return CaptureRestartReservation::StreamEpochExhausted;
    };

    // A permission denial is not a crash and not "environmental" either (it
    // will not resolve itself by waiting, unlike 9/10) -- checked before the
    // crash-budget/environmental-budget split below so it never spends
    // either budget: fail fast and let the caller surface a specific,
    // actionable UI state instead of the generic exhausted-budget one.
    if is_permission_denial_capture_exit(exit_code, reason) {
        supervision.should_run.store(false, Ordering::SeqCst);
        return CaptureRestartReservation::PermissionDenied {
            previous_stream_epoch: *stream_epoch,
        };
    }

    let attempt = if resume_after_sleep {
        0
    } else if is_environmental_capture_exit(exit_code) {
        let mut times = match supervision.environmental_restart_times.lock() {
            Ok(times) => times,
            Err(_) => return CaptureRestartReservation::Stale,
        };
        while times.front().is_some_and(|recorded| {
            now.checked_duration_since(*recorded)
                .is_some_and(|age| age >= CAPTURE_ENVIRONMENTAL_RESTART_WINDOW)
        }) {
            times.pop_front();
        }
        times.push_back(now);
        u32::try_from(times.len().saturating_sub(1)).unwrap_or(u32::MAX)
    } else {
        let mut crashes = match supervision.consecutive_crashes.lock() {
            Ok(crashes) => crashes,
            Err(_) => return CaptureRestartReservation::Stale,
        };
        let attempt = *crashes;
        *crashes = crashes.saturating_add(1);
        attempt
    };
    let previous_stream_epoch = *stream_epoch;
    *stream_epoch = next_stream_epoch;
    CaptureRestartReservation::Reserved {
        attempt,
        previous_stream_epoch,
        stream_epoch: next_stream_epoch,
    }
}

/// U8 (meeting-upgrade-plan): watches both capture-binary children and
/// respawns one that exits while it was still supposed to be running (a
/// crash — as opposed to stop_mic_capture/stop_system_audio deliberately
/// clearing `should_run` first). It never gives up on a crash: the delay
/// backs off to a ceiling and the restarts continue while the user wants to
/// record ("capture-failed" is reserved for permission denial). Every unexpected
/// exit (whether or not it gets respawned) also emits "capture-exited" so a
/// transient blip can show a brief note.
pub(crate) fn spawn_capture_supervisor(options: CaptureSupervisorOptions) {
    let CaptureSupervisorOptions {
        app,
        token,
        port,
        mic_child,
        mic_sup,
        system_child,
        system_sup,
        shutting_down,
    } = options;

    std::thread::spawn(move || {
        let worker = std::thread::current();
        let _ = mic_sup.worker.set(worker.clone());
        let _ = system_sup.worker.set(worker);
        loop {
            if shutting_down.load(Ordering::SeqCst) {
                return;
            }
            check_one_capture(
                &app,
                "mic",
                &token,
                port,
                &mic_child,
                &mic_sup,
                &shutting_down,
            );
            check_one_capture(
                &app,
                "system",
                &token,
                port,
                &system_child,
                &system_sup,
                &shutting_down,
            );
            std::thread::park_timeout(CAPTURE_SUPERVISE_POLL);
        }
    });
}

fn capture_paused_for_power(
    slot: &Arc<Mutex<Option<Child>>>,
    supervision: &CaptureSupervision,
    now: Instant,
) -> bool {
    let Ok(phase) = supervision.power.lock().map(|phase| *phase) else {
        return true;
    };
    if phase == CapturePowerPhase::Awake {
        return false;
    }
    let Ok(_operation) = supervision.stop_operation.try_lock() else {
        return true; // User Stop owns custody.
    };
    let retain_intent = supervision.should_run.load(Ordering::SeqCst)
        && !supervision.stop_requested.load(Ordering::SeqCst)
        && !supervision.exit_pending.load(Ordering::SeqCst);
    let mut resume_cleanly = retain_intent;
    if retain_intent {
        // Use the ordinary helper's owned stop control and clean EOS. This
        // advances durability normally while keeping the active session ID.
        // The callback never waits on capture I/O or holds a child lock.
        match poll_owned_capture_stop(slot, supervision, None, Instant::now(), true) {
            Ok(StopProgress::Complete | StopProgress::CancelledBeforeStart) => {}
            Err(_)
                if phase.ready_to_resume(now)
                    && release_terminal_sleep_attempt(slot, supervision) =>
            {
                // A device watchdog may have exited before it could send a
                // clean EOS. Keep the exited child for ordinary crash/spool
                // recovery and report its real status.
                resume_cleanly = false;
            }
            _ => return true,
        }
    }
    if !phase.ready_to_resume(now) {
        return true;
    }
    let Ok(mut current) = supervision.power.lock() else {
        return true;
    };
    if *current != phase {
        return true;
    }
    if resume_cleanly
        && supervision
            .last_session_id
            .lock()
            .is_ok_and(|session| session.is_some())
    {
        if let Ok(mut error) = supervision.last_err.lock() {
            *error = None;
        }
        supervision.resume_after_power.store(true, Ordering::SeqCst);
        supervision.respawn_pending.store(true, Ordering::SeqCst);
    }
    *current = CapturePowerPhase::Awake;
    false
}

fn release_terminal_sleep_attempt(
    slot: &Arc<Mutex<Option<Child>>>,
    supervision: &CaptureSupervision,
) -> bool {
    let Ok(mut slot) = slot.try_lock() else {
        return false;
    };
    let Ok(mut attempt) = supervision.stop_attempt.try_lock() else {
        return false;
    };
    let (Some(child), Some(owned)) = (slot.as_mut(), attempt.as_mut()) else {
        return false;
    };
    if owned.identity.child_id != child.id()
        || !matches!(child.try_wait(), Ok(Some(_)))
        || owned
            .writer
            .as_mut()
            .is_some_and(|writer| writer.poll().is_none())
    {
        return false;
    }
    *attempt = None;
    true
}

/// Add bounded, deterministic jitter to capture restarts. Both helpers can be
/// killed by the same sidecar/process-pressure event; sleeping for identical
/// fixed intervals makes them repeatedly contend for the same startup
/// resources. Session/kind/attempt hashing spreads those retries without a
/// random dependency or weakening the <10 s recovery budget. The delay stays
/// in [base, base+20%] and is stable enough for incident reproduction.
fn capture_restart_delay(attempt: u32, kind: &str, session_id: Option<&str>) -> Duration {
    let base = (CAPTURE_RESTART_BACKOFF_START * 2u32.pow(attempt.min(6)))
        .min(CAPTURE_RESTART_BACKOFF_CEILING);
    let jitter_cap_ms = (base.as_millis() * CAPTURE_RESTART_JITTER_PERCENT / 100) as u64;
    if jitter_cap_ms == 0 {
        return base;
    }
    // FNV-1a is used only as a stable spread function, never for security.
    let mut hash = 0xcbf29ce484222325u64;
    for byte in kind
        .as_bytes()
        .iter()
        .chain(session_id.unwrap_or("").as_bytes())
        .chain(attempt.to_le_bytes().iter())
    {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100000001b3);
    }
    base + Duration::from_millis(hash % (jitter_cap_ms + 1))
}

fn capture_exit_restart_delay(
    attempt: u32,
    kind: &str,
    session_id: Option<&str>,
    process_exit_code: i32,
    reason: &str,
) -> Duration {
    // The actual child status matters: a buffered route-change message can
    // precede a failed EOS. Keep normal backoff unless the clean route exit
    // and its reason agree, and continue backing off on repeated changes.
    if attempt == 0
        && kind == "mic"
        && platform::audio::mic_rebind_already_debounced(process_exit_code, reason)
    {
        return Duration::ZERO;
    }
    capture_restart_delay(attempt, kind, session_id)
}

fn check_one_capture(
    app: &AppHandle,
    kind: &'static str,
    token: &str,
    port: u16,
    child_arc: &Arc<Mutex<Option<Child>>>,
    sup: &CaptureSupervision,
    shutting_down: &Arc<AtomicBool>,
) {
    if capture_paused_for_power(child_arc, sup, Instant::now()) {
        return;
    }
    if !sup.should_run.load(Ordering::SeqCst) {
        return; // never started, or a deliberate stop already cleared intent
    }

    // Capture identity under the SAME child-slot lock that observes/removes
    // the exited process. Start/abort use child -> identity lock order too, so
    // Start B cannot install itself between "A exited" and this snapshot.
    let exited = {
        let guard = match child_arc.lock() {
            Ok(g) => g,
            Err(_) => return,
        };
        match with_current_slot(
            guard,
            || sup.should_run.load(Ordering::SeqCst) && capture_start_not_stopping(sup).is_ok(),
            |guard| match guard.as_mut() {
                Some(child) => match child.try_wait() {
                    Ok(Some(status)) => {
                        let identity = sup
                            .last_session_id
                            .lock()
                            .ok()
                            .and_then(|value| value.clone());
                        *guard = None;
                        Some((identity, status.code().unwrap_or(-1), false))
                    }
                    _ => None,
                },
                // `None` is normally the brief start_* race described below. A
                // failed crash-respawn explicitly sets respawn_pending, however,
                // and must re-enter the ordinary budgeted recovery path instead
                // of idling forever with no capture process.
                None if sup.respawn_pending.swap(false, Ordering::SeqCst) => {
                    let identity = sup
                        .last_session_id
                        .lock()
                        .ok()
                        .and_then(|value| value.clone());
                    Some((
                        identity,
                        -1,
                        sup.resume_after_power.swap(false, Ordering::SeqCst),
                    ))
                }
                None => None,
            },
        ) {
            Some(exited) => exited,
            None => return,
        }
    };
    let Some((exited_session_id, process_exit_code, resume_after_sleep)) = exited else {
        // C6 fixup: still running — check whether it's been healthy long
        // enough to top the restart budget back up. Cheap: this only touches
        // two mutexes, on the existing 500ms poll tick, and only actually
        // writes when a replenish is due.
        if let Ok(mut since_guard) = sup.healthy_since.lock() {
            if let Some(since) = *since_guard {
                if since.elapsed() >= CAPTURE_RESTART_REPLENISH_AFTER {
                    if let Ok(mut crashes) = sup.consecutive_crashes.lock() {
                        if *crashes > 0 {
                            *crashes = 0;
                            eprintln!("[tauri] {kind} capture healthy for {CAPTURE_RESTART_REPLENISH_AFTER:?}; crash backoff reset");
                        }
                    }
                    // Reset the clock regardless, so a long-running healthy
                    // capture keeps refreshing every interval rather than
                    // replenishing once and then never checking again.
                    *since_guard = Some(Instant::now());
                }
            }
        }
        return;
    };

    // Consume rather than clone: otherwise an exit that emits no MALBIT_ERR
    // inherits the previous helper's code and could be misclassified as free
    // environmental churn forever.
    let (code, reason) = if resume_after_sleep {
        (-1, "system-wake".to_string())
    } else {
        take_capture_error(sup, process_exit_code)
    };
    let incident_reason = incident_capture_reason(code, &reason);
    // `exited_session_id` was captured while the exited child still owned its
    // slot. Never re-read identity when labelling this event.
    if !resume_after_sleep {
        eprintln!("[tauri] {kind} capture exited unexpectedly (code={code} reason={reason})");
        let _ = app.emit(
            "capture-exited",
            CaptureEvent {
                kind,
                session_id: exited_session_id.clone(),
                code,
                reason: reason.clone(),
            },
        );
    }

    let restart_budget_before = sup.consecutive_crashes.lock().map(|value| *value).unwrap_or(0);
    let reservation = {
        // Re-enter the same child -> identity admission boundary before
        // touching restart budget, stream epoch, or should_run. Start B may
        // have completed after capture-exited was queued; in that case A has
        // nothing left to mutate and returns without disabling or respawning
        // B. Keep the child lock across the whole reservation so identity and
        // epoch cannot change between their separate mutex acquisitions.
        let _child_guard = match child_arc.lock() {
            Ok(guard) => guard,
            Err(_) => return,
        };
        reserve_capture_retry(
            sup,
            &exited_session_id,
            code,
            &reason,
            Instant::now(),
            resume_after_sleep,
        )
    };
    let restart_budget_after = sup.consecutive_crashes.lock().map(|value| *value).unwrap_or(0);
    let (attempt, previous_stream_epoch, stream_epoch) = match reservation {
        CaptureRestartReservation::Stale => {
            record_capture_incident(
                CaptureIncident::new("helper_exit", "stale")
                    .source(kind)
                    .session(exited_session_id.as_deref())
                    .error(code, incident_reason)
                    .restart_budget(restart_budget_before, restart_budget_after),
            );
            return;
        }
        CaptureRestartReservation::PermissionDenied {
            previous_stream_epoch,
        } => {
            // Item 98/31 (WP-C7): the whole point of this branch is what it
            // does NOT do -- restart_budget_after equals restart_budget_before
            // here, proving no crash-budget attempt was spent on a denial
            // that retrying could never fix.
            record_capture_incident(
                CaptureIncident::new("helper_exit", "permission_denied")
                    .source(kind)
                    .session(exited_session_id.as_deref())
                    .epochs(previous_stream_epoch, None)
                    .error(code, incident_reason)
                    .restart_budget(restart_budget_before, restart_budget_after),
            );
            let _ = app.emit(
                "capture-discontinuity",
                CaptureDiscontinuityEvent {
                    kind,
                    session_id: exited_session_id.clone(),
                    previous_stream_epoch,
                    next_stream_epoch: None,
                    code,
                    reason: reason.clone(),
                },
            );
            eprintln!(
                "[tauri] {kind} capture denied permission (code={code} reason={reason}); not spending the restart budget, giving up immediately"
            );
            let _ = app.emit(
                "capture-failed",
                CaptureEvent {
                    kind,
                    session_id: exited_session_id.clone(),
                    code,
                    reason,
                },
            );
            return;
        }
        CaptureRestartReservation::StreamEpochExhausted => {
            record_capture_incident(
                CaptureIncident::new("helper_exit", "stream_epoch_exhausted")
                    .source(kind)
                    .session(exited_session_id.as_deref())
                    .epochs(u64::MAX, None)
                    .error(code, incident_reason)
                    .restart_budget(restart_budget_before, restart_budget_after),
            );
            let _ = app.emit(
                "capture-discontinuity",
                CaptureDiscontinuityEvent {
                    kind,
                    session_id: exited_session_id.clone(),
                    previous_stream_epoch: u64::MAX,
                    next_stream_epoch: None,
                    code,
                    reason: "capture stream epoch exhausted".to_string(),
                },
            );
            let _ = app.emit(
                "capture-failed",
                CaptureEvent {
                    kind,
                    session_id: exited_session_id.clone(),
                    code,
                    reason: "capture stream epoch exhausted".to_string(),
                },
            );
            return;
        }
        CaptureRestartReservation::Reserved {
            attempt,
            previous_stream_epoch,
            stream_epoch,
        } => {
            record_capture_incident(
                CaptureIncident::new("helper_exit", "restart_scheduled")
                    .source(kind)
                    .session(exited_session_id.as_deref())
                    .epochs(previous_stream_epoch, Some(stream_epoch))
                    .error(code, incident_reason)
                    .restart_budget(restart_budget_before, restart_budget_after),
            );
            (attempt, previous_stream_epoch, stream_epoch)
        }
    };
    let _ = app.emit(
        "capture-discontinuity",
        CaptureDiscontinuityEvent {
            kind,
            session_id: exited_session_id.clone(),
            previous_stream_epoch,
            next_stream_epoch: Some(stream_epoch),
            code,
            reason: reason.clone(),
        },
    );
    if !resume_after_sleep {
        let backoff = capture_exit_restart_delay(
            attempt,
            kind,
            exited_session_id.as_deref(),
            process_exit_code,
            &reason,
        );
        if !backoff.is_zero() {
            std::thread::park_timeout(backoff);
        }
    }
    if shutting_down.load(Ordering::SeqCst) || !sup.should_run.load(Ordering::SeqCst) {
        return; // stop() ran while we were backing off
    }

    // A deliberate Stop A + Start B can complete during the sleep above.
    // Never let A's stale restart path spawn into (or overwrite) B. The event
    // already emitted remains correctly labelled A, and the frontend will
    // ignore it once B owns the UI.
    if !capture_identity_matches(sup, &exited_session_id) {
        eprintln!("[tauri] {kind} capture restart abandoned because session identity changed");
        return;
    }

    // Keep custody across spawn/readiness. Stop uses try_lock, so it returns
    // bounded busy rather than waiting for readiness; its intent fence leaves
    // the just-created child in this slot for a later Stop retry.
    let mut restart_slot = match child_arc.lock() {
        Ok(slot) => slot,
        Err(_) => return,
    };
    if !sup.should_run.load(Ordering::SeqCst)
        || capture_start_not_stopping(sup).is_err()
        || !capture_identity_matches(sup, &exited_session_id)
    {
        return;
    }
    if !restart_slot
        .as_mut()
        .is_none_or(|child| replacement_slot_available(child.try_wait()))
    {
        return;
    }
    let respawned = if kind == "mic" {
        let device = sup.last_device.lock().ok().and_then(|g| g.clone());
        spawn_mic_capture(
            token,
            port,
            device.as_deref(),
            exited_session_id.as_deref(),
            stream_epoch,
            Arc::clone(&sup.last_err),
        )
    } else {
        spawn_audiocap(
            token,
            port,
            exited_session_id.as_deref(),
            stream_epoch,
            Arc::clone(&sup.last_err),
        )
    };
    match respawned {
        Some(c) => {
            *restart_slot = Some(c);
            if !sup.should_run.load(Ordering::SeqCst) || capture_start_not_stopping(sup).is_err() {
                return;
            }
            drop(restart_slot);
            // C6 fixup: restart the healthy-time clock so a respawned process
            // has to prove itself healthy for a fresh CAPTURE_RESTART_REPLENISH_AFTER
            // window before its budget tops back up.
            if let Ok(mut since_guard) = sup.healthy_since.lock() {
                *since_guard = Some(Instant::now());
            }
            sup.respawn_pending.store(false, Ordering::SeqCst);
            eprintln!("[tauri] {kind} capture respawned");
            record_capture_incident(
                CaptureIncident::new("helper_recovery", "recovered")
                    .source(kind)
                    .session(exited_session_id.as_deref())
                    .epochs(stream_epoch, None)
                    .error(code, incident_reason)
                    .restart_budget(restart_budget_after, restart_budget_after),
            );
            let _ = app.emit(
                "capture-recovered",
                CaptureEvent {
                    kind,
                    session_id: exited_session_id.clone(),
                    code,
                    reason: "capture helper restarted".to_string(),
                },
            );
        }
        None => {
            // The child slot is empty. Arm the next poll to spend the next
            // reserved retry (or emit capture-failed when the budget is gone).
            // This is deliberately set only after a crash-respawn failure,
            // never for the initial start_* child-install window.
            sup.respawn_pending.store(true, Ordering::SeqCst);
            eprintln!("[tauri] {kind} capture respawn failed to even spawn");
            record_capture_incident(
                CaptureIncident::new("helper_recovery", "respawn_failed")
                    .source(kind)
                    .session(exited_session_id.as_deref())
                    .epochs(stream_epoch, None)
                    .error(code, incident_reason)
                    .restart_budget(restart_budget_after, restart_budget_after),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn direct_sidecar_imports_do_not_write_bundle_bytecode() {
        let root = std::env::temp_dir().join(format!("malbit-bytecode-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let main = root.join("main.py");
        std::fs::write(root.join("fixture_module.py"), "VALUE = 42\n").unwrap();
        std::fs::write(&main, "import fixture_module, sys\nassert fixture_module.VALUE == 42\nassert sys.argv[1:] == ['--use-prod-data']\n").unwrap();
        let python = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("sidecar/.venv312/bin/python");
        let python = if python.is_file() {
            python
        } else {
            "python3".into()
        };
        let output = super::direct_sidecar_command(&python, &main, true)
            .env_remove("PYTHONDONTWRITEBYTECODE")
            .env_remove("PYTHONPYCACHEPREFIX")
            .output()
            .unwrap();
        let wrote_bytecode = root.join("__pycache__").exists();
        std::fs::remove_dir_all(&root).unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(
            !wrote_bytecode,
            "sidecar imports wrote bytecode into bundled resources"
        );
        assert_eq!(
            super::direct_sidecar_command(&python, &main, false)
                .get_args()
                .collect::<Vec<_>>(),
            ["-B", main.to_str().unwrap()]
        );
    }

    #[test]
    fn supervisor_power_waits_for_1500_ms_after_a_long_sleep() {
        use super::{CapturePowerPhase, PowerEvent};
        let start = std::time::Instant::now();
        let slept = CapturePowerPhase::Awake.update(PowerEvent::WillSleep, start);
        let wake = start + std::time::Duration::from_secs(300);
        assert!(!slept.ready_to_resume(wake));
        let settling = slept.update(PowerEvent::DidWake, wake);
        assert!(!settling.ready_to_resume(wake + std::time::Duration::from_millis(1499)));
        assert!(settling.ready_to_resume(wake + std::time::Duration::from_millis(1500)));
        assert_eq!(
            settling.update(PowerEvent::WillSleep, wake),
            CapturePowerPhase::Sleeping
        );
    }

    #[cfg(unix)]
    #[test]
    fn supervisor_power_quiesces_owned_helper_and_resumes_original_session() {
        use super::*;
        let sup = CaptureSupervision::new();
        let session = Some("synthetic-power-session".to_string());
        *sup.last_session_id.lock().unwrap() = session.clone();
        sup.should_run.store(true, Ordering::SeqCst);
        let child = Command::new("/bin/sh")
            .args(["-c", "read -r action && test \"$action\" = stop"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let child_slot = Arc::new(Mutex::new(Some(child)));
        let start = Instant::now();
        *sup.power.lock().unwrap() = CapturePowerPhase::Sleeping;
        assert!(capture_start_not_stopping(&sup).is_err());
        while child_slot.lock().unwrap().is_some() && start.elapsed() < STOP_BUDGET {
            assert!(capture_paused_for_power(&child_slot, &sup, start));
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(child_slot.lock().unwrap().is_none());
        assert_eq!(*sup.last_session_id.lock().unwrap(), session);
        assert!(sup.should_run.load(Ordering::SeqCst));
        assert!(!sup.respawn_pending.load(Ordering::SeqCst));

        let wake = start + Duration::from_secs(300);
        *sup.power.lock().unwrap() = CapturePowerPhase::Sleeping.update(PowerEvent::DidWake, wake);
        assert!(capture_paused_for_power(&child_slot, &sup, wake));
        assert!(!capture_paused_for_power(
            &child_slot,
            &sup,
            wake + CAPTURE_WAKE_SETTLE
        ));
        assert!(sup.resume_after_power.load(Ordering::SeqCst));
        assert!(sup.respawn_pending.load(Ordering::SeqCst));
        assert!(capture_start_not_stopping(&sup).is_ok());
        assert!(matches!(
            reserve_capture_retry(&sup, &session, -1, "system-wake", wake, true),
            CaptureRestartReservation::Reserved {
                stream_epoch: 1,
                ..
            }
        ));
        assert_eq!(*sup.consecutive_crashes.lock().unwrap(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn supervisor_power_preserves_unclean_exit_for_normal_recovery() {
        use super::*;
        let sup = CaptureSupervision::new();
        *sup.last_session_id.lock().unwrap() = Some("synthetic-unclean".to_string());
        sup.should_run.store(true, Ordering::SeqCst);
        let child = Command::new("/bin/sh")
            .args(["-c", "read -r action; exit 9"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let slot = Arc::new(Mutex::new(Some(child)));
        let wake = Instant::now();
        *sup.power.lock().unwrap() = CapturePowerPhase::SettlingUntil(wake);
        while capture_paused_for_power(&slot, &sup, wake) && wake.elapsed() < STOP_BUDGET {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(*sup.power.lock().unwrap(), CapturePowerPhase::Awake);
        assert!(sup.stop_attempt.lock().unwrap().is_none());
        assert!(!sup.respawn_pending.load(Ordering::SeqCst));
        assert_eq!(
            slot.lock()
                .unwrap()
                .as_mut()
                .unwrap()
                .try_wait()
                .unwrap()
                .unwrap()
                .code(),
            Some(9)
        );
    }

    #[test]
    fn ollama_supervisor_pins_memory_and_locality_environment() {
        let mut command = std::process::Command::new("unused");
        super::ollama_supervisor_environment(&mut command, 63271);
        let env: std::collections::HashMap<_, _> = command
            .get_envs()
            .map(|(key, value)| (key.to_str().unwrap(), value.unwrap().to_str().unwrap()))
            .collect();
        assert_eq!(env["OLLAMA_HOST"], "127.0.0.1:63271");
        for (key, value) in [
            ("OLLAMA_NUM_PARALLEL", "2"),
            ("OLLAMA_FLASH_ATTENTION", "1"),
            ("OLLAMA_KV_CACHE_TYPE", "q8_0"),
            ("OLLAMA_CONTEXT_LENGTH", "4096"),
            ("OLLAMA_KEEP_ALIVE", "10m"),
            ("OLLAMA_MAX_LOADED_MODELS", "1"),
            ("OLLAMA_NO_CLOUD", "1"),
        ] {
            assert_eq!(env[key], value);
        }
        // The prompt-cache limit is set on Windows only.
        assert_eq!(
            env.get("LLAMA_ARG_CACHE_RAM").copied(),
            cfg!(windows).then_some("256")
        );
    }
    use super::{
        active_capture_session, capture_restart_delay, drain_ollama_log_pipe,
        is_malbit_sidecar_command, is_ollama_serve_command, listener_verdict,
        ollama_listener_verdict, process_exit_evidence, spawn_ollama_log_writer,
        AdmittedModelDirectory, AdmittedOllamaExecutable, BoundedRuntimeLog, CaptureSupervision,
        ListenerVerdict, OllamaListenerVerdict,
    };
    use sha2::Digest as _;
    use std::path::Path;
    use std::sync::atomic::Ordering;

    #[test]
    fn whisper_restart_requires_confirmed_exit_and_preserves_wait_error() {
        use super::whisper_restart_after_wait;
        assert!(!whisper_restart_after_wait(Ok(None)).unwrap());
        let error = whisper_restart_after_wait(Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "synthetic wait refusal",
        )))
        .unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::PermissionDenied);
        #[cfg(unix)]
        let exited = {
            use std::os::unix::process::ExitStatusExt as _;
            std::process::ExitStatus::from_raw(0)
        };
        #[cfg(windows)]
        let exited = {
            use std::os::windows::process::ExitStatusExt as _;
            std::process::ExitStatus::from_raw(0)
        };
        assert!(whisper_restart_after_wait(Ok(Some(exited))).unwrap());
    }

    #[test]
    fn whisper_exit_keeps_original_until_terminal_wait() {
        use super::register_whisper_child;
        use crate::platform::ipc::{retire_whisper_slot, WhisperRetirement};
        use std::sync::{atomic::AtomicBool, Mutex};
        let slot = Mutex::new(Some(Box::new(41)));
        let identity = slot.lock().unwrap().as_deref().unwrap() as *const i32;
        let ready = AtomicBool::new(true);
        let shutdown = AtomicBool::new(false);
        assert!(matches!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| Err(std::io::ErrorKind::Other.into()),
                |_| panic!("unknown wait must not signal")
            ),
            WhisperRetirement::Pending(_)
        ));
        assert!(!ready.load(Ordering::SeqCst) && shutdown.load(Ordering::SeqCst));
        assert_eq!(
            slot.lock().unwrap().as_deref().unwrap() as *const i32,
            identity
        );
        assert!(matches!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| Ok(false),
                |_| Err(std::io::ErrorKind::PermissionDenied.into())
            ),
            WhisperRetirement::Pending(_)
        ));
        assert!(matches!(
            retire_whisper_slot(&slot, &ready, &shutdown, |_| Ok(false), |_| Ok(())),
            WhisperRetirement::Pending(_)
        ));
        assert_eq!(
            slot.lock().unwrap().as_deref().unwrap() as *const i32,
            identity
        );
        assert_eq!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| Ok(true),
                |_| panic!("terminal child must not be signaled")
            ),
            WhisperRetirement::Retired
        );
        assert!(slot.lock().unwrap().is_none());
        assert_eq!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| panic!("absent original must not be observed"),
                |_| panic!("absent original must not be signaled")
            ),
            WhisperRetirement::Retired
        );
        assert!(register_whisper_child(&slot, &ready, &shutdown, || Ok(Box::new(42))).is_err());
    }

    #[test]
    fn whisper_exit_busy_and_poisoned_slots_remain_owned() {
        use crate::platform::ipc::{retire_whisper_slot, WhisperRetirement};
        use std::sync::{atomic::AtomicBool, Arc, Mutex};
        let slot = Arc::new(Mutex::new(Some(Box::new(41))));
        let ready = AtomicBool::new(true);
        let shutdown = AtomicBool::new(false);
        let held = slot.lock().unwrap();
        let identity = held.as_deref().unwrap() as *const i32;
        assert!(matches!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| panic!("busy original must not be observed"),
                |_| panic!("busy original must not be signaled")
            ),
            WhisperRetirement::Pending(_)
        ));
        assert_eq!(held.as_deref().unwrap() as *const i32, identity);
        drop(held);
        let poisoned = Arc::clone(&slot);
        assert!(std::thread::spawn(move || {
            let _held = poisoned.lock().unwrap();
            panic!("inert Whisper owner poison");
        })
        .join()
        .is_err());
        assert!(matches!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutdown,
                |_| panic!("poisoned original must not be observed"),
                |_| panic!("poisoned original must not be signaled")
            ),
            WhisperRetirement::Pending(_)
        ));
        assert_eq!(
            slot.lock().unwrap_err().into_inner().as_deref().unwrap() as *const i32,
            identity
        );
    }

    #[test]
    fn whisper_registration_refuses_poison_occupied_and_shutdown_before_spawn() {
        use super::register_whisper_child;
        use std::sync::atomic::AtomicBool;
        use std::sync::Mutex;
        let ready = AtomicBool::new(false);
        let shutdown = AtomicBool::new(false);
        let occupied = Mutex::new(Some(41));
        assert!(register_whisper_child(
            &occupied,
            &ready,
            &shutdown,
            || -> std::io::Result<i32> { panic!("occupied slot spawned") }
        )
        .is_err());
        assert_eq!(*occupied.lock().unwrap(), Some(41));
        let poisoned = Mutex::new(Some(42));
        let _ = std::panic::catch_unwind(|| {
            let _guard = poisoned.lock().unwrap();
            panic!("synthetic pre-spawn poison");
        });
        assert!(register_whisper_child(
            &poisoned,
            &ready,
            &shutdown,
            || -> std::io::Result<i32> { panic!("poisoned slot spawned") }
        )
        .is_err());
        assert_eq!(*poisoned.lock().unwrap_err().into_inner(), Some(42));
        shutdown.store(true, Ordering::SeqCst);
        let empty = Mutex::new(None);
        assert!(
            register_whisper_child(&empty, &ready, &shutdown, || -> std::io::Result<i32> {
                panic!("shutdown spawned")
            })
            .is_err()
        );
    }

    #[test]
    fn whisper_registered_owner_survives_unknown_readiness_and_unlocks_between_polls() {
        use super::{observe_whisper_start, register_whisper_child};
        use std::sync::atomic::{AtomicBool, AtomicUsize};
        use std::sync::{Arc, Mutex};
        struct Owner(Arc<AtomicUsize>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        let drops = Arc::new(AtomicUsize::new(0));
        let slot = Mutex::new(None);
        let ready = AtomicBool::new(false);
        let shutdown = AtomicBool::new(false);
        register_whisper_child(&slot, &ready, &shutdown, || {
            assert!(matches!(
                slot.try_lock(),
                Err(std::sync::TryLockError::WouldBlock)
            ));
            Ok(Owner(drops.clone()))
        })
        .unwrap();
        let identity = slot.lock().unwrap().as_ref().unwrap() as *const Owner;
        assert!(slot.try_lock().is_ok()); // No readiness-long mutex custody.
        assert!(!ready.load(Ordering::SeqCst));
        assert!(observe_whisper_start(&slot, &ready, &shutdown, |_| Err(
            "synthetic unknown wait".into()
        ))
        .is_err());
        assert_eq!(
            slot.lock().unwrap().as_ref().unwrap() as *const Owner,
            identity
        );
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        let held = slot.lock().unwrap();
        assert_eq!(
            observe_whisper_start(&slot, &ready, &shutdown, |_| panic!("busy slot observed")),
            Ok(None)
        );
        drop(held);
        assert_eq!(
            observe_whisper_start(&slot, &ready, &shutdown, |_| Ok(true)),
            Ok(Some(true))
        );
        assert!(ready.load(Ordering::SeqCst));
        // An owner-visible shutdown may remove the original between polls.
        let original = slot.lock().unwrap().take().unwrap();
        assert!(observe_whisper_start(&slot, &ready, &shutdown, |_| panic!(
            "removed owner observed"
        ))
        .is_err());
        assert!(!ready.load(Ordering::SeqCst));
        assert_eq!(drops.load(Ordering::SeqCst), 0);
        drop(original);
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn whisper_shutdown_during_readiness_cannot_publish_ready() {
        use super::{observe_whisper_start, register_whisper_child};
        use std::sync::atomic::AtomicBool;
        use std::sync::Mutex;
        let slot = Mutex::new(None);
        let ready = AtomicBool::new(false);
        let shutdown = AtomicBool::new(false);
        register_whisper_child(&slot, &ready, &shutdown, || Ok(41)).unwrap();
        assert!(observe_whisper_start(&slot, &ready, &shutdown, |_| {
            shutdown.store(true, Ordering::SeqCst);
            Ok(true)
        })
        .is_err());
        assert!(!ready.load(Ordering::SeqCst));
        assert_eq!(*slot.lock().unwrap(), Some(41));
    }

    #[test]
    fn whisper_poison_after_registration_retains_original_and_prevents_reacquisition() {
        use super::{observe_whisper_start, register_whisper_child};
        use std::sync::atomic::AtomicBool;
        use std::sync::Mutex;
        let slot = Mutex::new(None);
        let ready = AtomicBool::new(false);
        let shutdown = AtomicBool::new(false);
        register_whisper_child(&slot, &ready, &shutdown, || Ok(Box::new(41))).unwrap();
        let identity = slot.lock().unwrap().as_deref().unwrap() as *const i32;
        let _ = std::panic::catch_unwind(|| {
            let _guard = slot.lock().unwrap();
            panic!("synthetic post-registration poison");
        });
        assert!(observe_whisper_start(&slot, &ready, &shutdown, |_| panic!(
            "poisoned original observed"
        ))
        .is_err());
        assert!(register_whisper_child(
            &slot,
            &ready,
            &shutdown,
            || -> std::io::Result<Box<i32>> { panic!("poisoned original replaced") }
        )
        .is_err());
        assert!(!ready.load(Ordering::SeqCst));
        assert_eq!(
            slot.lock().unwrap_err().into_inner().as_deref().unwrap() as *const i32,
            identity
        );
    }

    #[test]
    fn whisper_unready_cancellation_retries_after_busy_slot_without_dropping_owner() {
        use super::cancel_unready_whisper_child;
        use std::cell::Cell;
        use std::sync::Mutex;
        let slot = Mutex::new(Some(Box::new(41)));
        let identity = slot.lock().unwrap().as_deref().unwrap() as *const i32;
        let requests = Cell::new(0);
        let held = slot.lock().unwrap();
        assert!(matches!(
            slot.try_lock(),
            Err(std::sync::TryLockError::WouldBlock)
        ));
        assert_eq!(requests.get(), 0); // First cleanup could not acquire custody.
        drop(held);
        {
            let mut guard = slot.lock().unwrap();
            let child = guard.as_mut().unwrap();
            // A later confirmed-live supervisor poll retries cancellation.
            assert!(cancel_unready_whisper_child(child, false, |_| {
                requests.set(requests.get() + 1);
                Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    "synthetic kill refusal",
                ))
            })
            .is_err());
            assert!(cancel_unready_whisper_child(child, false, |_| {
                requests.set(requests.get() + 1);
                Ok(())
            })
            .unwrap());
            assert!(!cancel_unready_whisper_child(child, true, |_| panic!(
                "ready original cancelled"
            ))
            .unwrap());
        }
        assert_eq!(requests.get(), 2);
        assert_eq!(
            slot.lock().unwrap().as_deref().unwrap() as *const i32,
            identity
        );
    }

    #[test]
    fn completed_lane_cannot_restart_while_full_stop_transaction_is_held() {
        let mic = CaptureSupervision::new();
        let system = CaptureSupervision::new();
        let mic_transaction = mic.stop_operation.lock().unwrap();
        let _system_transaction = system.stop_operation.lock().unwrap();
        // A's mic lane already completed, but system A is still pending.
        assert!(!mic.stop_requested.load(Ordering::SeqCst));
        assert!(mic.stop_attempt.lock().unwrap().is_none());
        let slot = std::sync::Mutex::new(None::<&str>);
        let installed = std::cell::Cell::new(false);
        let result = super::with_current_slot(
            slot.lock().unwrap(),
            || super::capture_start_not_stopping(&mic).is_ok(),
            |slot| {
                installed.set(true);
                *slot = Some("forbidden session B");
            },
        );
        assert!(result.is_none());
        assert!(!installed.get());
        assert!(slot.lock().unwrap().is_none());
        drop(mic_transaction);
        assert!(super::capture_start_not_stopping(&mic).is_ok());
    }

    #[test]
    fn accepted_close_keeps_start_closed_after_stop_transaction_releases() {
        let closing = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mic = CaptureSupervision::new().with_exit_pending(closing.clone());
        let transaction = mic.stop_operation.lock().unwrap();
        closing.store(true, Ordering::SeqCst); // before all-lane Stop
        drop(transaction); // Stop returned; window.close/exit still pending
        assert!(!mic.stop_requested.load(Ordering::SeqCst));
        assert!(mic.stop_attempt.lock().unwrap().is_none());
        assert!(super::capture_start_not_stopping(&mic).is_err());
        closing.store(false, Ordering::SeqCst); // explicit safe cancellation only
        assert!(super::capture_start_not_stopping(&mic).is_ok());
    }

    #[cfg(windows)]
    fn stand_in_helper(script: &str) -> Arc<Mutex<Option<Child>>> {
        let child = std::process::Command::new("cmd")
            .args(["/d", "/c", script])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        Arc::new(Mutex::new(Some(child)))
    }

    #[cfg(windows)]
    fn stop_one(
        slot: &Arc<Mutex<Option<Child>>>,
        sup: &CaptureSupervision,
        limit: Duration,
    ) -> Result<(), String> {
        super::stop_capture_lanes_before(
            [(true, slot, sup), (false, slot, sup), (false, slot, sup)],
            None,
            Instant::now() + limit,
        )
    }

    #[cfg(windows)]
    #[test]
    fn a_hung_helper_still_fails_every_stop() {
        let slot = stand_in_helper("ping -n 5 127.0.0.1 >nul");
        let sup = CaptureSupervision::new();
        for _ in 0..2 {
            let result = stop_one(&slot, &sup, Duration::from_millis(300));
            assert!(result.unwrap_err().contains("timed out"));
            assert!(slot.lock().unwrap().is_some());
            assert!(super::capture_start_not_stopping(&sup).is_err());
        }
        let _ = slot.lock().unwrap().as_mut().unwrap().kill();
    }

    // The window sends one Stop per lane at once; neither waits for the other.
    #[cfg(windows)]
    #[test]
    fn two_lane_stops_wait_together() {
        let lanes = [(); 2].map(|_| {
            let slot = stand_in_helper("set /p x= & ping -n 3 127.0.0.1 >nul");
            (slot, CaptureSupervision::new())
        });
        let started = Instant::now();
        std::thread::scope(|scope| {
            for (slot, sup) in &lanes {
                scope.spawn(|| assert_eq!(stop_one(slot, sup, Duration::from_secs(10)), Ok(())));
            }
        });
        // Each helper takes about 2 s, so one after the other would be about 4 s.
        assert!(
            started.elapsed() < Duration::from_millis(3500),
            "{:?}",
            started.elapsed()
        );
    }

    #[cfg(unix)]
    #[test]
    fn ollama_use_boundary_hash_caps_growing_input() {
        struct Growing {
            read: usize,
        }
        impl std::io::Read for Growing {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                let count = buffer.len().min(8);
                self.read += count;
                if self.read > 5 {
                    return Err(std::io::Error::other("test reader exceeded admitted bound"));
                }
                buffer[..count].fill(b'x');
                Ok(count)
            }
        }
        let mut growing = Growing { read: 0 };
        assert!(AdmittedOllamaExecutable::hash_exact(&mut growing, 4).is_err());
        assert_eq!(
            growing.read, 5,
            "growing input exceeded admitted bytes plus one"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn owned_ollama_startup_refuses_foreign_listener() {
        use std::process::{Child, Command, Stdio};
        use std::sync::atomic::AtomicBool;
        struct Original(Child);
        impl Drop for Original {
            fn drop(&mut self) {
                let _ = self.0.kill();
                self.0.wait().expect("consume original fixture wait");
            }
        }
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        assert_ne!(port, 11434);
        let mut command = Command::new("/bin/sleep");
        command
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        crate::platform::prepare_child(&mut command);
        super::prepare_ollama_child_fds(&mut command).unwrap();
        let mut original = Original(command.spawn().unwrap());
        assert!(
            !super::owned_ollama_startup_ready(
                &mut original.0,
                Path::new("/bin/sleep"),
                Path::new("/bin/cat"),
                port,
                &AtomicBool::new(false)
            ),
            "a foreign listener published owned-child readiness"
        );
        listener.set_nonblocking(true).unwrap();
        let (mut foreign, _) = listener
            .accept()
            .expect("probe reached the foreign listener");
        foreign.set_nonblocking(false).unwrap();
        foreign
            .set_read_timeout(Some(std::time::Duration::from_millis(100)))
            .unwrap();
        let mut byte = [0];
        assert_eq!(
            std::io::Read::read(&mut foreign, &mut byte).unwrap(),
            0,
            "application bytes escaped to the foreign listener"
        );
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "silent original-owned helper for the focused startup proof test"]
    fn owned_ollama_startup_fixture_server() {
        use std::io::{Read, Write};
        let marker = std::path::PathBuf::from(
            std::env::var_os("MALBIT_OWNED_STARTUP_FIXTURE").expect("fixture marker"),
        );
        let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let pending = marker.with_extension("pending");
        std::fs::write(&pending, listener.local_addr().unwrap().port().to_string()).unwrap();
        std::fs::rename(pending, marker).unwrap();
        let (mut channel, _) = listener.accept().unwrap();
        channel
            .set_read_timeout(Some(std::time::Duration::from_secs(2)))
            .unwrap();
        let mut request = Vec::new();
        let mut byte = [0];
        while !request.ends_with(b"\r\n\r\n") {
            assert!(request.len() < 1024);
            channel.read_exact(&mut byte).unwrap();
            request.push(byte[0]);
        }
        assert!(request.starts_with(b"GET /api/version HTTP/1.1\r\n"));
        channel.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 19\r\nConnection: close\r\n\r\n{\"version\":\"1.2.3\"}").unwrap();
        drop(channel);
        // Parent retains the original Child until its post-response proof.
        let _ = std::io::stdin().read(&mut byte);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn owned_ollama_startup_accepts_only_the_retained_original() {
        owned_ollama_startup_journey(None);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn owned_ollama_startup_discards_inherited_socket() {
        let ambient = std::net::UdpSocket::bind(("127.0.0.1", 0)).unwrap();
        owned_ollama_startup_journey(Some(&ambient));
        assert!(ambient.local_addr().is_ok(), "parent socket was disturbed");
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn owned_ollama_startup_keeps_stdio_and_exec_error_reporting() {
        use std::io::Write;
        let mut command = Command::new("/bin/sh");
        command
            .args([
                "-c",
                "read -r line; printf '%s' \"$line\"; printf '%s' \"$line\" >&2",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        super::prepare_ollama_child_fds(&mut command).unwrap();
        let mut child = command.spawn().unwrap();
        child.stdin.take().unwrap().write_all(b"stdio\n").unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(output.status.success());
        assert_eq!(output.stdout, b"stdio");
        assert_eq!(output.stderr, b"stdio");

        let absent = std::env::temp_dir().join(format!("malbit-absent-{}", uuid::Uuid::new_v4()));
        let mut command = Command::new(absent);
        super::prepare_ollama_child_fds(&mut command).unwrap();
        assert_eq!(
            command.spawn().unwrap_err().raw_os_error(),
            Some(libc::ENOENT)
        );
    }

    #[cfg(target_os = "macos")]
    fn owned_ollama_startup_journey(ambient: Option<&std::net::UdpSocket>) {
        use std::os::fd::AsRawFd;
        use std::os::unix::process::CommandExt;
        use std::process::{Child, Command, Stdio};
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};
        struct Original(Child);
        impl Drop for Original {
            fn drop(&mut self) {
                let _ = self.0.kill();
                self.0.wait().expect("original fixture wait");
            }
        }
        let root =
            std::env::temp_dir().join(format!("malbit-owned-startup-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let marker = root.join("port");
        let executable = std::env::current_exe().unwrap().canonicalize().unwrap();
        let mut command = Command::new(&executable);
        command
            .args([
                "--exact",
                "supervisor::tests::owned_ollama_startup_fixture_server",
                "--ignored",
                "--nocapture",
            ])
            .env("MALBIT_OWNED_STARTUP_FIXTURE", &marker)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        crate::platform::prepare_child(&mut command);
        if let Some(ambient) = ambient {
            let fd = ambient.as_raw_fd();
            // Reproduce a live non-CLOEXEC socket in only this fixture child.
            unsafe {
                command.pre_exec(move || {
                    if libc::fcntl(fd, libc::F_SETFD, 0) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    Ok(())
                });
            }
        }
        super::prepare_ollama_child_fds(&mut command).unwrap();
        let mut original = Original(command.spawn().unwrap());
        let deadline = Instant::now() + Duration::from_secs(2);
        while !marker.exists() {
            assert!(Instant::now() < deadline, "fixture startup deadline");
            assert!(
                original.0.try_wait().unwrap().is_none(),
                "fixture exited before readiness"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        let port = std::fs::read_to_string(&marker).unwrap().parse().unwrap();
        assert!(super::owned_ollama_startup_ready(
            &mut original.0,
            &executable,
            Path::new("/bin/cat"),
            port,
            &AtomicBool::new(false)
        ));
        assert!(!super::owned_ollama_startup_ready(
            &mut original.0,
            &executable,
            Path::new("/bin/cat"),
            port,
            &AtomicBool::new(true)
        ));
        drop(original);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn ollama_use_boundary_rejects_rename_substitution_after_authority_check() {
        let root =
            std::env::temp_dir().join(format!("malbit-ollama-admit-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("ollama");
        let original = b"authority-bound executable";
        std::fs::write(&path, original).unwrap();
        let digest = format!("{:x}", sha2::Sha256::digest(original));
        let mut admitted =
            AdmittedOllamaExecutable::open(&path, &digest, original.len() as u64).unwrap();
        let planted = root.join("planted");
        std::fs::write(&planted, original).unwrap();
        std::fs::rename(&planted, &path).unwrap();
        assert!(admitted
            .reverify_name()
            .unwrap_err()
            .contains("admitted inode"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn ollama_use_boundary_rejects_in_place_byte_mutation() {
        let root =
            std::env::temp_dir().join(format!("malbit-ollama-rewrite-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("ollama");
        let original = b"authority-bound executable";
        std::fs::write(&path, original).unwrap();
        let digest = format!("{:x}", sha2::Sha256::digest(original));
        let mut admitted =
            AdmittedOllamaExecutable::open(&path, &digest, original.len() as u64).unwrap();
        std::fs::write(&path, b"attacker-mutated-executable").unwrap();
        assert!(admitted.reverify_name().is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    fn admitted_ollama_payload_fixture() -> (PathBuf, super::AdmittedOllamaPayload) {
        use std::os::unix::fs::{symlink, PermissionsExt};
        let root = std::env::temp_dir().join(format!(
            "malbit-ollama-runner-rewrite-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(root.join("ollama/lib/ollama")).unwrap();
        std::fs::create_dir(root.join("runtime")).unwrap();
        let root = root.canonicalize().unwrap();
        let mut rows = Vec::<std::collections::BTreeMap<String, serde_json::Value>>::new();
        for relative in ["lib", "lib/ollama"] {
            let path = root.join("ollama").join(relative);
            let mode = std::fs::metadata(path).unwrap().permissions().mode() & 0o777;
            rows.push(
                serde_json::from_value(serde_json::json!({
                    "path": relative, "kind": "dir", "mode": mode, "bytes": 0,
                }))
                .unwrap(),
            );
        }
        for (relative, raw) in [
            ("ollama", b"authority daemon".as_slice()),
            ("lib/ollama/llama-server", b"original runner".as_slice()),
            ("lib/ollama/libggml.dylib", b"original dylib".as_slice()),
        ] {
            let path = root.join("ollama").join(relative);
            std::fs::write(&path, raw).unwrap();
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).unwrap();
            rows.push(
                serde_json::from_value(serde_json::json!({
                    "path": relative, "kind": "file", "mode": 0o700, "bytes": raw.len(),
                    "sha256": format!("{:x}", sha2::Sha256::digest(raw)),
                }))
                .unwrap(),
            );
        }
        let target = "libggml.dylib";
        let alias = root.join("ollama/lib/ollama/libggml.so");
        symlink(target, &alias).unwrap();
        let mode = std::fs::symlink_metadata(alias)
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        rows.push(
            serde_json::from_value(serde_json::json!({
                "path": "lib/ollama/libggml.so", "kind": "symlink", "mode": mode,
                "bytes": target.len(), "target": target,
                "sha256": format!("{:x}", sha2::Sha256::digest(target.as_bytes())),
            }))
            .unwrap(),
        );
        rows.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
        let mut tree = serde_json::to_vec(&rows).unwrap();
        tree.push(b'\n');
        let manifest = serde_json::to_vec(&serde_json::json!({
            "schema_version": 2, "components": [{"id": "ollama", "bundled": true,
                "destination": "ollama", "entrypoint": "ollama", "input_kind": "directory-v1",
                "files": rows, "tree_sha256": format!("{:x}", sha2::Sha256::digest(tree))}],
        }))
        .unwrap();
        std::fs::write(root.join("runtime/macos-runtime-inputs.json"), &manifest).unwrap();
        let held = super::AdmittedOllamaPayload::open(
            &root,
            &format!("{:x}", sha2::Sha256::digest(manifest)),
        )
        .unwrap();
        (root, held)
    }

    #[cfg(unix)]
    #[test]
    fn ollama_payload_use_boundary_accepts_unchanged_anchored_tree() {
        let (root, mut admitted) = admitted_ollama_payload_fixture();
        assert!(admitted.reverify().is_ok());
        assert!(super::AdmittedOllamaPayload::open(&root, &"0".repeat(64)).is_err());
        let manifest = root.join("runtime/macos-runtime-inputs.json");
        std::fs::write(&manifest, vec![b' '; 1024 * 1024 + 1]).unwrap();
        assert!(super::AdmittedOllamaPayload::open(&root, &"0".repeat(64))
            .err()
            .unwrap()
            .contains("oversized"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn ollama_payload_use_boundary_rejects_runner_mutation() {
        let (root, mut admitted) = admitted_ollama_payload_fixture();
        let runner = root.join("ollama/lib/ollama/llama-server");
        let modified = std::fs::metadata(&runner).unwrap().modified().unwrap();
        std::fs::write(&runner, b"modified runner").unwrap();
        std::fs::File::open(&runner)
            .unwrap()
            .set_times(std::fs::FileTimes::new().set_modified(modified))
            .unwrap();
        let refused = admitted.reverify().is_err();
        std::fs::remove_dir_all(root).unwrap();
        assert!(
            refused,
            "runner mutation survived native use-boundary admission"
        );
    }

    #[cfg(unix)]
    #[test]
    fn ollama_payload_use_boundary_rejects_namespace_and_alias_replacement() {
        use std::os::unix::fs::symlink;
        for mutation in ["extra", "alias", "hardlink", "manifest"] {
            let (root, mut admitted) = admitted_ollama_payload_fixture();
            let payload = root.join("ollama/lib/ollama");
            match mutation {
                "extra" => std::fs::write(payload.join("planted"), b"unadmitted").unwrap(),
                "alias" => {
                    std::fs::remove_file(payload.join("libggml.so")).unwrap();
                    symlink("llama-server", payload.join("libggml.so")).unwrap();
                }
                "hardlink" => {
                    std::fs::hard_link(payload.join("libggml.dylib"), root.join("extra-link"))
                        .unwrap();
                }
                _ => std::fs::write(root.join("runtime/macos-runtime-inputs.json"), b"{}").unwrap(),
            }
            let refused = admitted.reverify().is_err();
            std::fs::remove_dir_all(root).unwrap();
            assert!(refused, "{mutation} survived native payload admission");
        }
    }

    #[cfg(unix)]
    #[test]
    fn ollama_model_use_boundary_rejects_child_swap_after_authority_check() {
        let root =
            std::env::temp_dir().join(format!("malbit-ollama-model-swap-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(root.join("blobs")).unwrap();
        let model = root.join("blobs/model");
        std::fs::write(&model, b"verified model bytes").unwrap();
        let admitted = AdmittedModelDirectory::open(&root).unwrap();
        let replacement = root.join("replacement");
        std::fs::write(&replacement, b"verified model bytes").unwrap();
        std::fs::rename(&replacement, &model).unwrap();
        assert!(admitted
            .reverify()
            .unwrap_err()
            .contains("changed before spawn"));
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn ollama_model_use_boundary_rejects_same_size_overwrite_with_restored_mtime() {
        use std::io::Write as _;

        let root = std::env::temp_dir().join(format!(
            "malbit-ollama-model-in-place-{}",
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(root.join("blobs")).unwrap();
        let model = root.join("blobs/model");
        let original = b"0123456789abcdef0123456789abcdef";
        let replacement = b"fedcba9876543210fedcba9876543210";
        std::fs::write(&model, original).unwrap();
        let original_mtime = std::fs::metadata(&model).unwrap().modified().unwrap();
        let admitted = AdmittedModelDirectory::open(&root).unwrap();
        let mut file = OpenOptions::new().write(true).open(&model).unwrap();
        file.write_all(replacement).unwrap();
        file.sync_all().unwrap();
        file.set_times(std::fs::FileTimes::new().set_modified(original_mtime))
            .unwrap();
        assert_eq!(
            std::fs::metadata(&model).unwrap().len(),
            original.len() as u64
        );
        assert_eq!(
            std::fs::metadata(&model).unwrap().modified().unwrap(),
            original_mtime,
            "the attack fixture must really restore mtime"
        );
        let (mutated_snapshot, mutated_tree_sha256) =
            AdmittedModelDirectory::snapshot(&root).unwrap();
        let original_entry = admitted
            .snapshot
            .iter()
            .find(|row| row.relative == Path::new("blobs/model"))
            .unwrap();
        let mutated_entry = mutated_snapshot
            .iter()
            .find(|row| row.relative == Path::new("blobs/model"))
            .unwrap();
        assert_eq!(original_entry.bytes, mutated_entry.bytes);
        assert_eq!(original_entry.modified, mutated_entry.modified);
        assert_ne!(original_entry.sha256, mutated_entry.sha256);
        assert_ne!(admitted.tree_sha256, mutated_tree_sha256);
        assert!(admitted
            .reverify()
            .unwrap_err()
            .contains("changed before spawn"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn strict_windows_ollama_fails_closed_without_native_handle_authority() {
        assert!(!ollama_spawn_boundary_supported(
            RuntimeProfile::Strict,
            true
        ));
        assert!(ollama_spawn_boundary_supported(
            RuntimeProfile::Strict,
            false
        ));
        assert!(ollama_spawn_boundary_supported(
            crate::policy::RuntimeProfile::Development,
            true
        ));
    }

    #[test]
    fn ollama_runtime_log_is_bounded_during_a_live_pipe_drain() {
        let path = std::env::temp_dir().join(format!(
            "malbit-ollama-live-log-test-{}.log",
            uuid::Uuid::new_v4()
        ));
        let cap = 160_u64;
        let sink = BoundedRuntimeLog::open(&path, cap).unwrap();
        let (sender, writer) = spawn_ollama_log_writer(sink).unwrap();
        let payload = [vec![b'a'; 127], vec![b'b'; 1_024], vec![b'c'; 31]].concat();
        let handle = drain_ollama_log_pipe(std::io::Cursor::new(payload), sender.clone())
            .expect("log drainer thread should start");
        handle.join().unwrap();
        drop(sender);
        writer.join().unwrap();

        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() <= usize::try_from(cap).unwrap());
        assert!(bytes.ends_with(&[b'c'; 31]));
        assert!(bytes
            .windows(super::OLLAMA_LOG_TRUNCATION_MARKER.len())
            .any(|window| window == super::OLLAMA_LOG_TRUNCATION_MARKER));
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn ollama_pipe_drain_never_waits_for_a_full_disk_writer_queue() {
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let payload = vec![b'x'; 2 * 1024 * 1024];
        let handle = drain_ollama_log_pipe(std::io::Cursor::new(payload), sender)
            .expect("log drainer thread should start");
        handle.join().unwrap();

        // No receiver ran while the complete 2 MiB pipe was drained. At most
        // one 8 KiB chunk was retained; every other chunk was dropped rather
        // than blocking the child on diagnostic I/O.
        assert_eq!(receiver.try_recv().unwrap().len(), 8192);
        assert!(receiver.try_recv().is_err());
    }

    #[test]
    fn ollama_runtime_log_caps_an_oversized_existing_file_before_append() {
        let path = std::env::temp_dir().join(format!(
            "malbit-ollama-existing-log-test-{}.log",
            uuid::Uuid::new_v4()
        ));
        std::fs::write(&path, vec![b'x'; 512]).unwrap();
        let mut sink = BoundedRuntimeLog::open(&path, 96).unwrap();
        sink.append(b"latest failure\n").unwrap();
        drop(sink);

        assert_eq!(std::fs::read(&path).unwrap(), b"latest failure\n");
        assert!(std::fs::metadata(&path).unwrap().len() <= 96);
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn ollama_runtime_log_retains_the_newest_contiguous_tail_across_rotations() {
        let path = std::env::temp_dir().join(format!(
            "malbit-ollama-tail-log-test-{}.log",
            uuid::Uuid::new_v4()
        ));
        let cap = 160_u64;
        let mut sink = BoundedRuntimeLog::open(&path, cap).unwrap();
        sink.append(&[b'a'; 100]).unwrap();
        sink.append(&[b'b'; 100]).unwrap();
        sink.append(&[b'c'; 20]).unwrap();
        drop(sink);

        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.len() <= usize::try_from(cap).unwrap());
        assert!(bytes.starts_with(super::OLLAMA_LOG_TRUNCATION_MARKER));
        // Newest contiguous tail: the oldest bytes are dropped first, and
        // only part of the prior context is kept to amortize the rewrite.
        let tail = &bytes[super::OLLAMA_LOG_TRUNCATION_MARKER.len()..];
        assert!(tail.ends_with(&vec![b'c'; 20]));
        assert!(tail.iter().all(|byte| *byte != b'a'));
        assert!(tail.iter().any(|byte| *byte == b'b'));
        let _ = std::fs::remove_file(path);
    }

    // 2026-12-15: macOS flagged Malbit for 2.1 GB written in 100 idle minutes.
    // At the cap every small append read the prior tail and rewrote the whole
    // file. A rewrite must instead free room for roughly cap/2 further bytes.
    #[test]
    fn ollama_runtime_log_rewrite_amplification_is_bounded_at_the_cap() {
        let path = std::env::temp_dir().join(format!(
            "malbit-ollama-amplification-log-test-{}.log",
            uuid::Uuid::new_v4()
        ));
        let cap = 4096_u64;
        let mut sink = BoundedRuntimeLog::open(&path, cap).unwrap();
        let mut all = Vec::new();
        let mut max_len = 0;
        for index in 0..20_000_u32 {
            let line = format!("line-{index:06}\n").into_bytes();
            sink.append(&line).unwrap();
            all.extend_from_slice(&line);
            max_len = max_len.max(sink.len);
        }
        let written = sink.written;
        drop(sink);

        let bytes = std::fs::read(&path).unwrap();
        assert!(max_len <= cap);
        assert!(bytes.len() <= usize::try_from(cap).unwrap());
        assert!(bytes.starts_with(super::OLLAMA_LOG_TRUNCATION_MARKER));
        let tail = &bytes[super::OLLAMA_LOG_TRUNCATION_MARKER.len()..];
        assert!(all.ends_with(tail), "file must hold the newest contiguous tail");
        assert!(tail.len() >= 1024, "a rewrite must keep useful context");
        let logical = all.len() as u64;
        assert!(
            written <= logical * 4,
            "wrote {written} bytes for {logical} logical bytes"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn capture_restart_jitter_is_bounded_stable_and_session_scoped() {
        let first = capture_restart_delay(0, "mic", Some("session-a"));
        assert!(first >= std::time::Duration::from_millis(500));
        assert!(first <= std::time::Duration::from_millis(600));
        assert_eq!(first, capture_restart_delay(0, "mic", Some("session-a")));

        let delays = [
            capture_restart_delay(1, "mic", Some("session-a")),
            capture_restart_delay(1, "system", Some("session-a")),
            capture_restart_delay(1, "mic", Some("session-b")),
        ];
        assert!(delays.iter().all(|delay| {
            *delay >= std::time::Duration::from_millis(1000)
                && *delay <= std::time::Duration::from_millis(1200)
        }));
        assert!(delays.windows(2).any(|pair| pair[0] != pair[1]));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn first_clean_mic_route_rebind_does_not_repeat_the_native_debounce() {
        assert_eq!(
            capture_exit_restart_delay(0, "mic", Some("session-a"), 9, "device-changed"),
            std::time::Duration::ZERO
        );
        for (attempt, kind, actual_code, reason) in [
            (1, "mic", 9, "device-changed"),
            (0, "mic", 22, "device-changed"),
            (0, "mic", 9, "some-other-reason"),
            (0, "system", 9, "device-changed"),
        ] {
            assert_eq!(
                capture_exit_restart_delay(attempt, kind, Some("session-a"), actual_code, reason),
                capture_restart_delay(attempt, kind, Some("session-a"))
            );
        }
    }

    // 2026-08-23. A dev-shell sidecar outlived its shell by three days while
    // holding the WebSocket port; the supervisor refused attachment forever
    // and captures were TCC-denied under the dead shell's identity while
    // System Settings showed Malbit as allowed. The reclaim boundary below is
    // the safety contract: ONLY a same-uid, provably-orphaned (ppid 1) Malbit
    // sidecar may ever be terminated.
    #[test]
    fn the_exact_2026_08_23_orphan_is_killable() {
        // Verbatim shape of the real offender's command line.
        let cmd = "sidecar/.venv312/bin/python sidecar/main.py";
        assert!(is_malbit_sidecar_command(cmd));
        assert_eq!(
            listener_verdict(cmd, true, Some(1)),
            ListenerVerdict::KillableOrphan
        );
    }

    #[test]
    fn parentless_same_uid_ollama_serve_has_no_signal_authority() {
        let command = "/opt/homebrew/bin/ollama serve";
        assert!(is_ollama_serve_command(command));
        assert_eq!(
            ollama_listener_verdict(command, true, Some(1)),
            OllamaListenerVerdict::UnownedOrphan,
        );
        assert_eq!(
            ollama_listener_verdict(command, true, Some(4242)),
            OllamaListenerVerdict::LiveOllama,
        );
        assert_eq!(
            ollama_listener_verdict(command, false, Some(1)),
            OllamaListenerVerdict::Foreign,
        );
        assert!(!is_ollama_serve_command("vim ollama-serve-notes.txt"));
        assert!(!is_ollama_serve_command("python wrapper.py ollama serve"));
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_signal_exit_keeps_the_signal_number() {
        use std::os::unix::process::ExitStatusExt as _;
        let status = std::process::ExitStatus::from_raw(libc::SIGKILL);
        assert_eq!(
            process_exit_evidence(&status),
            (-libc::SIGKILL, "sidecar-signal-9".to_string()),
        );
    }

    #[test]
    fn active_capture_identity_is_attributed_only_when_unambiguous() {
        let mic = CaptureSupervision::new();
        let system = CaptureSupervision::new();
        let session = "123e4567-e89b-12d3-a456-426614174000".to_string();
        *mic.last_session_id.lock().unwrap() = Some(session.clone());
        *system.last_session_id.lock().unwrap() = Some(session.clone());
        mic.should_run.store(true, Ordering::SeqCst);
        system.should_run.store(true, Ordering::SeqCst);
        assert_eq!(active_capture_session(&mic, &system), Some(session));

        *system.last_session_id.lock().unwrap() =
            Some("223e4567-e89b-12d3-a456-426614174000".to_string());
        assert_eq!(active_capture_session(&mic, &system), None);
    }

    #[test]
    fn a_live_parented_dev_sidecar_is_left_alone() {
        // Someone running `python3 sidecar/main.py` in a foreground terminal:
        // parent (their shell) is alive, so the process is intentional.
        let cmd = "/usr/bin/python3 sidecar/main.py";
        assert_eq!(
            listener_verdict(cmd, true, Some(4242)),
            ListenerVerdict::LiveMalbitSidecar
        );
        // Unknown ppid must degrade to the conservative verdict, never kill.
        assert_eq!(
            listener_verdict(cmd, true, None),
            ListenerVerdict::LiveMalbitSidecar
        );
    }

    #[test]
    fn foreign_processes_are_never_touched() {
        // An arbitrary process squatting the port, even orphaned.
        assert_eq!(
            listener_verdict("/usr/bin/node some-server.js", true, Some(1)),
            ListenerVerdict::Foreign
        );
        // A different user's sidecar is not ours to kill either.
        assert_eq!(
            listener_verdict("python sidecar/main.py", false, Some(1)),
            ListenerVerdict::Foreign
        );
        // Near-miss names must not match (test binaries, malbit_lib-*, etc.).
        assert!(!is_malbit_sidecar_command(
            "target/debug/deps/malbit_lib-abc123"
        ));
        assert!(!is_malbit_sidecar_command("vim sidecar/main.py.orig"));
    }

    #[test]
    fn the_packaged_launcher_is_recognized_as_ours() {
        assert!(is_malbit_sidecar_command(
            "/Applications/Malbit.app/Contents/MacOS/malbit-sidecar-launcher"
        ));
    }

    // Live-process safety net: this test binds a real port in-process; the
    // listener is the cargo test runner (not a Malbit sidecar), so reclaim
    // must refuse and the test process must survive its own probe.
    #[cfg(target_os = "macos")]
    #[test]
    fn reclaim_refuses_to_kill_a_foreign_listener_for_real() {
        use super::{reclaim_orphaned_sidecar_listener, PortReclaim};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let port = listener.local_addr().expect("local_addr").port();
        let verdict = reclaim_orphaned_sidecar_listener(port);
        assert_eq!(verdict, PortReclaim::RefusedForeign);
        // We are alive to assert, and the socket still binds to us.
        drop(listener);
    }

    use super::*;

    #[test]
    fn capture_events_serialize_the_exact_session_identity() {
        let value = serde_json::to_value(CaptureEvent {
            kind: "mic",
            session_id: Some("session-a".to_string()),
            code: 7,
            reason: "device failed".to_string(),
        })
        .unwrap();
        assert_eq!(value["session_id"], "session-a");
        assert_eq!(value["kind"], "mic");
    }

    #[test]
    fn stale_restart_identity_does_not_match_a_new_session() {
        let supervision = CaptureSupervision::new();
        *supervision.last_session_id.lock().unwrap() = Some("session-a".into());
        let exited = Some("session-a".to_string());
        assert!(capture_identity_matches(&supervision, &exited));

        *supervision.last_session_id.lock().unwrap() = Some("session-b".into());
        assert!(!capture_identity_matches(&supervision, &exited));
    }

    #[test]
    fn process_exit_code_is_kept_when_a_helper_violates_the_malbit_err_contract() {
        let supervision = CaptureSupervision::new();
        assert_eq!(
            take_capture_error(&supervision, 2),
            (2, "process-exited-without-malbit-err".to_string()),
        );
        *supervision.last_err.lock().unwrap() = Some((11, "capture-callback-stalled".to_string()));
        assert_eq!(
            take_capture_error(&supervision, 2),
            (11, "capture-callback-stalled".to_string()),
        );
        // The parsed marker is consumed; it can never leak into the next exit.
        assert_eq!(
            take_capture_error(&supervision, 12),
            (12, "process-exited-without-malbit-err".to_string()),
        );
        assert_eq!(
            incident_capture_reason(40, "endpoint: Customer Headset"),
            "windows-capture-runtime-failed",
        );
    }

    #[test]
    fn initial_start_failure_has_a_schema_safe_fallback_and_consumes_helper_detail() {
        let supervision = CaptureSupervision::new();
        assert_eq!(
            take_capture_start_error(&supervision),
            (-1, "capture-helper-start-failed".to_string()),
        );
        *supervision.last_err.lock().unwrap() = Some((4, "capture-start-failed".to_string()));
        assert_eq!(
            take_capture_start_error(&supervision),
            (4, "capture-start-failed".to_string()),
        );
        assert_eq!(
            take_capture_start_error(&supervision),
            (-1, "capture-helper-start-failed".to_string()),
        );
    }

    #[test]
    fn stale_restart_reservation_cannot_mutate_the_new_sessions_state() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        *supervision.last_session_id.lock().unwrap() = Some("session-b".into());
        *supervision.consecutive_crashes.lock().unwrap() = 2;
        *supervision.stream_epoch.lock().unwrap() = 7;

        assert_eq!(
            reserve_capture_restart(&supervision, &Some("session-a".into())),
            CaptureRestartReservation::Stale,
        );
        assert_eq!(*supervision.consecutive_crashes.lock().unwrap(), 2);
        assert_eq!(*supervision.stream_epoch.lock().unwrap(), 7);
        assert!(supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn deliberately_stopped_session_cannot_consume_a_restart_reservation() {
        let supervision = CaptureSupervision::new();
        *supervision.last_session_id.lock().unwrap() = Some("session-a".into());
        *supervision.consecutive_crashes.lock().unwrap() = 2;
        *supervision.stream_epoch.lock().unwrap() = 7;

        assert_eq!(
            reserve_capture_restart(&supervision, &Some("session-a".into())),
            CaptureRestartReservation::Stale,
        );
        assert_eq!(*supervision.consecutive_crashes.lock().unwrap(), 2);
        assert_eq!(*supervision.stream_epoch.lock().unwrap(), 7);
    }

    #[test]
    fn current_restart_reserves_budget_and_epoch_as_one_decision() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        *supervision.last_session_id.lock().unwrap() = Some("session-a".into());
        *supervision.consecutive_crashes.lock().unwrap() = 0;
        *supervision.stream_epoch.lock().unwrap() = 4;

        assert_eq!(
            reserve_capture_restart(&supervision, &Some("session-a".into())),
            CaptureRestartReservation::Reserved {
                attempt: 0,
                previous_stream_epoch: 4,
                stream_epoch: 5,
            },
        );
        assert_eq!(*supervision.consecutive_crashes.lock().unwrap(), 1);
        assert_eq!(*supervision.stream_epoch.lock().unwrap(), 5);
        assert!(supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn environmental_capture_exits_never_give_up_or_touch_the_crash_streak() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        *supervision.consecutive_crashes.lock().unwrap() = 2;
        let began = Instant::now();

        // Far past the old twelve-per-hour cap, every exit is still restarted.
        for index in 0..100u32 {
            let reservation = reserve_capture_restart_for_exit(
                &supervision,
                &session,
                if index % 2 == 0 { 9 } else { 10 },
                "",
                began + Duration::from_secs(u64::from(index)),
            );
            assert!(matches!(
                reservation,
                CaptureRestartReservation::Reserved { attempt, .. } if attempt == index
            ));
        }
        assert_eq!(*supervision.consecutive_crashes.lock().unwrap(), 2);
        assert!(supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn crash_restarts_continue_past_the_old_limit_with_capped_backoff() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();

        // The old limit was three restarts; keep going far beyond it.
        for expected in 0..50u32 {
            assert!(matches!(
                reserve_capture_restart_for_exit(&supervision, &session, 1, "crash", Instant::now()),
                CaptureRestartReservation::Reserved { attempt, .. } if attempt == expected
            ));
            assert!(supervision.should_run.load(Ordering::SeqCst));
        }

        let delays: Vec<Duration> = (0..50)
            .map(|attempt| capture_restart_delay(attempt, "mic", Some("session-a")))
            .collect();
        assert!(delays.windows(2).take(6).all(|pair| pair[1] > pair[0]));
        for delay in &delays[7..] {
            assert!(*delay >= Duration::from_secs(30));
            assert!(*delay <= Duration::from_secs(36));
        }
    }

    #[test]
    fn environmental_restart_window_expires_but_true_crashes_still_cost_budget() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        let began = Instant::now();

        assert!(matches!(
            reserve_capture_restart_for_exit(&supervision, &session, 10, "", began),
            CaptureRestartReservation::Reserved { .. }
        ));
        assert!(matches!(
            reserve_capture_restart_for_exit(
                &supervision,
                &session,
                9,
                "",
                began + CAPTURE_ENVIRONMENTAL_RESTART_WINDOW,
            ),
            CaptureRestartReservation::Reserved { .. }
        ));
        assert_eq!(
            supervision
                .environmental_restart_times
                .lock()
                .unwrap()
                .len(),
            1,
        );
        assert_eq!(
            *supervision.consecutive_crashes.lock().unwrap(),
            0
        );

        assert!(matches!(
            reserve_capture_restart_for_exit(
                &supervision,
                &session,
                19,
                "",
                began + CAPTURE_ENVIRONMENTAL_RESTART_WINDOW + Duration::from_secs(1),
            ),
            CaptureRestartReservation::Reserved { .. }
        ));
        assert_eq!(
            *supervision.consecutive_crashes.lock().unwrap(),
            1,
        );
    }

    // Item 98/31 (WP-C7): exit-code-4 permission-denial disambiguation.

    #[test]
    fn is_permission_denial_capture_exit_matches_dedicated_codes_and_the_system_helper_reason() {
        assert!(is_permission_denial_capture_exit(
            13,
            "mic-permission-preflight-denied"
        ));
        assert!(is_permission_denial_capture_exit(
            14,
            "system-audio-permission-preflight-denied"
        ));
        // The defense-in-depth path: code 4 means permission denial ONLY when
        // paired with the system helper's exact reason string.
        assert!(is_permission_denial_capture_exit(4, "capture-start-failed"));
        // The mic helper's own, unrelated meaning of the SAME code 4 must
        // never be misclassified as a permission denial.
        assert!(!is_permission_denial_capture_exit(
            4,
            "converter-build-failed"
        ));
        // Item 8/98 red-team fix (20 Aug 2026): system_audio_capture.swift's
        // catch block now disambiguates via CGPreflightScreenCaptureAccess()
        // and emits this distinct reason for a transient SCK/WindowServer
        // failure it confirmed is NOT a permission denial (a display
        // connecting/disconnecting mid-startup, a WindowServer/replayd
        // hiccup). It must fall through to the normal crash-restart budget,
        // not the zero-retry permanent-drop path -- that was the whole bug.
        assert!(!is_permission_denial_capture_exit(
            4,
            "capture-start-failed-transient"
        ));
        assert!(!is_permission_denial_capture_exit(9, "device-changed"));
        assert!(!is_permission_denial_capture_exit(-1, ""));
    }

    #[test]
    fn transient_system_helper_failure_uses_crash_budget_not_permanent_drop() {
        // Item 8/98 red-team fix (20 Aug 2026), end-to-end regression pin:
        // before this fix, EVERY failure in system_audio_capture.swift's
        // catch block -- including a transient, unrelated ScreenCaptureKit
        // failure -- was reported as fail(4, "capture-start-failed") and
        // therefore misclassified as a permanent permission denial,
        // permanently dropping the system-audio channel for the rest of the
        // meeting on what could have self-healed within the ordinary
        // 3-attempt crash-restart budget. The Swift-side fix now reports a
        // confirmed-transient failure under a distinct reason string
        // ("capture-start-failed-transient"); this test pins that the Rust
        // side actually reserves a normal crash-budget restart for it,
        // mirroring permission_denial_on_mic_helper_still_uses_crash_budget's
        // shape for the system helper's own new case.
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        *supervision.consecutive_crashes.lock().unwrap() = 0;
        *supervision.stream_epoch.lock().unwrap() = 2;

        let reservation = reserve_capture_restart_for_exit(
            &supervision,
            &session,
            4,
            "capture-start-failed-transient",
            Instant::now(),
        );
        assert_eq!(
            reservation,
            CaptureRestartReservation::Reserved {
                attempt: 0,
                previous_stream_epoch: 2,
                stream_epoch: 3,
            },
        );
        assert_eq!(
            *supervision.consecutive_crashes.lock().unwrap(),
            1
        );
        assert!(supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn permission_denial_on_system_helper_does_not_consume_restart_budget() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        *supervision.consecutive_crashes.lock().unwrap() = 0;
        *supervision.stream_epoch.lock().unwrap() = 2;

        let reservation = reserve_capture_restart_for_exit(
            &supervision,
            &session,
            4,
            "capture-start-failed",
            Instant::now(),
        );
        assert_eq!(
            reservation,
            CaptureRestartReservation::PermissionDenied {
                previous_stream_epoch: 2,
            },
        );
        // The whole point: not one attempt of the 3-restart crash budget was
        // spent on a denial that retrying can never fix, and no new stream
        // epoch was opened for a restart that will not happen.
        assert_eq!(
            *supervision.consecutive_crashes.lock().unwrap(),
            0
        );
        assert_eq!(*supervision.stream_epoch.lock().unwrap(), 2);
        assert!(!supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn permission_denial_on_mic_helper_still_uses_crash_budget() {
        // Regression pin: the mic helper's code 4 ("converter-build-failed")
        // must NOT be swept into the permission-denied bucket by the system
        // helper's fix -- the two helpers are genuinely disambiguated by
        // reason string, not both silently reclassified.
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        *supervision.consecutive_crashes.lock().unwrap() = 0;
        *supervision.stream_epoch.lock().unwrap() = 2;

        let reservation = reserve_capture_restart_for_exit(
            &supervision,
            &session,
            4,
            "converter-build-failed",
            Instant::now(),
        );
        assert_eq!(
            reservation,
            CaptureRestartReservation::Reserved {
                attempt: 0,
                previous_stream_epoch: 2,
                stream_epoch: 3,
            },
        );
        assert_eq!(
            *supervision.consecutive_crashes.lock().unwrap(),
            1
        );
        assert!(supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn preflight_codes_13_14_classified_as_permission_denial() {
        for (code, reason) in [
            (13, "mic-permission-preflight-denied"),
            (14, "system-audio-permission-preflight-denied"),
        ] {
            let supervision = CaptureSupervision::new();
            supervision.should_run.store(true, Ordering::SeqCst);
            let session = Some("session-a".to_string());
            *supervision.last_session_id.lock().unwrap() = session.clone();
            *supervision.consecutive_crashes.lock().unwrap() = 0;

            let reservation = reserve_capture_restart_for_exit(
                &supervision,
                &session,
                code,
                reason,
                Instant::now(),
            );
            assert_eq!(
                reservation,
                CaptureRestartReservation::PermissionDenied {
                    previous_stream_epoch: 0,
                },
                "code {code} ({reason}) should be classified as a permission denial",
            );
            assert_eq!(
                *supervision.consecutive_crashes.lock().unwrap(),
                0
            );
            assert!(!supervision.should_run.load(Ordering::SeqCst));
        }
    }

    #[cfg(not(target_os = "windows"))]
    #[test]
    fn typed_microphone_settings_control_echo_cancellation_without_volume_writes() {
        for enabled in [false, true] {
            let config =
                crate::config::from_value(&serde_json::json!({"aec_enabled": enabled})).unwrap();
            let mut command = Command::new("unused-capture-fixture");
            super::configure_microphone_settings(&mut command, &config);
            let arguments: Vec<_> = command
                .get_args()
                .map(|arg| arg.to_string_lossy().into_owned())
                .collect();
            let expected = if enabled { vec!["--vpio"] } else { vec![] };
            assert_eq!(arguments, expected);
        }
    }

    #[test]
    fn helper_restart_reserves_a_strictly_new_epoch() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        assert!(matches!(
            reserve_capture_restart(&supervision, &session),
            CaptureRestartReservation::Reserved {
                previous_stream_epoch: 0,
                stream_epoch: 1,
                ..
            }
        ));
        assert!(matches!(
            reserve_capture_restart(&supervision, &session),
            CaptureRestartReservation::Reserved {
                previous_stream_epoch: 1,
                stream_epoch: 2,
                ..
            }
        ));
        assert_eq!(*supervision.stream_epoch.lock().unwrap(), 2);
    }

    #[test]
    fn helper_restart_epoch_exhaustion_fails_closed() {
        let supervision = CaptureSupervision::new();
        supervision.should_run.store(true, Ordering::SeqCst);
        let session = Some("session-a".to_string());
        *supervision.last_session_id.lock().unwrap() = session.clone();
        *supervision.stream_epoch.lock().unwrap() = u64::MAX;
        assert_eq!(
            reserve_capture_restart(&supervision, &session),
            CaptureRestartReservation::StreamEpochExhausted,
        );
        assert_eq!(*supervision.stream_epoch.lock().unwrap(), u64::MAX);
        assert!(!supervision.should_run.load(Ordering::SeqCst));
    }

    #[test]
    fn capture_discontinuity_event_names_session_and_epoch_boundary() {
        let event = CaptureDiscontinuityEvent {
            kind: "mic",
            session_id: Some("123e4567-e89b-12d3-a456-426614174000".to_string()),
            previous_stream_epoch: 3,
            next_stream_epoch: Some(4),
            code: 9,
            reason: "device-changed".to_string(),
        };
        let value = serde_json::to_value(event).unwrap();
        assert_eq!(value["kind"], "mic");
        assert_eq!(value["session_id"], "123e4567-e89b-12d3-a456-426614174000");
        assert_eq!(value["previous_stream_epoch"], 3);
        assert_eq!(value["next_stream_epoch"], 4);
        assert_eq!(value["reason"], "device-changed");
    }

    #[test]
    fn ollama_lifecycle_line_names_the_event_and_child_age() {
        let line = ollama_lifecycle_line(
            "restart marker consumed",
            Some(Duration::from_millis(812_400)),
        );
        assert_eq!(
            line,
            "----- [tauri] ollama lifecycle: restart marker consumed; child had run 812.4 s -----\n"
        );
        assert!(ollama_lifecycle_line("exited", None).ends_with("lifecycle: exited -----\n"));
    }

    #[test]
    fn ollama_restart_signal_is_launch_scoped_and_consumed_once() {
        let token = uuid::Uuid::new_v4().to_string();
        let root = std::env::temp_dir().join(format!("malbit-restart-test-{token}"));
        let path = ollama_restart_signal_path_in(&root, &token)
            .expect("generated token must produce a signal path");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, []).unwrap();
        assert!(consume_ollama_restart_signal(&path));
        assert!(!consume_ollama_restart_signal(&path));
        std::fs::remove_dir_all(root).unwrap();
    }

    // 2026-12-15 live recording: four sidecar-requested recycles in ~5 min.
    // The recycle path never re-armed the spawn budget, so the fourth one hit
    // `spawns_left == 0` and sat out OLLAMA_GIVEUP_BACKOFF (60 s) with
    // translation dead. A child that stayed up past the replenish window earns
    // a fresh budget however it leaves its slot.
    #[test]
    fn recycled_ollama_that_lived_long_rearms_the_spawn_budget() {
        let mut left = OLLAMA_MAX_SPAWNS - 1; // initial spawn consumed one
        // Seconds each retired child had lived, from the incident log.
        for lived in [40_u64, 29, 171, 97] {
            left = ollama_spawn_budget_after_retirement(
                left,
                Some(Duration::from_secs(lived)),
            );
            assert!(left > 0, "recycle after {lived}s must not exhaust the budget");
            left -= 1; // the respawn
        }
        // A rapid recycle storm still runs the budget down (no hot loop).
        let mut rapid = OLLAMA_MAX_SPAWNS;
        for _ in 0..OLLAMA_MAX_SPAWNS {
            rapid = ollama_spawn_budget_after_retirement(
                rapid,
                Some(Duration::from_secs(5)),
            );
            rapid -= 1;
        }
        assert_eq!(rapid, 0);
    }

    #[test]
    fn ollama_spawn_budget_replenish_boundary() {
        let long = Some(OLLAMA_SPAWN_REPLENISH_AFTER);
        let short = Some(OLLAMA_SPAWN_REPLENISH_AFTER - Duration::from_millis(1));
        assert_eq!(ollama_spawn_budget_after_retirement(0, long), OLLAMA_MAX_SPAWNS);
        assert_eq!(ollama_spawn_budget_after_retirement(1, short), 1);
        assert_eq!(ollama_spawn_budget_after_retirement(1, None), 1);
    }

    #[test]
    fn ollama_restart_signal_rejects_unsafe_or_empty_tokens() {
        assert!(ollama_restart_signal_path("").is_none());
        assert!(ollama_restart_signal_path("../../system-ollama").is_none());
        assert!(ollama_restart_signal_path("not_a_uuid").is_none());
    }

    #[cfg(unix)]
    #[test]
    fn capture_helper_readiness_requires_exact_identity_and_capability() {
        const SESSION_ID: &str = "123e4567-e89b-12d3-a456-426614174000";
        fn fixture(marker: &str) -> Child {
            Command::new("/bin/sh")
                .arg("-c")
                .arg("printf '%s\\n' \"$READY_MARKER\"")
                .env("READY_MARKER", marker)
                .stdout(Stdio::piped())
                .spawn()
                .unwrap()
        }

        let marker =
            capture_helper_ready_marker("mic", SESSION_ID, 7, "capture_v3_durable_spool_v1")
                .unwrap();
        let mut ready = fixture(&marker);
        assert!(await_capture_helper_ready(
            &mut ready,
            "fixture",
            "mic",
            SESSION_ID,
            7,
            "capture_v3_durable_spool_v1",
        )
        .is_ok());
        ready.wait().unwrap();

        let wrong_session = "223e4567-e89b-12d3-a456-426614174000";
        for incompatible in [
            capture_helper_ready_marker("system", SESSION_ID, 7, "capture_v3_durable_spool_v1")
                .unwrap(),
            capture_helper_ready_marker("mic", wrong_session, 7, "capture_v3_durable_spool_v1")
                .unwrap(),
            capture_helper_ready_marker("mic", SESSION_ID, 8, "capture_v3_durable_spool_v1")
                .unwrap(),
            // The pre-spool helper's complete legacy marker: no epoch and no
            // durable-spool capability. It must never satisfy a modern shell.
            format!("MALBIT_READY mic {SESSION_ID}"),
            capture_helper_ready_marker("mic", SESSION_ID, 7, "capture_v3_network_v1").unwrap(),
        ] {
            let began = Instant::now();
            let mut child = fixture(&incompatible);
            assert!(await_capture_helper_ready(
                &mut child,
                "fixture",
                "mic",
                SESSION_ID,
                7,
                "capture_v3_durable_spool_v1",
            )
            .is_err());
            assert!(
                began.elapsed() < Duration::from_secs(1),
                "an incompatible helper should fail immediately"
            );
            child.wait().unwrap();
        }

        let mut ready = Command::new("/bin/sh")
            .arg("-c")
            .arg("printf 'unrelated output\\n'")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        assert!(await_capture_helper_ready(
            &mut ready,
            "fixture",
            "mic",
            SESSION_ID,
            7,
            "capture_v3_durable_spool_v1",
        )
        .is_err());
        ready.wait().unwrap();

        let began = Instant::now();
        let mut exited_before_ready = Command::new("/bin/sh")
            .arg("-c")
            .arg("exit 16")
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        assert!(await_capture_helper_ready(
            &mut exited_before_ready,
            "fixture",
            "mic",
            SESSION_ID,
            7,
            "capture_v3_durable_spool_v1",
        )
        .is_err());
        assert!(
            began.elapsed() < Duration::from_secs(1),
            "an exited helper should fail at EOF, not consume the full readiness timeout"
        );
        exited_before_ready.wait().unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn exit_lifecycle_shared_deadline_retires_real_capture_and_runtime_owners() {
        fn spawn(script: &str) -> Child {
            let mut command = Command::new("/bin/sh");
            command
                .args(["-c", script])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            platform::prepare_child(&mut command);
            let mut child = command.spawn().unwrap();
            let mut ready = String::new();
            std::io::BufRead::read_line(
                &mut std::io::BufReader::new(child.stdout.take().unwrap()),
                &mut ready,
            )
            .unwrap();
            platform::contain_child(&child).unwrap();
            child
        }
        let capture = Arc::new(Mutex::new(Some(spawn(
            "echo ready; read line; sleep 0.9; exit 0",
        ))));
        let sidecar = Arc::new(Mutex::new(Some(spawn(
            "trap '' TERM; echo ready; exec sleep 300",
        ))));
        let model = Arc::new(Mutex::new(Some(spawn(
            "trap '' TERM; echo ready; exec sleep 300",
        ))));
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let capture_task = capture.clone();
        let sidecar_task = sidecar.clone();
        let model_task = model.clone();
        let model_started = Arc::new(AtomicBool::new(false));
        let capture_observes_model = model_started.clone();
        let started = Instant::now();
        let deadline = started + Duration::from_millis(1500);
        let result = crate::exit_lifecycle::run(
            deadline,
            vec![
                Box::new(move |deadline| {
                    let sup = CaptureSupervision::new();
                    stop_capture_lanes_before(
                        [
                            (true, &capture_task, &sup),
                            (false, &capture_task, &sup),
                            (false, &capture_task, &sup),
                        ],
                        None,
                        deadline - Duration::from_millis(500),
                    )?;
                    if !capture_observes_model.load(Ordering::SeqCst) {
                        return Err("runtime retirement serialized behind capture".into());
                    }
                    crate::sidecar_retirement::retire_slot(
                        &mut *sidecar_task.lock().unwrap(),
                        |child| {
                            shutdown_sidecar_child_before(
                                child,
                                "synthetic-local-token",
                                port,
                                deadline,
                            )
                        },
                    )
                }),
                Box::new(move |deadline| {
                    model_started.store(true, Ordering::SeqCst);
                    crate::sidecar_retirement::retire_slot(
                        &mut *model_task.lock().unwrap(),
                        |child| shutdown_child_before(child, deadline),
                    )
                }),
            ],
        );
        let elapsed = started.elapsed();
        // Always retain/clean exact synthetic owners on a red outcome.
        for slot in [&capture, &sidecar, &model] {
            if let Some(child) = slot.lock().unwrap().as_mut() {
                let _ = shutdown_child(child);
            }
        }
        eprintln!(
            "HL11 production-shared coordinator elapsed_ms={} result={result:?}",
            elapsed.as_millis()
        );
        assert!(result.is_ok());
        assert!(capture.lock().unwrap().is_none());
        assert!(sidecar.lock().unwrap().is_none());
        assert!(model.lock().unwrap().is_none());
        assert!(elapsed < Duration::from_millis(1500));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn sidecar_retirement_capture_timeout_is_bounded_and_retains_owner() {
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", "echo ready; read line; exec sleep 300"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        platform::prepare_child(&mut command);
        let mut child = command.spawn().unwrap();
        let mut ready = String::new();
        std::io::BufRead::read_line(
            &mut std::io::BufReader::new(child.stdout.take().unwrap()),
            &mut ready,
        )
        .unwrap();
        let id = child.id();
        let slot = Arc::new(Mutex::new(Some(child)));
        let sup = CaptureSupervision::new();
        let started = Instant::now();
        let result = stop_capture_lanes(
            [
                (true, &slot, &sup),
                (false, &slot, &sup),
                (false, &slot, &sup),
            ],
            None,
        );
        let elapsed = started.elapsed();
        eprintln!(
            "HL11 synthetic capture pending elapsed_ms={}",
            elapsed.as_millis()
        );
        let retained = slot.lock().unwrap().as_ref().unwrap().id() == id;
        let attempt_retained = sup.stop_attempt.lock().unwrap().is_some();
        shutdown_child(slot.lock().unwrap().as_mut().unwrap()).unwrap();
        assert!(result.unwrap_err().contains("timed out"));
        assert!(retained && attempt_retained);
        assert!(
            elapsed <= Duration::from_millis(1500),
            "capture pending response {elapsed:?}"
        );
    }

    #[test]
    fn sidecar_retirement_shutdown_handshake_has_a_total_deadline() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let peer = std::thread::spawn(move || {
            let (_stream, _) = listener.accept().unwrap();
            std::thread::sleep(Duration::from_millis(250));
        });
        let started = Instant::now();
        let result = request_sidecar_shutdown("synthetic-local-token", port);
        let elapsed = started.elapsed();
        peer.join().unwrap();
        eprintln!(
            "HL11 synthetic stalled handshake elapsed_ms={}",
            elapsed.as_millis()
        );
        assert!(result.is_err());
        assert!(elapsed <= Duration::from_millis(200));
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_retirement_quit_process_pair_has_one_second_budget() {
        let mut children = Vec::new();
        for _ in 0..2 {
            let mut command = Command::new("/bin/sh");
            command
                .args(["-c", "trap '' TERM; echo ready; exec sleep 300"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            platform::prepare_child(&mut command);
            let mut child = command.spawn().unwrap();
            let mut ready = String::new();
            std::io::BufRead::read_line(
                &mut std::io::BufReader::new(child.stdout.take().unwrap()),
                &mut ready,
            )
            .unwrap();
            platform::contain_child(&child).unwrap();
            children.push(child);
        }
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);
        let started = Instant::now();
        shutdown_sidecar_child(&mut children[0], "synthetic-local-token", port).unwrap();
        shutdown_child(&mut children[1]).unwrap();
        let elapsed = started.elapsed();
        eprintln!(
            "HL11 synthetic sequential sidecar+model elapsed_ms={}",
            elapsed.as_millis()
        );
        assert!(children
            .iter()
            .all(|child| !platform::child_tree_alive(child)));
        assert!(
            elapsed <= Duration::from_millis(1500),
            "owned pair exceeded 1500ms: {elapsed:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_child_terminates_the_complete_owned_process_group() {
        use std::io::{BufRead as _, BufReader};

        // Model the sidecar -> model/helper relationship: the direct shell
        // creates a long-lived descendant, then waits. shutdown_child must
        // leave neither process behind.
        let mut command = Command::new("/bin/sh");
        command
            .arg("-c")
            // The original stays alive to reap its descendant after TERM.
            // A terminal original with an unknown group must be retained.
            .arg("trap 'wait; exit 0' TERM; sleep 300 & echo $!; wait")
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        platform::prepare_child(&mut command);
        let mut child = command.spawn().expect("spawn controller fixture");
        platform::contain_child(&child).expect("contain controller fixture");
        let mut pid_line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut pid_line)
            .unwrap();
        let descendant_pid: libc::pid_t = pid_line.trim().parse().unwrap();
        assert_eq!(
            unsafe { libc::getpgid(descendant_pid) },
            child.id() as libc::pid_t,
            "fixture descendant escaped the prepared process group"
        );

        shutdown_child(&mut child).expect("retire complete owned process group");
        let deadline = Instant::now() + Duration::from_secs(2);
        while unsafe { libc::kill(descendant_pid, 0) } == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(
            unsafe { libc::kill(descendant_pid, 0) },
            -1,
            "descendant remained after controller shutdown"
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
    }

    #[test]
    fn windows_capture_launch_contract_is_environment_only_for_mic_and_system() {
        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let token = "environment-secret";
        for source in ["mic", "system"] {
            let mut command = Command::new("malbit-audio-capture.exe");
            configure_windows_capture_command(&mut command, token, 8765, source, session_id, 7)
                .unwrap();

            let args: Vec<String> = command
                .get_args()
                .map(|value| value.to_string_lossy().into_owned())
                .collect();
            assert_eq!(
                args,
                [
                    "--port",
                    "8765",
                    "--source",
                    source,
                    "--session-id",
                    session_id,
                    "--stream-epoch",
                    "7",
                ]
            );
            assert!(!args
                .iter()
                .any(|value| value == "--token" || value == token));

            let environment: Vec<(String, Option<String>)> = command
                .get_envs()
                .map(|(key, value)| {
                    (
                        key.to_string_lossy().into_owned(),
                        value.map(|item| item.to_string_lossy().into_owned()),
                    )
                })
                .collect();
            assert_eq!(
                environment.iter().find(|(key, _)| key == SIDECAR_TOKEN_ENV),
                Some(&(SIDECAR_TOKEN_ENV.into(), Some(token.into())))
            );
        }
    }

    #[test]
    fn windows_capture_launch_contract_fails_closed_before_building_command() {
        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let mut command = Command::new("malbit-audio-capture.exe");
        assert!(
            configure_windows_capture_command(&mut command, "", 8765, "mic", session_id, 0,)
                .is_err()
        );
        assert!(configure_windows_capture_command(
            &mut command,
            "secret",
            8765,
            "other",
            session_id,
            0,
        )
        .is_err());
        assert_eq!(command.get_args().count(), 0);
        assert_eq!(command.get_envs().count(), 0);
    }

    #[test]
    fn strict_capture_and_sidecar_share_the_default_purge_lifecycle_root() {
        let root = std::env::temp_dir().join("malbit-fixture-support");
        let resolve_override = || Some(root.join("other").join("tombstones.sqlite3"));
        let resolve_support = || Some(root.clone());
        assert_eq!(
            purge_lifecycle_root_in(
                RuntimeProfile::Strict,
                || panic!("strict capture consulted a development override"),
                resolve_support,
            )
            .unwrap(),
            root,
        );
        assert_eq!(
            purge_lifecycle_root_in(
                RuntimeProfile::Development,
                resolve_override,
                resolve_support
            )
            .unwrap(),
            root.join("other"),
        );
    }

    #[test]
    fn macos_capture_launch_passes_the_frontends_session_identity() {
        // The Swift helper's protocol-v3 hello must declare the SAME session
        // UUID HUD.tsx sends the sidecar directly in its `start` message —
        // this is the argv wiring that makes that possible (RE_AUDIT_2026-07-27 #2).
        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root =
            std::env::temp_dir().join(format!("malbit-spool-launch-test-{}", uuid::Uuid::new_v4()));
        let lifecycle = root.join("lifecycle");
        let mut command = Command::new("mic-capture");
        configure_macos_capture_command_in(
            &mut command,
            "environment-secret",
            8765,
            "mic",
            Some(session_id),
            3,
            &root,
            &lifecycle,
        )
        .unwrap();

        let args: Vec<String> = command
            .get_args()
            .map(|value| value.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            &args[..8],
            [
                "--port",
                "8765",
                "--owned-stop-pipe",
                "--session-id",
                session_id,
                "--stream-epoch",
                "3",
                CAPTURE_SPOOL_OPTION,
            ]
        );
        assert_eq!(args.len(), 9);
        assert_eq!(
            Path::new(&args[8]),
            root.join(session_id)
                .join("helper-spool")
                .join("mic-epoch-3.pcm"),
        );
        assert!(!args
            .iter()
            .any(|value| value == "--token" || value == "environment-secret"));

        let environment: Vec<(String, Option<String>)> = command
            .get_envs()
            .map(|(key, value)| {
                (
                    key.to_string_lossy().into_owned(),
                    value.map(|item| item.to_string_lossy().into_owned()),
                )
            })
            .collect();
        assert_eq!(
            environment.iter().find(|(key, _)| key == SIDECAR_TOKEN_ENV),
            Some(&(SIDECAR_TOKEN_ENV.into(), Some("environment-secret".into())))
        );
        assert!(root.join(session_id).join("helper-spool").is_dir());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn macos_capture_launch_omits_session_flags_for_a_sessionless_manual_invocation() {
        // A manual/dev invocation with no frontend-issued session_id must
        // still be launchable — parseCaptureSessionArgs (capture_protocol_v3.swift)
        // mints its own session UUID in that case.
        let mut command = Command::new("mic-capture");
        configure_macos_capture_command_in(
            &mut command,
            "secret",
            8765,
            "mic",
            None,
            0,
            Path::new("unused-sessionless-base"),
            Path::new("unused-lifecycle-base"),
        )
        .unwrap();

        let args: Vec<String> = command
            .get_args()
            .map(|value| value.to_string_lossy().into_owned())
            .collect();
        assert_eq!(args, ["--port", "8765", "--owned-stop-pipe"]);
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_tombstone_refuses_before_creating_recordings_tree() {
        use std::os::unix::fs::PermissionsExt as _;

        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-tombstone-test-{}",
            uuid::Uuid::new_v4()
        ));
        let recordings = root.join("recordings");
        let lifecycle = root.join("lifecycle");
        let identity = capture_lifecycle_identity(session_id);
        // Python hashlib.sha256(session_id.encode("utf-8")).hexdigest().
        // Pinning the literal prevents a silent cross-language path split.
        assert_eq!(
            identity,
            "986c0dc956dc822b5d8f698661b9eb1ef880786ff9043c16744d2a420e99e9bb"
        );
        let marker_dir = lifecycle
            .join(PURGE_TOMBSTONE_DIRECTORY)
            .join(&identity[..3]);
        std::fs::create_dir_all(&marker_dir).unwrap();
        std::fs::set_permissions(
            lifecycle.join(PURGE_TOMBSTONE_DIRECTORY),
            std::fs::Permissions::from_mode(0o700),
        )
        .unwrap();
        std::fs::set_permissions(&marker_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        // A directory is deliberately malformed, but any object at the exact
        // marker path is conservative purge evidence and must fence capture.
        std::fs::create_dir(marker_dir.join(format!("{identity}.tombstone"))).unwrap();

        let mut command = Command::new("mic-capture");
        let error = configure_macos_capture_command_in(
            &mut command,
            "secret",
            8765,
            "mic",
            Some(session_id),
            0,
            &recordings,
            &lifecycle,
        )
        .unwrap_err();
        assert!(error.contains("permanently purged"));
        assert!(!recordings.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_refuses_symlinked_marker_authority_even_when_exact_marker_is_absent() {
        use std::os::unix::fs::symlink;

        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-marker-authority-test-{}",
            uuid::Uuid::new_v4()
        ));
        let recordings = root.join("recordings");
        let lifecycle = root.join("lifecycle");
        let redirected = root.join("redirected-markers");
        std::fs::create_dir_all(&lifecycle).unwrap();
        std::fs::create_dir_all(&redirected).unwrap();
        symlink(&redirected, lifecycle.join(PURGE_TOMBSTONE_DIRECTORY)).unwrap();

        let mut command = Command::new("mic-capture");
        let error = configure_macos_capture_command_in(
            &mut command,
            "secret",
            8765,
            "mic",
            Some(session_id),
            0,
            &recordings,
            &lifecycle,
        )
        .unwrap_err();
        assert!(error.contains("not a real directory"));
        assert!(!recordings.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_refuses_symlinked_lock_authority_before_recordings_mkdir() {
        use std::os::unix::fs::symlink;

        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-lock-authority-test-{}",
            uuid::Uuid::new_v4()
        ));
        let recordings = root.join("recordings");
        let lifecycle = root.join("lifecycle");
        let redirected = root.join("redirected-locks");
        std::fs::create_dir_all(&lifecycle).unwrap();
        std::fs::create_dir_all(&redirected).unwrap();
        symlink(&redirected, lifecycle.join(PURGE_LOCK_DIRECTORY)).unwrap();

        let mut command = Command::new("mic-capture");
        let error = configure_macos_capture_command_in(
            &mut command,
            "secret",
            8765,
            "mic",
            Some(session_id),
            0,
            &recordings,
            &lifecycle,
        )
        .unwrap_err();
        assert!(error.contains("not a real directory"));
        assert!(!recordings.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_refuses_symlinked_lifecycle_root_before_recordings_mkdir() {
        use std::os::unix::fs::symlink;

        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-lifecycle-authority-test-{}",
            uuid::Uuid::new_v4()
        ));
        let recordings = root.join("recordings");
        let lifecycle = root.join("lifecycle");
        let redirected = root.join("redirected-lifecycle");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::create_dir_all(&redirected).unwrap();
        symlink(&redirected, &lifecycle).unwrap();

        let mut command = Command::new("mic-capture");
        let error = configure_macos_capture_command_in(
            &mut command,
            "secret",
            8765,
            "mic",
            Some(session_id),
            0,
            &recordings,
            &lifecycle,
        )
        .unwrap_err();
        assert!(error.contains("lifecycle root is not a real directory"));
        assert!(!recordings.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_repairs_owned_preexisting_lock_mode_before_flock() {
        use std::os::unix::fs::{MetadataExt as _, PermissionsExt as _};

        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-lock-mode-test-{}",
            uuid::Uuid::new_v4()
        ));
        let identity = capture_lifecycle_identity(session_id);
        let lock_dir = root.join(PURGE_LOCK_DIRECTORY);
        std::fs::create_dir_all(&lock_dir).unwrap();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&lock_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
        let lock_path = lock_dir.join(format!("{}.lock", &identity[..3]));
        std::fs::write(&lock_path, b"").unwrap();
        std::fs::set_permissions(&lock_path, std::fs::Permissions::from_mode(0o666)).unwrap();

        let lock = acquire_capture_lifecycle_lock_in(&root, session_id).unwrap();
        assert_eq!(lock.metadata().unwrap().mode() & 0o777, 0o600);
        drop(lock);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_exclusive_purge_lock_refuses_before_creating_recordings_tree() {
        use std::os::fd::AsRawFd as _;

        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-purge-lock-test-{}",
            uuid::Uuid::new_v4()
        ));
        let recordings = root.join("recordings");
        let lifecycle = root.join("lifecycle");
        let identity = capture_lifecycle_identity(session_id);
        let seed = acquire_capture_lifecycle_lock_in(&lifecycle, session_id).unwrap();
        // A concurrent fork can briefly retain the seed's open file description.
        assert_eq!(unsafe { libc::flock(seed.as_raw_fd(), libc::LOCK_UN) }, 0);
        drop(seed);
        let lock_path = lifecycle
            .join(PURGE_LOCK_DIRECTORY)
            .join(format!("{}.lock", &identity[..3]));
        let purge_lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(lock_path)
            .unwrap();
        assert_eq!(
            unsafe { libc::flock(purge_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0
        );

        let mut command = Command::new("mic-capture");
        let error = configure_macos_capture_command_in(
            &mut command,
            "secret",
            8765,
            "mic",
            Some(session_id),
            0,
            &recordings,
            &lifecycle,
        )
        .unwrap_err();
        assert!(error.contains("being purged"));
        assert!(!recordings.exists());
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    struct LifecycleTestChild(Child);

    #[cfg(unix)]
    impl Drop for LifecycleTestChild {
        fn drop(&mut self) {
            // Only an inert fixture Child created by this test is owned here.
            if matches!(self.0.try_wait(), Ok(None)) {
                let _ = self.0.kill();
            }
            let _ = self.0.wait();
        }
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_child_inherits_shared_lock_for_its_complete_lifetime() {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::fs::PermissionsExt as _;

        for source in ["mic", "system"] {
            for epoch in [0, 1] {
                let session_id = "123e4567-e89b-12d3-a456-426614174000";
                let root = std::env::temp_dir().join(format!(
                    "malbit-spool-child-lock-test-{}",
                    uuid::Uuid::new_v4()
                ));
                std::fs::create_dir_all(&root).unwrap();
                let recordings = root.join("recordings");
                let lifecycle = root.join("lifecycle");
                let ready = root.join("ready");
                let helper = root.join("fixture-helper");
                std::fs::write(
                    &helper,
                    "#!/bin/sh\nprintf launched > \"$MALBIT_TEST_READY\"\nIFS= read -r stop\ntest \"$stop\" = STOP\n",
                )
                .unwrap();
                std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o700)).unwrap();

                let mut command = Command::new(&helper);
                command.env("MALBIT_TEST_READY", &ready);
                configure_macos_capture_command_in(
                    &mut command,
                    "secret",
                    8765,
                    source,
                    Some(session_id),
                    epoch,
                    &recordings,
                    &lifecycle,
                )
                .unwrap();
                let mut child = LifecycleTestChild(command.spawn().unwrap());
                let mut unrelated = LifecycleTestChild(
                    Command::new("/bin/sh")
                        .args(["-c", "IFS= read -r stop; test \"$stop\" = STOP"])
                        .stdin(Stdio::piped())
                        .spawn()
                        .unwrap(),
                );
                // Command retains its captured descriptor after spawn. Production
                // drops it when spawn_mic_capture returns; drop it here so this test
                // proves the child's inherited fd independently owns the flock.
                drop(command);
                for _ in 0..100 {
                    if ready.exists() {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                assert!(ready.exists(), "fixture helper did not start");

                let identity = capture_lifecycle_identity(session_id);
                let lock_path = lifecycle
                    .join(PURGE_LOCK_DIRECTORY)
                    .join(format!("{}.lock", &identity[..3]));
                let purge_lock = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(lock_path)
                    .unwrap();
                let while_alive =
                    unsafe { libc::flock(purge_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
                use std::io::Write as _;
                child.0.stdin.take().unwrap().write_all(b"STOP\n").unwrap();
                assert!(
                    child.0.wait().unwrap().success(),
                    "owned Stop did not reach fixture stdin"
                );
                let after_exit =
                    unsafe { libc::flock(purge_lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
                unrelated
                    .0
                    .stdin
                    .take()
                    .unwrap()
                    .write_all(b"STOP\n")
                    .unwrap();
                assert!(unrelated.0.wait().unwrap().success());
                assert_ne!(
                    while_alive, 0,
                    "purge acquired its exclusive lock while the helper was alive"
                );
                assert_eq!(
                    after_exit, 0,
                    "helper exit did not release its lock, or unrelated exec inherited it"
                );
                std::fs::remove_dir_all(&root).unwrap();
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn macos_capture_failed_spawn_releases_lifecycle_lock_when_command_drops() {
        let mut fixture = LifecycleTestChild(
            Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "supervisor::tests::macos_capture_failed_spawn_lock_fixture",
                    "--ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("MALBIT_TEST_LOCK_FAILURE_ISOLATED", "1")
                .spawn()
                .unwrap(),
        );
        assert!(
            fixture.0.wait().unwrap().success(),
            "isolated lifecycle oracle failed"
        );
    }

    #[cfg(unix)]
    #[test]
    #[ignore = "inert isolated failed-spawn and inherited-fork lifecycle oracle"]
    fn macos_capture_failed_spawn_lock_fixture() {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::process::CommandExt as _;
        assert_eq!(
            std::env::var("MALBIT_TEST_LOCK_FAILURE_ISOLATED").as_deref(),
            Ok("1")
        );
        // CLOEXEC excludes unrelated execs, not copies held between fork and
        // exec. Isolate the immediate-drop assertion from parallel test forks;
        // prove that distinct inherited-custody boundary separately below.
        for source in ["mic", "system"] {
            for fail_pre_exec in [false, true] {
                let root = std::env::temp_dir()
                    .join(format!("malbit-lock-failure-{}", uuid::Uuid::new_v4()));
                let session = "123e4567-e89b-12d3-a456-426614174000";
                let executable = if fail_pre_exec {
                    PathBuf::from("/bin/sh")
                } else {
                    root.join("missing")
                };
                let mut command = Command::new(executable);
                configure_macos_capture_command_in(
                    &mut command,
                    "fixture-token",
                    8765,
                    source,
                    Some(session),
                    0,
                    &root.join("recordings"),
                    &root.join("lifecycle"),
                )
                .unwrap();
                if fail_pre_exec {
                    unsafe {
                        command.pre_exec(|| Err(std::io::Error::from_raw_os_error(libc::EPERM)));
                    }
                }
                assert!(command.spawn().is_err());
                let identity = capture_lifecycle_identity(session);
                let lock = OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(
                        root.join("lifecycle")
                            .join(PURGE_LOCK_DIRECTORY)
                            .join(format!("{}.lock", &identity[..3])),
                    )
                    .unwrap();
                let while_command_retained =
                    unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
                let retained_error = std::io::Error::last_os_error();
                drop(command);
                assert_ne!(
                    while_command_retained, 0,
                    "configured Command lost its lock before drop: source={source}, fail_pre_exec={fail_pre_exec}, errno={retained_error}"
                );
                let after_drop =
                    unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
                let after_drop_error = std::io::Error::last_os_error();
                assert_eq!(
                    after_drop, 0,
                    "post-drop lock retained: source={source}, fail_pre_exec={fail_pre_exec}, errno={after_drop_error}"
                );
                std::fs::remove_dir_all(root).unwrap();
            }
        }
        failed_spawn_fork_custody_boundary();
    }

    #[cfg(unix)]
    fn failed_spawn_fork_custody_boundary() {
        use std::os::fd::AsRawFd as _;
        use std::os::unix::net::UnixStream;
        fn reap(pid: libc::pid_t) -> std::io::Result<i32> {
            loop {
                let mut status = 0;
                let result = unsafe { libc::waitpid(pid, &mut status, 0) };
                if result == pid {
                    return Ok(status);
                }
                let error = std::io::Error::last_os_error();
                // Interrupted waits retain original-child ownership. This is
                // not a retry of the lock oracle or an extended deadline.
                if error.kind() != std::io::ErrorKind::Interrupted {
                    return Err(error);
                }
            }
        }
        struct ForkOwner {
            pid: Option<libc::pid_t>,
            release: Option<UnixStream>,
        }
        impl Drop for ForkOwner {
            fn drop(&mut self) {
                // EOF releases only our original child; no numeric signal or
                // group operation. Its inherited receive timeout is a fail-safe.
                self.release.take();
                if let Some(pid) = self.pid {
                    let _ = reap(pid);
                }
            }
        }
        let root = std::env::temp_dir().join(format!("malbit-lock-fork-{}", uuid::Uuid::new_v4()));
        let session = "123e4567-e89b-12d3-a456-426614174000";
        let mut command = Command::new(root.join("missing"));
        configure_macos_capture_command_in(
            &mut command,
            "fixture-token",
            8765,
            "mic",
            Some(session),
            0,
            &root.join("recordings"),
            &root.join("lifecycle"),
        )
        .unwrap();
        let (parent, child) = UnixStream::pair().unwrap();
        child
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let parent_fd = parent.as_raw_fd();
        let child_fd = child.as_raw_fd();
        // SAFETY: the single-test fixture forks only this inert ownership
        // probe. Child uses async-signal-safe syscalls, never Rust destructors.
        let pid = unsafe { libc::fork() };
        assert!(
            pid >= 0,
            "fork fixture failed: {}",
            std::io::Error::last_os_error()
        );
        if pid == 0 {
            unsafe {
                libc::close(parent_fd);
                let mut byte = 0u8;
                let read = libc::read(child_fd, (&mut byte as *mut u8).cast(), 1);
                libc::_exit(if read == 0 { 0 } else { 71 });
            }
        }
        let mut owner = ForkOwner {
            pid: Some(pid),
            release: Some(parent),
        };
        drop(child);
        let identity = capture_lifecycle_identity(session);
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(
                root.join("lifecycle")
                    .join(PURGE_LOCK_DIRECTORY)
                    .join(format!("{}.lock", &identity[..3])),
            )
            .unwrap();
        drop(command);
        let while_fork_retained =
            unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        let retained_error = std::io::Error::last_os_error();
        assert_ne!(
            while_fork_retained, 0,
            "fork copy lost live lifecycle custody"
        );
        assert!(
            matches!(
                retained_error.raw_os_error(),
                Some(libc::EAGAIN) | Some(libc::EACCES)
            ),
            "unexpected fork-held flock refusal: {retained_error}"
        );
        owner.release.take();
        let status = reap(pid).expect("exact fork fixture child could not be reaped");
        owner.pid = None;
        assert!(
            libc::WIFEXITED(status) && libc::WEXITSTATUS(status) == 0,
            "fork fixture failed before authenticated EOF release: status={status}"
        );
        let after_reap = unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        assert_eq!(
            after_reap,
            0,
            "reaped fork retained lock: {}",
            std::io::Error::last_os_error()
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "inert subprocess entrypoint for the parent-exit lifecycle test"]
    fn macos_capture_lifecycle_parent_exit_fixture() {
        let root =
            PathBuf::from(std::env::var_os("MALBIT_TEST_LOCK_PARENT_ROOT").expect("fixture root"));
        let mut command = Command::new("/bin/sh");
        command.args(["-c", "printf '%s' $$ > \"$MALBIT_TEST_READY\"; IFS= read -r stop; count=0; while [ ! -f \"$MALBIT_TEST_RELEASE\" ] && [ \"$count\" -lt 500 ]; do count=$((count + 1)); sleep 0.01; done; test -f \"$MALBIT_TEST_RELEASE\"", "fixture"])
            .env("MALBIT_TEST_READY", root.join("ready"))
            .env("MALBIT_TEST_RELEASE", root.join("release"))
            .stdout(Stdio::null()).stderr(Stdio::null());
        configure_macos_capture_command_in(
            &mut command,
            "fixture-token",
            8765,
            "mic",
            Some("123e4567-e89b-12d3-a456-426614174000"),
            0,
            &root.join("recordings"),
            &root.join("lifecycle"),
        )
        .unwrap();
        let child = command.spawn().unwrap();
        // Both parent copies, including the Stop writer, close at process exit.
        // Keep Command alive through exit so inheritance cannot be confused
        // with an earlier explicit drop releasing the fence.
        std::mem::forget(child);
        std::mem::forget(command);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_capture_lifecycle_lock_survives_launcher_exit() {
        use std::os::fd::{AsRawFd as _, FromRawFd as _, OwnedFd};
        struct ReleaseFixture(PathBuf);
        impl Drop for ReleaseFixture {
            fn drop(&mut self) {
                let _ = std::fs::write(self.0.join("release"), b"release");
            }
        }
        let root =
            std::env::temp_dir().join(format!("malbit-lock-parent-exit-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let release = ReleaseFixture(root.clone());
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "supervisor::tests::macos_capture_lifecycle_parent_exit_fixture",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("MALBIT_TEST_LOCK_PARENT_ROOT", &root)
            .status()
            .unwrap();
        assert!(status.success(), "inert launcher failed");
        // Bounded synchronization only: the flock assertion below runs once.
        for _ in 0..100 {
            if root.join("ready").exists() {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let pid: usize = std::fs::read_to_string(root.join("ready"))
            .unwrap()
            .parse()
            .unwrap();
        let queue = unsafe { libc::kqueue() };
        assert!(queue >= 0);
        let queue = unsafe { OwnedFd::from_raw_fd(queue) };
        let change = libc::kevent {
            ident: pid,
            filter: libc::EVFILT_PROC,
            flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
            fflags: libc::NOTE_EXIT,
            data: 0,
            udata: std::ptr::null_mut(),
        };
        assert_eq!(
            unsafe {
                libc::kevent(
                    queue.as_raw_fd(),
                    &change,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            },
            0
        );
        let identity = capture_lifecycle_identity("123e4567-e89b-12d3-a456-426614174000");
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .open(
                root.join("lifecycle")
                    .join(PURGE_LOCK_DIRECTORY)
                    .join(format!("{}.lock", &identity[..3])),
            )
            .unwrap();
        let while_orphaned =
            unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        drop(release);
        let mut event = change;
        let timeout = libc::timespec {
            tv_sec: 5,
            tv_nsec: 0,
        };
        assert_eq!(
            unsafe {
                libc::kevent(
                    queue.as_raw_fd(),
                    std::ptr::null(),
                    0,
                    &mut event,
                    1,
                    &timeout,
                )
            },
            1,
            "inert child did not exit after release"
        );
        assert_eq!(event.flags & libc::EV_ERROR, 0);
        assert_ne!(event.fflags & libc::NOTE_EXIT, 0);
        assert_ne!(
            while_orphaned, 0,
            "launcher exit released the live child's lifecycle flock"
        );
        assert_eq!(
            unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
            0,
            "terminal child retained lifecycle flock"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn macos_capture_spool_never_reuses_an_existing_epoch() {
        let session_id = "123e4567-e89b-12d3-a456-426614174000";
        let root = std::env::temp_dir().join(format!(
            "malbit-spool-exclusive-test-{}",
            uuid::Uuid::new_v4()
        ));
        let path = prepare_macos_capture_spool_path(&root, session_id, "system", 7).unwrap();
        std::fs::write(&path, b"evidence").unwrap();
        let error = prepare_macos_capture_spool_path(&root, session_id, "system", 7).unwrap_err();
        assert!(error.contains("already exists"));
        assert_eq!(std::fs::read(path).unwrap(), b"evidence");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn release_sidecar_environment_is_empty_before_controlled_values() {
        let mut command = Command::new("/usr/bin/env");
        command
            .env("PYTHONPATH", "/attacker/python")
            .env("PATH", "/attacker/bin")
            .env("HOME", "/attacker/home");
        clear_strict_child_environment(&mut command);
        command.env("MALBIT_PRODUCTION", "1");
        let output = command.output().unwrap();
        assert!(output.status.success());
        let environment = String::from_utf8(output.stdout).unwrap();
        assert_eq!(environment, "MALBIT_PRODUCTION=1\n");
    }

    #[test]
    fn permanent_sidecar_layout_failure_latches_and_records_one_incident() {
        let latch = AtomicBool::new(false);
        let incidents = std::cell::RefCell::new(Vec::new());
        for _ in 0..2 {
            assert!(accept_sidecar_spawn_outcome_with(
                SidecarSpawnOutcome::PermanentFailure("base-glossary-layout-invalid"),
                &latch,
                |incident| incidents.borrow_mut().push(incident),
            )
            .is_none());
        }
        assert!(latch.load(Ordering::SeqCst));
        let incidents = incidents.into_inner();
        assert_eq!(incidents.len(), 1);
        assert_eq!(incidents[0].event, "sidecar_start");
        assert_eq!(incidents[0].outcome, "permanent_failure");
        assert_eq!(
            incidents[0].reason.as_deref(),
            Some("base-glossary-layout-invalid")
        );
    }

    #[test]
    fn relative_or_missing_sidecar_generation_is_rejected_before_tool_checks() {
        let relative = selected_sidecar_generation(
            Path::new("relative/sidecar"),
            crate::paths::SidecarProvenance::DevCheckout,
        )
        .unwrap_err();
        assert!(relative.contains("must be absolute"));

        let missing = selected_sidecar_generation(
            Path::new("__MALBIT_BUNDLED_SIDECAR_MISSING__"),
            crate::paths::SidecarProvenance::Missing,
        )
        .unwrap_err();
        assert!(missing.contains("missing sidecar"));
    }

    // MX.003c -- authorize_export needs a real sidecar to exercise the
    // decision itself (that's sidecar/tests/test_export_authorize_protocol.py's
    // job); no live-socket test exists for request_sidecar_shutdown either,
    // for the same reason. What IS testable without one: a dead port fails
    // CLOSED with an Err the caller can surface, rather than panicking or
    // silently returning Ok and letting a write proceed unauthorized.
    #[test]
    fn authorize_export_fails_closed_when_nothing_is_listening() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind an ephemeral port");
        let port = listener.local_addr().expect("local_addr").port();
        drop(listener); // free the port; nothing answers it now

        let result = authorize_export(
            "irrelevant-token",
            port,
            "/tmp/whatever",
            "diagnostics",
            None,
        );
        assert!(
            result.is_err(),
            "a refused connection must be Err, not a panic or a silent Ok"
        );
    }
}
