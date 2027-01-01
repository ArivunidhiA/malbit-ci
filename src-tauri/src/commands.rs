//! The `#[tauri::command]` entrypoints the frontend calls directly, plus the
//! small helpers only those commands need (session browser, diagnostics
//! export/scrubbing, legacy-recordings import, filename sanitization).

use crate::platform::export::create_private_diagnostics_dir;
#[cfg(any(target_os = "macos", target_os = "windows"))]
use crate::platform::export::stage_diagnostics_archive;

use std::io::{Read as _, Seek as _, SeekFrom, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use sha2::{Digest as _, Sha256};
use tauri::State;

#[path = "capture_start_poll.rs"]
mod capture_start_poll;
use capture_start_poll::capture_start_slot_running;

use crate::build_identity::{support_build_identity, SupportBuildIdentity};
use crate::hardware_profile::device_profile_status;
use crate::incident_log::{
    export_scrubbed_incidents, incident_ledger_summary, record_capture_incident, CaptureIncident,
    IncidentLedgerSummary,
};
use crate::model_install::{
    model_release_dir, model_root, run_model_manager, run_signed_model_install, ModelInstallState,
};
use crate::paths::{
    application_support_dir, bundle_resources_dir, config_value, configured_update_channel,
    executable_file_name, home_dir, hud_config_path, mic_capture_bin, recordings_dir,
};
use crate::policy::{
    active_profile_runtime_value_or_dev_default, ensure_recording_allowed, managed_policy,
    managed_policy_path, production_models_ready, production_models_ready_for, runtime_profile,
    runtime_profile_artifact_or_dev_default, selected_profile_id, RuntimeProfile,
};
use crate::runtime_authority::{load_verified_bootstrap_authority, run_strict_authority_command};
use crate::supervisor::{
    authorize_export, cancel_capture_close, capture_start_not_stopping, do_restart_sidecar,
    incident_capture_reason, ollama_reachable, reserve_capture_close, spawn_audiocap,
    spawn_mic_capture, spawn_screen_names, stop_owned_captures, take_capture_start_error,
    OllamaState, SidecarState, WhisperState,
};

#[derive(serde::Serialize)]
pub(crate) struct SidecarConfig {
    port: u16,
    token: String,
    #[serde(rename = "speechNotIncluded")]
    speech_not_included: bool,
}

#[derive(serde::Serialize)]
pub(crate) struct CapturePermissionStatus {
    microphone: String,
    system_audio: String,
}

// An archive replay must never ask the host for recording access.
#[cfg(all(target_os = "macos", not(feature = "isolated-replay")))]
#[link(name = "CoreGraphics", kind = "framework")]
extern "C" {
    fn CGPreflightScreenCaptureAccess() -> bool;
    fn CGRequestScreenCaptureAccess() -> bool;
}

/// Read-only TCC preflight. It never triggers a prompt and never guesses
/// "granted" from the absence of an error.
#[tauri::command]
pub(crate) fn capture_permission_status() -> CapturePermissionStatus {
    #[cfg(all(target_os = "macos", not(feature = "isolated-replay")))]
    {
        let microphone = Command::new(mic_capture_bin())
            .arg("--permission-status")
            .output()
            .ok()
            .filter(|output| output.status.success())
            .and_then(|output| String::from_utf8(output.stdout).ok())
            .map(|value| value.trim().to_string())
            .filter(|value| {
                matches!(
                    value.as_str(),
                    "granted" | "denied" | "not_determined" | "unknown"
                )
            })
            .unwrap_or_else(|| "unknown".into());
        // SAFETY: CoreGraphics exposes this no-argument, read-only process
        // permission query. It returns false for both denied and not-yet-
        // determined; report that honestly as `not_granted`.
        let system_audio = if unsafe { CGPreflightScreenCaptureAccess() } {
            "granted"
        } else {
            "not_granted"
        };
        CapturePermissionStatus {
            microphone,
            system_audio: system_audio.into(),
        }
    }
    #[cfg(any(not(target_os = "macos"), feature = "isolated-replay"))]
    CapturePermissionStatus {
        microphone: "unknown".into(),
        system_audio: "unknown".into(),
    }
}

/// 2026-08-23 (always-on permissions): proactively raise BOTH recording
/// permission prompts so the user grants everything once, up front, instead
/// of discovering a missing grant mid-meeting. Until the first real request,
/// macOS does not even list the app under System Settings → Privacy →
/// Microphone — which read to the operator as "I can't add Malbit to my
/// microphone settings". Both requests are one-time system prompts: macOS
/// shows each at most once per determination, so calling this when already
/// granted (or already denied) is a no-op and can never nag.
#[tauri::command]
pub(crate) fn request_capture_permissions() -> CapturePermissionStatus {
    #[cfg(all(target_os = "macos", not(feature = "isolated-replay")))]
    {
        let already = capture_permission_status();
        if already.microphone == "not_determined" {
            // The helper blocks on the user's answer; run it detached so the
            // UI thread does not wait on a human decision.
            let _ = Command::new(mic_capture_bin())
                .arg("--request-permission")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn();
        }
        if already.system_audio != "granted" {
            // SAFETY: no-argument CoreGraphics call; shows the standard
            // Screen & System Audio Recording prompt at most once, and
            // simply returns the current verdict otherwise.
            unsafe {
                CGRequestScreenCaptureAccess();
            }
        }
        capture_permission_status()
    }
    #[cfg(any(not(target_os = "macos"), feature = "isolated-replay"))]
    capture_permission_status()
}

#[derive(serde::Serialize)]
pub(crate) struct CaptureHelperIdentity {
    path: String,
    present: bool,
    executable: bool,
    capability_present: bool,
    sha256: Option<String>,
}

#[derive(serde::Serialize)]
pub(crate) struct CaptureHelperStatus {
    ready: bool,
    expected_capability: String,
    microphone: CaptureHelperIdentity,
    system_audio: CaptureHelperIdentity,
}

#[cfg(target_os = "windows")]
const HEALTH_CAPTURE_CAPABILITY: &str = "capture_v3_network_owned_stop_v1";
#[cfg(not(target_os = "windows"))]
const HEALTH_CAPTURE_CAPABILITY: &str = "capture_v3_durable_spool_owned_stop_v1";

fn capture_helper_identity(path: &Path, capability: &str) -> CaptureHelperIdentity {
    let bytes = std::fs::read(path).ok();
    let present = bytes.is_some();
    #[cfg(unix)]
    let executable = std::fs::metadata(path)
        .ok()
        .map(|metadata| {
            use std::os::unix::fs::PermissionsExt as _;
            metadata.is_file() && metadata.permissions().mode() & 0o111 != 0
        })
        .unwrap_or(false);
    #[cfg(not(unix))]
    let executable = std::fs::metadata(path)
        .ok()
        .map(|metadata| metadata.is_file())
        .unwrap_or(false);
    let capability_present = bytes.as_ref().is_some_and(|data| {
        data.windows(capability.len())
            .any(|window| window == capability.as_bytes())
    });
    let sha256 = bytes.map(|data| format!("{:x}", Sha256::digest(data)));
    CaptureHelperIdentity {
        path: path.display().to_string(),
        present,
        executable,
        capability_present,
        sha256,
    }
}

/// Passive capture-generation preflight for Settings → Health. This reads the
/// exact binaries the shell would launch but never executes them, opens an
/// audio device, or requests a permission. Start still performs the stronger
/// authenticated source/session/epoch handshake immediately before capture.
#[tauri::command]
pub(crate) fn capture_helper_status() -> CaptureHelperStatus {
    let microphone = capture_helper_identity(&mic_capture_bin(), HEALTH_CAPTURE_CAPABILITY);
    let system_audio =
        capture_helper_identity(&crate::paths::audiocap_bin(), HEALTH_CAPTURE_CAPABILITY);
    let ready = [&microphone, &system_audio].iter().all(|helper| {
        helper.present && helper.executable && helper.capability_present && helper.sha256.is_some()
    });
    CaptureHelperStatus {
        ready,
        expected_capability: HEALTH_CAPTURE_CAPABILITY.into(),
        microphone,
        system_audio,
    }
}

/// MX.004 scope guard: re-evaluates whether the signed updater's IPC surface
/// may exist, when the enclosing command returns — on *every* path, including
/// the `?` early-outs and the "already running" short-circuits. Capture
/// commands have four or five exits each, and a missed one is not a cosmetic
/// bug: it leaves `plugin:updater|install` callable while audio is flowing.
///
/// Declare it *before* the capture-handle `MutexGuard` in the command body.
/// Rust drops locals in reverse declaration order, so declaring it first means
/// it runs last — after the lock it needs to re-read has been released.
struct ReconcileUpdaterOnDrop<'a>(&'a tauri::AppHandle);

impl Drop for ReconcileUpdaterOnDrop<'_> {
    fn drop(&mut self) {
        crate::update_guard::reconcile_updater_plugin(self.0);
    }
}

fn reconcile_updater_plugin_on_exit(app: &tauri::AppHandle) -> ReconcileUpdaterOnDrop<'_> {
    ReconcileUpdaterOnDrop(app)
}

// ---------------------------------------------------------------------------
// F-25 (QA audit 2026-08-08): capture-start admission.
//
// Both start commands used to short-circuit with a bare `return Ok(())` the
// moment their helper process was alive -- BEFORE writing the requested
// session id into `CaptureSupervision::last_session_id`. A second Record press
// (the UI has no pending state, so a double-press is a normal user action)
// therefore left the capture helper streaming frames tagged with session A's
// id while the sidecar had already opened session B. Every subsequent
// crash-respawn also reused session A, because that is what `last_session_id`
// still held. The two halves of the recording end up in different session
// directories with no error anywhere: a silent data-integrity failure, not a
// cosmetic one.
//
// The fix is to make "already running" a *decision* rather than an assumption.
// A duplicate start for the same identity is a genuine no-op; a start that
// would change the identity of a live stream is refused, loudly, so the UI can
// show it instead of producing a split recording.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CaptureStartAdmission {
    /// Nothing is running: spawn, and record the new identity.
    Spawn,
    /// Already running under exactly this identity: a true no-op.
    AlreadyRunning,
    /// Already running under a *different* identity: refuse.
    Conflict(String),
}

/// Decide what a start request means given what is already streaming.
///
/// `requested_session == None` means "whatever session is current", which is
/// how the pre-session-id callers behaved and must keep behaving: it adopts
/// the live identity rather than conflicting with it. A request that *names* a
/// session, however, is a claim, and a claim that contradicts the live stream
/// is the bug this function exists to catch.
pub(crate) fn admit_capture_start(
    kind: &str,
    running: bool,
    active_session: Option<&str>,
    requested_session: Option<&str>,
    active_device: Option<&str>,
    requested_device: Option<&str>,
) -> CaptureStartAdmission {
    if !running {
        return CaptureStartAdmission::Spawn;
    }
    if let Some(requested) = requested_session {
        match active_session {
            Some(active) if active != requested => {
                return CaptureStartAdmission::Conflict(format!(
                    "{kind} capture is already streaming into session {active}; refusing to \
                     re-point it at session {requested} while it runs. Stop the current \
                     recording first."
                ));
            }
            // The helper is alive but the supervisor has no session recorded
            // (only reachable if a previous start raced a stop). Refusing is
            // the safe direction: adopting the claim would silently relabel an
            // in-flight stream.
            None => {
                return CaptureStartAdmission::Conflict(format!(
                    "{kind} capture is already running without a recorded session; refusing to \
                     adopt session {requested}. Stop the current recording first."
                ));
            }
            Some(_) => {}
        }
    }
    // Device is only meaningful for mic capture; system audio always passes
    // None for both and this comparison is trivially satisfied.
    if requested_device.is_some() && requested_device != active_device {
        return CaptureStartAdmission::Conflict(format!(
            "{kind} capture is already running on input {:?}; refusing to switch to {:?} \
             mid-stream. Stop the current recording first.",
            active_device.unwrap_or("(default)"),
            requested_device.unwrap_or("(default)"),
        ));
    }
    CaptureStartAdmission::AlreadyRunning
}

/// Shows the HUD and focuses it. `show()` alone leaves a minimised Windows window minimised.
pub(crate) fn reveal_window(window: &tauri::WebviewWindow) {
    #[cfg(target_os = "windows")]
    let _ = window.unminimize();
    let _ = window.show();
    let _ = window.set_focus();
}

#[tauri::command]
pub(crate) fn get_sidecar_config(state: State<SidecarState>) -> SidecarConfig {
    SidecarConfig {
        port: state.port,
        token: state.token.clone(),
        speech_not_included: crate::supervisor::SPEECH_NOT_INCLUDED
            .load(std::sync::atomic::Ordering::SeqCst),
    }
}

/// V30: deep-link to System Settings > Privacy & Security > Screen Recording,
/// for the frontend's "grant permission" affordance. (The helper itself also
/// triggers the native one-time prompt via CGRequestScreenCaptureAccess on
/// first run — this command is the manual re-entry point after a denial.)
#[tauri::command]
pub(crate) fn open_screen_recording_settings() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let result = Command::new("open")
        .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture")
        .spawn();
    #[cfg(target_os = "windows")]
    // 2026-08-23: was ms-settings:privacy-microphone — a copy-paste from the
    // mic shortcut that sent Windows users to the wrong pane.
    let result = Command::new("explorer.exe")
        .arg("ms-settings:privacy-graphicscaptureprogrammatic")
        .spawn();
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    return result
        .map(|_| ())
        .map_err(|e| format!("failed to open privacy settings: {e}"));
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    Err("privacy settings shortcut is unavailable on this platform".into())
}

#[tauri::command]
pub(crate) fn open_microphone_settings() -> Result<(), String> {
    #[cfg(target_os = "macos")]
    let result = Command::new("open")
        .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone")
        .spawn();
    #[cfg(target_os = "windows")]
    let result = Command::new("explorer.exe")
        .arg("ms-settings:privacy-microphone")
        .spawn();
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    return result
        .map(|_| ())
        .map_err(|e| format!("failed to open microphone settings: {e}"));
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    Err("microphone settings shortcut is unavailable on this platform".into())
}

/// Start the driverless system-audio capture helper (system/speaker source —
/// Online mode, and Meeting mode's dual capture since U1). Idempotent: a
/// no-op if it is already running.
#[tauri::command]
pub(crate) fn start_system_audio(
    app: tauri::AppHandle,
    state: State<SidecarState>,
    updates: State<crate::update_guard::UpdateActivitySources>,
    session_id: Option<String>,
) -> Result<(), String> {
    #[cfg(feature = "isolated-replay")]
    if crate::acceptance_file_capture() {
        return Err("System audio is disabled during file acceptance".into());
    }
    ensure_recording_allowed()?;
    // The shared Rust authority serializes Idle -> capture-starting against
    // Idle -> update-installing. Acquire it before touching spawn identity,
    // restart budget, should_run, or either child slot.
    let _update_exclusion = updates
        .reserve_capture_start()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    // MX.004: withdraw the updater's IPC surface for the duration of the
    // session. Runs on return, once the helper has actually been spawned and
    // the audiocap lock is free again, so the reconcile sees the live child.
    let _defer_updates = reconcile_updater_plugin_on_exit(&app);
    let mut guard = state
        .audiocap
        .lock()
        .map_err(|_| "audiocap lock".to_string())?;
    capture_start_not_stopping(&state.system_sup)?;
    capture_start_not_stopping(&state.names_sup)?;
    // F-25: decide before short-circuiting. The old code returned Ok(()) here
    // without ever reaching the `last_session_id` write below, so a second
    // start under a new session id left the helper streaming under the old one.
    // A failed poll does not release custody of the original child.
    let running = capture_start_slot_running(guard.as_mut().map(|child| child.try_wait()))
        .map_err(|error| format!("failed to inspect system-audio capture: {error}"))?;
    let active_session = state
        .system_sup
        .last_session_id
        .lock()
        .ok()
        .and_then(|value| value.clone());
    match admit_capture_start(
        "system-audio",
        running,
        active_session.as_deref(),
        session_id.as_deref(),
        None,
        None,
    ) {
        CaptureStartAdmission::AlreadyRunning => return Ok(()),
        CaptureStartAdmission::Conflict(reason) => return Err(reason),
        CaptureStartAdmission::Spawn => {}
    }
    *state.system_sup.last_err.lock().unwrap() = None;
    *state.system_sup.consecutive_crashes.lock().unwrap() = 0;
    *state.system_sup.last_session_id.lock().unwrap() = session_id.clone();
    *state
        .capture_session
        .lock()
        .map_err(|_| "capture session lock")? = session_id.clone();
    *state.system_sup.stream_epoch.lock().unwrap() = 0;
    state
        .system_sup
        .respawn_pending
        .store(false, Ordering::SeqCst);
    state.system_sup.should_run.store(true, Ordering::SeqCst);
    match spawn_audiocap(
        &state.token,
        state.port,
        session_id.as_deref(),
        0,
        Arc::clone(&state.system_sup.last_err),
    ) {
        Some(c) => {
            *guard = Some(c);
            // Stop may have requested custody while startup held this lock.
            // Retain the newly admitted child; do not report a successful Start.
            capture_start_not_stopping(&state.system_sup)?;
            *state.system_sup.healthy_since.lock().unwrap() = Some(Instant::now());
            // V30 (flag-gated, best-effort): the screen-OCR name helper rides
            // along with system-audio capture — an online/dual meeting is the
            // only time meeting-app names are on screen. Failure to spawn is
            // logged, never an error: names are a bonus, audio is the product.
            if crate::paths::screen_names_enabled() {
                if let Ok(mut sn) = state.screen_names.lock() {
                    capture_start_not_stopping(&state.system_sup)?;
                    capture_start_not_stopping(&state.names_sup)?;
                    // Names are optional, but an unobserved child is still owned.
                    let available = matches!(
                        capture_start_slot_running(sn.as_mut().map(|child| child.try_wait())),
                        Ok(false)
                    );
                    if available {
                        *state.names_sup.last_session_id.lock().unwrap() = session_id.clone();
                        *state.names_sup.stream_epoch.lock().unwrap() = 0;
                        *sn = spawn_screen_names(
                            &state.token,
                            state.port,
                            Arc::clone(&state.system_sup.last_err),
                        );
                        capture_start_not_stopping(&state.system_sup)?;
                        capture_start_not_stopping(&state.names_sup)?;
                    }
                }
            }
            Ok(())
        }
        None => {
            state.system_sup.should_run.store(false, Ordering::SeqCst);
            let (code, reason) = take_capture_start_error(&state.system_sup);
            record_capture_incident(
                CaptureIncident::new("helper_start", "failed")
                    .source("system")
                    .session(session_id.as_deref())
                    .epochs(0, None)
                    .error(code, incident_capture_reason(code, &reason))
                    .restart_budget(0, 0),
            );
            if code == -2 {
                Err(reason)
            } else {
                Err("failed to start system-audio capture".into())
            }
        }
    }
}

/// Stop the system-audio capture helper (back to mic, or on stop/quit).
// Windows waits longer for Stop (CAPTURE_STOP_BUDGET), so it runs off the window thread.
#[cfg_attr(target_os = "windows", tauri::command(async))]
#[cfg_attr(not(target_os = "windows"), tauri::command)]
pub(crate) fn stop_system_audio(
    app: tauri::AppHandle,
    state: State<SidecarState>,
) -> Result<(), String> {
    // MX.004: capture stopping is a *candidate* for restoring the updater, not
    // a guarantee — the session is typically `sealed`/`finalizing` on disk at
    // this point, and the reconcile will keep updates withdrawn until the
    // post-jobs have drained.
    let _defer_updates = reconcile_updater_plugin_on_exit(&app);
    #[cfg(windows)]
    let _stopping = StopInFlight::begin(&state, false, true);
    stop_owned_captures(&state, false, true, None)
}

/// Start the native mic-capture helper (Presentation and Meeting modes' audio
/// source). `device` is an input device name (or substring, e.g. "BlackHole")
/// for Meeting mode's fallback path; omit/None for the default (physical)
/// input, used by Presentation mode and Meeting mode's dual-capture path.
/// Idempotent: a no-op if it is already running.
#[tauri::command]
pub(crate) fn start_mic_capture(
    app: tauri::AppHandle,
    state: State<SidecarState>,
    updates: State<crate::update_guard::UpdateActivitySources>,
    device: Option<String>,
    session_id: Option<String>,
) -> Result<(), String> {
    ensure_recording_allowed()?;
    // See start_system_audio. Dual-lane starts may each hold a logical capture
    // reservation; an updater cannot enter until both have either installed
    // their helper or failed, and then native child/lifecycle observation is
    // authoritative.
    let _update_exclusion = updates
        .reserve_capture_start()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    // MX.004: see start_system_audio — mic capture is the other way a session
    // goes live, so it withdraws the updater's IPC surface identically.
    let _defer_updates = reconcile_updater_plugin_on_exit(&app);
    let mut guard = state
        .mic_capture
        .lock()
        .map_err(|_| "mic_capture lock".to_string())?;
    capture_start_not_stopping(&state.mic_sup)?;
    // F-25 (the concrete data-corruption case the audit reproduced): this
    // short-circuit used to run before the `last_session_id` write below, so a
    // double-press of Record left this helper tagging frames with session A
    // while the sidecar had already opened session B.
    // Refuse before changing identity or replacing an unobserved child.
    let running = capture_start_slot_running(guard.as_mut().map(|child| child.try_wait()))
        .map_err(|error| format!("failed to inspect mic capture: {error}"))?;
    let (active_session, active_device) = {
        let session = state
            .mic_sup
            .last_session_id
            .lock()
            .ok()
            .and_then(|value| value.clone());
        let device = state
            .mic_sup
            .last_device
            .lock()
            .ok()
            .and_then(|value| value.clone());
        (session, device)
    };
    match admit_capture_start(
        "mic",
        running,
        active_session.as_deref(),
        session_id.as_deref(),
        active_device.as_deref(),
        device.as_deref(),
    ) {
        CaptureStartAdmission::AlreadyRunning => return Ok(()),
        CaptureStartAdmission::Conflict(reason) => return Err(reason),
        CaptureStartAdmission::Spawn => {}
    }
    *state.mic_sup.last_err.lock().unwrap() = None;
    *state.mic_sup.consecutive_crashes.lock().unwrap() = 0;
    *state.mic_sup.last_device.lock().unwrap() = device.clone();
    *state.mic_sup.last_session_id.lock().unwrap() = session_id.clone();
    *state
        .capture_session
        .lock()
        .map_err(|_| "capture session lock")? = session_id.clone();
    *state.mic_sup.stream_epoch.lock().unwrap() = 0;
    state.mic_sup.respawn_pending.store(false, Ordering::SeqCst);
    state.mic_sup.should_run.store(true, Ordering::SeqCst);
    match spawn_mic_capture(
        &state.token,
        state.port,
        device.as_deref(),
        session_id.as_deref(),
        0,
        Arc::clone(&state.mic_sup.last_err),
    ) {
        Some(c) => {
            *guard = Some(c);
            capture_start_not_stopping(&state.mic_sup)?;
            *state.mic_sup.healthy_since.lock().unwrap() = Some(Instant::now());
            Ok(())
        }
        None => {
            state.mic_sup.should_run.store(false, Ordering::SeqCst);
            let (code, reason) = take_capture_start_error(&state.mic_sup);
            record_capture_incident(
                CaptureIncident::new("helper_start", "failed")
                    .source("mic")
                    .session(session_id.as_deref())
                    .epochs(0, None)
                    .error(code, incident_capture_reason(code, &reason))
                    .restart_budget(0, 0),
            );
            if code == -2 {
                Err(reason)
            } else {
                Err("failed to start mic capture".into())
            }
        }
    }
}

/// Stop the native mic-capture helper (on Stop, mode switch, or quit).
#[cfg_attr(target_os = "windows", tauri::command(async))]
#[cfg_attr(not(target_os = "windows"), tauri::command)]
pub(crate) fn stop_mic_capture(
    app: tauri::AppHandle,
    state: State<SidecarState>,
) -> Result<(), String> {
    // MX.004: see stop_system_audio — a stop only *offers* to restore updates.
    let _defer_updates = reconcile_updater_plugin_on_exit(&app);
    #[cfg(windows)]
    let _stopping = StopInFlight::begin(&state, true, false);
    stop_owned_captures(&state, true, false, None)
}

// ---------------------------------------------------------------------------
// Failed native-start retirement.
//
// macOS helpers create `<session>/helper-spool` before the sidecar is allowed
// to authorize capture. That ordering is what makes append-before-send safe,
// but it also means a permission/spawn failure can leave an empty UUID-shaped
// directory that the archive mistakes for a meeting. If Start reached the
// sidecar before the failure, the ordinary exact-id Stop seals another empty
// directory a few seconds later.
//
// The abort command below handles both shapes. It stops only helpers whose
// recorded identity equals the supplied UUID, then watches that one directory
// for the sidecar's bounded Stop/finalize transition. It removes files one by
// one only when the shape proves there are zero canonical samples and zero
// user/transcript content. Any non-empty audio/index, transcript, correction,
// unknown file, malformed metadata, symlink, or I/O ambiguity is evidence and
// is retained. There is deliberately no recursive deletion primitive here.
// ---------------------------------------------------------------------------

const ABORT_SESSION_JSON_MAX_BYTES: u64 = 2 * 1024 * 1024;
const ABORT_LEDGER_MAX_BYTES: u64 = 128 * 1024;
const ABORT_CLEANUP_WATCH: Duration = Duration::from_secs(30);
const ABORT_CLEANUP_POLL: Duration = Duration::from_millis(250);
const ABORT_CLEANUP_MISSING_QUIET: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AbortedCaptureDirectoryDecision {
    Missing,
    DeleteBootstrap,
    DeleteTerminal,
    Retry,
    Preserve,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HelperSpoolArtifact {
    Pcm,
    Frames,
    Ledger,
}

fn helper_spool_artifact(name: &str) -> Option<(&'static str, u64, HelperSpoolArtifact)> {
    for source in ["mic", "system"] {
        let prefix = format!("{source}-epoch-");
        let Some(tail) = name.strip_prefix(&prefix) else {
            continue;
        };
        for (suffix, kind) in [
            (".pcm.ledger.json", HelperSpoolArtifact::Ledger),
            (".pcm.frames", HelperSpoolArtifact::Frames),
            (".pcm", HelperSpoolArtifact::Pcm),
        ] {
            if let Some(epoch) = tail.strip_suffix(suffix) {
                if !epoch.is_empty() && epoch.bytes().all(|byte| byte.is_ascii_digit()) {
                    return epoch.parse().ok().map(|value| (source, value, kind));
                }
            }
        }
    }
    None
}

fn read_bounded_json(path: &Path, maximum: u64) -> Option<serde_json::Value> {
    let metadata = std::fs::symlink_metadata(path).ok()?;
    if !metadata.file_type().is_file() || metadata.len() > maximum {
        return None;
    }
    let file = std::fs::File::open(path).ok()?;
    serde_json::from_reader(file).ok()
}

fn json_zero(value: &serde_json::Value, key: &str) -> bool {
    value.get(key).and_then(serde_json::Value::as_u64) == Some(0)
}

fn empty_helper_ledger(path: &Path, session_id: &str, source: &str, stream_epoch: u64) -> bool {
    let Some(value) = read_bounded_json(path, ABORT_LEDGER_MAX_BYTES) else {
        return false;
    };
    value.get("session_id").and_then(serde_json::Value::as_str) == Some(session_id)
        && value.get("source").and_then(serde_json::Value::as_str) == Some(source)
        && value
            .get("stream_epoch")
            .and_then(serde_json::Value::as_u64)
            == Some(stream_epoch)
        && json_zero(&value, "durable_sample_count")
        && json_zero(&value, "durable_byte_count")
        && json_zero(&value, "frame_count")
        && json_zero(&value, "network_emitted_sequence")
        && json_zero(&value, "network_emitted_sample_end")
        && json_zero(&value, "network_acknowledged_sample_end")
}

fn helper_spool_is_proven_empty(path: &Path, session_id: &str) -> bool {
    let Ok(metadata) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !metadata.file_type().is_dir() {
        return false;
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    for entry in entries {
        let Ok(entry) = entry else {
            return false;
        };
        let Ok(metadata) = entry.metadata_no_follow() else {
            return false;
        };
        if !metadata.file_type().is_file() {
            return false;
        }
        let name = entry.file_name().to_string_lossy().to_string();
        let Some((source, epoch, kind)) = helper_spool_artifact(&name) else {
            // Unknown/temporary evidence is retained. Cleanup is optional;
            // preservation under ambiguity is not.
            return false;
        };
        match kind {
            HelperSpoolArtifact::Pcm | HelperSpoolArtifact::Frames if metadata.len() != 0 => {
                return false
            }
            HelperSpoolArtifact::Ledger
                if !empty_helper_ledger(&entry.path(), session_id, source, epoch) =>
            {
                return false
            }
            _ => {}
        }
    }
    true
}

fn session_counts_are_zero(value: &serde_json::Value, session_id: &str) -> bool {
    if value.get("session_id").and_then(serde_json::Value::as_str) != Some(session_id) {
        return false;
    }
    let Some(counts) = value
        .get("channel_sample_counts")
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    !counts.is_empty() && counts.values().all(|count| count.as_u64() == Some(0))
}

fn inspect_aborted_capture_path(
    session: &Path,
    session_id: &str,
) -> AbortedCaptureDirectoryDecision {
    let metadata = match std::fs::symlink_metadata(session) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return AbortedCaptureDirectoryDecision::Missing;
        }
        Err(_) => return AbortedCaptureDirectoryDecision::Retry,
    };
    if !metadata.file_type().is_dir() {
        return AbortedCaptureDirectoryDecision::Preserve;
    }

    let state_path = session.join("session.json");
    let mut saw_state = false;
    let mut saw_helper_spool = false;
    let mut saw_sidecar_root_artifact = false;
    let entries = match std::fs::read_dir(session) {
        Ok(entries) => entries,
        Err(_) => return AbortedCaptureDirectoryDecision::Retry,
    };
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(_) => return AbortedCaptureDirectoryDecision::Retry,
        };
        let name = entry.file_name().to_string_lossy().to_string();
        let metadata = match entry.metadata_no_follow() {
            Ok(metadata) => metadata,
            Err(_) => return AbortedCaptureDirectoryDecision::Retry,
        };
        match name.as_str() {
            "helper-spool" => {
                if !metadata.file_type().is_dir()
                    || !helper_spool_is_proven_empty(&entry.path(), session_id)
                {
                    return AbortedCaptureDirectoryDecision::Preserve;
                }
                saw_helper_spool = true;
            }
            "session.json" => {
                if !metadata.file_type().is_file() {
                    return AbortedCaptureDirectoryDecision::Preserve;
                }
                saw_state = true;
            }
            // The recorder creates these at Start. They are content files, so
            // even one byte is enough to preserve the session.
            "transcript.txt" | "utterances.jsonl" | "corrections.jsonl" | "mic.pcm"
            | "system.pcm" => {
                if !metadata.file_type().is_file() || metadata.len() != 0 {
                    return AbortedCaptureDirectoryDecision::Preserve;
                }
                saw_sidecar_root_artifact = true;
            }
            // State transitions are metadata, not meeting content. The state
            // manifest below is the authority for whether this is terminal.
            "events.jsonl" => {
                if !metadata.file_type().is_file() {
                    return AbortedCaptureDirectoryDecision::Preserve;
                }
                saw_sidecar_root_artifact = true;
            }
            // Atomic session-state publication can expose this name briefly.
            "session.json.tmp" => return AbortedCaptureDirectoryDecision::Retry,
            _ => return AbortedCaptureDirectoryDecision::Preserve,
        }
    }
    if !saw_state {
        return if saw_sidecar_root_artifact {
            // The sidecar is between claiming the native bootstrap and
            // publishing session.json. Its root descriptors may still be
            // open; wait for a terminal manifest rather than quarantining it.
            AbortedCaptureDirectoryDecision::Retry
        } else if saw_helper_spool {
            AbortedCaptureDirectoryDecision::DeleteBootstrap
        } else {
            AbortedCaptureDirectoryDecision::Preserve
        };
    }
    let Some(state) = read_bounded_json(&state_path, ABORT_SESSION_JSON_MAX_BYTES) else {
        return AbortedCaptureDirectoryDecision::Retry;
    };
    if !session_counts_are_zero(&state, session_id) {
        return AbortedCaptureDirectoryDecision::Preserve;
    }
    match state
        .get("lifecycle_state")
        .and_then(serde_json::Value::as_str)
    {
        Some("complete" | "complete_degraded" | "failed") => {
            AbortedCaptureDirectoryDecision::DeleteTerminal
        }
        Some("starting" | "recording" | "quiescing" | "sealed" | "finalizing") => {
            AbortedCaptureDirectoryDecision::Retry
        }
        _ => AbortedCaptureDirectoryDecision::Preserve,
    }
}

fn inspect_aborted_capture_directory(
    base: &Path,
    session_id: &str,
) -> AbortedCaptureDirectoryDecision {
    inspect_aborted_capture_path(&base.join(session_id), session_id)
}

fn restore_quarantined_capture_directory(quarantine: &Path, original: &Path) {
    if std::fs::symlink_metadata(original).is_err() {
        let _ = std::fs::rename(quarantine, original);
    }
}

/// Move the exact candidate out of the live session namespace before any
/// unlink. This is the TOCTOU boundary: a late path-based writer now targets a
/// newly-created original path, while an already-open descriptor follows the
/// quarantined inode and is observed by the mandatory second inspection.
fn quarantine_proven_empty_capture_directory<F>(
    base: &Path,
    session_id: &str,
    after_rename: F,
) -> bool
where
    F: FnOnce(&Path),
{
    if !matches!(
        inspect_aborted_capture_directory(base, session_id),
        AbortedCaptureDirectoryDecision::DeleteBootstrap
            | AbortedCaptureDirectoryDecision::DeleteTerminal
    ) {
        return false;
    }
    let original = base.join(session_id);
    let quarantine = base.join(format!(
        ".capture-abort-{session_id}-{}",
        uuid::Uuid::new_v4()
    ));
    if std::fs::rename(&original, &quarantine).is_err() {
        return false;
    }
    after_rename(&quarantine);
    if !matches!(
        inspect_aborted_capture_path(&quarantine, session_id),
        AbortedCaptureDirectoryDecision::DeleteBootstrap
            | AbortedCaptureDirectoryDecision::DeleteTerminal
    ) {
        // Evidence appeared after the first inspection. Put it back under its
        // original name when possible; if a queued sidecar Start already
        // recreated that name, retain the quarantine intact for forensics.
        restore_quarantined_capture_directory(&quarantine, &original);
        return false;
    }

    let Ok(entries) = std::fs::read_dir(&quarantine) else {
        restore_quarantined_capture_directory(&quarantine, &original);
        return false;
    };
    let mut root_files = Vec::new();
    let mut spool = None;
    for entry in entries {
        let Ok(entry) = entry else {
            restore_quarantined_capture_directory(&quarantine, &original);
            return false;
        };
        if entry.file_name().to_string_lossy() == "helper-spool" {
            spool = Some(entry.path());
        } else {
            root_files.push(entry.path());
        }
    }
    if let Some(spool) = spool {
        let Ok(entries) = std::fs::read_dir(&spool) else {
            restore_quarantined_capture_directory(&quarantine, &original);
            return false;
        };
        for entry in entries {
            let Ok(entry) = entry else {
                restore_quarantined_capture_directory(&quarantine, &original);
                return false;
            };
            // The quarantine has no legitimate owner. Re-check every exact
            // artifact immediately before unlink anyway; a late descriptor
            // write is evidence, never cleanup fodder.
            let name = entry.file_name().to_string_lossy().to_string();
            let Some((source, epoch, kind)) = helper_spool_artifact(&name) else {
                restore_quarantined_capture_directory(&quarantine, &original);
                return false;
            };
            let Ok(metadata) = entry.metadata_no_follow() else {
                restore_quarantined_capture_directory(&quarantine, &original);
                return false;
            };
            let empty = metadata.file_type().is_file()
                && match kind {
                    HelperSpoolArtifact::Pcm | HelperSpoolArtifact::Frames => metadata.len() == 0,
                    HelperSpoolArtifact::Ledger => {
                        empty_helper_ledger(&entry.path(), session_id, source, epoch)
                    }
                };
            if !empty || std::fs::remove_file(entry.path()).is_err() {
                restore_quarantined_capture_directory(&quarantine, &original);
                return false;
            }
        }
        if std::fs::remove_dir(&spool).is_err() {
            restore_quarantined_capture_directory(&quarantine, &original);
            return false;
        }
    }
    for path in root_files {
        // A complete second tree inspection already admitted only exact root
        // names. Re-check content-bearing files at the unlink boundary.
        let name = path
            .file_name()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        let Ok(metadata) = std::fs::symlink_metadata(&path) else {
            restore_quarantined_capture_directory(&quarantine, &original);
            return false;
        };
        if !metadata.file_type().is_file()
            || (matches!(
                name,
                "transcript.txt"
                    | "utterances.jsonl"
                    | "corrections.jsonl"
                    | "mic.pcm"
                    | "system.pcm"
            ) && metadata.len() != 0)
        {
            restore_quarantined_capture_directory(&quarantine, &original);
            return false;
        }
        if std::fs::remove_file(path).is_err() {
            restore_quarantined_capture_directory(&quarantine, &original);
            return false;
        }
    }
    if std::fs::remove_dir(&quarantine).is_err() {
        restore_quarantined_capture_directory(&quarantine, &original);
        return false;
    }
    if let Ok(parent) = std::fs::File::open(base) {
        let _ = parent.sync_all();
    }
    true
}

fn remove_proven_empty_capture_directory(base: &Path, session_id: &str) -> bool {
    quarantine_proven_empty_capture_directory(base, session_id, |_| {})
}

fn schedule_aborted_capture_cleanup(base: PathBuf, session_id: String) {
    std::thread::spawn(move || {
        let deadline = Instant::now() + ABORT_CLEANUP_WATCH;
        let mut missing_since: Option<Instant> = None;
        while Instant::now() < deadline {
            match inspect_aborted_capture_directory(&base, &session_id) {
                AbortedCaptureDirectoryDecision::DeleteBootstrap
                | AbortedCaptureDirectoryDecision::DeleteTerminal => {
                    let _ = remove_proven_empty_capture_directory(&base, &session_id);
                    // Keep watching briefly: a queued sidecar Start can race a
                    // bootstrap deletion, recreate the same exact UUID, then
                    // process the already-queued exact Stop.
                    missing_since = None;
                }
                AbortedCaptureDirectoryDecision::Missing => {
                    let since = missing_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= ABORT_CLEANUP_MISSING_QUIET {
                        return;
                    }
                }
                AbortedCaptureDirectoryDecision::Retry => missing_since = None,
                AbortedCaptureDirectoryDecision::Preserve => return,
            }
            std::thread::sleep(ABORT_CLEANUP_POLL);
        }
    });
}

/// Abort one start attempt without touching any helper owned by another UUID.
/// The frontend still sends the sidecar's exact-id `stop` after this returns;
/// the cleanup watcher accounts for both the pre-sidecar bootstrap and the
/// terminal empty session that exact Stop may produce.
#[tauri::command]
pub(crate) fn abort_capture_start(
    app: tauri::AppHandle,
    state: State<SidecarState>,
    session_id: String,
) -> Result<(), String> {
    let parsed = uuid::Uuid::parse_str(&session_id)
        .map_err(|error| format!("invalid capture session ID: {error}"))?;
    let session_id = parsed.to_string();
    let _defer_updates = reconcile_updater_plugin_on_exit(&app);
    stop_owned_captures(&state, true, true, Some(&session_id))?;
    // The owned helper stops above determine this command's outcome. Archive
    // cleanup is optional: refusing its root must not report unsafe native
    // retirement to the HUD after those stops already succeeded.
    match recordings_dir() {
        Ok(base) => schedule_aborted_capture_cleanup(base, session_id),
        Err(error) => eprintln!("[tauri] aborted capture cleanup skipped: {error}"),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// F-20 (QA audit 2026-08-08): a native contract for closing the window while a
// recording is live.
//
// There was no `CloseRequested` handler anywhere in `src-tauri`. The HUD's X
// button called `closeWindow()` unconditionally, the window closed, and the
// only cleanup that ever ran was `RunEvent::Exit` — which kills the sidecar and
// both capture helpers outright. Mid-meeting that is a teardown with no stop,
// no EOS, and no seal: the audio that was being captured is orphaned in
// whatever lifecycle state the sidecar last wrote. Meanwhile the *other* way to
// end a recording (the Footer's Stop button) has an elaborate stop-and-seal
// guard, so the two exits from the same state behaved completely differently.
//
// The contract added here:
//   * `CloseRequested` while a session is live/finalizing → the close is
//     prevented and a `close-requested` event is emitted for the frontend to
//     run its stop-and-seal flow (the confirm UI is the frontend agent's half);
//   * `confirm_close_window` is how the frontend says "sealing finished" or
//     "the user chose to discard" — only then does the window actually close;
//   * `cancel_close_window` resets the prompt if the user backs out;
//   * pressing X repeatedly is the escape hatch if the frontend never answers,
//     so a wedged renderer cannot make the window unclosable. It is deliberately
//     press-count-based rather than time-based: a slow user must never lose a
//     recording just for thinking about it, but three further deliberate presses
//     are unambiguous intent.
// ---------------------------------------------------------------------------

/// Further close presses, after the first prompt, that force the window shut.
pub(crate) const CLOSE_FORCE_PRESSES: u32 = 3;

/// What a close request should do right now.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CloseDecision {
    /// Nothing to protect (or the frontend already confirmed): let it close.
    Allow,
    /// A session is live: prevent the close and ask the frontend to seal.
    HoldForSeal,
    /// The user kept pressing while the prompt was up and nothing answered:
    /// close anyway rather than trapping them in the app.
    ForceAfterRepeatedPresses,
}

/// The pure rule. Kept free of Tauri types so every branch is unit-testable
/// without a window, a webview, or a live recording.
pub(crate) fn close_decision(
    confirmed: bool,
    session_state: Option<&str>,
    presses_since_prompt: u32,
) -> CloseDecision {
    if confirmed {
        return CloseDecision::Allow;
    }
    let blocking = session_state
        .is_some_and(|state| crate::update_guard::BLOCKING_SESSION_STATES.contains(&state));
    if !blocking {
        return CloseDecision::Allow;
    }
    if presses_since_prompt >= CLOSE_FORCE_PRESSES {
        return CloseDecision::ForceAfterRepeatedPresses;
    }
    CloseDecision::HoldForSeal
}

fn close_decision_from_observation(
    confirmed: bool,
    observation: Result<Option<&str>, &str>,
    presses_since_prompt: u32,
) -> CloseDecision {
    match observation {
        Ok(state) => close_decision(confirmed, state, presses_since_prompt),
        Err(_) if confirmed => CloseDecision::Allow,
        Err(_) if presses_since_prompt >= CLOSE_FORCE_PRESSES => {
            CloseDecision::ForceAfterRepeatedPresses
        }
        Err(_) => CloseDecision::HoldForSeal,
    }
}

/// Backend state for the close handshake. Managed as Tauri state so the window
/// event handler and the two commands below share one set of facts.
#[derive(Default)]
pub(crate) struct CloseGuard {
    /// Set by `confirm_close_window`; makes the next close unconditional.
    confirmed: std::sync::atomic::AtomicBool,
    /// How many close requests have arrived since the prompt went up. 0 means
    /// no prompt is outstanding.
    presses: std::sync::atomic::AtomicU32,
}

impl CloseGuard {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn pending(&self) -> bool {
        self.presses.load(Ordering::SeqCst) > 0
    }

    fn reset(&self) {
        self.confirmed.store(false, Ordering::SeqCst);
        self.presses.store(0, Ordering::SeqCst);
    }
}

/// How many further close presses remain before the force path triggers,
/// given the count observed at the start of the current press.
///
/// The forcing press is the one whose *pre-increment* count has reached
/// `CLOSE_FORCE_PRESSES`, i.e. press number `CLOSE_FORCE_PRESSES + 1`. Pure so
/// the off-by-one lives somewhere it can be pinned by a test rather than
/// somewhere it silently mis-labels a button in the confirm dialog.
pub(crate) fn presses_until_force(presses_before_this_one: u32) -> u32 {
    CLOSE_FORCE_PRESSES.saturating_sub(presses_before_this_one)
}

/// Payload the frontend receives on `close-requested`.
#[derive(Clone, serde::Serialize)]
pub(crate) struct CloseRequestedEvent {
    pub(crate) close_generation: u64,
    /// The blocking lifecycle state observed by the backend
    /// (`recording`/`sealed`/`finalizing`/…) — not a renderer-supplied value.
    pub(crate) session_state: String,
    /// Root resolution failed; no idle/recording claim can be made from disk.
    pub(crate) observation_error: Option<String>,
    /// How many more X presses will force the window shut regardless.
    pub(crate) presses_until_force: u32,
}

const MAX_CLOSE_GENERATION: u64 = crate::supervisor::MAX_CLOSE_GENERATION;

fn next_close_prompt(
    state: &SidecarState,
    guard: &CloseGuard,
    expected: Option<u64>,
    presses: u32,
) -> Result<u64, String> {
    // Metadata-only critical section: no Child/OS operation, observer or await
    // holds this lock, so an error outcome cannot strand a confirming phase.
    let mut close = state
        .capture_close
        .lock()
        .map_err(|_| "close admission poisoned")?;
    if expected.is_some_and(|generation| generation != close.generation)
        || (expected.is_none() && close.confirming)
    {
        return Err("stale close generation or confirmation in progress".into());
    }
    close.generation = close
        .generation
        .checked_add(1)
        .filter(|generation| *generation <= MAX_CLOSE_GENERATION)
        .ok_or_else(|| "close generation exhausted".to_string())?;
    close.confirming = false;
    close.accepted = false;
    state.capture_exit_pending.store(true, Ordering::SeqCst);
    guard.confirmed.store(false, Ordering::SeqCst);
    guard.presses.store(presses, Ordering::SeqCst);
    if close.session_id.is_none() {
        close.session_id = state
            .capture_session
            .lock()
            .map_err(|_| "capture session lock")?
            .clone();
    }
    Ok(close.generation)
}

fn transition_close_confirmation(
    state: &SidecarState,
    guard: &CloseGuard,
    generation: u64,
    accept: bool,
) -> Result<(), String> {
    let mut close = state
        .capture_close
        .lock()
        .map_err(|_| "close admission poisoned")?;
    if generation == 0
        || generation != close.generation
        || close.accepted
        || !state.capture_exit_pending.load(Ordering::SeqCst)
        || close.confirming != accept
    {
        return Err("stale close generation or confirmation in progress".into());
    }
    close.confirming = !accept;
    close.accepted = accept;
    guard.confirmed.store(accept, Ordering::SeqCst);
    if accept {
        guard.presses.store(0, Ordering::SeqCst);
    }
    Ok(())
}

/// Windows: a helper that already exited can never finish its retained Stop
/// (each retry re-reads the same exit), which refused every later Stop and every
/// close. A gone process holds nothing, so a later user action drops it. The
/// first Stop still reports the failure, a running helper is still retained, and
/// the seal gate still decides whether Save & close may finish.
#[cfg(any(windows, test))]
fn release_exited_capture_helpers(state: &SidecarState, mic: bool, system: bool) {
    for (selected, slot, sup) in [
        (mic, &state.mic_capture, &state.mic_sup),
        (system, &state.audiocap, &state.system_sup),
        (system, &state.screen_names, &state.names_sup),
    ] {
        // A concurrent Stop still owns its helper between polls.
        let Ok(_operation) = sup.stop_operation.try_lock() else {
            continue;
        };
        if !selected || !sup.stop_requested.load(Ordering::SeqCst) {
            continue;
        }
        // try_lock only, in the Stop poll's order: child slot, then attempt.
        let (Ok(mut child), Ok(mut attempt)) = (slot.try_lock(), sup.stop_attempt.try_lock())
        else {
            continue;
        };
        let exited = child
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(Some(_))));
        if attempt.is_none() || !exited {
            continue;
        }
        *child = None;
        *attempt = None;
        if let Ok(mut session) = sup.last_session_id.try_lock() {
            *session = None;
        }
        sup.stop_requested.store(false, Ordering::SeqCst);
        eprintln!("[tauri] released a capture helper that had already exited after a failed Stop");
    }
}

/// Stop commands running off the window thread. A close must not release a
/// helper under one, or that Stop would report success for an unclean exit.
#[cfg(windows)]
static STOPS_IN_FLIGHT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(windows)]
struct StopInFlight;

#[cfg(windows)]
impl StopInFlight {
    fn begin(state: &SidecarState, mic: bool, system: bool) -> Self {
        release_exited_capture_helpers(state, mic, system);
        STOPS_IN_FLIGHT.fetch_add(1, Ordering::SeqCst);
        Self
    }
}

#[cfg(windows)]
impl Drop for StopInFlight {
    fn drop(&mut self) {
        STOPS_IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(windows)]
fn release_exited_capture_helpers_for_close(state: &SidecarState) {
    if STOPS_IN_FLIGHT.load(Ordering::SeqCst) == 0 {
        release_exited_capture_helpers(state, true, true);
    }
}

/// Keep the existing close/retry surface alive when native custody is not yet
/// released. This is not an additional force-close escape or auto-exit path.
pub(crate) fn hold_capture_stop_close(app: &tauri::AppHandle, error: String) {
    use tauri::{Emitter as _, Manager as _};
    let (Some(guard), Some(state)) = (
        app.try_state::<CloseGuard>(),
        app.try_state::<SidecarState>(),
    ) else {
        return;
    };
    let Ok(generation) = next_close_prompt(&state, &guard, None, 1) else {
        return;
    };
    let _ = app.emit(
        "close-requested",
        CloseRequestedEvent {
            close_generation: generation,
            session_state: "policy_unavailable".into(),
            observation_error: Some(error),
            presses_until_force: CLOSE_FORCE_PRESSES,
        },
    );
    if let Some(window) = app.get_webview_window("main") {
        reveal_window(&window);
    }
}

/// Dock/tray quit and managed OS signals must enter the same Save-and-close
/// handshake as X. Native EOS is not proof that the session sealed.
pub(crate) fn defer_exit_for_session(app: &tauri::AppHandle) -> bool {
    use tauri::{Emitter as _, Manager as _};
    let Some(guard) = app.try_state::<CloseGuard>() else {
        return false;
    };
    if guard.confirmed.load(Ordering::SeqCst) {
        return false;
    }
    let Some(state) = app.try_state::<SidecarState>() else {
        return true;
    };
    if let Err(error) = reserve_capture_close(&state) {
        hold_capture_stop_close(app, error);
        return true;
    }
    let observation = app
        .try_state::<crate::update_guard::UpdateActivitySources>()
        .map(|sources| {
            sources
                .observe_for_close(true)
                .map(|activity| activity.session_state)
        })
        .unwrap_or_else(|| Err("session observation unavailable".into()));
    let observation = close_observation_with_owned_seal(&state, observation, recordings_dir);
    if close_decision_from_observation(
        false,
        observation
            .as_ref()
            .map(|state| state.as_deref())
            .map_err(String::as_str),
        0,
    ) == CloseDecision::Allow
    {
        return false;
    }
    let Ok(generation) = next_close_prompt(&state, &guard, None, 1) else {
        return true;
    };
    let _ = app.emit(
        "close-requested",
        CloseRequestedEvent {
            close_generation: generation,
            session_state: observation
                .as_ref()
                .ok()
                .and_then(|state| state.clone())
                .unwrap_or_else(|| "policy_unavailable".into()),
            observation_error: observation.err(),
            presses_until_force: CLOSE_FORCE_PRESSES,
        },
    );
    if let Some(window) = app.get_webview_window("main") {
        reveal_window(&window);
    }
    true
}

/// The `CloseRequested` handler, wired in `lib.rs`.
///
/// Returns the decision it took so the wiring stays thin and the behavior is
/// observable from tests of the pure rule above.
pub(crate) fn handle_close_requested(
    window: &tauri::Window,
    api: &tauri::CloseRequestApi,
) -> CloseDecision {
    use tauri::{Emitter, Manager};
    let app = window.app_handle();
    let Some(guard) = app.try_state::<CloseGuard>() else {
        return CloseDecision::Allow;
    };
    if let Some(state) = app.try_state::<SidecarState>() {
        if reserve_capture_close(&state).is_err()
            || state
                .capture_close
                .try_lock()
                .map_or(true, |close| close.confirming)
        {
            api.prevent_close();
            return CloseDecision::HoldForSeal;
        }
    }
    #[cfg(windows)]
    if let Some(state) = app.try_state::<SidecarState>() {
        release_exited_capture_helpers_for_close(&state);
    }
    if app.try_state::<SidecarState>().is_some_and(|state| {
        state.mic_sup.stop_requested.load(Ordering::SeqCst)
            || state.system_sup.stop_requested.load(Ordering::SeqCst)
            || state.names_sup.stop_requested.load(Ordering::SeqCst)
    }) {
        api.prevent_close();
        hold_capture_stop_close(
            app,
            "Native Stop is unresolved; retry Stop before closing.".into(),
        );
        return CloseDecision::HoldForSeal;
    }
    // Preserve the updater's activity observation, then independently require
    // the exact close-owned session's durable receipt before an idle Allow.
    // Historical failed/corrupt ledgers are not new close receipt obligations.
    let observation = app
        .try_state::<crate::update_guard::UpdateActivitySources>()
        .map(|sources| {
            sources
                .observe_for_close(true)
                .map(|activity| activity.session_state)
        })
        .unwrap_or(Ok(None));
    let observation = match app.try_state::<SidecarState>() {
        Some(state) if !guard.confirmed.load(Ordering::SeqCst) => {
            close_observation_with_owned_seal(&state, observation, recordings_dir)
        }
        _ => observation,
    };
    if let Err(error) = &observation {
        eprintln!("[tauri] close cannot establish session state: {error}");
    }
    let session_state = observation.as_ref().ok().and_then(|state| state.as_deref());

    let presses = guard.presses.load(Ordering::SeqCst);
    let decision = close_decision_from_observation(
        guard.confirmed.load(Ordering::SeqCst),
        observation
            .as_ref()
            .map(|state| state.as_deref())
            .map_err(String::as_str),
        presses,
    );
    match decision {
        CloseDecision::Allow => {
            // Clear any stale prompt count. Otherwise a prompt raised during an
            // earlier meeting would leave the counter part-way to the force
            // threshold, and the FIRST X press of the next meeting could skip
            // straight to an unsealed close.
            guard.presses.store(0, Ordering::SeqCst);
        }
        CloseDecision::ForceAfterRepeatedPresses => {
            eprintln!(
                "[tauri] close forced after {presses} further presses while session state was \
                 {session_state:?}; the recording may not have been sealed"
            );
            // Preserve the existing explicit repeated-X choice across the
            // shared ExitRequested handshake. Unresolved native Stop still
            // overrides this confirmation and keeps original custody.
            let Some(state) = app.try_state::<SidecarState>() else {
                api.prevent_close();
                return CloseDecision::HoldForSeal;
            };
            let Ok(mut close) = state.capture_close.lock() else {
                api.prevent_close();
                return CloseDecision::HoldForSeal;
            };
            close.accepted = true;
            guard.confirmed.store(true, Ordering::SeqCst);
            guard.presses.store(0, Ordering::SeqCst);
        }
        CloseDecision::HoldForSeal => {
            let Some(state) = app.try_state::<SidecarState>() else {
                api.prevent_close();
                return CloseDecision::HoldForSeal;
            };
            let Ok(generation) = next_close_prompt(&state, &guard, None, presses.saturating_add(1))
            else {
                api.prevent_close();
                return CloseDecision::HoldForSeal;
            };
            let payload = CloseRequestedEvent {
                close_generation: generation,
                session_state: session_state.unwrap_or("policy_unavailable").to_string(),
                observation_error: observation.as_ref().err().cloned(),
                presses_until_force: presses_until_force(presses),
            };
            // Emit BEFORE preventing the close. If the renderer cannot be
            // reached there is nobody to run the seal flow, and trapping the
            // user in the app is worse than the unsealed close they explicitly
            // asked for — so in that case the close is simply allowed to
            // proceed. Doing it in this order also avoids having to re-issue a
            // close from inside the close handler.
            match window.emit("close-requested", payload) {
                Ok(()) => {
                    api.prevent_close();
                    println!(
                        "[tauri] close deferred (session state {session_state:?}): asked the HUD \
                         to stop and seal first"
                    );
                }
                Err(error) => {
                    eprintln!(
                        "[tauri] could not ask the HUD to seal before closing ({error}); allowing \
                         the close -- the session may not have been sealed"
                    );
                    return CloseDecision::Allow;
                }
            }
        }
    }
    decision
}

/// The frontend's answer to `close-requested`: sealing finished, or the user
/// chose to discard. Either way the window closes after this returns.
///
/// `discard: true` stops the capture helpers first, so a discarded session ends
/// with the helpers shut down deliberately rather than killed by process exit.
fn close_manifest_is_sealed(value: &serde_json::Value, session_id: &str) -> bool {
    // docs/CONTRACTS "Session seal versus record completeness";
    // SessionRecorder.seal fsyncs PCM before durable transition("sealed").
    // complete_degraded may also follow failed seal; lifecycle/legacy/
    // record_complete alone are NOT proof. Only the producer's post-fsync
    // receipt for this exact recorder incarnation is a positive boundary.
    let Some(incarnation) = value
        .get("recorder_incarnation")
        .and_then(serde_json::Value::as_str)
    else {
        return false;
    };
    if !uuid::Uuid::parse_str(incarnation).is_ok_and(|id| id.to_string() == incarnation) {
        return false;
    }
    let Some(receipt) = value
        .get("audio_seal_receipt")
        .and_then(serde_json::Value::as_object)
    else {
        return false;
    };
    receipt.len() == 3
        && receipt.get("version").and_then(serde_json::Value::as_u64) == Some(1)
        && receipt
            .get("session_id")
            .and_then(serde_json::Value::as_str)
            == Some(session_id)
        && receipt
            .get("recorder_incarnation")
            .and_then(serde_json::Value::as_str)
            == Some(incarnation)
        && value.get("session_id").and_then(serde_json::Value::as_str) == Some(session_id)
        && matches!(
            value
                .get("lifecycle_state")
                .and_then(serde_json::Value::as_str),
            Some("sealed" | "finalizing" | "complete" | "complete_degraded")
        )
}

fn require_owned_session_sealed(root: &Path, session_id: &str) -> Result<(), String> {
    let uuid = uuid::Uuid::parse_str(session_id).map_err(|_| "invalid close-owned session UUID")?;
    if uuid.to_string() != session_id {
        return Err("noncanonical close-owned session UUID".into());
    }
    let path = root.join(session_id).join("session.json");
    // Close alone establishes receipt persistence. Ordinary renderer reads
    // remain read-only and never acquire this additional authority.
    let check = || {
        read_close_manifest_with_barrier(root, &path, |bytes| {
            let value =
                serde_json::from_slice(bytes).map_err(|_| "close session manifest malformed")?;
            if !close_manifest_is_sealed(&value, session_id) {
                return Err("matching session is not durably sealed; wait for Stop/seal before saving and closing".into());
            }
            Ok(())
        })
    };
    #[cfg(windows)]
    crate::platform::close_manifest::retry_collisions(check)?;
    #[cfg(not(windows))]
    {
        let mut check = check;
        check()?;
    }
    Ok(())
}

fn close_observation_with_owned_seal(
    state: &SidecarState,
    observation: Result<Option<String>, String>,
    root: impl FnOnce() -> Result<PathBuf, String>,
) -> Result<Option<String>, String> {
    let observed = observation?;
    if close_decision(false, observed.as_deref(), 0) != CloseDecision::Allow {
        return Ok(observed);
    }
    let (generation, session_id) = {
        let mut close = state
            .capture_close
            .lock()
            .map_err(|_| "close admission poisoned")?;
        if !state.capture_exit_pending.load(Ordering::SeqCst) || close.confirming {
            return Err("close reservation unavailable".into());
        }
        if close.session_id.is_none() {
            close.session_id = state
                .capture_session
                .lock()
                .map_err(|_| "capture session lock")?
                .clone();
        }
        (close.generation, close.session_id.clone())
    };
    let Some(session_id) = session_id else {
        return Ok(observed);
    };
    require_owned_session_sealed(&root()?, &session_id)?;
    let close = state
        .capture_close
        .lock()
        .map_err(|_| "close admission poisoned")?;
    if close.generation != generation
        || close.confirming
        || !state.capture_exit_pending.load(Ordering::SeqCst)
        || close.session_id.as_deref() != Some(session_id.as_str())
    {
        return Err("close reservation or owned session changed".into());
    }
    Ok(observed)
}

fn require_close_session_sealed(
    state: &SidecarState,
    generation: u64,
    root: &Path,
) -> Result<(), String> {
    let session_id = {
        let close = state
            .capture_close
            .lock()
            .map_err(|_| "close admission poisoned")?;
        if close.generation != generation || !close.confirming {
            return Err("stale close generation".into());
        }
        close.session_id.clone().ok_or_else(|| {
            "close session identity unavailable; cannot establish durable seal".to_string()
        })?
    };
    require_owned_session_sealed(root, &session_id)?;
    let close = state
        .capture_close
        .lock()
        .map_err(|_| "close admission poisoned")?;
    if close.generation != generation
        || !close.confirming
        || close.session_id.as_deref() != Some(session_id.as_str())
    {
        return Err("stale close generation or session".into());
    }
    Ok(())
}

#[tauri::command]
pub(crate) fn confirm_close_window(
    app: tauri::AppHandle,
    state: State<SidecarState>,
    guard: State<CloseGuard>,
    generation: u64,
    discard: Option<bool>,
) -> Result<(), String> {
    use tauri::Manager as _;
    transition_close_confirmation(&state, &guard, generation, false)?;
    let saving = !discard.unwrap_or(false);
    if saving {
        if let Err(error) = recordings_dir()
            .and_then(|root| require_close_session_sealed(&state, generation, &root))
        {
            return close_attempt_result(&app, &state, &guard, generation, Err(error));
        }
    }
    // Even an explicit discard cannot turn an uncertain native Stop into a
    // success or drop its retained writer/Child. Retry stays available.
    #[cfg(windows)]
    release_exited_capture_helpers_for_close(&state);
    if let Err(error) = stop_owned_captures(&state, true, true, None) {
        return close_attempt_result(&app, &state, &guard, generation, Err(error));
    }
    if saving {
        if let Err(error) = recordings_dir()
            .and_then(|root| require_close_session_sealed(&state, generation, &root))
        {
            return close_attempt_result(&app, &state, &guard, generation, Err(error));
        }
    }
    if discard.unwrap_or(false) {
        println!("[tauri] close confirmed with discard: capture helpers stopped");
    } else {
        println!("[tauri] close confirmed after the HUD reported sealing complete");
    }
    if let Err(error) = transition_close_confirmation(&state, &guard, generation, true) {
        return close_attempt_result(&app, &state, &guard, generation, Err(error));
    }
    let result = app
        .get_webview_window("main")
        .ok_or_else(|| "main window is gone".to_string())
        .and_then(|window| window.close().map_err(|error| error.to_string()));
    close_attempt_result(&app, &state, &guard, generation, result)
}

fn close_attempt_result(
    app: &tauri::AppHandle,
    state: &SidecarState,
    guard: &CloseGuard,
    generation: u64,
    result: Result<(), String>,
) -> Result<(), String> {
    use tauri::Emitter as _;
    if let Err(error) = &result {
        // A failed window lookup/close must not authorize the next unrelated
        // close. A fresh failure prompt keeps the admission latch; only its
        // exact safe cancellation can reopen Start. Stale completions do not
        // clear a newer prompt or its confirmation.
        if let Ok(next) = record_close_failure(state, guard, generation) {
            let _ = app.emit(
                "close-requested",
                CloseRequestedEvent {
                    close_generation: next,
                    session_state: "policy_unavailable".into(),
                    observation_error: Some(error.clone()),
                    presses_until_force: CLOSE_FORCE_PRESSES,
                },
            );
        }
    }
    result
}

fn record_close_failure(
    state: &SidecarState,
    guard: &CloseGuard,
    generation: u64,
) -> Result<u64, String> {
    next_close_prompt(state, guard, Some(generation), 1)
}

/// The user backed out of the close prompt. Clears the outstanding prompt so
/// the force-close press count starts again from zero next time.
#[tauri::command]
pub(crate) fn cancel_close_window(
    state: State<SidecarState>,
    guard: State<CloseGuard>,
    generation: u64,
) -> Result<(), String> {
    cancel_capture_close(&state, generation, || guard.reset())?;
    Ok(())
}

/// Build the content-free runtime readiness snapshot shared by the Tauri
/// command and the packaged-binary headless release smoke. Keeping one value
/// builder prevents the CI launch path from validating a hand-written shadow
/// of what Settings actually reads.
pub(crate) fn runtime_status_value(
    model_installing: bool,
    asr_runtime_ready: bool,
) -> serde_json::Value {
    let policy = managed_policy();
    let policy_json = match &policy {
        Ok(value) => serde_json::json!({
            "valid": true,
            "path": managed_policy_path(),
            "disable_updater": value.disable_updater,
            "disable_model_downloads": value.disable_model_downloads,
            "disable_diagnostics_export": value.disable_diagnostics_export,
            "require_content_encryption": value.require_content_encryption,
            "recording_enabled": value.recording_enabled,
            "shared_model_root": value.shared_model_root,
            "managed_recordings_root": value.managed_recordings_root,
        }),
        Err(error) => serde_json::json!({
            "valid": false, "path": managed_policy_path(), "error": error,
        }),
    };
    let resources = bundle_resources_dir();
    let root = model_root().ok();
    let active = root
        .as_ref()
        .and_then(|path| model_release_dir(path, "active"));
    let previous = root
        .as_ref()
        .and_then(|path| model_release_dir(path, "previous"));
    let paused = root
        .as_ref()
        .is_some_and(|path| path.join("control/pause").is_file());
    let progress = root
        .as_ref()
        .and_then(|path| std::fs::read_to_string(path.join("control/progress.json")).ok())
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .unwrap_or_else(|| {
            serde_json::json!({
                "phase": "idle", "downloaded_bytes": 0, "total_bytes": 0
            })
        });
    let device_profile = device_profile_status();
    let asr_artifact =
        runtime_profile_artifact_or_dev_default(&device_profile, "asr", "whisper-large-v3-turbo");
    let translation_artifact =
        runtime_profile_artifact_or_dev_default(&device_profile, "translation", "qwen3-8b-ollama");
    let whisper_runtime_artifact = active_profile_runtime_value_or_dev_default(
        &device_profile,
        "runtime_artifact",
        if cfg!(target_os = "windows") {
            "whisper-server-windows-cuda-x64"
        } else {
            ""
        },
    );
    let (update_channel, update_channel_configured) = configured_update_channel();
    // M-69: make the same content-free incident record exported in the
    // diagnostics bundle visible to the Health surface.  Never expose a raw
    // ledger line (or a session id) over IPC; the typed record has already
    // passed the incident log's closed schema/token normalization.
    let (latest_capture_incident, capture_incident_ledger) = incident_ledger_summary();
    serde_json::json!({
        "app_version": crate::display_app_version(),
        "bundled": resources.as_ref().is_some_and(|path| {
            if cfg!(target_os = "windows") {
                path.join("runtime/python/python.exe").is_file()
            } else {
                path.join("runtime/python/bin/python3").is_file()
            }
        }),
        "python_ready": resources.as_ref().is_some_and(|path| {
            if cfg!(target_os = "windows") {
                path.join("runtime/python/python.exe").is_file()
            } else {
                path.join("runtime/python/bin/python3").is_file()
            }
        }),
        "model_manager_ready": resources.as_ref().is_some_and(|path| path.join("sidecar/model_manager.py").is_file()),
        "ollama_ready": resources.as_ref().is_some_and(|path| {
            path.join("ollama").join(executable_file_name("ollama")).is_file()
        }),
        "asr_runtime_ready": asr_runtime_ready,
        "asr_runtime_artifact": whisper_runtime_artifact,
        "active_model_release": active.map(|path| path.display().to_string()),
        "previous_model_release": previous.map(|path| path.display().to_string()),
        "model_installing": model_installing,
        "model_paused": paused,
        "model_progress": progress,
        "model_ready": production_models_ready_for(&asr_artifact, &translation_artifact),
        "platform": std::env::consts::OS,
        "architecture": std::env::consts::ARCH,
        // AUDIT_FINDINGS.md 3.5: the updater's pubkey is still the unreplaced
        // placeholder in every build until the owner completes
        // packaging/KEY_MANAGEMENT.md, so it can never verify a real update.
        // false here means "don't attempt it" regardless of managed_policy.
        "updater_configured": !crate::update_guard::updater_pubkey_is_placeholder(),
        "update_channel": update_channel,
        "update_channel_configured": update_channel_configured,
        "latest_capture_incident": latest_capture_incident.map(|incident| serde_json::json!({
            "ts_unix_ms": incident.ts_unix_ms,
            "event": incident.event,
            "outcome": incident.outcome,
            "source": incident.source,
            "code": incident.code,
            "reason": incident.reason,
        })),
        "capture_incident_ledger": capture_incident_ledger,
        "managed_policy": policy_json,
        "device_profile": device_profile,
    })
}

#[tauri::command(async)]
pub(crate) fn runtime_status(
    app: tauri::AppHandle,
    model_state: State<ModelInstallState>,
    whisper_state: State<WhisperState>,
) -> serde_json::Value {
    // MX.004: this is the app's natural updater tick. `updateManager.ts` calls
    // runtime_status immediately before every check/download/install (to read
    // managed_policy.disable_updater), and the settings + onboarding panels
    // poll it — so reconciling here is what restores the updater's IPC surface
    // once a session has fully finalized, without a dedicated watchdog thread
    // whose only job would be to un-wedge the updater.
    crate::update_guard::reconcile_updater_plugin(&app);
    let asr_runtime_ready = if cfg!(target_os = "windows") {
        whisper_state
            .child
            .try_lock()
            .ok()
            .and_then(|mut guard| {
                // Bind readiness to this same locked original, not a flag
                // sampled before a supervisor could register a replacement.
                if !whisper_state.ready.load(Ordering::SeqCst)
                    || whisper_state.shutting_down.load(Ordering::SeqCst)
                {
                    return Some(false);
                }
                guard.as_mut().map(|child| {
                    matches!(child.process.try_wait(), Ok(None))
                        && crate::network_guard::connect_timeout(
                            &std::net::SocketAddr::from(([127, 0, 0, 1], whisper_state.port)),
                            Duration::from_millis(50),
                        )
                        .is_ok()
                        && !whisper_state.shutting_down.load(Ordering::SeqCst)
                })
            })
            .unwrap_or(false)
    } else {
        true
    };
    runtime_status_value(
        model_state.installing.load(Ordering::SeqCst),
        asr_runtime_ready,
    )
}

#[tauri::command]
pub(crate) async fn model_install_start(
    app: tauri::AppHandle,
    updates: State<'_, crate::update_guard::UpdateActivitySources>,
    state: State<'_, ModelInstallState>,
    sidecar: State<'_, SidecarState>,
) -> Result<serde_json::Value, String> {
    let reservation = updates
        .reserve_model_work()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    let installing = Arc::clone(&state.installing);
    let shutdown = Arc::clone(&sidecar.shutting_down);
    let result = tauri::async_runtime::spawn_blocking(move || {
        let _reservation = reservation;
        run_signed_model_install(&installing, shutdown)
    })
    .await
    .map_err(|error| format!("model installer task failed: {error}"))?;
    // MX.004: `installing` is raised and lowered inside the blocking task, so
    // the *withdrawal* during a model install comes from the runtime_status
    // polling the install UI already does. This call is the matching restore:
    // without it, an install that finishes while nothing polls would leave the
    // updater withdrawn until the next capture stop.
    crate::update_guard::reconcile_updater_plugin(&app);
    result
}

#[tauri::command(async)]
pub(crate) fn model_install_pause(
    updates: State<crate::update_guard::UpdateActivitySources>,
) -> Result<serde_json::Value, String> {
    let _reservation = updates
        .reserve_model_work()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    run_model_manager(&["pause"])
}

#[tauri::command]
pub(crate) async fn model_install_resume(
    updates: State<'_, crate::update_guard::UpdateActivitySources>,
    state: State<'_, ModelInstallState>,
    sidecar: State<'_, SidecarState>,
) -> Result<serde_json::Value, String> {
    if managed_policy()?.disable_model_downloads {
        return Err("model downloads are disabled by your organization's Malbit policy".into());
    }
    let reservation = updates
        .reserve_model_work()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    run_model_manager(&["resume"])?;
    if state.installing.load(Ordering::SeqCst) {
        Ok(serde_json::json!({"status": "resumed"}))
    } else {
        let installing = Arc::clone(&state.installing);
        let shutdown = Arc::clone(&sidecar.shutting_down);
        tauri::async_runtime::spawn_blocking(move || {
            let _reservation = reservation;
            run_signed_model_install(&installing, shutdown)
        })
        .await
        .map_err(|error| format!("model installer task failed: {error}"))?
    }
}

#[tauri::command(async)]
pub(crate) fn model_install_cancel(
    updates: State<crate::update_guard::UpdateActivitySources>,
) -> Result<serde_json::Value, String> {
    let _reservation = updates
        .reserve_model_work()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    run_model_manager(&["cancel"])
}

#[tauri::command(async)]
pub(crate) fn model_restore_previous(
    state: State<ModelInstallState>,
    updates: State<crate::update_guard::UpdateActivitySources>,
) -> Result<serde_json::Value, String> {
    let _reservation = updates
        .reserve_model_work()
        .map_err(|refusal| format!("{}: {}", refusal.code, refusal.reason))?;
    if state.installing.load(Ordering::SeqCst) {
        return Err("cannot restore models while an installation is active".into());
    }
    if runtime_profile() == RuntimeProfile::Strict {
        let profile = device_profile_status();
        let profile_id = selected_profile_id(&profile)
            .map(Ok)
            .unwrap_or_else(|| load_verified_bootstrap_authority().map(|r| r.profile_id))?;
        run_strict_authority_command("restore-previous", &profile_id)
    } else {
        run_model_manager(&["restore-previous"])
    }
}

fn system_command(program: &str, arguments: &[&str]) -> Option<String> {
    Command::new(program)
        .args(arguments)
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
        .filter(|output| !output.is_empty())
}

fn scrub_config(raw: &str) -> serde_json::Value {
    let Ok(serde_json::Value::Object(values)) = serde_json::from_str(raw) else {
        return serde_json::json!({"invalid": true});
    };
    let mut scrubbed = serde_json::Map::new();
    for (key, value) in values {
        let upper = key.to_ascii_uppercase();
        let sensitive = [
            "TOKEN", "SECRET", "PASSWORD", "PRIVATE", "GLOSSARY", "NAME",
            // These values can contain customer/program identity or literal
            // meeting vocabulary even when their keys look like ordinary
            // tuning knobs. Diagnostics need the fact a key is configured,
            // not its prompt/context payload.
            "PROMPT", "CONTEXT", "COMPANY", "PROJECT", "PREPARED",
        ]
        .iter()
        .any(|marker| upper.contains(marker));
        let path_like = value.as_str().is_some_and(looks_like_private_path);
        scrubbed.insert(
            key,
            if sensitive || path_like {
                serde_json::Value::String("<redacted>".into())
            } else {
                value
            },
        );
    }
    serde_json::Value::Object(scrubbed)
}

fn looks_like_private_path(text: &str) -> bool {
    let bytes = text.as_bytes();
    text.starts_with('/')
        || text.starts_with("\\\\")
        || text.contains("/Users/")
        || text.contains("\\Users\\")
        || (bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && matches!(bytes[2], b'\\' | b'/'))
}

#[cfg(target_os = "macos")]
fn diagnostic_os_info() -> serde_json::Value {
    serde_json::json!({
        "family": "macos",
        "version": system_command("/usr/bin/sw_vers", &["-productVersion"]),
        "build": system_command("/usr/bin/sw_vers", &["-buildVersion"]),
        "machine_model": system_command("/usr/sbin/sysctl", &["-n", "hw.model"]),
    })
}

#[cfg(target_os = "windows")]
fn diagnostic_os_info() -> serde_json::Value {
    let native = bundle_resources_dir()
        .map(|root| root.join("helpers/malbit-hardware-inventory.exe"))
        .filter(|path| path.is_file())
        .and_then(|path| {
            crate::platform::no_console_window(&mut Command::new(path))
                .arg("--json")
                .output()
                .ok()
        })
        .filter(|output| output.status.success())
        .and_then(|output| serde_json::from_slice::<serde_json::Value>(&output.stdout).ok())
        .filter(|value| {
            value.get("authority").and_then(serde_json::Value::as_str)
                == Some("windows_native_dxgi_v1")
        });
    serde_json::json!({
        "family": "windows",
        "build": native.as_ref().and_then(|value| value.get("windows_build")),
        "hardware_authority": native.as_ref().and_then(|value| value.get("authority")),
        // A mutable OEM marketing string is not part of hardware admission.
        "machine_model": null,
    })
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn diagnostic_os_info() -> serde_json::Value {
    serde_json::json!({"family": std::env::consts::OS})
}

/// Is `c` part of a script meeting speech is transcribed/translated in
/// (Hangul syllables, Hiragana/Katakana, or CJK Unified Ideographs)? Used by
/// [`redact_cjk_runs`] — any such character reaching a diagnostics export
/// almost certainly came from real transcript/translation content, not
/// structural log scaffolding.
fn is_cjk_char(c: char) -> bool {
    matches!(c as u32, 0xAC00..=0xD7A3 | 0x3040..=0x30FF | 0x4E00..=0x9FFF)
}

/// Collapse every contiguous run of Hangul/Hiragana/Katakana/CJK characters
/// in `line` to a single `<redacted>` marker. A multi-word Korean phrase
/// (space-separated) becomes several `<redacted>` markers rather than one —
/// still zero Hangul left, which is what matters for a diagnostics export.
fn redact_cjk_runs(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if !is_cjk_char(c) {
            out.push(c);
            continue;
        }
        out.push_str("<redacted>");
        while matches!(chars.peek(), Some(next) if is_cjk_char(*next)) {
            chars.next();
        }
    }
    out
}

/// Collapse every quoted span (`'...'` or `"..."`) in `line` to a single
/// `<redacted>` marker. This is what actually strips content-bearing debug
/// prints like sidecar/stt.py's `"[stt] collapsed phrase loop -> {text!r}"`
/// — by the time that f-string reaches a log line, `{text!r}` has already
/// been rendered to a quoted Python repr of the real ASR text, which looks
/// exactly like any other quoted string here. Structural `key=value`
/// telemetry (no quotes) is untouched. A stray apostrophe with no matching
/// close quote on the same line (e.g. "isn't") is left exactly as written —
/// nothing between it and end-of-line is dropped.
fn redact_quoted_payloads(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\'' && c != '"' {
            out.push(c);
            continue;
        }
        let quote = c;
        let mut body = String::new();
        let mut closed = false;
        while let Some(next) = chars.next() {
            if next == '\\' {
                body.push(next);
                if let Some(escaped) = chars.next() {
                    body.push(escaped);
                }
                continue;
            }
            if next == quote {
                closed = true;
                break;
            }
            body.push(next);
        }
        if closed {
            out.push_str("<redacted>");
        } else {
            out.push(quote);
            out.push_str(&body);
        }
    }
    out
}

fn scrub_log(raw: &str) -> String {
    let home = home_dir()
        .map(|path| path.display().to_string())
        .unwrap_or_default();
    raw.lines()
        .map(|line| {
            // Quoted/repr payloads first (a CJK phrase usually lives inside
            // one of these too, e.g. `'회의록 텍스트'`), then any remaining
            // bare CJK run that wasn't quoted at all.
            let redacted = redact_cjk_runs(&redact_quoted_payloads(line));
            if home.is_empty() {
                redacted
            } else {
                redacted.replace(&home, "<home>")
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn session_state_summary() -> Result<serde_json::Value, String> {
    let mut states: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut post_jobs: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    if let Ok(entries) = std::fs::read_dir(recordings_dir()?) {
        for entry in entries.flatten() {
            let path = entry.path().join("session.json");
            let Ok(raw) = std::fs::read_to_string(path) else {
                continue;
            };
            let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
                continue;
            };
            if let Some(state) = value
                .get("lifecycle_state")
                .or_else(|| value.get("state"))
                .and_then(|item| item.as_str())
            {
                *states.entry(state.to_string()).or_default() += 1;
            }
            if let Some(object) = value
                .get("post_jobs")
                .or_else(|| value.get("post_job_status"))
                .and_then(|item| item.as_object())
            {
                for status in object.values().filter_map(|item| item.as_str()) {
                    *post_jobs.entry(status.to_string()).or_default() += 1;
                }
            }
        }
    }
    Ok(
        serde_json::json!({"session_count": states.values().sum::<u64>(), "states": states, "post_jobs": post_jobs}),
    )
}

fn content_free_support_summary(
    build: &SupportBuildIdentity<'_>,
    os: &serde_json::Value,
    pressure: &str,
    available_bytes: Option<u64>,
    latest: Option<&CaptureIncident>,
    ledger: IncidentLedgerSummary,
) -> String {
    let os_family = os
        .get("family")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown");
    let os_version = os
        .get("version")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown");
    let available = available_bytes
        .map(|bytes| format!("{:.1} GiB", bytes as f64 / (1024_f64.powi(3))))
        .unwrap_or_else(|| "unknown".into());
    let latest_line = latest.map_or_else(
        || "none".to_string(),
        |incident| {
            format!(
                "{} / {} / source={} / code={} / reason={}",
                incident.event,
                incident.outcome,
                incident.source.as_deref().unwrap_or("unknown"),
                incident
                    .code
                    .map_or_else(|| "none".into(), |value| value.to_string()),
                incident.reason.as_deref().unwrap_or("none"),
            )
        },
    );
    let source_state = match build.source_dirty {
        Some(true) => "dirty",
        Some(false) => "clean",
        None => "unknown",
    };
    let channel_origin = if build.update_channel_configured {
        "configured"
    } else {
        "default"
    };
    format!(
        "Malbit diagnostic summary\n\
         App version: {}\n\
         Build commit: {}\n\
         Source fingerprint: {}\n\
         Source state: {}\n\
         Update channel: {} ({})\n\
         Platform: {} {} ({})\n\
         Storage: {} ({} available)\n\
         Capture incidents: {} valid, {} rejected\n\
         Latest incident: {}\n\
         Privacy: no transcript, translation, note, audio, device name, or filesystem path included\n\
         Support destination: not configured; share only through your approved support channel",
        crate::display_app_version(),
        build.commit.unwrap_or("unknown"),
        build.source_fingerprint_sha256.unwrap_or("unknown"),
        source_state,
        build.update_channel,
        channel_origin,
        os_family,
        os_version,
        std::env::consts::ARCH,
        pressure,
        available,
        ledger.rows,
        ledger.malformed_rows,
        latest_line,
    )
}

#[tauri::command]
pub(crate) fn diagnostics_summary(sidecar_state: State<SidecarState>) -> Result<String, String> {
    let _capture_idle = capture_idle_lease(
        &sidecar_state,
        "diagnostics wait until the active meeting is sealed",
    )?;
    let os = diagnostic_os_info();
    let capacity = crate::paths::filesystem_capacity(&recordings_dir()?);
    let (latest, ledger) = incident_ledger_summary();
    Ok(content_free_support_summary(
        &support_build_identity(),
        &os,
        storage_pressure(capacity),
        capacity.map(|(_, available)| available),
        latest.as_ref(),
        ledger,
    ))
}

fn is_raw_incident_ledger_name(name: &str) -> bool {
    name.starts_with("capture-incidents") && name.ends_with(".jsonl")
}

fn copy_scrubbed_logs(destination: &Path) -> Result<usize, String> {
    let Some(root) = application_support_dir().map(|path| path.join("logs")) else {
        return Ok(0);
    };
    let Ok(entries) = std::fs::read_dir(root) else {
        return Ok(0);
    };
    std::fs::create_dir_all(destination).map_err(|error| error.to_string())?;
    let mut count = 0;
    for entry in entries.flatten().take(20) {
        let path = entry.path();
        let name = entry.file_name();
        let name_text = name.to_string_lossy();
        // The incident ledger has a stricter schema and its own parse +
        // re-serialize export path. Never let its raw bytes bypass that path
        // merely because JSONL is also a generic log extension.
        if is_raw_incident_ledger_name(&name_text) {
            continue;
        }
        let allowed = matches!(
            path.extension().and_then(|item| item.to_str()),
            Some("log" | "jsonl" | "crash")
        );
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let small_enough = metadata.len() <= 10 * 1024 * 1024;
        if !allowed || !file_type.is_file() || file_type.is_symlink() || !small_enough {
            continue;
        }
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let Ok(file) = options.open(&path) else {
            continue;
        };
        let mut raw = String::new();
        if file
            .take(10 * 1024 * 1024 + 1)
            .read_to_string(&mut raw)
            .is_err()
            || raw.len() > 10 * 1024 * 1024
        {
            continue;
        }
        let name = sanitize_filename(&name_text);
        std::fs::write(destination.join(name), scrub_log(&raw))
            .map_err(|error| error.to_string())?;
        count += 1;
    }
    Ok(count)
}

#[tauri::command(async)]
pub(crate) fn diagnostics_export(
    destination: String,
    include_content: bool,
    content_confirmation: Option<String>,
    model_state: State<ModelInstallState>,
    sidecar_state: State<SidecarState>,
) -> Result<String, String> {
    if managed_policy()?.disable_diagnostics_export {
        return Err("diagnostics export is disabled by your organization's Malbit policy".into());
    }
    let _capture_idle = capture_idle_lease(
        &sidecar_state,
        "diagnostics export waits until the active meeting is sealed",
    )?;
    if include_content && content_confirmation.as_deref() != Some("INCLUDE_PRIVATE_SESSION_CONTENT")
    {
        return Err("private content requires a separate explicit confirmation".into());
    }
    let output = PathBuf::from(destination);
    if output.extension().and_then(|value| value.to_str()) != Some("zip") {
        return Err("diagnostics destination must end in .zip".into());
    }
    if output.exists() {
        return Err("refusing to overwrite an existing diagnostics file".into());
    }
    let parent = output
        .parent()
        .ok_or_else(|| "diagnostics path has no parent".to_string())?;
    if !parent.is_dir() {
        return Err("diagnostics destination directory does not exist".into());
    }
    #[cfg(target_os = "macos")]
    let (output, held_destination) = {
        let canonical_parent = parent.canonicalize().map_err(|error| error.to_string())?;
        let held = crate::platform::export::ExportDirectory::open(&canonical_parent)
            .map_err(|error| error.to_string())?;
        let leaf = output
            .file_name()
            .ok_or("diagnostics path has no filename")?;
        (canonical_parent.join(leaf), held)
    };
    // MX.003c -- classify+audit the destination before a single byte of the
    // diagnostics bundle is staged. No session_id: a diagnostics bundle
    // belongs to no one meeting.
    authorize_export(
        &sidecar_state.token,
        sidecar_state.port,
        &output.display().to_string(),
        "diagnostics",
        None,
    )?;
    let staging = std::env::temp_dir().join(format!("malbit-diagnostics-{}", uuid::Uuid::new_v4()));
    create_private_diagnostics_dir(&staging)
        .map_err(|error| format!("create diagnostics staging: {error}"))?;
    let result = (|| {
        let config_present = hud_config_path().is_some_and(|path| path.is_file());
        let config = hud_config_path()
            .and_then(|path| std::fs::read_to_string(path).ok())
            .map(|raw| scrub_config(&raw))
            .unwrap_or_else(|| serde_json::json!({}));
        let scrubbed_log_count = copy_scrubbed_logs(&staging.join("scrubbed-logs"))?;
        let incident_ledger = export_scrubbed_incidents(&staging)?;
        let mut private_content_files = 0_usize;
        let mut private_content_sessions = 0_usize;
        if include_content {
            let content_dir = staging.join("explicit-private-content");
            std::fs::create_dir(&content_dir).map_err(|error| error.to_string())?;
            if let Ok(entries) = std::fs::read_dir(recordings_dir()?) {
                for (index, entry) in entries
                    .flatten()
                    .filter(|entry| entry.path().is_dir())
                    .enumerate()
                {
                    let session_out = content_dir.join(format!("session-{index:04}"));
                    let mut wrote_session = false;
                    for file in ["transcript.txt", "corrections.jsonl"] {
                        let source = entry.path().join(file);
                        if source.is_file() {
                            if !wrote_session {
                                std::fs::create_dir(&session_out)
                                    .map_err(|error| error.to_string())?;
                                wrote_session = true;
                                private_content_sessions += 1;
                            }
                            std::fs::copy(source, session_out.join(file))
                                .map_err(|error| error.to_string())?;
                            private_content_files += 1;
                        }
                    }
                }
            }
        }
        let os = diagnostic_os_info();
        let capacity = crate::paths::filesystem_capacity(&recordings_dir()?);
        let (latest_incident, _) = incident_ledger_summary();
        let build = support_build_identity();
        let summary = content_free_support_summary(
            &build,
            &os,
            storage_pressure(capacity),
            capacity.map(|(_, available)| available),
            latest_incident.as_ref(),
            incident_ledger,
        );
        let report = serde_json::json!({
            "schema_version": 2,
            "created_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map(|value| value.as_secs()).unwrap_or(0),
            "app_version": env!("CARGO_PKG_VERSION"),
            "build_identity": build,
            "architecture": std::env::consts::ARCH,
            "os": os,
            "runtime": {
                "bundled_resources": bundle_resources_dir().is_some(),
                "model_installing": model_state.installing.load(Ordering::SeqCst),
                "model_active": model_root().ok().and_then(|root| model_release_dir(&root, "active"))
                    .is_some(),
            },
            "configuration": config,
            "sessions": session_state_summary()?,
            "incident_ledger": incident_ledger,
            "completeness": {
                "configuration": if config_present { "included_scrubbed" } else { "absent" },
                "sessions": "aggregate_only",
                "capture_incidents": if incident_ledger.rows > 0 { "included_scrubbed" } else { "absent" },
                "scrubbed_logs": {"files": scrubbed_log_count},
                "explicit_private_content": {
                    "requested": include_content,
                    "sessions": private_content_sessions,
                    "files": private_content_files,
                },
            },
            "privacy": {
                "content_included": include_content,
                "automatic_upload": false,
                "incident_rows_schema_only": true,
            },
            "support": {"contact_configured": false},
        });
        std::fs::write(
            staging.join("diagnostics.json"),
            serde_json::to_vec_pretty(&report).map_err(|error| error.to_string())?,
        )
        .map_err(|error| error.to_string())?;
        std::fs::write(staging.join("support-summary.txt"), summary)
            .map_err(|error| error.to_string())?;
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        return stage_diagnostics_archive(
            &output,
            #[cfg(target_os = "macos")]
            &held_destination,
            |archive| {
                #[cfg(target_os = "macos")]
                let mut command = {
                    let mut command = Command::new("/usr/bin/ditto");
                    command
                        .args(["-c", "-k", "--norsrc", "."])
                        .arg(archive)
                        .current_dir(&staging);
                    command
                };
                #[cfg(target_os = "windows")]
                let mut command = {
                    let mut command = Command::new("tar.exe");
                    crate::platform::no_console_window(&mut command)
                        .args(["-a", "-c", "-f"])
                        .arg(archive)
                        .arg("-C")
                        .arg(&staging)
                        .arg(".");
                    command
                };
                let status = command
                    .status()
                    .map_err(|error| format!("create diagnostics ZIP: {error}"))?;
                if !status.success() {
                    return Err(format!("diagnostics archiver failed with {status}"));
                }
                Ok(())
            },
        );
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        Err("diagnostics ZIP creation is unsupported on this platform".into())
    })();
    if let Err(error) = std::fs::remove_dir_all(&staging) {
        eprintln!(
            "diagnostics content staging cleanup failed: {:?}",
            error.kind()
        );
    }
    result
}

// ---------------------------------------------------------------------------
// Frontend contract commands
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
pub(crate) struct SidecarStatus {
    running: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pid: Option<u32>,
}

/// Lock-held proof that no native capture can start while an engine mutation
/// is admitted. A renderer-side disabled button is useful feedback, but it is
/// not the concurrency boundary: Tauri commands can arrive on separate tasks.
struct CaptureIdleLease<'a> {
    _mic: std::sync::MutexGuard<'a, Option<std::process::Child>>,
    _system: std::sync::MutexGuard<'a, Option<std::process::Child>>,
}

fn capture_slot_live(slot: &mut Option<std::process::Child>) -> bool {
    match slot.as_mut() {
        None => false,
        Some(child) => !matches!(child.try_wait(), Ok(Some(_))),
    }
}

fn capture_idle_lease_in<'a>(
    state: &'a SidecarState,
    recordings_root: &Path,
    refusal: &str,
) -> Result<CaptureIdleLease<'a>, String> {
    // Every native Start uses the same child-slot locks. Hold both until the
    // config write or engine restart is complete, so Start cannot cross the
    // check/use boundary. The on-disk lifecycle closes the brief interval
    // after helpers stop but before the sidecar has sealed/finalized.
    let mut mic = state
        .mic_capture
        .lock()
        .map_err(|_| "mic_capture lock".to_string())?;
    let mut system = state
        .audiocap
        .lock()
        .map_err(|_| "audiocap lock".to_string())?;
    let capture_live = state.capture_exit_pending.load(Ordering::SeqCst)
        || state.mic_sup.should_run.load(Ordering::SeqCst)
        || state.system_sup.should_run.load(Ordering::SeqCst)
        || state.mic_sup.stop_requested.load(Ordering::SeqCst)
        || state.system_sup.stop_requested.load(Ordering::SeqCst)
        || state.names_sup.stop_requested.load(Ordering::SeqCst)
        || capture_slot_live(&mut mic)
        || capture_slot_live(&mut system);
    if crate::update_guard::observed_session_state(capture_live, recordings_root).is_some() {
        return Err(refusal.to_string());
    }
    Ok(CaptureIdleLease {
        _mic: mic,
        _system: system,
    })
}

fn capture_idle_lease<'a>(
    state: &'a SidecarState,
    refusal: &str,
) -> Result<CaptureIdleLease<'a>, String> {
    capture_idle_lease_in(state, &recordings_dir()?, refusal)
}

/// `running` is true only when the app-managed child is alive. An unrelated
/// listener is never treated as Malbit merely because it owns the same port.
/// Kept async so the child-state probe never runs on the window/UI event loop.
#[tauri::command(async)]
pub(crate) fn sidecar_status(state: State<SidecarState>) -> SidecarStatus {
    if let Ok(mut guard) = state.child.lock() {
        if let Some(child) = guard.as_mut() {
            if matches!(child.try_wait(), Ok(None)) {
                return SidecarStatus {
                    running: true,
                    pid: Some(child.id()),
                };
            }
        }
    }
    SidecarStatus {
        running: false,
        pid: None,
    }
}

/// Kill the managed sidecar child; the supervisor thread respawns it (same
/// token) within a couple of seconds. Errors when the only sidecar around is
/// one we don't own.
#[tauri::command]
pub(crate) async fn restart_sidecar(state: State<'_, SidecarState>) -> Result<(), String> {
    restart_sidecar_owned(&state)
}

pub(crate) fn restart_sidecar_owned(state: &SidecarState) -> Result<(), String> {
    let _capture_idle =
        capture_idle_lease(state, "cannot restart the engine while capture is active")?;
    do_restart_sidecar(&state.child, &state.token, state.port)
}

#[derive(serde::Serialize)]
pub(crate) struct OllamaStatus {
    running: bool,
    /// true when the running instance is a child of this app
    managed: bool,
    /// true when no ollama binary could be found on this machine
    binary_missing: bool,
}

#[tauri::command]
pub(crate) async fn ollama_status(state: State<'_, OllamaState>) -> Result<OllamaStatus, String> {
    let managed = state
        .child
        .lock()
        .map(|mut g| {
            g.as_mut()
                .map(|c| matches!(c.try_wait(), Ok(None)))
                .unwrap_or(false)
        })
        .unwrap_or(false);
    Ok(OllamaStatus {
        running: ollama_reachable(state.port),
        managed,
        binary_missing: state.binary_missing.load(Ordering::SeqCst),
    })
}

/// The current typed settings, including canonical defaults.
#[tauri::command]
pub(crate) async fn read_sidecar_config() -> Result<String, String> {
    let path = hud_config_path().ok_or_else(|| "cannot resolve home directory".to_string())?;
    let object = read_config_object_for_merge(&path)?;
    let settings = crate::config::from_value(&serde_json::Value::Object(object))?;
    serde_json::to_string(&settings).map_err(|error| format!("serialize config: {error}"))
}

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
static CONFIG_FILE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[cfg(test)]
fn validate_renderer_config(json: &str) -> Result<serde_json::Value, String> {
    crate::config::validate_patch(json).map(serde_json::Value::Object)
}

#[cfg(test)]
fn apply_renderer_config_at(path: &Path, json: &str) -> Result<(), String> {
    apply_renderer_config_patch_at(path, crate::config::validate_patch(json)?)
}

fn apply_renderer_config_patch_at(
    path: &Path,
    incoming: serde_json::Map<String, serde_json::Value>,
) -> Result<(), String> {
    let mut existing = read_config_object_for_merge(path)?;
    let current = crate::config::from_value(&serde_json::Value::Object(existing.clone()))?;
    let mut settings = crate::config::value(&current)
        .as_object()
        .expect("config object")
        .clone();
    settings.extend(incoming);
    let updated = crate::config::from_value(&serde_json::Value::Object(settings))?;
    existing.extend(
        crate::config::value(&updated)
            .as_object()
            .expect("config object")
            .clone(),
    );
    write_config_atomically(path, &serde_json::Value::Object(existing))
}

fn validated_update_channel(channel: &str) -> Result<&'static str, String> {
    match channel {
        "pilot" => Ok("pilot"),
        "stable" => Ok("stable"),
        _ => Err("update channel must be exactly 'pilot' or 'stable'".into()),
    }
}

/// Read config.json's bytes under the same guards every config reader uses:
/// never follow a link, never accept a directory, never read past the size cap.
/// `Ok(None)` means the file simply does not exist yet.
fn read_config_text(path: &Path) -> Result<Option<String>, String> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err("config.json must be a regular file, not a link or directory".into());
        }
        Ok(metadata) if metadata.len() > MAX_CONFIG_BYTES => {
            return Err("config.json exceeds the 1 MiB safety limit".into());
        }
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(None);
        }
        Err(error) => return Err(format!("inspect {}: {error}", path.display())),
    };
    debug_assert!(metadata.is_file());
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut raw = String::new();
    options
        .open(path)
        .map_err(|error| format!("open {}: {error}", path.display()))?
        .take(MAX_CONFIG_BYTES + 1)
        .read_to_string(&mut raw)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    if raw.len() as u64 > MAX_CONFIG_BYTES {
        return Err("config.json exceeds the 1 MiB safety limit".into());
    }
    Ok(Some(raw))
}

/// Base document for a renderer save. Identical to the patch reader except
/// that an unparseable file is treated as empty instead of fatal: the sidecar
/// cannot read such a file either, so nothing in it is actually in effect, and
/// failing here would leave Settings permanently unusable with no in-app way
/// to repair the file. Link/size/permission guards still fail loudly.
fn read_config_object_for_merge(
    path: &Path,
) -> Result<serde_json::Map<String, serde_json::Value>, String> {
    let Some(raw) = read_config_text(path)? else {
        return Ok(serde_json::Map::new());
    };
    match serde_json::from_str::<serde_json::Value>(&raw) {
        Ok(serde_json::Value::Object(object)) => Ok(object),
        _ => Ok(serde_json::Map::new()),
    }
}

fn write_config_atomically(path: &Path, value: &serde_json::Value) -> Result<(), String> {
    let directory = path
        .parent()
        .ok_or_else(|| "config path has no parent".to_string())?;
    std::fs::create_dir_all(directory)
        .map_err(|error| format!("create {}: {error}", directory.display()))?;
    let directory_metadata = std::fs::symlink_metadata(directory)
        .map_err(|error| format!("inspect {}: {error}", directory.display()))?;
    if directory_metadata.file_type().is_symlink() || !directory_metadata.is_dir() {
        return Err("config parent must be a regular directory".into());
    }
    let mut bytes =
        serde_json::to_vec_pretty(value).map_err(|error| format!("serialize config: {error}"))?;
    bytes.push(b'\n');
    if bytes.len() as u64 > MAX_CONFIG_BYTES {
        return Err("config.json exceeds the 1 MiB safety limit".into());
    }
    let temporary = directory.join(format!(".config-{}.json.tmp", uuid::Uuid::new_v4()));
    let result = (|| {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options
                .mode(0o600)
                .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let mut file = options
            .open(&temporary)
            .map_err(|error| format!("create {}: {error}", temporary.display()))?;
        file.write_all(&bytes)
            .map_err(|error| format!("write {}: {error}", temporary.display()))?;
        file.sync_all()
            .map_err(|error| format!("sync {}: {error}", temporary.display()))?;
        drop(file);
        replace_file_atomically(&temporary, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&temporary);
    }
    result
}

#[cfg(target_os = "windows")]
fn replace_file_atomically(source: &Path, destination: &Path) -> Result<(), String> {
    use std::os::windows::ffi::OsStrExt as _;
    use windows::core::PCWSTR;
    use windows::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let source_wide = source
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let destination_wide = destination
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    // std::fs::rename cannot replace an existing destination on Windows.
    // MoveFileExW keeps repeated Settings writes atomic, and WRITE_THROUGH
    // does not report success before the replacement reaches durable media.
    unsafe {
        MoveFileExW(
            PCWSTR(source_wide.as_ptr()),
            PCWSTR(destination_wide.as_ptr()),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    }
    .map_err(|error| format!("replace {}: {error}", destination.display()))
}

#[cfg(not(target_os = "windows"))]
fn replace_file_atomically(source: &Path, destination: &Path) -> Result<(), String> {
    std::fs::rename(source, destination)
        .map_err(|error| format!("replace {}: {error}", destination.display()))?;
    // The temporary file was synced before rename. Sync the parent as well so
    // a power loss cannot acknowledge a preference whose directory entry was
    // never made durable.
    let directory = destination
        .parent()
        .ok_or_else(|| "config path has no parent".to_string())?;
    std::fs::File::open(directory)
        .and_then(|file| file.sync_all())
        .map_err(|error| format!("sync {}: {error}", directory.display()))
}

fn persist_update_channel_at(path: &Path, channel: &str) -> Result<&'static str, String> {
    let channel = validated_update_channel(channel)?;
    let sibling = crate::paths::update_channel_path(path);
    write_config_atomically(&sibling, &serde_json::json!({"channel": channel}))?;
    Ok(channel)
}

/// Persist the updater subscription in its own sibling preference file.
#[tauri::command]
pub(crate) fn set_update_channel(
    state: State<'_, SidecarState>,
    channel: String,
) -> Result<String, String> {
    let _capture_idle = capture_idle_lease(
        &state,
        "cannot change the update channel while capture is active",
    )?;
    let lock = CONFIG_FILE_LOCK.get_or_init(|| Mutex::new(()));
    let _guard = lock
        .lock()
        .map_err(|_| "config writer lock is unavailable".to_string())?;
    let path = hud_config_path().ok_or_else(|| "cannot resolve home directory".to_string())?;
    persist_update_channel_at(&path, &channel).map(str::to_string)
}

fn renderer_config_capture_lease_in<'a>(
    state: &'a SidecarState,
    recordings_root: &Path,
    incoming: &serde_json::Map<String, serde_json::Value>,
) -> Result<Option<CaptureIdleLease<'a>>, String> {
    if incoming.len() == 1
        && (incoming.contains_key("hud_opacity") || incoming.contains_key("auto_detect_meetings"))
    {
        return Ok(None);
    }
    capture_idle_lease_in(
        state,
        recordings_root,
        "cannot change engine settings while capture is active",
    )
    .map(Some)
}

/// Atomically persist a validated typed settings patch. Opacity and meeting
/// detection can each change during capture. Other patches retain the lease.
#[tauri::command]
pub(crate) async fn write_sidecar_config(
    state: State<'_, SidecarState>,
    json: String,
) -> Result<(), String> {
    let incoming = crate::config::validate_patch(&json)?;
    let _capture_idle = renderer_config_capture_lease_in(&state, &recordings_dir()?, &incoming)?;
    let lock = CONFIG_FILE_LOCK.get_or_init(|| Mutex::new(()));
    let _guard = lock
        .lock()
        .map_err(|_| "config writer lock is unavailable".to_string())?;
    let path = hud_config_path().ok_or_else(|| "cannot resolve home directory".to_string())?;
    apply_renderer_config_patch_at(&path, incoming)
}

/// Make an arbitrary suggested name safe to use as a single filename component:
/// path separators and control/special characters become '_', hidden-file dots
/// are stripped, length is capped. Unicode letters (e.g. Hangul) pass through.
fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, ' ' | '.' | '-' | '_' | '(' | ')') {
                c
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = cleaned.trim().trim_start_matches('.').trim();
    let capped: String = trimmed.chars().take(120).collect();
    if capped.is_empty() {
        "transcript".into()
    } else {
        capped
    }
}

/// Split "name.ext" → ("name", "ext"), defaulting to "txt" when there is no
/// usable extension.
fn split_filename(name: &str) -> (String, String) {
    match name.rfind('.') {
        Some(i) if i > 0 && i + 1 < name.len() => {
            (name[..i].to_string(), name[i + 1..].to_string())
        }
        _ => (name.trim_end_matches('.').to_string(), "txt".into()),
    }
}

/// Create "<stem>.<ext>", or "<stem> (n).<ext>" if taken — `create_new` makes
/// the existence check and the creation one atomic step (no overwrite races).
#[cfg(any(not(unix), test))]
fn create_unique_file(
    dir: &Path,
    stem: &str,
    ext: &str,
) -> Result<(PathBuf, std::fs::File), String> {
    for attempt in 0..1000u32 {
        let name = if attempt == 0 {
            format!("{stem}.{ext}")
        } else {
            format!("{stem} ({attempt}).{ext}")
        };
        let path = dir.join(&name);
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
        {
            Ok(file) => return Ok((path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("create {}: {e}", path.display())),
        }
    }
    Err("could not find a free filename after 1000 attempts".into())
}

/// Write `content` under ~/Downloads using a sanitized `suggested_name`,
/// suffixing " (1)", " (2)", … instead of overwriting. Returns the final path.
/// NOTE: args are snake_case on the JS side too: { content, suggested_name, session_id }.
#[tauri::command(rename_all = "snake_case")]
pub(crate) async fn export_transcript(
    content: String,
    suggested_name: String,
    session_id: String,
    sidecar_state: State<'_, SidecarState>,
) -> Result<String, String> {
    let downloads = home_dir()
        .ok_or_else(|| "cannot resolve home directory".to_string())?
        .join("Downloads");
    #[cfg(unix)]
    {
        std::fs::create_dir_all(&downloads).map_err(|error| error.to_string())?;
        let downloads = downloads
            .canonicalize()
            .map_err(|error| error.to_string())?;
        let sanitized = sanitize_filename(&suggested_name);
        let (stem, extension) = split_filename(&sanitized);
        let path = crate::platform::export::publish_unique(
            &downloads,
            &stem,
            &extension,
            content.as_bytes(),
            |directory| {
                authorize_export(
                    &sidecar_state.token,
                    sidecar_state.port,
                    &directory.display().to_string(),
                    "transcript",
                    Some(&session_id),
                )
            },
        )?;
        Ok(path.display().to_string())
    }
    #[cfg(not(unix))]
    {
        // MX.003c -- ~/Downloads is hardcoded today, not user-chosen, but a
        // symlink or a relocated home folder can still land it somewhere that
        // syncs off this device; classify the real destination before writing.
        authorize_export(
            &sidecar_state.token,
            sidecar_state.port,
            &downloads.display().to_string(),
            "transcript",
            Some(&session_id),
        )?;
        std::fs::create_dir_all(&downloads)
            .map_err(|e| format!("create {}: {e}", downloads.display()))?;
        let sanitized = sanitize_filename(&suggested_name);
        let (stem, ext) = split_filename(&sanitized);
        let (path, mut file) = create_unique_file(&downloads, &stem, &ext)?;
        file.write_all(content.as_bytes())
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(path.display().to_string())
    }
}

/// Reveal the recordings folder in Finder (creating it if needed).
#[tauri::command]
pub(crate) async fn open_recordings_dir() -> Result<String, String> {
    let dir = recordings_dir()?;
    std::fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("open")
            .arg(&dir)
            .status()
            .map_err(|e| format!("open: {e}"))?;
        if !status.success() {
            return Err(format!("`open` exited with {status}"));
        }
        Ok(dir.display().to_string())
    }
    #[cfg(target_os = "windows")]
    {
        let status = Command::new("explorer.exe")
            .arg(&dir)
            .status()
            .map_err(|e| format!("Explorer: {e}"))?;
        if !status.success() {
            return Err(format!("Explorer exited with {status}"));
        }
        Ok(dir.display().to_string())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Err("opening recordings is unsupported on this platform".into())
    }
}

fn legacy_recordings_dir() -> Result<Option<PathBuf>, String> {
    let current = recordings_dir()?;
    let configured = config_value("MALBIT_RECORDINGS_DIR").map(PathBuf::from);
    let from_sidecar = config_value("MALBIT_SIDECAR_DIR").and_then(|path| {
        PathBuf::from(path)
            .parent()
            .map(|parent| parent.join("recordings"))
    });
    let debug_default = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .map(|parent| parent.join("recordings"));
    Ok(configured
        .or(from_sidecar)
        .or(debug_default)
        .filter(|path| path.is_dir() && *path != current))
}

fn tree_bytes(root: &Path) -> u64 {
    let mut total: u64 = 0;
    let mut pending = vec![root.to_path_buf()];
    while let Some(path) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(path) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if metadata.is_dir() {
                pending.push(entry.path());
            } else if metadata.is_file() {
                total = total.saturating_add(metadata.len());
            }
        }
    }
    total
}

fn available_bytes(path: &Path) -> Option<u64> {
    let output = Command::new("/bin/df")
        .args(["-Pk"])
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    text.lines()
        .last()?
        .split_whitespace()
        .nth(3)?
        .parse::<u64>()
        .ok()
        .map(|kilobytes| kilobytes.saturating_mul(1024))
}

fn files_equal(left: &Path, right: &Path) -> Result<bool, String> {
    let mut a =
        std::io::BufReader::new(std::fs::File::open(left).map_err(|error| error.to_string())?);
    let mut b =
        std::io::BufReader::new(std::fs::File::open(right).map_err(|error| error.to_string())?);
    let mut left_block = [0u8; 64 * 1024];
    let mut right_block = [0u8; 64 * 1024];
    loop {
        let an = a.read(&mut left_block).map_err(|error| error.to_string())?;
        let bn = b
            .read(&mut right_block)
            .map_err(|error| error.to_string())?;
        if an != bn || left_block[..an] != right_block[..bn] {
            return Ok(false);
        }
        if an == 0 {
            return Ok(true);
        }
    }
}

fn copy_tree_verified(source: &Path, destination: &Path) -> Result<(), String> {
    std::fs::create_dir(destination)
        .map_err(|error| format!("create {}: {error}", destination.display()))?;
    for entry in std::fs::read_dir(source).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        let file_type = entry.file_type().map_err(|error| error.to_string())?;
        let target = destination.join(entry.file_name());
        if file_type.is_symlink() {
            return Err(format!(
                "legacy session contains a symlink: {}",
                entry.path().display()
            ));
        }
        if file_type.is_dir() {
            copy_tree_verified(&entry.path(), &target)?;
        } else if file_type.is_file() {
            std::fs::copy(entry.path(), &target).map_err(|error| error.to_string())?;
            std::fs::OpenOptions::new()
                .read(true)
                .open(&target)
                .and_then(|file| file.sync_all())
                .map_err(|error| error.to_string())?;
            if !files_equal(&entry.path(), &target)? {
                return Err(format!(
                    "legacy copy verification failed: {}",
                    entry.path().display()
                ));
            }
        }
    }
    Ok(())
}

#[derive(serde::Serialize)]
pub(crate) struct LegacyMigrationStatus {
    available: bool,
    source: Option<String>,
    session_count: usize,
    bytes: u64,
    imported: bool,
}

#[tauri::command(async)]
pub(crate) fn legacy_migration_status() -> Result<LegacyMigrationStatus, String> {
    let source = legacy_recordings_dir()?;
    let sessions = source
        .as_ref()
        .and_then(|path| std::fs::read_dir(path).ok())
        .map(|entries| {
            entries
                .flatten()
                .filter(|entry| entry.path().is_dir())
                .count()
        })
        .unwrap_or(0);
    let bytes = source.as_ref().map(|path| tree_bytes(path)).unwrap_or(0);
    let imported =
        application_support_dir().is_some_and(|path| path.join("migration.json").is_file());
    Ok(LegacyMigrationStatus {
        available: source.is_some() && sessions > 0 && !imported,
        source: source.map(|path| path.display().to_string()),
        session_count: sessions,
        bytes,
        imported,
    })
}

#[tauri::command(async)]
pub(crate) fn legacy_import_start() -> Result<serde_json::Value, String> {
    let source =
        legacy_recordings_dir()?.ok_or_else(|| "no legacy recordings were found".to_string())?;
    let destination = recordings_dir()?;
    std::fs::create_dir_all(&destination).map_err(|error| error.to_string())?;
    let needed = tree_bytes(&source);
    let free = available_bytes(&destination)
        .ok_or_else(|| "available disk space could not be measured".to_string())?;
    if free < needed.saturating_add(512 * 1024 * 1024) {
        return Err(format!(
            "not enough space to copy and verify legacy sessions; originals remain read-only at {}",
            source.display()
        ));
    }
    let mut imported = 0usize;
    for entry in std::fs::read_dir(&source).map_err(|error| error.to_string())? {
        let entry = entry.map_err(|error| error.to_string())?;
        if !entry.path().is_dir() {
            continue;
        }
        let session_id = uuid::Uuid::new_v4().to_string();
        let temporary = destination.join(format!(".import-{session_id}.tmp"));
        let target = destination.join(&session_id);
        let copied = (|| {
            copy_tree_verified(&entry.path(), &temporary)?;
            let state = temporary.join("session.json");
            let mut state_value = std::fs::read_to_string(&state)
                .ok()
                .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
                .and_then(|value| value.as_object().cloned())
                .unwrap_or_default();
            state_value.insert("schema_version".into(), 2.into());
            state_value.insert("session_id".into(), session_id.clone().into());
            state_value
                .entry("lifecycle_state")
                .or_insert("complete_degraded".into());
            state_value.insert("phase".into(), "legacy_import".into());
            state_value.insert("legacy_original_retained".into(), true.into());
            std::fs::write(
                &state,
                serde_json::to_vec_pretty(&state_value).map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
            std::fs::rename(&temporary, &target).map_err(|error| error.to_string())?;
            Ok::<(), String>(())
        })();
        if let Err(error) = copied {
            let _ = std::fs::remove_dir_all(&temporary);
            return Err(error);
        }
        imported += 1;
    }
    let support = application_support_dir()
        .ok_or_else(|| "cannot resolve Application Support".to_string())?;
    let marker = support.join("migration.json.tmp");
    std::fs::write(
        &marker,
        serde_json::to_vec_pretty(&serde_json::json!({
            "schema_version": 1,
            "source_retained": true,
            "imported_sessions": imported,
        }))
        .map_err(|error| error.to_string())?,
    )
    .map_err(|error| error.to_string())?;
    std::fs::rename(marker, support.join("migration.json")).map_err(|error| error.to_string())?;
    // Checkout overrides are retired only from a verified, self-contained
    // bundle. The source recordings themselves are never modified or removed.
    if bundle_resources_dir().is_some_and(|root| {
        if cfg!(target_os = "windows") {
            root.join("runtime/python/python.exe").is_file()
        } else {
            root.join("runtime/python/bin/python3").is_file()
        }
    }) && production_models_ready()
    {
        if let Some(path) = hud_config_path() {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(serde_json::Value::Object(mut config)) = serde_json::from_str(&raw) {
                    config.remove("MALBIT_RECORDINGS_DIR");
                    config.remove("MALBIT_SIDECAR_DIR");
                    let temporary = path.with_extension("json.tmp");
                    std::fs::write(
                        &temporary,
                        serde_json::to_vec_pretty(&config).map_err(|error| error.to_string())?,
                    )
                    .map_err(|error| error.to_string())?;
                    std::fs::rename(temporary, path).map_err(|error| error.to_string())?;
                }
            }
        }
    }
    Ok(
        serde_json::json!({"status": "imported", "sessions": imported,
                          "source_retained": source.display().to_string()}),
    )
}

// ---------------------------------------------------------------------------
// Session browser: list recorded sessions + read their text artifacts so the
// HUD can surface the recordings/ archive (transcript.txt / summary.txt) as a
// findable in-app list instead of raw timestamp folders in Finder.
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
pub(crate) struct SessionInfo {
    name: String,
    /// Authoritative meeting creation time from session.json (RFC3339 UTC).
    /// Missing for legacy, malformed, oversized, or unsafe manifests; callers
    /// then fall back to the historical folder-name/mtime behaviour.
    created_at: Option<String>,
    /// Legacy display/sort epoch in unix seconds (0 if unreadable). This is
    /// directory/core-capture creation time where available, falling back to
    /// folder mtime only when no immutable capture-era timestamp exists.
    /// The wire key remains `modified` for renderer compatibility.
    modified: u64,
    /// F-22: total bytes under the session folder, INCLUDING `clips/` — which
    /// is usually the bulk of a session and which the old top-level-only sum
    /// silently omitted, so the browser under-reported real disk usage by an
    /// order of magnitude on any session with clips.
    size_bytes: u64,
    has_transcript: bool,
    has_summary: bool,
    transcript_revision: Option<String>,
    summary_revision: Option<String>,
    summary_json_revision: Option<String>,
    recovery_revision: Option<String>,
    manifest_revision: Option<String>,
    drops_revision: Option<String>,
    has_audio: bool,
    /// END_OF_MEETING_UX §5.3: the F2 worker copies minutes.docx into the
    /// session dir on completion.
    has_minutes: bool,
    /// §5.3: false until the owner's first open-items export for this
    /// session (F3 copies open_items.xlsx in only then) — expected, not a bug.
    has_open_items: bool,
    /// Verified terminal receipt outcome for the open-items transaction.
    /// `None` means missing/corrupt or disallowed by the durable post-job
    /// state; callers must never infer success from a workbook alone.
    open_items_receipt: Option<&'static str>,
    /// first transcript line's spoken text, truncated — a human-readable label
    preview: String,
    duration_seconds: Option<u64>,
    mode: Option<String>,
    language: Option<String>,
    /// Durable post-job verdicts from session.json. Only protocol-known kinds
    /// and renderer-supported statuses are exposed; summary/open-items retain
    /// bounded unknown values for fail-closed admission. This is the reconnect snapshot for missed WebSocket
    /// lifecycle ticks.
    post_jobs: std::collections::BTreeMap<String, String>,
    /// Selected meeting's explicit optional-document choices, never globals.
    post_job_requests: std::collections::BTreeMap<String, String>,
    summary_recovery_request_id: Option<String>,
    lifecycle_state: Option<String>,
    transcript_needs_review: bool,
    /// Display-only interruption fact, never a capture resume/seal authority.
    capture_recovery_status: Option<String>,
}

/// Legacy transcript rows carry wall-clock timestamps, not elapsed offsets.
/// Keep this only as a compatibility fallback and measure the interval between
/// the first and last row. Treating the final `HH:MM:SS` as a duration made a
/// line written at 19:44 display as 1,184 minutes.
fn transcript_duration_seconds(path: &Path) -> Option<u64> {
    const TAIL_BYTES: u64 = 8 * 1024;
    fn wall_seconds(line: &str) -> Option<u64> {
        let stamp = line.strip_prefix('[')?.split(']').next()?;
        let parts: Vec<u64> = stamp
            .split(':')
            .map(str::parse::<u64>)
            .collect::<Result<_, _>>()
            .ok()?;
        if parts.len() != 3 || parts[0] > 23 || parts[1] > 59 || parts[2] > 59 {
            return None;
        }
        Some(parts[0] * 3600 + parts[1] * 60 + parts[2])
    }
    let mut file = std::fs::File::open(path).ok()?;
    let length = file.metadata().ok()?.len();
    let mut head = vec![0_u8; 8 * 1024];
    let head_len = file.read(&mut head).ok()?;
    head.truncate(head_len);
    let first = String::from_utf8_lossy(&head)
        .lines()
        .find_map(wall_seconds)?;
    file.seek(SeekFrom::Start(length.saturating_sub(TAIL_BYTES)))
        .ok()?;
    let mut tail = Vec::with_capacity(TAIL_BYTES as usize);
    file.read_to_end(&mut tail).ok()?;
    let text = String::from_utf8_lossy(&tail);
    let last = text.lines().rev().find_map(wall_seconds)?;
    // A real meeting may cross midnight. More than one rollover cannot be
    // recovered from wall-clock-only legacy rows, so fail closed at one day.
    Some(if last >= first {
        last - first
    } else {
        24 * 3600 - first + last
    })
}

/// A session manifest is normally a few KiB. Refuse an unexpectedly large
/// file instead of making the archive listing proportional to attacker- or
/// corruption-controlled input. The session remains visible via legacy
/// folder-name/mtime fallback.
const SESSION_MANIFEST_MAX_BYTES: u64 = 256 * 1024;
const OPEN_ITEMS_RECEIPT_MAX_BYTES: u64 = 256 * 1024;
const OPEN_ITEMS_METRICS_MAX_BYTES: u64 = 4 * 1024 * 1024;
const OPEN_ITEMS_WORKBOOK_MAX_BYTES: u64 = 64 * 1024 * 1024;

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct OpenItemsSourceReceipt {
    present: bool,
    sha256: Option<String>,
    size: u64,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct OpenItemsModelReceipt {
    model: String,
    model_digest: Option<String>,
    model_digest_verified: bool,
    extract_attempts: u64,
    reconcile_attempts: u64,
    started_at: String,
    completed_at: String,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct OpenItemsProvenance {
    selected_transcript: String,
    sources: std::collections::BTreeMap<String, OpenItemsSourceReceipt>,
    model_receipt: OpenItemsModelReceipt,
}

#[derive(serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct OpenItemsReceipt {
    schema: u64,
    phase: String,
    session_id: String,
    generation_sha256: String,
    computed_sha256: String,
    config: serde_json::Value,
    config_sha256: String,
    provenance: OpenItemsProvenance,
    provenance_sha256: String,
    model: String,
    model_digest: Option<String>,
    model_digest_verified: bool,
    outcome: String,
    ledger_batch_id: Option<String>,
    ledger_after_sha256: String,
    external_path: Option<String>,
    external_sha256: Option<String>,
    external_size: u64,
    session_workbook_sha256: Option<String>,
    session_workbook_size: u64,
    metrics_sha256: String,
    metrics_size: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpenItemsReceiptOutcome {
    Complete,
    SkippedNoItems,
    SkippedDisabled,
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn is_sha256(value: &str) -> bool {
    value.len() == 64
        && value
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
}

fn canonical_json_bytes(value: &serde_json::Value) -> Option<Vec<u8>> {
    fn append(value: &serde_json::Value, output: &mut String) -> Option<()> {
        match value {
            serde_json::Value::Null => output.push_str("null"),
            serde_json::Value::Bool(value) => {
                output.push_str(if *value { "true" } else { "false" })
            }
            serde_json::Value::Number(value) => output.push_str(&value.to_string()),
            serde_json::Value::String(value) => {
                output.push_str(&serde_json::to_string(value).ok()?)
            }
            serde_json::Value::Array(values) => {
                output.push('[');
                for (index, value) in values.iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                    }
                    append(value, output)?;
                }
                output.push(']');
            }
            serde_json::Value::Object(values) => {
                output.push('{');
                let mut keys = values.keys().collect::<Vec<_>>();
                keys.sort_unstable();
                for (index, key) in keys.into_iter().enumerate() {
                    if index > 0 {
                        output.push(',');
                    }
                    output.push_str(&serde_json::to_string(key).ok()?);
                    output.push(':');
                    append(values.get(key)?, output)?;
                }
                output.push('}');
            }
        }
        Some(())
    }

    let mut output = String::new();
    append(value, &mut output)?;
    output.push('\n');
    Some(output.into_bytes())
}

fn valid_open_items_config(receipt: &OpenItemsReceipt) -> bool {
    const KEYS: [&str; 19] = [
        "schema",
        "route",
        "feature_flag",
        "model",
        "model_digest",
        "model_digest_verified",
        "translation_model",
        "translation_model_digest",
        "translation_model_digest_verified",
        "extract_prompt_sha256",
        "extract_schema_sha256",
        "reconcile_prompt_sha256",
        "reconcile_schema_sha256",
        "consistency_runs",
        "max_output_tokens",
        "runtime_limit_seconds",
        "document_languages",
        "external_path",
        "generator_build",
    ];
    let Some(config) = receipt.config.as_object() else {
        return false;
    };
    if config.len() != KEYS.len() || KEYS.iter().any(|key| !config.contains_key(*key)) {
        return false;
    }
    let bounded_integer = |key: &str, low: u64, high: u64| {
        config
            .get(key)
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|value| (low..=high).contains(&value))
    };
    let config_model = config.get("model").and_then(serde_json::Value::as_str);
    let digest = config
        .get("model_digest")
        .and_then(serde_json::Value::as_str);
    let verified = config
        .get("model_digest_verified")
        .and_then(serde_json::Value::as_bool);
    let translation_model = config
        .get("translation_model")
        .and_then(serde_json::Value::as_str);
    let translation_digest = config
        .get("translation_model_digest")
        .and_then(serde_json::Value::as_str);
    let translation_verified = config
        .get("translation_model_digest_verified")
        .and_then(serde_json::Value::as_bool);
    let model_authority_valid = match verified {
        Some(true) => digest.is_some_and(is_sha256),
        Some(false) => config
            .get("model_digest")
            .is_some_and(serde_json::Value::is_null),
        None => false,
    };
    let translation_authority_valid = if translation_model.is_none() {
        config
            .get("translation_model")
            .is_some_and(serde_json::Value::is_null)
            && config
                .get("translation_model_digest")
                .is_some_and(serde_json::Value::is_null)
            && config
                .get("translation_model_digest_verified")
                .is_some_and(serde_json::Value::is_null)
    } else {
        match translation_verified {
            Some(true) => translation_digest.is_some_and(is_sha256),
            Some(false) => config
                .get("translation_model_digest")
                .is_some_and(serde_json::Value::is_null),
            None => false,
        }
    };
    let prompt_hashes_valid = [
        "extract_prompt_sha256",
        "extract_schema_sha256",
        "reconcile_prompt_sha256",
        "reconcile_schema_sha256",
    ]
    .into_iter()
    .all(|key| {
        config
            .get(key)
            .and_then(serde_json::Value::as_str)
            .is_some_and(is_sha256)
    });
    let external_path_valid = config
        .get("external_path")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|value| {
            Path::new(value).is_absolute() && !value.contains('\0') && value.ends_with(".xlsx")
        });
    let document_languages = config
        .get("document_languages")
        .and_then(serde_json::Value::as_str);
    let config_digest_valid = canonical_json_bytes(&receipt.config)
        .is_some_and(|bytes| sha256_hex(&bytes) == receipt.config_sha256);
    config.get("schema").and_then(serde_json::Value::as_u64) == Some(1)
        && config
            .get("route")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| matches!(value, "post_job" | "manual"))
        && config
            .get("feature_flag")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| matches!(value, "0" | "1"))
        && config_model.is_some_and(|value| !value.is_empty() && value.len() <= 512)
        && config_model == Some(receipt.model.as_str())
        && receipt.model_digest.as_deref() == digest
        && receipt.model_digest_verified == verified.unwrap_or(false)
        && model_authority_valid
        && translation_authority_valid
        && prompt_hashes_valid
        && bounded_integer("consistency_runs", 1, 8)
        && bounded_integer("max_output_tokens", 1, 32768)
        && bounded_integer("runtime_limit_seconds", 1, 1800)
        && document_languages.is_some_and(|value| matches!(value, "en" | "ko" | "en+ko"))
        && (document_languages == Some("en") || translation_model.is_some())
        && external_path_valid
        && config
            .get("generator_build")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|value| !value.is_empty() && value.len() <= 512)
        && is_sha256(&receipt.config_sha256)
        && config_digest_valid
}

fn valid_open_items_provenance(receipt: &OpenItemsReceipt) -> bool {
    let provenance = &receipt.provenance;
    let expected: &[(&str, u64)] = if provenance.selected_transcript == "transcript.txt" {
        &[
            ("session.json", 4 * 1024 * 1024),
            ("utterances.jsonl", 256 * 1024 * 1024),
            ("transcript.txt", 256 * 1024 * 1024),
            ("decisions.jsonl", 64 * 1024 * 1024),
        ]
    } else if provenance.selected_transcript == "transcript_archive.txt" {
        &[
            ("session.json", 4 * 1024 * 1024),
            ("utterances.jsonl", 256 * 1024 * 1024),
            ("transcript.txt", 256 * 1024 * 1024),
            ("decisions.jsonl", 64 * 1024 * 1024),
            ("transcript_archive.txt", 256 * 1024 * 1024),
            ("archive_manifest.json", 32 * 1024 * 1024),
        ]
    } else {
        return false;
    };
    if provenance.sources.len() != expected.len() {
        return false;
    }
    for (name, maximum) in expected {
        let Some(source) = provenance.sources.get(*name) else {
            return false;
        };
        if source.present {
            if source
                .sha256
                .as_deref()
                .is_none_or(|value| !is_sha256(value))
                || source.size > *maximum
            {
                return false;
            }
        } else if *name != "decisions.jsonl" || source.sha256.is_some() || source.size != 0 {
            return false;
        }
    }
    let model = &provenance.model_receipt;
    if model.model != receipt.model
        || model.model_digest != receipt.model_digest
        || model.model_digest_verified != receipt.model_digest_verified
        || model.extract_attempts > 1000
        || model.reconcile_attempts > 1000
        || model.started_at.is_empty()
        || model.started_at.len() > 128
        || model.completed_at.is_empty()
        || model.completed_at.len() > 128
    {
        return false;
    }
    serde_json::to_value(provenance)
        .ok()
        .and_then(|value| canonical_json_bytes(&value))
        .is_some_and(|bytes| sha256_hex(&bytes) == receipt.provenance_sha256)
        && is_sha256(&receipt.provenance_sha256)
}

fn safe_bounded_regular_bytes(path: &Path, maximum: u64) -> Option<Vec<u8>> {
    let before = std::fs::symlink_metadata(path).ok()?;
    if !before.file_type().is_file() || before.len() > maximum {
        return None;
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        // Open the reparse point itself rather than following it. The metadata
        // checks below then reject it because it is not a regular file.
        options.custom_flags(0x0020_0000); // FILE_FLAG_OPEN_REPARSE_POINT
    }
    let mut file = options.open(path).ok()?;
    let opened = file.metadata().ok()?;
    if !opened.file_type().is_file() || opened.len() > maximum {
        return None;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if before.dev() != opened.dev()
            || before.ino() != opened.ino()
            || opened.nlink() != 1
            || opened.uid() != unsafe { libc::geteuid() }
            || opened.mode() & 0o022 != 0
        {
            return None;
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        if before.file_attributes() != opened.file_attributes()
            || before.creation_time() != opened.creation_time()
            || before.last_write_time() != opened.last_write_time()
            || before.file_size() != opened.file_size()
        {
            return None;
        }
    }
    let mut bytes = Vec::with_capacity(opened.len() as usize);
    std::io::Read::by_ref(&mut file)
        .take(maximum + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > maximum {
        return None;
    }
    let after = file.metadata().ok()?;
    let path_after = std::fs::symlink_metadata(path).ok()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if opened.dev() != after.dev()
            || opened.ino() != after.ino()
            || opened.len() != after.len()
            || opened.modified().ok() != after.modified().ok()
            || path_after.dev() != after.dev()
            || path_after.ino() != after.ino()
            || path_after.len() != after.len()
        {
            return None;
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        if opened.file_attributes() != after.file_attributes()
            || opened.creation_time() != after.creation_time()
            || opened.last_write_time() != after.last_write_time()
            || opened.file_size() != after.file_size()
            || path_after.file_attributes() != after.file_attributes()
            || path_after.creation_time() != after.creation_time()
            || path_after.last_write_time() != after.last_write_time()
            || path_after.file_size() != after.file_size()
        {
            return None;
        }
    }
    (bytes.len() as u64 == after.len()).then_some(bytes)
}

fn verified_open_items_receipt(path: &Path, session_id: &str) -> Option<OpenItemsReceiptOutcome> {
    let receipt_raw = safe_bounded_regular_bytes(
        &path.join("open_items_receipt.json"),
        OPEN_ITEMS_RECEIPT_MAX_BYTES,
    )?;
    let receipt: OpenItemsReceipt = match serde_json::from_slice(&receipt_raw) {
        Ok(value) => value,
        Err(_) => return None,
    };
    if serde_json::to_value(&receipt)
        .ok()
        .and_then(|value| canonical_json_bytes(&value))
        .as_deref()
        != Some(receipt_raw.as_slice())
    {
        return None;
    }
    let digests_valid = [
        receipt.generation_sha256.as_str(),
        receipt.computed_sha256.as_str(),
        receipt.config_sha256.as_str(),
        receipt.provenance_sha256.as_str(),
        receipt.ledger_after_sha256.as_str(),
        receipt.metrics_sha256.as_str(),
    ]
    .into_iter()
    .all(is_sha256)
        && receipt.ledger_batch_id.as_deref().is_none_or(is_sha256);
    if receipt.schema != 1
        || receipt.phase != "committed"
        || receipt.session_id != session_id
        || !valid_open_items_config(&receipt)
        || !valid_open_items_provenance(&receipt)
        || !digests_valid
        || receipt.metrics_size > OPEN_ITEMS_METRICS_MAX_BYTES
    {
        return None;
    }
    let metrics = safe_bounded_regular_bytes(
        &path.join("open_items_metrics.json"),
        OPEN_ITEMS_METRICS_MAX_BYTES,
    )?;
    let metrics_value = serde_json::from_slice::<serde_json::Value>(&metrics).ok()?;
    if metrics.len() as u64 != receipt.metrics_size
        || sha256_hex(&metrics) != receipt.metrics_sha256
        || canonical_json_bytes(&metrics_value).as_deref() != Some(metrics.as_slice())
    {
        return None;
    }
    match receipt.outcome.as_str() {
        "complete" => {
            if receipt
                .config
                .get("feature_flag")
                .and_then(serde_json::Value::as_str)
                != Some("1")
            {
                return None;
            }
            let workbook_sha256 = receipt.session_workbook_sha256.as_deref()?;
            if !is_sha256(workbook_sha256)
                || receipt.session_workbook_size == 0
                || receipt.session_workbook_size > OPEN_ITEMS_WORKBOOK_MAX_BYTES
                || receipt.external_size != receipt.session_workbook_size
                || receipt
                    .external_path
                    .as_deref()
                    .is_none_or(|value| !Path::new(value).is_absolute())
                || receipt.external_sha256.as_deref() != Some(workbook_sha256)
            {
                return None;
            }
            let workbook = safe_bounded_regular_bytes(
                &path.join("open_items.xlsx"),
                OPEN_ITEMS_WORKBOOK_MAX_BYTES,
            )?;
            if workbook.len() as u64 != receipt.session_workbook_size
                || sha256_hex(&workbook) != workbook_sha256
            {
                return None;
            }
            Some(OpenItemsReceiptOutcome::Complete)
        }
        "skipped_no_items" => {
            if receipt
                .config
                .get("feature_flag")
                .and_then(serde_json::Value::as_str)
                != Some("1")
            {
                return None;
            }
            if receipt.external_path.is_some()
                || receipt.external_sha256.is_some()
                || receipt.external_size != 0
                || receipt.session_workbook_sha256.is_some()
                || receipt.session_workbook_size != 0
                || path.join("open_items.xlsx").exists()
            {
                return None;
            }
            Some(OpenItemsReceiptOutcome::SkippedNoItems)
        }
        "skipped_disabled" => {
            if receipt
                .config
                .get("feature_flag")
                .and_then(serde_json::Value::as_str)
                != Some("0")
                || receipt.external_path.is_some()
                || receipt.external_sha256.is_some()
                || receipt.external_size != 0
                || receipt.session_workbook_sha256.is_some()
                || receipt.session_workbook_size != 0
                || path.join("open_items.xlsx").exists()
            {
                return None;
            }
            Some(OpenItemsReceiptOutcome::SkippedDisabled)
        }
        _ => None,
    }
}

fn open_items_state_allows_artifact(metadata: &SessionDisplayMetadata) -> bool {
    matches!(
        metadata.post_jobs.get("open_items").map(String::as_str),
        Some("complete") | None
    )
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct SessionDisplayMetadata {
    session_id: Option<String>,
    created_at: Option<String>,
    created_sort_nanos: Option<i128>,
    duration_seconds: Option<u64>,
    mode: Option<String>,
    language: Option<String>,
    post_jobs: std::collections::BTreeMap<String, String>,
    post_job_requests: std::collections::BTreeMap<String, String>,
    summary_recovery_request_id: Option<String>,
    lifecycle_state: Option<String>,
    transcript_needs_review: bool,
    capture_recovery_status: Option<String>,
}

/// Parse the RFC3339 subset written by Malbit/Python into a timezone-normalized
/// Unix nanosecond key. This is intentionally dependency-free and strict:
/// malformed values never become authoritative merely because they resemble a
/// date. Fractional seconds of any precision are accepted (precision beyond
/// nanoseconds is truncated only for ordering).
fn rfc3339_sort_nanos(value: &str) -> Option<i128> {
    let bytes = value.as_bytes();
    if bytes.len() < 20
        || bytes.get(4) != Some(&b'-')
        || bytes.get(7) != Some(&b'-')
        || !matches!(bytes.get(10), Some(b'T') | Some(b't'))
        || bytes.get(13) != Some(&b':')
        || bytes.get(16) != Some(&b':')
    {
        return None;
    }
    let digits = |start: usize, end: usize| -> Option<i64> {
        let raw = bytes.get(start..end)?;
        if raw.iter().any(|byte| !byte.is_ascii_digit()) {
            return None;
        }
        std::str::from_utf8(raw).ok()?.parse().ok()
    };
    let year = digits(0, 4)?;
    let month = digits(5, 7)?;
    let day = digits(8, 10)?;
    let hour = digits(11, 13)?;
    let minute = digits(14, 16)?;
    let second = digits(17, 19)?;
    if !(1..=12).contains(&month) || hour > 23 || minute > 59 || second > 59 {
        return None;
    }
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let month_days = match month {
        2 if leap => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if day < 1 || day > month_days {
        return None;
    }

    let mut cursor = 19;
    let mut fraction_nanos = 0_i128;
    if bytes.get(cursor) == Some(&b'.') {
        cursor += 1;
        let fraction_start = cursor;
        let mut places = 0_u32;
        while let Some(byte) = bytes.get(cursor) {
            if !byte.is_ascii_digit() {
                break;
            }
            if places < 9 {
                fraction_nanos = fraction_nanos * 10 + i128::from(byte - b'0');
                places += 1;
            }
            cursor += 1;
        }
        if cursor == fraction_start {
            return None;
        }
        while places < 9 {
            fraction_nanos *= 10;
            places += 1;
        }
    }

    let offset_seconds = match bytes.get(cursor) {
        Some(b'Z') | Some(b'z') if cursor + 1 == bytes.len() => 0_i64,
        Some(sign @ (b'+' | b'-'))
            if cursor + 6 == bytes.len() && bytes.get(cursor + 3) == Some(&b':') =>
        {
            let offset_hour = digits(cursor + 1, cursor + 3)?;
            let offset_minute = digits(cursor + 4, cursor + 6)?;
            if offset_hour > 23 || offset_minute > 59 {
                return None;
            }
            let seconds = offset_hour * 3600 + offset_minute * 60;
            if *sign == b'+' {
                seconds
            } else {
                -seconds
            }
        }
        _ => return None,
    };

    // Howard Hinnant's civil-date conversion, using Euclidean division so it
    // remains correct before 1970 as well as for today's sessions.
    let adjusted_year = year - i64::from(month <= 2);
    let era = adjusted_year.div_euclid(400);
    let year_of_era = adjusted_year - era * 400;
    let shifted_month = month + if month > 2 { -3 } else { 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    let days_since_epoch = era * 146_097 + day_of_era - 719_468;
    let unix_seconds =
        days_since_epoch * 86_400 + hour * 3600 + minute * 60 + second - offset_seconds;
    Some(i128::from(unix_seconds) * 1_000_000_000 + fraction_nanos)
}

fn session_display_metadata(path: &Path) -> SessionDisplayMetadata {
    // A framed state journal makes session.json a non-authoritative projection,
    // including for recordings copied from Windows. Refuse until a shared
    // journal reader can supply display metadata.
    let framed_state = path.join("ordinary-state.frames");
    let framed_state_absent = || {
        matches!(
            std::fs::symlink_metadata(&framed_state),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound
        )
    };
    if !framed_state_absent() {
        return SessionDisplayMetadata::default();
    }
    let manifest = path.join("session.json");
    let Ok(file_metadata) = std::fs::symlink_metadata(&manifest) else {
        return SessionDisplayMetadata::default();
    };
    // Do not follow a session.json symlink out of the managed recording.
    if !file_metadata.file_type().is_file() || file_metadata.len() > SESSION_MANIFEST_MAX_BYTES {
        return SessionDisplayMetadata::default();
    }
    let Ok(file) = std::fs::File::open(&manifest) else {
        return SessionDisplayMetadata::default();
    };
    let mut raw = Vec::with_capacity(file_metadata.len() as usize);
    if file
        .take(SESSION_MANIFEST_MAX_BYTES + 1)
        .read_to_end(&mut raw)
        .is_err()
        || raw.len() as u64 > SESSION_MANIFEST_MAX_BYTES
        || !framed_state_absent()
    {
        return SessionDisplayMetadata::default();
    }
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(&raw) else {
        return SessionDisplayMetadata::default();
    };
    let created = value.get("created_at").and_then(|item| item.as_str());
    let created_sort_nanos = created.and_then(rfc3339_sort_nanos);
    // Expose only a value that passed the same strict parser used for sorting;
    // otherwise the UI's permissive Date parser could display a different
    // interpretation from the native archive order.
    let created_at = created_sort_nanos.map(|_| created.unwrap().to_string());
    // The recorder's durable sample counters are the authoritative meeting
    // audio clock. Use the longest channel (not their sum for dual capture).
    // Bound it to the recorder's eight-hour validated session ceiling so a
    // corrupt manifest cannot advertise an absurd duration.
    const SESSION_SAMPLE_RATE: u64 = 16_000;
    const MAX_SESSION_SAMPLES: u64 = SESSION_SAMPLE_RATE * 8 * 60 * 60;
    let duration_seconds = value
        .get("channel_sample_counts")
        .and_then(serde_json::Value::as_object)
        .and_then(|counts| counts.values().filter_map(serde_json::Value::as_u64).max())
        .filter(|samples| *samples > 0 && *samples <= MAX_SESSION_SAMPLES)
        .map(|samples| samples.div_ceil(SESSION_SAMPLE_RATE));
    let mode = value
        .get("mode")
        .and_then(|item| item.as_str())
        .map(str::to_string);
    let language = value
        .get("language_policy")
        .and_then(|item| item.as_str())
        .map(str::to_string);
    let session_id = value
        .get("session_id")
        .and_then(|item| item.as_str())
        .filter(|session_id| path.file_name().and_then(|name| name.to_str()) == Some(*session_id))
        .map(str::to_string);
    const POST_JOB_KINDS: &[&str] = &[
        "finalize",
        "diarization",
        "summary",
        "minutes",
        "open_items",
        "archive",
        "vad_recovery",
        "meeting_memory",
    ];
    const POST_JOB_STATUSES: &[&str] = &["deferred", "complete", "failed"];
    let post_jobs = value
        .get("post_jobs")
        .and_then(|item| item.as_object())
        .map(|items| {
            items
                .iter()
                .filter_map(|(kind, value)| {
                    if !POST_JOB_KINDS.contains(&kind.as_str()) {
                        return None;
                    }
                    if kind == "open_items" || kind == "summary" {
                        // Preserve every declared summary/open-items state so the
                        // artifact gate can reject queued, running, blocked,
                        // disabled, malformed, or future unknown states. An
                        // absent key remains distinct for legacy/manual
                        // receipts that predate the post-job state machine.
                        let status = value
                            .as_str()
                            .filter(|status| status.len() <= 64)
                            .unwrap_or("<invalid>");
                        return Some((kind.clone(), status.to_string()));
                    }
                    let status = value.as_str()?;
                    POST_JOB_STATUSES
                        .contains(&status)
                        .then(|| (kind.clone(), status.to_string()))
                })
                .collect()
        })
        .unwrap_or_default();
    let post_job_requests = value
        .get("post_job_requests")
        .filter(|_| session_id.is_some())
        .and_then(serde_json::Value::as_object)
        .map(|items| {
            items
                .iter()
                .filter_map(|(kind, request)| {
                    if !["minutes", "open_items", "meeting_memory"].contains(&kind.as_str()) {
                        return None;
                    }
                    let request = request.as_str()?;
                    if request.trim().is_empty()
                        || request.len() > 128
                        || request.chars().any(char::is_control)
                    {
                        return None;
                    }
                    Some((kind.clone(), request.to_string()))
                })
                .collect()
        })
        .unwrap_or_default();
    let lifecycle_state = value
        .get("lifecycle_state")
        .filter(|_| session_id.is_some())
        .and_then(serde_json::Value::as_str)
        .filter(|state| {
            [
                "starting",
                "recording",
                "paused",
                "quiescing",
                "sealed",
                "finalizing",
                "complete",
                "complete_degraded",
                "failed",
            ]
            .contains(state)
        })
        .map(str::to_string);
    let capture_recovery_status = value
        .get("capture_sparse_v3_recovery")
        .filter(|_| {
            session_id.is_some()
                && value
                    .get("capture_authority_backend")
                    .and_then(serde_json::Value::as_str)
                    == Some("sparse_segmented_v3")
        })
        .filter(|recovery| {
            recovery
                .get("initial_lifecycle")
                .and_then(serde_json::Value::as_str)
                == Some("OPEN")
                && recovery
                    .get("generation")
                    .and_then(serde_json::Value::as_u64)
                    .is_some()
                && recovery
                    .get("tip_sha256")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|tip| {
                        tip.len() == 64
                            && tip
                                .bytes()
                                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
                    })
        })
        .and_then(|recovery| recovery.get("status"))
        .and_then(serde_json::Value::as_str)
        .filter(|status| {
            matches!(
                *status,
                "open_requires_terminal_authority" | "open_requires_lane_admission_authority"
            )
        })
        .map(str::to_string);
    let transcript_needs_review = session_id.is_some()
        && (value
            .get("transcript_incomplete")
            .and_then(serde_json::Value::as_bool)
            == Some(true)
            || value
                .pointer("/record_incomplete_counts/review_required")
                .and_then(serde_json::Value::as_u64)
                .is_some_and(|count| count > 0));
    SessionDisplayMetadata {
        session_id,
        created_at,
        created_sort_nanos,
        duration_seconds,
        mode,
        language,
        post_jobs,
        summary_recovery_request_id: value
            .get("summary_recovery")
            .filter(|receipt| {
                receipt["session_id"] == value["session_id"]
                    && receipt["recorder_incarnation"] == value["recorder_incarnation"]
            })
            .and_then(|receipt| receipt["request_id"].as_str())
            .filter(|request| {
                !request.is_empty()
                    && request.len() <= 128
                    && request.bytes().all(|b| (33..=126).contains(&b))
            })
            .map(str::to_string),
        post_job_requests,
        transcript_needs_review,
        lifecycle_state,
        capture_recovery_status,
    }
}

// ---------------------------------------------------------------------------
// F-21 / F-22 (QA audit 2026-08-08): bound the session browser.
//
// `list_sessions` walked EVERY session directory and, to produce a ~90-character
// preview label, did a full `read_to_string` of that session's entire
// `transcript.txt` — an hour-long meeting's transcript read in full, discarded
// after its first line, once per session, on every open of the browser. It then
// summed the top-level file sizes, which excluded `clips/` (F-22) and so
// reported a number that was both expensive and wrong.
//
// Three bounds, all of them established patterns in this file (cf. the
// `.take(20)` at the diagnostics site):
//   * the preview reads at most PREVIEW_HEAD_BYTES from the head of the file,
//   * the listing is paged (`limit`/`offset`), with a default cap, and
//     `count_sessions` gives the cheap total the UI needs to page,
//   * the size is genuinely recursive but memoised per session, keyed on a
//     signature that changes whenever the session's own or its subdirectories'
//     contents change.
// ---------------------------------------------------------------------------

/// How much of a transcript is read to produce its one-line preview. The first
/// `[hh:mm:ss] (speaker): text` line lives within the first few hundred bytes
/// of every transcript this app writes; 8 KiB is generous headroom for a long
/// leading header without ever being proportional to meeting length.
const PREVIEW_HEAD_BYTES: usize = 8 * 1024;

/// Default page size when the caller does not ask for one. Above today's
/// real-world archive size (69 directories at audit time), so nothing changes
/// for current users, while the worst case stops being unbounded.
const SESSION_LIST_DEFAULT_LIMIT: usize = 200;

/// Hard ceiling on a single page, whatever the caller asks for.
const SESSION_LIST_MAX_LIMIT: usize = 1_000;

/// Depth and entry ceilings for the recursive size walk. A session directory is
/// shallow by construction (`clips/` is the only nesting), so these exist purely
/// so a symlink loop or a pathological tree cannot turn a browser refresh into
/// an unbounded filesystem crawl.
const SIZE_WALK_MAX_DEPTH: u32 = 6;
const SIZE_WALK_MAX_ENTRIES: usize = 50_000;

/// Total bytes under `path`, following no symlinks and giving up rather than
/// crawling forever. Returns the bytes counted and whether the walk was
/// truncated by a ceiling (a truncated total is an under-count, never an
/// over-count, so it is safe to display but must not be presented as exact).
fn recursive_dir_size(path: &Path) -> (u64, bool) {
    let mut total: u64 = 0;
    let mut visited: usize = 0;
    let mut truncated = false;
    let mut stack: Vec<(PathBuf, u32)> = vec![(path.to_path_buf(), 0)];
    while let Some((dir, depth)) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            visited += 1;
            if visited > SIZE_WALK_MAX_ENTRIES {
                return (total, true);
            }
            // symlink_metadata: a symlink is counted as its own (tiny) size and
            // never followed, so a link back into the tree cannot loop and a
            // link out of it cannot bill an unrelated directory to this session.
            let Ok(meta) = entry.metadata_no_follow() else {
                continue;
            };
            if meta.is_dir() {
                if depth + 1 > SIZE_WALK_MAX_DEPTH {
                    truncated = true;
                    continue;
                }
                stack.push((entry.path(), depth + 1));
            } else {
                total = total.saturating_add(meta.len());
            }
        }
    }
    (total, truncated)
}

/// `DirEntry::metadata()` follows symlinks; this does not.
trait NoFollowMetadata {
    fn metadata_no_follow(&self) -> std::io::Result<std::fs::Metadata>;
}

impl NoFollowMetadata for std::fs::DirEntry {
    fn metadata_no_follow(&self) -> std::io::Result<std::fs::Metadata> {
        std::fs::symlink_metadata(self.path())
    }
}

/// A cheap fingerprint of a session's shape: the mtime of the session folder
/// combined with the mtimes of its immediate subdirectories.
///
/// The session folder's own mtime changes when a top-level file is added or
/// removed, but NOT when a clip is written inside `clips/` — which is exactly
/// the case F-22 is about. Folding in the subdirectory mtimes closes that hole
/// while staying O(top-level entries) rather than O(tree).
fn session_size_signature(path: &Path) -> u64 {
    /// NANOSECOND resolution, deliberately. A second-resolution mtime leaves a
    /// window in which a clip written in the same second as the previous walk
    /// does not change the signature, so the cache serves a stale size for the
    /// live session — the one case that matters most. APFS and NTFS both keep
    /// sub-second timestamps, so there is no reason to throw that away.
    fn mtime(meta: &std::fs::Metadata) -> u64 {
        meta.modified()
            .ok()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|delta| delta.as_nanos() as u64)
            .unwrap_or(0)
    }
    let mut signature = std::fs::metadata(path).as_ref().map(mtime).unwrap_or(0);
    let mut children: u64 = 0;
    if let Ok(entries) = std::fs::read_dir(path) {
        for entry in entries.flatten() {
            children = children.wrapping_add(1);
            if let Ok(meta) = entry.metadata_no_follow() {
                if meta.is_dir() {
                    // Order-independent (read_dir order is not stable), so the
                    // signature is a function of the contents, not the listing.
                    signature ^= mtime(&meta).rotate_left(17);
                }
            }
        }
    }
    signature.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ children
}

type SessionSizeCache = std::sync::Mutex<std::collections::HashMap<String, (u64, u64, bool)>>;

fn session_size_cache() -> &'static SessionSizeCache {
    static CACHE: std::sync::OnceLock<SessionSizeCache> = std::sync::OnceLock::new();
    CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

/// Recursive session size, memoised against `session_size_signature`.
///
/// A finished session is walked once and then answered from memory forever; a
/// live session is re-walked only when its shape actually changed.
fn cached_session_size(name: &str, path: &Path) -> (u64, bool) {
    let signature = session_size_signature(path);
    if let Ok(cache) = session_size_cache().lock() {
        if let Some(&(cached_signature, bytes, truncated)) = cache.get(name) {
            if cached_signature == signature {
                return (bytes, truncated);
            }
        }
    }
    let (bytes, truncated) = recursive_dir_size(path);
    if let Ok(mut cache) = session_size_cache().lock() {
        cache.insert(name.to_string(), (signature, bytes, truncated));
    }
    (bytes, truncated)
}

/// The first transcript line's spoken text, read from the HEAD of the file.
///
/// Reads at most `PREVIEW_HEAD_BYTES`. Because that cut can land mid-line and
/// mid-UTF-8, the final partial line is dropped unless the whole file fit —
/// otherwise a preview could show a truncated word or a replacement character
/// as if it were the transcript's actual content.
fn transcript_preview(path: &Path) -> String {
    let Ok(mut file) = std::fs::File::open(path) else {
        return String::new();
    };
    let mut head = vec![0_u8; PREVIEW_HEAD_BYTES];
    let mut filled = 0;
    while filled < head.len() {
        match file.read(&mut head[filled..]) {
            Ok(0) => break,
            Ok(n) => filled += n,
            Err(_) => break,
        }
    }
    let complete = filled < PREVIEW_HEAD_BYTES;
    head.truncate(filled);
    let text = String::from_utf8_lossy(&head);
    let mut lines: Vec<&str> = text.lines().collect();
    if !complete && !text.ends_with('\n') {
        lines.pop();
    }
    lines
        .into_iter()
        .find(|line| line.starts_with('['))
        .map(|line| {
            line.split_once("): ")
                .map(|(_, suffix)| suffix)
                .unwrap_or(line)
                .chars()
                .take(90)
                .collect()
        })
        .unwrap_or_default()
}

/// Reject a session name that could escape the recordings dir.
fn safe_session_name(name: &str) -> bool {
    !name.is_empty() && !name.contains('/') && !name.contains('\\') && !name.contains("..")
}

/// Clamp caller-supplied paging to something this command will actually do.
/// Pure so the clamping rules are testable without a filesystem.
fn session_page_bounds(limit: Option<usize>, offset: Option<usize>) -> (usize, usize) {
    let limit = limit
        .unwrap_or(SESSION_LIST_DEFAULT_LIMIT)
        .clamp(1, SESSION_LIST_MAX_LIMIT);
    (limit, offset.unwrap_or(0))
}

/// Every real (non-symlink) session directory name paired with its stable
/// legacy display epoch — the cheap half used by counts and storage totals
/// (one `read_dir`, bounded top-level metadata only, no recursion).
fn session_directory_entries(base: &Path) -> Result<Vec<(String, u64)>, String> {
    let entries = match std::fs::read_dir(base) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(format!("read {}: {error}", base.display())),
    };
    Ok(entries
        .flatten()
        .filter_map(|entry| {
            let metadata = entry.metadata_no_follow().ok()?;
            if !metadata.file_type().is_dir() {
                return None;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            // Native append-before-send must create this directory before a
            // meeting exists. Never count/show that proven-empty bootstrap as
            // a session while the exact abort worker retires it. Quarantine
            // names are abort-owned and likewise never user meetings.
            if name.starts_with(".capture-abort-")
                || matches!(
                    inspect_aborted_capture_directory(base, &name),
                    AbortedCaptureDirectoryDecision::DeleteBootstrap
                )
            {
                return None;
            }
            let unix_seconds = |time: std::time::SystemTime| {
                time.duration_since(std::time::UNIX_EPOCH)
                    .ok()
                    .map(|delta| delta.as_secs())
            };
            // Legacy/recovered sessions may have no created_at. Recovery and
            // post-jobs add files and therefore advance directory mtime,
            // which used to relabel an old meeting as "today". Prefer the
            // immutable directory birth time where the filesystem provides
            // it; otherwise use the earliest core capture artifact timestamp.
            let mut legacy_epoch = metadata.created().ok().and_then(unix_seconds);
            for artifact in [
                "audio.wav",
                "audio.mp3",
                "mic.pcm",
                "system.pcm",
                "mic.wav",
                "system.wav",
                "utterances.jsonl",
                "transcript.txt",
            ] {
                let Ok(core) = std::fs::symlink_metadata(entry.path().join(artifact)) else {
                    continue;
                };
                if !core.file_type().is_file() {
                    continue;
                }
                let candidate = [
                    core.created().ok().and_then(unix_seconds),
                    core.modified().ok().and_then(unix_seconds),
                ]
                .into_iter()
                .flatten()
                .min();
                if let Some(candidate) = candidate {
                    legacy_epoch =
                        Some(legacy_epoch.map_or(candidate, |prior| prior.min(candidate)));
                }
            }
            let fallback = metadata.modified().ok().and_then(unix_seconds).unwrap_or(0);
            Some((name, legacy_epoch.unwrap_or(fallback)))
        })
        .collect())
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SessionDirectoryIndexEntry {
    name: String,
    modified: u64,
    metadata: SessionDisplayMetadata,
    sort_nanos: i128,
}

/// Listing index ordered by immutable session.json `created_at`. Legacy
/// sessions without a safe/valid manifest retain mtime ordering. Name is the
/// final deterministic tiebreak, so equal timestamps never repeat or skip a
/// row merely because `read_dir` changed order between page requests.
fn session_directory_index(base: &Path) -> Result<Vec<SessionDirectoryIndexEntry>, String> {
    let mut index: Vec<SessionDirectoryIndexEntry> = session_directory_entries(base)?
        .into_iter()
        .map(|(name, modified)| {
            let metadata = session_display_metadata(&base.join(&name));
            let sort_nanos = metadata
                .created_sort_nanos
                .unwrap_or_else(|| i128::from(modified) * 1_000_000_000);
            SessionDirectoryIndexEntry {
                name,
                modified,
                metadata,
                sort_nanos,
            }
        })
        .collect();
    index.sort_by(|left, right| {
        right
            .sort_nanos
            .cmp(&left.sort_nanos)
            .then_with(|| left.name.cmp(&right.name))
    });
    Ok(index)
}

/// How many sessions exist. One `read_dir`, no file contents — the cheap total
/// the browser needs to page without materialising every row (F-21).
#[tauri::command]
pub(crate) async fn count_sessions() -> Result<usize, String> {
    Ok(session_directory_entries(&recordings_dir()?)?.len())
}

/// List recorded sessions (newest first) with light metadata for the browser.
///
/// F-21: paged. `limit` defaults to `SESSION_LIST_DEFAULT_LIMIT` and is capped
/// at `SESSION_LIST_MAX_LIMIT`; `offset` defaults to 0. Both are optional, so
/// the existing zero-argument `invoke("list_sessions")` keeps working and
/// simply gets the first (default-sized) page. Pair with `count_sessions` to
/// know whether more pages exist.
#[tauri::command]
pub(crate) async fn list_sessions(
    limit: Option<usize>,
    offset: Option<usize>,
) -> Result<Vec<SessionInfo>, String> {
    list_sessions_at(&recordings_dir()?, limit, offset)
}

// A recovery can start and finish between two list snapshots. These hints
// invalidate displayed files only. Reads still use the bounded artifact checks.
fn artifact_revision(path: &Path) -> Option<String> {
    let meta = path.symlink_metadata().ok()?;
    if !meta.is_file() {
        return None;
    }
    let stamp = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?;
    Some(format!("{}-{}", stamp.as_nanos(), meta.len()))
}

// Human review changes independently of capture events, including deletion.
// These metadata-only hints invalidate the same bounded recovery view.
fn recovery_artifact_revision(path: &Path) -> Option<String> {
    let events = artifact_revision(&path.join("events.jsonl"));
    match artifact_revision(&path.join(RECOVERY_TRANSCRIPTS_FILE)) {
        Some(reviews) => Some(format!("{}:reviews:{reviews}", events.unwrap_or_default())),
        None => events,
    }
}

/// The filesystem half of the `list_sessions` Tauri command.
///
/// Keeping the command as a one-line adapter lets the silent cross-process
/// smoke harness exercise the exact enumeration implementation against a
/// repository fixture without launching a WebView or touching the operator's
/// real meeting archive.  Production and the probe therefore cannot drift
/// into two independently implemented directory walkers.
fn list_sessions_at(
    base: &Path,
    limit: Option<usize>,
    offset: Option<usize>,
) -> Result<Vec<SessionInfo>, String> {
    let (limit, offset) = session_page_bounds(limit, offset);
    let index = session_directory_index(base)?;

    let mut out: Vec<SessionInfo> = Vec::new();
    // Ordering has already read at most SESSION_MANIFEST_MAX_BYTES per session
    // to obtain immutable created_at. Only the requested page receives the
    // heavier transcript preview/duration and recursive-size hydration below.
    for entry in index.into_iter().skip(offset).take(limit) {
        let SessionDirectoryIndexEntry {
            name,
            modified,
            metadata,
            ..
        } = entry;
        let path = base.join(&name);
        let transcript = path.join("transcript.txt");
        let (size_bytes, _truncated) = cached_session_size(&name, &path);
        let duration_seconds = metadata
            .duration_seconds
            .or_else(|| transcript_duration_seconds(&transcript));
        let open_items_receipt = if metadata.session_id.as_deref() == Some(name.as_str())
            && open_items_state_allows_artifact(&metadata)
        {
            verified_open_items_receipt(&path, &name)
        } else {
            None
        };
        let has_open_items = open_items_receipt == Some(OpenItemsReceiptOutcome::Complete);
        let open_items_receipt = open_items_receipt.map(|outcome| match outcome {
            OpenItemsReceiptOutcome::Complete => "complete",
            OpenItemsReceiptOutcome::SkippedNoItems => "skipped_no_items",
            OpenItemsReceiptOutcome::SkippedDisabled => "skipped_disabled",
        });
        out.push(SessionInfo {
            transcript_revision: artifact_revision(&transcript),
            summary_revision: artifact_revision(&path.join("summary.txt")),
            summary_json_revision: artifact_revision(&path.join("summary.json")),
            recovery_revision: recovery_artifact_revision(&path),
            manifest_revision: artifact_revision(&path.join("session.json")),
            drops_revision: artifact_revision(&path.join("asr_drops.jsonl")),
            has_transcript: transcript.is_file(),
            has_summary: path.join("summary.txt").is_file(),
            has_audio: path.join("audio.mp3").is_file() || path.join("audio.wav").is_file(),
            has_minutes: crate::minutes_semantic_authority::minutes_available_at(base, &name),
            has_open_items,
            open_items_receipt,
            preview: transcript_preview(&transcript),
            duration_seconds,
            created_at: metadata.created_at,
            mode: metadata.mode,
            language: metadata.language,
            post_jobs: metadata.post_jobs,
            post_job_requests: metadata.post_job_requests,
            summary_recovery_request_id: metadata.summary_recovery_request_id,
            lifecycle_state: metadata.lifecycle_state,
            transcript_needs_review: metadata.transcript_needs_review,
            capture_recovery_status: metadata.capture_recovery_status,
            name,
            modified,
            size_bytes,
        });
    }
    Ok(out)
}

/// F-22: what the recordings archive is costing, and whether the volume it
/// lives on is about to become a problem.
///
/// The session browser previously showed a per-session number that excluded
/// `clips/` and never showed a total or any disk-pressure signal at all, so
/// "the disk filled up mid-meeting" was undetectable in-app until it happened.
/// Totals reuse the same memoised recursive walk the listing does, so calling
/// this after a listing is nearly free.
#[tauri::command]
pub(crate) async fn storage_status() -> Result<serde_json::Value, String> {
    let base = recordings_dir()?;
    let index = session_directory_entries(&base)?;
    let mut total_bytes: u64 = 0;
    let mut truncated_any = false;
    for (name, _) in &index {
        let (bytes, truncated) = cached_session_size(name, &base.join(name));
        total_bytes = total_bytes.saturating_add(bytes);
        truncated_any |= truncated;
    }
    let capacity = crate::paths::filesystem_capacity(&base);
    Ok(serde_json::json!({
        "recordings_dir": base.display().to_string(),
        "session_count": index.len(),
        "total_bytes": total_bytes,
        // Null rather than 0 when the volume cannot be queried: "unknown" and
        // "full" must not render identically.
        "capacity_bytes": capacity.map(|(capacity, _)| capacity),
        "available_bytes": capacity.map(|(_, available)| available),
        "pressure": storage_pressure(capacity),
        // True when a size walk hit its depth/entry ceiling, i.e. the totals
        // are a lower bound rather than exact.
        "size_truncated": truncated_any,
    }))
}

/// Disk-pressure level from the volume's free space.
///
/// Thresholds are absolute-OR-relative on purpose: 5% of a 4 TB disk is still
/// 200 GB (not a problem), while 5% of a 128 GB disk is 6 GB (about one long
/// meeting's clips). Whichever signal fires first wins.
pub(crate) fn storage_pressure(capacity: Option<(u64, u64)>) -> &'static str {
    const GIB: u64 = 1024 * 1024 * 1024;
    let Some((capacity, available)) = capacity else {
        return "unknown";
    };
    if capacity == 0 {
        return "unknown";
    }
    // Absolute thresholds from the measured meeting footprint (~0.34 GB/hour;
    // an 8-hour dual-capture session is ~5.4 GB). Volume percentage says
    // nothing about whether the next meeting fits, so it is not used.
    if available < 2 * GIB {
        "critical"
    } else if available < 6 * GIB {
        "low"
    } else {
        "ok"
    }
}

/// Filenames `read_session_file` may read. Module-level (not function-local)
/// so its own regression test in `mod tests` below exercises the real
/// array, not a copy that could silently drift from it.
const READ_SESSION_FILE_ALLOWED: [&str; 7] = [
    "transcript.txt",
    "summary.txt",
    "summary.json",
    "diarization.txt",
    "utterances.jsonl",
    "corrections.jsonl",
    "asr_drops.jsonl",
];

// An eight-hour session can produce tens of thousands of short utterances,
// but none of these renderer-facing commands may materialize an arbitrarily
// large or arbitrarily deep artifact. The JSONL/transcript allowance is large
// enough for 100,000 compact rows; summaries and correction logs have tighter
// product-specific ceilings. Per-utterance WAVs are normally below 300 KiB
// (8 s, 16-kHz mono PCM plus padding); 1 MiB leaves generous format headroom.
const SESSION_TEXT_MAX_ROWS: usize = 100_000;
const SESSION_TRANSCRIPT_MAX_BYTES: u64 = 64 * 1024 * 1024;
const SESSION_UTTERANCES_MAX_BYTES: u64 = 128 * 1024 * 1024;
const SESSION_SUMMARY_MAX_BYTES: u64 = 4 * 1024 * 1024;
const SESSION_DIARIZATION_MAX_BYTES: u64 = 16 * 1024 * 1024;
const SESSION_AUDIO_CLIP_MAX_BYTES: u64 = 1024 * 1024;
const SESSION_AUDIO_MAX_CHUNKS: usize = 1024;

#[derive(Clone, Copy)]
struct SessionArtifactLimits {
    max_bytes: u64,
    max_rows: Option<usize>,
}

fn session_text_limits(file: &str) -> Option<SessionArtifactLimits> {
    let limits = match file {
        "transcript.txt" => SessionArtifactLimits {
            max_bytes: SESSION_TRANSCRIPT_MAX_BYTES,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
        "utterances.jsonl" => SessionArtifactLimits {
            max_bytes: SESSION_UTTERANCES_MAX_BYTES,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
        "corrections.jsonl" => SessionArtifactLimits {
            max_bytes: CORRECTIONS_MAX_BYTES,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
        "asr_drops.jsonl" => SessionArtifactLimits {
            max_bytes: 8 * 1024 * 1024,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
        "diarization.txt" => SessionArtifactLimits {
            max_bytes: SESSION_DIARIZATION_MAX_BYTES,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
        "summary.txt" | "summary.json" => SessionArtifactLimits {
            max_bytes: SESSION_SUMMARY_MAX_BYTES,
            max_rows: Some(20_000),
        },
        _ => return None,
    };
    Some(limits)
}

fn unavailable_artifact(path: &Path, detail: impl std::fmt::Display) -> String {
    format!("session artifact unavailable: {}: {detail}", path.display())
}

fn corrupt_artifact(path: &Path, detail: impl std::fmt::Display) -> String {
    format!(
        "session artifact corrupt or unsafe: {}: {detail}",
        path.display()
    )
}

fn oversized_artifact(path: &Path, detail: impl std::fmt::Display) -> String {
    format!("session artifact oversized: {}: {detail}", path.display())
}

#[cfg(unix)]
fn same_file_identity(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    left.dev() == right.dev() && left.ino() == right.ino()
}

#[cfg(not(unix))]
fn same_file_identity(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    // On platforms where std does not expose a stable file ID, the
    // symlink/reparse checks plus size and modification-time fence are the
    // strongest portable comparison available.
    left.len() == right.len() && left.modified().ok() == right.modified().ok()
}

fn same_file_version(left: &std::fs::Metadata, right: &std::fs::Metadata) -> bool {
    let portable = same_file_identity(left, right)
        && left.len() == right.len()
        && left.modified().ok() == right.modified().ok();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        portable
            && left.ctime() == right.ctime()
            && left.ctime_nsec() == right.ctime_nsec()
            && left.mtime() == right.mtime()
            && left.mtime_nsec() == right.mtime_nsec()
    }
    #[cfg(not(unix))]
    {
        portable
    }
}

fn require_unique_regular_file(path: &Path, metadata: &std::fs::Metadata) -> Result<(), String> {
    if !metadata.file_type().is_file() {
        return Err(corrupt_artifact(path, "expected a regular file"));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        if metadata.nlink() != 1 {
            return Err(corrupt_artifact(
                path,
                format!(
                    "hard-linked files are refused (link count {})",
                    metadata.nlink()
                ),
            ));
        }
    }
    Ok(())
}

fn validate_artifact_parent(root: &Path, path: &Path) -> Result<(), String> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| corrupt_artifact(path, "path escapes the recordings root"))?;
    let parent = relative
        .parent()
        .ok_or_else(|| corrupt_artifact(path, "artifact has no session parent"))?;
    let mut cursor = root.to_path_buf();
    for component in parent.components() {
        let std::path::Component::Normal(part) = component else {
            return Err(corrupt_artifact(path, "non-normal path component"));
        };
        cursor.push(part);
        let metadata = std::fs::symlink_metadata(&cursor)
            .map_err(|error| unavailable_artifact(&cursor, error))?;
        if metadata.file_type().is_symlink() || !metadata.file_type().is_dir() {
            return Err(corrupt_artifact(
                &cursor,
                "session path component is not a real directory",
            ));
        }
    }
    let canonical_root = root
        .canonicalize()
        .map_err(|error| unavailable_artifact(root, error))?;
    let canonical_parent = path
        .parent()
        .expect("parent checked above")
        .canonicalize()
        .map_err(|error| unavailable_artifact(path, error))?;
    if !canonical_parent.starts_with(&canonical_root) {
        return Err(corrupt_artifact(
            path,
            "resolved parent escapes recordings root",
        ));
    }
    Ok(())
}

#[cfg(test)]
std::thread_local! {
    // One shot and thread-local: only the deterministic disposable reader
    // test installs this boundary, never production or another test thread.
    static SESSION_ARTIFACT_PRE_OPEN: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = std::cell::RefCell::new(None);
}

fn read_bounded_session_artifact_with_hook<F>(
    root: &Path,
    path: &Path,
    limits: SessionArtifactLimits,
    after_open: F,
) -> Result<Vec<u8>, String>
where
    F: FnOnce(),
{
    read_bounded_session_artifact_slice(root, path, limits, None, after_open)
}

struct SessionArtifactRange {
    offset: u64,
    length: u64,
    expected_size: u64,
    header: Option<Vec<u8>>,
}

fn read_bounded_session_artifact_slice<F: FnOnce()>(
    root: &Path,
    path: &Path,
    limits: SessionArtifactLimits,
    range: Option<SessionArtifactRange>,
    after_open: F,
) -> Result<Vec<u8>, String> {
    validate_artifact_parent(root, path)?;
    let before =
        std::fs::symlink_metadata(path).map_err(|error| unavailable_artifact(path, error))?;
    if before.file_type().is_symlink() {
        return Err(corrupt_artifact(path, "symbolic links are refused"));
    }
    require_unique_regular_file(path, &before)?;
    if range.is_none() && before.len() > limits.max_bytes {
        return Err(oversized_artifact(
            path,
            format!(
                "{} bytes exceeds the {}-byte limit",
                before.len(),
                limits.max_bytes
            ),
        ));
    }
    let canonical_root = root
        .canonicalize()
        .map_err(|error| unavailable_artifact(root, error))?;
    let canonical_path = path
        .canonicalize()
        .map_err(|error| unavailable_artifact(path, error))?;
    if !canonical_path.starts_with(&canonical_root) {
        return Err(corrupt_artifact(
            path,
            "resolved file escapes recordings root",
        ));
    }

    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    #[cfg(test)]
    SESSION_ARTIFACT_PRE_OPEN.with(|slot| {
        let hook = slot.borrow_mut().take();
        if let Some(hook) = hook {
            hook();
        }
    });
    let mut file = options
        .open(path)
        .map_err(|error| unavailable_artifact(path, format!("open failed: {error}")))?;
    let opened = file
        .metadata()
        .map_err(|error| unavailable_artifact(path, format!("metadata failed: {error}")))?;
    require_unique_regular_file(path, &opened)?;
    if !same_file_version(&before, &opened) {
        return Err(corrupt_artifact(
            path,
            "file changed between inspection and open",
        ));
    }

    after_open();
    let mut bytes = Vec::with_capacity(
        usize::try_from(opened.len().min(limits.max_bytes).min(1024 * 1024)).unwrap_or(0),
    );
    let read_limit = if let Some(range) = &range {
        if opened.len() != range.expected_size
            || range.length > limits.max_bytes
            || range
                .offset
                .checked_add(range.length)
                .is_none_or(|end| end > range.expected_size)
        {
            return Err(corrupt_artifact(
                path,
                "saved sample range exceeds audio authority",
            ));
        }
        if let Some(expected_header) = &range.header {
            let mut header = vec![0; expected_header.len()];
            file.read_exact(&mut header)
                .map_err(|error| unavailable_artifact(path, error))?;
            if header != *expected_header {
                return Err(corrupt_artifact(
                    path,
                    "channel WAV header disagrees with session",
                ));
            }
        }
        file.seek(SeekFrom::Start(range.offset))
            .map_err(|error| unavailable_artifact(path, error))?;
        range.length
    } else {
        limits.max_bytes + 1
    };
    let mut bounded = file.take(read_limit);
    bounded
        .read_to_end(&mut bytes)
        .map_err(|error| unavailable_artifact(path, format!("read failed: {error}")))?;
    if range.is_some() && bytes.len() as u64 != read_limit {
        return Err(corrupt_artifact(path, "saved sample range was truncated"));
    }
    if bytes.len() as u64 > limits.max_bytes {
        return Err(oversized_artifact(
            path,
            format!("content exceeds the {}-byte limit", limits.max_bytes),
        ));
    }
    if let Some(max_rows) = limits.max_rows {
        let rows = bytes.iter().filter(|byte| **byte == b'\n').count()
            + usize::from(!bytes.is_empty() && bytes.last() != Some(&b'\n'));
        if rows > max_rows {
            return Err(oversized_artifact(
                path,
                format!("{rows} rows exceeds the {max_rows}-row limit"),
            ));
        }
    }

    let opened_after = bounded.into_inner().metadata().map_err(|error| {
        unavailable_artifact(path, format!("post-read metadata failed: {error}"))
    })?;
    // Re-resolve every parent after the read as well. File identity alone is
    // not enough if an attacker moves the original directory and replaces an
    // intermediate component with a link to that same inode outside root.
    validate_artifact_parent(root, path)?;
    let path_after = std::fs::symlink_metadata(path)
        .map_err(|error| corrupt_artifact(path, format!("path vanished after read: {error}")))?;
    if path_after.file_type().is_symlink()
        || !same_file_version(&opened, &opened_after)
        || !same_file_version(&opened_after, &path_after)
    {
        return Err(corrupt_artifact(
            path,
            "file or path changed while being read",
        ));
    }
    require_unique_regular_file(path, &path_after)?;
    Ok(bytes)
}

fn read_bounded_session_artifact(
    root: &Path,
    path: &Path,
    limits: SessionArtifactLimits,
) -> Result<Vec<u8>, String> {
    read_bounded_session_artifact_with_hook(root, path, limits, || {})
}

// A close-only persistence barrier. Never route ordinary session browsing
// through it: a visible candidate receipt is not already-durable authority.
fn read_close_manifest_with_barrier<V>(
    root: &Path,
    path: &Path,
    validate: V,
) -> Result<Vec<u8>, String>
where
    V: FnOnce(&[u8]) -> Result<(), String>,
{
    #[cfg(unix)]
    return read_close_manifest_with_barrier_hooks(
        root,
        path,
        validate,
        |_| {},
        |file, stage| {
            file.sync_all()
                .map_err(|error| format!("close {stage} durability failed: {error}"))
        },
    );
    #[cfg(windows)]
    return crate::platform::close_manifest::read_with_barrier(
        root,
        path,
        SESSION_MANIFEST_MAX_BYTES,
        validate,
    );
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (root, path, validate);
        Err("durable Save & close is unsupported until native Windows held-handle directory flushing is qualified; recording data is retained".into())
    }
}

#[cfg(unix)]
fn read_close_manifest_with_barrier_hooks<V, H, S>(
    root: &Path,
    path: &Path,
    validate: V,
    mut hook: H,
    mut sync: S,
) -> Result<Vec<u8>, String>
where
    V: FnOnce(&[u8]) -> Result<(), String>,
    H: FnMut(&str),
    S: FnMut(&std::fs::File, &str) -> Result<(), String>,
{
    use std::os::fd::{AsRawFd as _, FromRawFd as _};
    use std::os::unix::ffi::OsStrExt as _;
    // Root ancestry is retained too, not merely canonicalized before/after.
    if !root.is_absolute()
        || path.parent().and_then(Path::parent) != Some(root)
        || path.file_name() != Some(std::ffi::OsStr::new("session.json"))
    {
        return Err("invalid exact close manifest path".into());
    }
    let mut ancestry = Vec::new();
    let mut cursor = PathBuf::from("/");
    let anchor =
        std::fs::File::open(&cursor).map_err(|error| unavailable_artifact(&cursor, error))?;
    let metadata = anchor
        .metadata()
        .map_err(|error| unavailable_artifact(&cursor, error))?;
    ancestry.push((cursor.clone(), anchor, metadata));
    for component in path
        .parent()
        .ok_or("close manifest parent missing")?
        .components()
    {
        let name = match component {
            std::path::Component::RootDir => continue,
            std::path::Component::Normal(name) => name,
            _ => return Err("non-normal close ancestry".into()),
        };
        let name_c =
            std::ffi::CString::new(name.as_bytes()).map_err(|_| "invalid close directory name")?;
        let parent = &ancestry.last().ok_or("close ancestry missing")?.1;
        let fd = unsafe {
            libc::openat(
                parent.as_raw_fd(),
                name_c.as_ptr(),
                libc::O_RDONLY
                    | libc::O_DIRECTORY
                    | libc::O_NOFOLLOW
                    | libc::O_CLOEXEC
                    | libc::O_NONBLOCK,
            )
        };
        if fd < 0 {
            return Err(unavailable_artifact(
                &cursor.join(name),
                std::io::Error::last_os_error(),
            ));
        }
        let directory = unsafe { std::fs::File::from_raw_fd(fd) };
        cursor.push(name);
        let metadata = directory
            .metadata()
            .map_err(|error| unavailable_artifact(&cursor, error))?;
        if !metadata.is_dir() {
            return Err(corrupt_artifact(
                &cursor,
                "close ancestry is not a directory",
            ));
        }
        ancestry.push((cursor.clone(), directory, metadata));
    }
    let session = &ancestry.last().ok_or("close session directory missing")?.1;
    let fd = unsafe {
        libc::openat(
            session.as_raw_fd(),
            c"session.json".as_ptr(),
            libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if fd < 0 {
        return Err(unavailable_artifact(path, std::io::Error::last_os_error()));
    }
    let mut file = unsafe { std::fs::File::from_raw_fd(fd) };
    let opened = file
        .metadata()
        .map_err(|error| unavailable_artifact(path, error))?;
    require_unique_regular_file(path, &opened)?;
    if opened.len() > SESSION_MANIFEST_MAX_BYTES {
        return Err(oversized_artifact(path, "close manifest exceeds bound"));
    }
    let check = |file: &std::fs::File| -> Result<(), String> {
        for (name, directory, admitted) in &ancestry {
            let held = directory
                .metadata()
                .map_err(|error| unavailable_artifact(name, error))?;
            let named = std::fs::symlink_metadata(name)
                .map_err(|error| unavailable_artifact(name, error))?;
            if !held.is_dir()
                || !named.is_dir()
                || named.file_type().is_symlink()
                || !same_file_identity(admitted, &held)
                || !same_file_identity(&held, &named)
            {
                return Err(corrupt_artifact(name, "close directory identity changed"));
            }
            if (name == root || Some(name.as_path()) == path.parent())
                && (!same_file_version(admitted, &held) || !same_file_version(&held, &named))
            {
                return Err(corrupt_artifact(name, "close directory generation changed"));
            }
        }
        let held = file
            .metadata()
            .map_err(|error| unavailable_artifact(path, error))?;
        let named =
            std::fs::symlink_metadata(path).map_err(|error| unavailable_artifact(path, error))?;
        require_unique_regular_file(path, &held)?;
        require_unique_regular_file(path, &named)?;
        if named.file_type().is_symlink()
            || !same_file_version(&opened, &held)
            || !same_file_version(&held, &named)
        {
            return Err(corrupt_artifact(path, "close manifest generation changed"));
        }
        Ok(())
    };
    hook("opened");
    check(&file)?;
    let mut bytes = Vec::new();
    (&mut file)
        .take(SESSION_MANIFEST_MAX_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| unavailable_artifact(path, error))?;
    if bytes.len() as u64 > SESSION_MANIFEST_MAX_BYTES {
        return Err(oversized_artifact(path, "close manifest exceeds bound"));
    }
    validate(&bytes)?;
    hook("validated");
    check(&file)?;
    sync(&file, "manifest")?;
    hook("manifest");
    check(&file)?;
    sync(session, "session-directory")?;
    hook("session-directory");
    check(&file)?;
    let recordings = &ancestry
        .get(ancestry.len().checked_sub(2).ok_or("close root missing")?)
        .ok_or("close root missing")?
        .1;
    sync(recordings, "recordings-root")?;
    hook("recordings-root");
    check(&file)?;
    Ok(bytes)
}

#[cfg(unix)]
fn preferred_recovery_transcript_at(root: &Path, name: &str) -> Result<&'static str, String> {
    use serde_json::value::RawValue;
    use std::os::unix::fs::MetadataExt as _;
    #[derive(serde::Deserialize)]
    struct Selection<'a> {
        #[serde(borrow)]
        schema_version: Option<&'a RawValue>,
        #[serde(borrow)]
        utterance_count: Option<&'a RawValue>,
        #[serde(borrow)]
        utterances: Option<&'a RawValue>,
    }
    let live = "transcript.txt";
    let manifest_path = root.join(name).join("archive_manifest.json");
    let before = match std::fs::symlink_metadata(&manifest_path) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(live),
        Err(error) => return Err(unavailable_artifact(&manifest_path, error)),
    };
    // Reuse bounded/no-follow native artifact custody. Unknown or unsafe
    // object metadata cannot authorize a fallback to a potentially stale pair.
    let raw = read_bounded_session_artifact(
        root,
        &manifest_path,
        SessionArtifactLimits {
            max_bytes: 16 * 1024 * 1024,
            max_rows: None,
        },
    )?;
    let after = std::fs::symlink_metadata(&manifest_path)
        .map_err(|error| unavailable_artifact(&manifest_path, error))?;
    if !same_file_version(&before, &after) {
        return Err(corrupt_artifact(
            &manifest_path,
            "summary selection changed",
        ));
    }
    let first = |bytes: &[u8]| {
        bytes
            .iter()
            .copied()
            .find(|byte| !matches!(byte, b' ' | b'\t' | b'\r' | b'\n'))
    };
    if first(&raw) != Some(b'{') {
        return Ok(live);
    }
    let unavailable = || corrupt_artifact(&manifest_path, "summary archive selection unavailable");
    let manifest: Selection<'_> = serde_json::from_slice(&raw).map_err(|_| unavailable())?;
    let Some(schema) = manifest.schema_version else {
        return Ok(live);
    };
    if schema.get() != "true" && schema.get().parse::<f64>().ok() != Some(1.0) {
        return Ok(live);
    }
    let (Some(count), Some(rows)) = (manifest.utterance_count, manifest.utterances) else {
        return Ok(live);
    };
    if first(rows.get().as_bytes()) != Some(b'[') {
        return Ok(live);
    }
    let rows: Vec<&RawValue> = serde_json::from_str(rows.get()).map_err(|_| unavailable())?;
    if rows
        .iter()
        .any(|row| first(row.get().as_bytes()) != Some(b'{'))
    {
        return Ok(live);
    }
    // Preserve lexical integer -0: serde Value otherwise converts it to f64,
    // making it indistinguishable from Python-invalid float count -0.0.
    if count.get() != rows.len().to_string() && !(count.get() == "-0" && rows.is_empty()) {
        return Ok(live);
    }
    let archive_path = root.join(name).join("transcript_archive.txt");
    let archive = match std::fs::symlink_metadata(&archive_path) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(live),
        Err(error) => return Err(unavailable_artifact(&archive_path, error)),
    };
    if archive.file_type().is_symlink() {
        return Err(corrupt_artifact(
            &archive_path,
            "summary archive selection is unsafe",
        ));
    }
    if !archive.is_file() {
        return Ok(live);
    }
    require_unique_regular_file(&archive_path, &archive)?;
    // CPython os.path.getmtime compares floating POSIX seconds, not rounded
    // integer seconds or exact-nanosecond SystemTime ordering.
    let seconds = |metadata: &std::fs::Metadata| {
        metadata.mtime() as f64 + metadata.mtime_nsec() as f64 * 1e-9
    };
    Ok(if seconds(&after) >= seconds(&archive) {
        "transcript_archive.txt"
    } else {
        live
    })
}

// Python recovery policy digests use compact sorted JSON without the file
// serializer's trailing newline. Other receipt formats retain that newline.
fn summary_recovery_policy_sha256(policy: &serde_json::Value) -> Option<String> {
    let mut raw = canonical_json_bytes(policy)?;
    if raw.pop() != Some(b'\n') {
        return None;
    }
    Some(sha256_hex(&raw))
}

fn read_session_text_at(root: &Path, name: &str, file: &str) -> Result<String, String> {
    if !safe_session_name(name) {
        return Err("invalid session name".into());
    }
    // Virtual view only. Never expose the recovery journal to the renderer.
    if file == "recovery_ranges.jsonl" {
        return recovery_ranges_view(root, name);
    }
    if !READ_SESSION_FILE_ALLOWED.contains(&file) {
        return Err(format!("file {file:?} not allowed"));
    }
    let limits = session_text_limits(file)
        .ok_or_else(|| format!("file {file:?} has no bounded read profile"))?;
    let path = root.join(name).join(file);
    let bytes = read_bounded_session_artifact(root, &path, limits)?;
    if file == "summary.txt" || file == "summary.json" {
        let state_path = root.join(name).join("session.json");
        if state_path.exists() {
            let state_raw = read_bounded_session_artifact(
                root,
                &state_path,
                SessionArtifactLimits {
                    max_bytes: 1024 * 1024,
                    max_rows: None,
                },
            )?;
            let state: serde_json::Value = serde_json::from_slice(&state_raw)
                .map_err(|_| corrupt_artifact(&path, "summary state unavailable"))?;
            if let Some(owner) = state.get("summary_recovery") {
                let text_path = root.join(name).join("summary.txt");
                let json_path = root.join(name).join("summary.json");
                let profile = session_text_limits("summary.txt").unwrap();
                let text = read_bounded_session_artifact(root, &text_path, profile)?;
                let paired_raw = read_bounded_session_artifact(
                    root,
                    &json_path,
                    session_text_limits("summary.json").unwrap(),
                )?;
                let paired: serde_json::Value = serde_json::from_slice(&paired_raw)
                    .map_err(|_| corrupt_artifact(&path, "summary pair unavailable"))?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::MetadataExt as _;
                    let directory = std::fs::symlink_metadata(root.join(name))
                        .map_err(|_| corrupt_artifact(&path, "summary directory unavailable"))?;
                    if owner["directory_identity"]
                        != serde_json::json!([directory.dev(), directory.ino()])
                    {
                        return Err(corrupt_artifact(&path, "summary directory changed"));
                    }
                }
                #[cfg(not(unix))]
                return Err(corrupt_artifact(
                    &path,
                    "summary recovery identity unsupported",
                ));
                let source_name = owner["source"]
                    .as_str()
                    .filter(|source| ["transcript.txt", "transcript_archive.txt"].contains(source))
                    .ok_or_else(|| corrupt_artifact(&path, "summary source unavailable"))?;
                #[cfg(unix)]
                if preferred_recovery_transcript_at(root, name)? != source_name {
                    return Err(corrupt_artifact(
                        &path,
                        "summary transcript selection changed",
                    ));
                }
                let source = read_bounded_session_artifact(
                    root,
                    &root.join(name).join(source_name),
                    SessionArtifactLimits {
                        max_bytes: 16 * 1024 * 1024,
                        max_rows: None,
                    },
                )?;
                if owner["source_sha256"].as_str() != Some(sha256_hex(&source).as_str())
                    || owner["policy_sha256"].as_str()
                        != summary_recovery_policy_sha256(&state["capture_output_budget_policy"])
                            .as_deref()
                {
                    return Err(corrupt_artifact(&path, "summary source changed"));
                }
                let seal = &owner["seal"];
                let generation = seal["generation"]
                    .as_u64()
                    .ok_or_else(|| corrupt_artifact(&path, "summary seal unavailable"))?;
                let checkpoint = format!("capture-sparse-v3-checkpoint-{generation:016}.chk");
                let checkpoint_raw = read_bounded_session_artifact(
                    root,
                    &root.join(name).join(checkpoint),
                    SessionArtifactLimits {
                        max_bytes: 1024,
                        max_rows: None,
                    },
                )?;
                if *seal != state["capture_sparse_v3_manifest"]
                    || seal["final_checkpoint_sha256"].as_str()
                        != Some(sha256_hex(&checkpoint_raw).as_str())
                {
                    return Err(corrupt_artifact(&path, "summary sealed generation changed"));
                }
                let marker = &paired["_malbit_summary_publication"];
                let structured_json = paired["structured_json"].as_str().ok_or_else(|| {
                    corrupt_artifact(&path, "summary structured bytes unavailable")
                })?;
                let structured_digest = sha256_hex(structured_json.as_bytes());
                if owner["schema"] != "malbit.summary-recovery.v1"
                    || state["post_jobs"]["summary"] != "complete"
                    || owner["session_id"] != name
                    || owner["recorder_incarnation"] != state["recorder_incarnation"]
                    || marker["owner"] != *owner
                    || marker["text_sha256"].as_str() != Some(sha256_hex(&text).as_str())
                    || marker["structured_sha256"].as_str() != Some(structured_digest.as_str())
                    || state_raw
                        != read_bounded_session_artifact(
                            root,
                            &state_path,
                            SessionArtifactLimits {
                                max_bytes: 1024 * 1024,
                                max_rows: None,
                            },
                        )?
                    || (file == "summary.txt" && bytes != text)
                    || (file == "summary.json" && bytes != paired_raw)
                {
                    return Err(corrupt_artifact(&path, "summary generation unavailable"));
                }
                #[cfg(unix)]
                if preferred_recovery_transcript_at(root, name)? != source_name {
                    return Err(corrupt_artifact(
                        &path,
                        "summary transcript selection changed",
                    ));
                }
                let structured: serde_json::Value = serde_json::from_str(structured_json)
                    .map_err(|_| corrupt_artifact(&path, "summary structured JSON unavailable"))?;
                return if file == "summary.json" {
                    serde_json::to_string(&structured)
                        .map_err(|_| corrupt_artifact(&path, "summary JSON unavailable"))
                } else {
                    String::from_utf8(text)
                        .map_err(|_| corrupt_artifact(&path, "summary text unavailable"))
                };
            }
        }
    }
    String::from_utf8(bytes)
        .map_err(|error| corrupt_artifact(&path, format!("invalid UTF-8: {error}")))
}

fn validate_session_wav(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 12 {
        return Err(corrupt_artifact(path, "truncated RIFF/WAVE header"));
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(corrupt_artifact(path, "expected a RIFF/WAVE file"));
    }
    let declared_riff_size = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
    let actual_riff_size = bytes.len() - 8;
    if declared_riff_size != actual_riff_size {
        return Err(corrupt_artifact(
            path,
            format!(
                "RIFF length mismatch: header declares {declared_riff_size} bytes, file contains {actual_riff_size}"
            ),
        ));
    }

    let mut offset = 12_usize;
    let mut chunks = 0_usize;
    let mut found_format = false;
    let mut found_data = false;
    while offset < bytes.len() {
        chunks += 1;
        if chunks > SESSION_AUDIO_MAX_CHUNKS {
            return Err(corrupt_artifact(
                path,
                format!("more than {SESSION_AUDIO_MAX_CHUNKS} WAV chunks"),
            ));
        }
        let header_end = offset
            .checked_add(8)
            .ok_or_else(|| corrupt_artifact(path, "WAV chunk header overflow"))?;
        if header_end > bytes.len() {
            return Err(corrupt_artifact(path, "truncated WAV chunk header"));
        }
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_size =
            u32::from_le_bytes(bytes[offset + 4..header_end].try_into().unwrap()) as usize;
        let data_end = header_end
            .checked_add(chunk_size)
            .ok_or_else(|| corrupt_artifact(path, "WAV chunk length overflow"))?;
        if data_end > bytes.len() {
            return Err(corrupt_artifact(
                path,
                format!(
                    "truncated WAV chunk {:?}: declares {chunk_size} bytes",
                    String::from_utf8_lossy(chunk_id)
                ),
            ));
        }

        if chunk_id == b"fmt " {
            if found_format {
                return Err(corrupt_artifact(path, "duplicate WAV fmt chunk"));
            }
            if chunk_size < 16 {
                return Err(corrupt_artifact(
                    path,
                    "WAV fmt chunk is shorter than 16 bytes",
                ));
            }
            let format = u16::from_le_bytes(bytes[header_end..header_end + 2].try_into().unwrap());
            let channels =
                u16::from_le_bytes(bytes[header_end + 2..header_end + 4].try_into().unwrap());
            let sample_rate =
                u32::from_le_bytes(bytes[header_end + 4..header_end + 8].try_into().unwrap());
            let byte_rate =
                u32::from_le_bytes(bytes[header_end + 8..header_end + 12].try_into().unwrap());
            let block_align =
                u16::from_le_bytes(bytes[header_end + 12..header_end + 14].try_into().unwrap());
            let bits_per_sample =
                u16::from_le_bytes(bytes[header_end + 14..header_end + 16].try_into().unwrap());
            if format != 1
                || channels != 1
                || sample_rate != 16_000
                || byte_rate != 32_000
                || block_align != 2
                || bits_per_sample != 16
            {
                return Err(corrupt_artifact(
                    path,
                    "unsupported WAV format; expected 16-kHz mono 16-bit PCM",
                ));
            }
            found_format = true;
        } else if chunk_id == b"data" {
            if found_data {
                return Err(corrupt_artifact(path, "duplicate WAV data chunk"));
            }
            if chunk_size == 0 || chunk_size % 2 != 0 {
                return Err(corrupt_artifact(
                    path,
                    "WAV data must contain complete non-empty 16-bit samples",
                ));
            }
            found_data = true;
        }

        offset = data_end
            .checked_add(chunk_size % 2)
            .ok_or_else(|| corrupt_artifact(path, "WAV padding overflow"))?;
        if offset > bytes.len() {
            return Err(corrupt_artifact(path, "truncated WAV chunk padding"));
        }
    }
    if !found_format || !found_data {
        return Err(corrupt_artifact(
            path,
            "WAV requires exactly one fmt chunk and one non-empty data chunk",
        ));
    }
    Ok(())
}

/// Read one text artifact of a session (transcript / summary / diarization).
/// Path-traversal-safe: the name is validated and only a fixed allowlist of
/// filenames is permitted.
#[tauri::command]
pub(crate) async fn read_session_file(name: String, file: String) -> Result<String, String> {
    read_session_text_at(&recordings_dir()?, &name, &file)
}

#[derive(serde::Deserialize)]
pub(crate) struct SessionCorrection {
    utt_id: String,
    error_side: String,
    corrected_asr: Option<String>,
    corrected_mt: Option<String>,
    note: Option<String>,
}

// ---------------------------------------------------------------------------
// F-17 (QA audit 2026-08-08): review resume + no more silent contradictions.
//
// `corrections.jsonl` was write-only from this app's point of view: the review
// UI kept its edits in component-local state, nothing ever read the file back,
// and this command appended with `create(true).append(true)` without ever
// looking at what was already there. Reviewing the same session twice — or
// reopening it after a restart — therefore wrote two rows for the same
// `utt_id` with different corrected text and no way for any consumer to tell
// which one the human meant. The training join downstream would happily ingest
// both as contradictory ground truth.
//
// The file stays strictly append-only. That is not a stylistic choice: the
// sidecar (`sidecar/corrections.py::append_correction`) is a second, concurrent
// writer of the same file, so rewriting it in place from here would race with
// the wrap-up flow and could lose the sidecar's rows entirely.
//
// So instead of an in-place upsert, each new row records an explicit revision
// chain — `row_id`, `revision`, `supersedes` — and `project_corrections`
// resolves "what does the human currently claim about this utterance?" by
// keeping the highest revision per `utt_id`. Rows written by the sidecar carry
// none of those keys; they project as revision 0 and are ordered by their
// position in the file, so the two writers compose correctly.
// ---------------------------------------------------------------------------

/// Largest `corrections.jsonl` this app will parse. A correction file is a few
/// hundred bytes per reviewed line; 16 MiB is orders of magnitude past any real
/// session and exists so a corrupt/adversarial file cannot be read into memory
/// unbounded before every append.
const CORRECTIONS_MAX_BYTES: u64 = 16 * 1024 * 1024;

/// The current state of a session's corrections, resolved from the append-only
/// log: one winning row per `utt_id`, plus enough bookkeeping for the review UI
/// to show that a line has been revised before.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct ProjectedCorrections {
    /// `utt_id` → the winning row, in file order of first appearance.
    latest: Vec<(String, serde_json::Value)>,
    /// `utt_id` → how many rows exist for it (1 = never revised).
    revisions: std::collections::BTreeMap<String, usize>,
    /// Lines that were not valid JSON objects with a non-empty `utt_id`.
    /// Surfaced rather than swallowed: a file that is partly unreadable must
    /// not look identical to a clean one.
    malformed: usize,
    /// Highest `revision` seen per `utt_id`, used to number the next append.
    highest_revision: std::collections::BTreeMap<String, u64>,
}

/// Resolve the append-only log into current state.
///
/// Winner = highest `revision`; ties (including the all-zero case produced by
/// rows the sidecar wrote, which have no `revision` key) are broken by file
/// order, so the last write still wins exactly as a naive reader would expect.
pub(crate) fn project_corrections(raw: &str) -> ProjectedCorrections {
    let mut projected = ProjectedCorrections::default();
    // utt_id → (index into `latest`, winning revision, winning line number)
    let mut winners: std::collections::HashMap<String, (usize, u64, usize)> =
        std::collections::HashMap::new();

    for (line_number, line) in raw.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let Ok(serde_json::Value::Object(row)) = serde_json::from_str::<serde_json::Value>(line)
        else {
            projected.malformed += 1;
            continue;
        };
        let Some(utt_id) = row.get("utt_id").and_then(|value| value.as_str()) else {
            projected.malformed += 1;
            continue;
        };
        if utt_id.trim().is_empty() {
            projected.malformed += 1;
            continue;
        }
        let utt_id = utt_id.to_string();
        let revision = row
            .get("revision")
            .and_then(|value| value.as_u64())
            .unwrap_or(0);
        let value = serde_json::Value::Object(row);

        *projected.revisions.entry(utt_id.clone()).or_insert(0) += 1;
        let highest = projected
            .highest_revision
            .entry(utt_id.clone())
            .or_insert(0);
        *highest = (*highest).max(revision);

        match winners.get_mut(&utt_id) {
            Some((index, best_revision, best_line)) => {
                if revision > *best_revision
                    || (revision == *best_revision && line_number >= *best_line)
                {
                    projected.latest[*index].1 = value;
                    *best_revision = revision;
                    *best_line = line_number;
                }
            }
            None => {
                winners.insert(
                    utt_id.clone(),
                    (projected.latest.len(), revision, line_number),
                );
                projected.latest.push((utt_id, value));
            }
        }
    }
    projected
}

/// Read a session's `corrections.jsonl`, bounded. Missing file → empty string;
/// oversized file → an error rather than an unbounded read.
#[cfg(test)]
fn read_corrections_raw(path: &Path) -> Result<String, String> {
    let Some(root) = path.parent() else {
        return Err(corrupt_artifact(path, "correction log has no parent"));
    };
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(error) => return Err(unavailable_artifact(path, error)),
        Ok(_) => {}
    }
    let bytes = read_bounded_session_artifact(
        root,
        path,
        SessionArtifactLimits {
            max_bytes: CORRECTIONS_MAX_BYTES,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
    )?;
    String::from_utf8(bytes)
        .map_err(|error| corrupt_artifact(path, format!("invalid UTF-8: {error}")))
}

fn read_session_corrections_at(root: &Path, name: &str) -> Result<String, String> {
    if !safe_session_name(name) {
        return Err("invalid session name".into());
    }
    let path = root.join(name).join("corrections.jsonl");
    validate_artifact_parent(root, &path)?;
    match std::fs::symlink_metadata(&path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(String::new()),
        Err(error) => return Err(unavailable_artifact(&path, error)),
        Ok(_) => {}
    }
    let bytes = read_bounded_session_artifact(
        root,
        &path,
        SessionArtifactLimits {
            max_bytes: CORRECTIONS_MAX_BYTES,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
    )?;
    String::from_utf8(bytes)
        .map_err(|error| corrupt_artifact(&path, format!("invalid UTF-8: {error}")))
}

/// F-17: the read path the review UI needs to resume.
///
/// `corrections.jsonl` was already on `read_session_file`'s allowlist, but that
/// hands back raw JSONL and leaves every consumer to re-implement the
/// resolution rules (and get the revision ordering subtly different). This
/// returns the resolved state directly.
#[tauri::command]
pub(crate) async fn read_session_corrections(name: String) -> Result<serde_json::Value, String> {
    Ok(corrections_payload(&project_corrections(
        &read_session_corrections_at(&recordings_dir()?, &name)?,
    )))
}

/// The wire shape `read_session_corrections` returns. Split from the command so
/// the contract the frontend parses is pinned by a test rather than only by
/// whatever happens to be on disk.
pub(crate) fn corrections_payload(projected: &ProjectedCorrections) -> serde_json::Value {
    let latest: serde_json::Map<String, serde_json::Value> = projected
        .latest
        .iter()
        .map(|(utt_id, row)| (utt_id.clone(), row.clone()))
        .collect();
    serde_json::json!({
        // Resolved current claim per utterance, ready to seed the review form.
        "latest": latest,
        // Stable order for rendering (first appearance in the log).
        "order": projected.latest.iter().map(|(utt_id, _)| utt_id.clone())
            .collect::<Vec<_>>(),
        // How many rows exist per utt_id; > 1 means the line was revised.
        "revisions": projected.revisions.iter()
            .map(|(utt_id, count)| (utt_id.clone(), serde_json::json!(count)))
            .collect::<serde_json::Map<_, _>>(),
        "malformed_lines": projected.malformed,
    })
}

#[tauri::command]
pub(crate) async fn append_session_correction(
    name: String,
    correction: Option<SessionCorrection>,
    recovery_transcript: Option<RecoveryTranscript>,
) -> Result<serde_json::Value, String> {
    if let Some(recovery_transcript) = recovery_transcript {
        if correction.is_some() {
            return Err("choose one type of session correction".into());
        }
        #[cfg(unix)]
        {
            let root = recordings_dir()?;
            let _hold = crate::supervisor::hold_recovery_session_lifecycle(&name)?;
            let row = save_recovery_transcript_at(&root, &name, recovery_transcript)?;
            return serde_json::to_value(row).map_err(|error| error.to_string());
        }
        #[cfg(not(unix))]
        {
            let _ = recovery_transcript;
            return Err("manual recovery transcripts are unavailable on this platform".into());
        }
    }
    let correction = correction.ok_or("missing session correction")?;
    if !safe_session_name(&name) {
        return Err("invalid session name".into());
    }
    // 2026-08-06 audit (E-10): "none" is the fourth error_side -- a human
    // confirming a line that was already right. It has to be accepted here as
    // well as in sidecar/corrections.py, or the two writers of the same
    // append-only file would disagree about what the file may contain, and a
    // confirmation from the session browser would be refused while the same
    // confirmation from the wrap-up succeeded.
    if !matches!(
        correction.error_side.as_str(),
        "asr" | "mt" | "both" | "none"
    ) {
        return Err("error_side must be asr, mt, both, or none".into());
    }
    let asr = correction.corrected_asr.as_deref().unwrap_or("").trim();
    let mt = correction.corrected_mt.as_deref().unwrap_or("").trim();
    if correction.utt_id.trim().is_empty()
        || (matches!(correction.error_side.as_str(), "asr" | "both" | "none") && asr.is_empty())
        || (matches!(correction.error_side.as_str(), "mt" | "both" | "none") && mt.is_empty())
    {
        return Err("the selected error side needs corrected text".into());
    }
    let recordings = recordings_dir()?;
    let path = recordings.join(&name).join("corrections.jsonl");
    // F-17: read before writing. Without this the same utt_id could be written
    // twice with contradictory text and nothing on disk said which one the
    // human meant.
    let existing = project_corrections(&read_session_corrections_at(&recordings, &name)?);
    let previous = existing
        .latest
        .iter()
        .find(|(utt_id, _)| utt_id == &correction.utt_id);
    let revision = existing
        .highest_revision
        .get(&correction.utt_id)
        .map(|value| value + 1)
        .unwrap_or(0);
    let supersedes = previous
        .and_then(|(_, row)| row.get("row_id").cloned())
        .unwrap_or(serde_json::Value::Null);

    let row = serde_json::json!({
        "utt_id": correction.utt_id,
        "error_side": correction.error_side,
        "corrected_asr": if asr.is_empty() { serde_json::Value::Null } else { asr.into() },
        "corrected_mt": if mt.is_empty() { serde_json::Value::Null } else { mt.into() },
        "note": correction.note.unwrap_or_default(),
        "ts_unix": std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
            .map(|value| value.as_secs()).unwrap_or(0),
        // The revision chain. Additive: `sidecar/corrections.py` writes rows
        // without these keys and they still project correctly as revision 0.
        "row_id": uuid::Uuid::new_v4().to_string(),
        "revision": revision,
        // The row this one replaces, or null for the first claim about this
        // utterance. Makes the supersession explicit on disk instead of leaving
        // a reader to infer it from line order.
        "supersedes": supersedes,
    });
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .map_err(|e| format!("open {}: {e}", path.display()))?;
    writeln!(
        file,
        "{}",
        serde_json::to_string(&row).map_err(|e| e.to_string())?
    )
    .map_err(|e| format!("write {}: {e}", path.display()))?;
    file.sync_all()
        .map_err(|e| format!("sync {}: {e}", path.display()))?;
    Ok(row)
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CitationAudioRange {
    channel: String,
    start_seconds: f64,
    end_seconds: f64,
}

#[tauri::command]
pub(crate) async fn read_session_audio(
    name: String,
    relative_path: String,
    citation: Option<CitationAudioRange>,
) -> Result<String, String> {
    use base64::Engine as _;
    let data = read_session_audio_at(&recordings_dir()?, &name, &relative_path, citation.as_ref())?;
    Ok(base64::engine::general_purpose::STANDARD.encode(data))
}

fn read_session_audio_at(
    root: &Path,
    name: &str,
    relative_path: &str,
    citation: Option<&CitationAudioRange>,
) -> Result<Vec<u8>, String> {
    if !safe_session_name(name) {
        return Err("invalid session name".into());
    }
    let relative = PathBuf::from(relative_path);
    let components: Vec<_> = relative.components().collect();
    if components.len() != 2 || relative.extension().and_then(|value| value.to_str()) != Some("wav")
    {
        return Err("invalid local audio reference".into());
    }
    if components[0].as_os_str() == "citation-audio" {
        let utterance = relative
            .file_stem()
            .and_then(|stem| stem.to_str())
            .ok_or_else(|| "invalid citation identity".to_string())?;
        let citation = citation.ok_or("missing citation audio range")?;
        return read_session_utterance_pcm(root, name, utterance, 8_000, Some(citation));
    }
    if let Some(kind @ ("recovery-audio" | "recovery-context")) = components[0].as_os_str().to_str()
    {
        let range = recovery_ranges(root, name)?
            .into_iter()
            .find(|r| relative_path == format!("{kind}/{}.wav", r.key()))
            .ok_or("unknown recovery range")?;
        let margin_samples = if kind == "recovery-context" {
            16_000
        } else {
            0
        };
        return read_verified_recovery_audio(root, name, &range, margin_samples);
    }
    if components[0].as_os_str() == "review-audio" {
        let index = relative
            .file_stem()
            .and_then(|stem| stem.to_str())
            .and_then(|stem| {
                stem.parse::<usize>()
                    .ok()
                    .filter(|index| index.to_string() == stem)
            })
            .ok_or_else(|| "invalid speech review reference".to_string())?;
        return read_session_review_pcm(root, name, index);
    }
    if components[0].as_os_str() != "clips" {
        return Err("invalid local audio reference".into());
    }
    let path = root.join(name).join(relative);
    if std::fs::symlink_metadata(&path)
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    {
        let utterance = path
            .file_stem()
            .and_then(|part| part.to_str())
            .ok_or_else(|| "invalid clip identity".to_string())?;
        return read_session_utterance_pcm(root, name, utterance, 0, None);
    }
    let bytes = read_bounded_session_artifact(
        root,
        &path,
        SessionArtifactLimits {
            max_bytes: SESSION_AUDIO_CLIP_MAX_BYTES,
            max_rows: None,
        },
    )?;
    validate_session_wav(&path, &bytes)?;
    Ok(bytes)
}

fn read_session_utterance_pcm(
    root: &Path,
    name: &str,
    utterance: &str,
    margin_samples: u64,
    citation: Option<&CitationAudioRange>,
) -> Result<Vec<u8>, String> {
    if utterance.is_empty()
        || utterance.len() > 128
        || !utterance
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-".contains(&byte))
    {
        return Err("invalid utterance ID".into());
    }
    let manifest = read_session_text_at(root, name, "utterances.jsonl")?;
    let mut row = None;
    for line in manifest.lines().filter(|line| !line.trim().is_empty()) {
        let value: serde_json::Value =
            serde_json::from_str(line).map_err(|_| "invalid utterance manifest")?;
        if value["id"].as_str() == Some(utterance) {
            if row.is_some() || value["session_id"].as_str() != Some(name) {
                return Err("utterance identity is ambiguous".into());
            }
            row = Some(value);
        }
    }
    let row = row.ok_or_else(|| "utterance is unavailable".to_string())?;
    read_session_channel_pcm_range(
        root,
        name,
        &row,
        "audio_start",
        "audio_end",
        margin_samples,
        citation,
    )
}

struct RecoveryRange {
    channel: String,
    start: u64,
    end: u64,
    digest: String,
}

impl RecoveryRange {
    fn key(&self) -> String {
        format!("{}-{}-{}", self.channel, self.start, self.end)
    }
}

fn read_verified_recovery_audio(
    root: &Path,
    name: &str,
    range: &RecoveryRange,
    margin_samples: u64,
) -> Result<Vec<u8>, String> {
    let row = serde_json::json!({
        "channel": range.channel,
        "start": range.start as f64 / 16000.0,
        "end": range.end as f64 / 16000.0,
    });
    let wav = read_session_channel_pcm_range(root, name, &row, "start", "end", margin_samples, None)?;
    // Verify the flagged samples inside the same read that supplies the context.
    let start = 44 + range.start.min(margin_samples) as usize * 2;
    let end = start + (range.end - range.start) as usize * 2;
    let flagged = wav.get(start..end).ok_or("recovery audio changed")?;
    if sha256_hex(flagged) != range.digest {
        return Err("recovery audio changed".into());
    }
    Ok(wav)
}

#[derive(Clone, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct RecoveryTranscript {
    range_key: String,
    audio_sha256: String,
    text: String,
    #[serde(default, skip_serializing_if = "Option::is_none", deserialize_with = "deserialize_recovery_review")]
    review: Option<String>,
}

fn deserialize_recovery_review<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <String as serde::Deserialize>::deserialize(deserializer).map(Some)
}

#[cfg(any(unix, windows))]
fn recovery_transcript_content_valid(draft: &RecoveryTranscript) -> bool {
    match draft.review.as_deref() {
        None => !draft.text.trim().is_empty()
            && draft.text.len() <= RECOVERY_TRANSCRIPT_MAX_TEXT_BYTES,
        Some("no_speech" | "unintelligible") => draft.text.is_empty(),
        Some(_) => false,
    }
}

#[cfg(any(unix, windows))]
const RECOVERY_TRANSCRIPTS_FILE: &str = "recovery_transcripts.json";
#[cfg(any(unix, windows))]
const RECOVERY_TRANSCRIPTS_MAX_BYTES: u64 = 1024 * 1024;
#[cfg(any(unix, windows))]
const RECOVERY_TRANSCRIPT_MAX_TEXT_BYTES: usize = 4096;
#[cfg(any(unix, windows))]
type RecoveryTranscripts = std::collections::BTreeMap<String, RecoveryTranscript>;

#[cfg(any(unix, windows))]
fn read_recovery_transcripts(root: &Path, name: &str) -> Result<RecoveryTranscripts, String> {
    let path = root.join(name).join(RECOVERY_TRANSCRIPTS_FILE);
    validate_artifact_parent(root, &path)?;
    if std::fs::symlink_metadata(&path)
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    {
        return Ok(RecoveryTranscripts::new());
    }
    #[cfg(unix)]
    let content = read_bounded_session_artifact(
        root,
        &path,
        SessionArtifactLimits {
            max_bytes: RECOVERY_TRANSCRIPTS_MAX_BYTES,
            max_rows: None,
        },
    )?;
    #[cfg(windows)]
    let content = {
        // Open the original path, not its canonical resolution. The existing
        // held-input reader refuses reparse points in the file and its parents,
        // hard links and concurrent writers, and holds the chain during I/O.
        let mut held = crate::platform::held_handles::open_input(&path)
            .ok_or("saved recovery transcripts are unavailable or unsafe")?;
        let mut bytes = Vec::new();
        (&mut held.file)
            .take(RECOVERY_TRANSCRIPTS_MAX_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(|_| "could not read saved recovery transcripts")?;
        if bytes.len() as u64 > RECOVERY_TRANSCRIPTS_MAX_BYTES {
            return Err("saved recovery transcripts exceed their storage limit".into());
        }
        bytes
    };
    // A legacy writer would silently discard unknown fields on each row.
    // The versioned envelope makes that writer refuse the entire update.
    #[derive(serde::Deserialize)]
    #[serde(untagged, deny_unknown_fields)]
    enum Archive {
        Reviewed { version: u8, reviews: RecoveryTranscripts },
        Text(RecoveryTranscripts),
    }
    match serde_json::from_slice(&content) {
        Ok(Archive::Reviewed { version: 2, reviews }) => Ok(reviews),
        Ok(Archive::Text(rows)) => Ok(rows),
        _ => Err("invalid saved recovery transcripts".into()),
    }
}

#[cfg(unix)]
fn save_recovery_transcript_at(
    root: &Path,
    name: &str,
    mut draft: RecoveryTranscript,
) -> Result<RecoveryTranscript, String> {
    static SAVE: Mutex<()> = Mutex::new(());
    if !canonical_recovery_session(name) {
        return Err("invalid session name".into());
    }
    if draft.review.is_none() {
        draft.text = draft.text.trim().to_string();
    }
    if !recovery_transcript_content_valid(&draft) {
        return Err("invalid recovery review or transcription".into());
    }
    let _save = SAVE
        .lock()
        .map_err(|_| "recovery transcript save is unavailable")?;
    let canonical_root = root
        .canonicalize()
        .map_err(|_| "recordings root is unavailable")?;
    let session = crate::platform::export::ExportDirectory::open(&canonical_root.join(name))
        .map_err(|_| "recovery session is unavailable")?;
    let ranges = recovery_ranges(&canonical_root, name)?;
    let mut candidates = ranges.iter().filter(|range| range.key() == draft.range_key);
    let range = candidates.next().ok_or("unknown recovery range")?;
    if candidates.next().is_some() || draft.audio_sha256 != range.digest {
        return Err("recovery range changed".into());
    }
    read_verified_recovery_audio(&canonical_root, name, range, 0)?;
    let mut saved = read_recovery_transcripts(&canonical_root, name)?;
    saved.insert(draft.range_key.clone(), draft.clone());
    let bytes = if saved.values().any(|row| row.review.is_some()) {
        serde_json::to_vec(&serde_json::json!({"version": 2, "reviews": saved}))
    } else {
        serde_json::to_vec(&saved)
    }.map_err(|_| "could not encode recovery transcript")?;
    if bytes.len() as u64 > RECOVERY_TRANSCRIPTS_MAX_BYTES {
        return Err("saved recovery transcripts exceed their storage limit".into());
    }
    session
        .replace_exact(
            std::ffi::OsStr::new(RECOVERY_TRANSCRIPTS_FILE),
            &mut bytes.as_slice(),
        )
        .map_err(|_| "could not save recovery transcript")?;
    Ok(draft)
}

#[cfg(any(unix, windows))]
fn canonical_recovery_session(name: &str) -> bool {
    uuid::Uuid::parse_str(name).is_ok_and(|id| id.hyphenated().to_string() == name)
}

fn recovery_ranges_view(root: &Path, name: &str) -> Result<String, String> {
    let ranges = recovery_ranges(root, name)?;
    // An unreadable annotation file never hides the gap or its audio.
    #[cfg(any(unix, windows))]
    let saved = canonical_recovery_session(name)
        .then(|| read_recovery_transcripts(root, name).unwrap_or_default());
    #[cfg(any(unix, windows))]
    let mut unique = std::collections::BTreeMap::new();
    #[cfg(any(unix, windows))]
    for range in &ranges {
        unique.entry(range.key()).and_modify(|value| *value = false).or_insert(true);
    }
    Ok(ranges
        .iter()
        .map(|range| {
            let row = serde_json::json!({
                "channel": range.channel, "start": range.start, "end": range.end,
            });
            #[cfg(any(unix, windows))]
            let row = if let Some(saved) = &saved {
                let mut row = row;
                let key = range.key();
                if unique.get(&key) != Some(&true) {
                    return row.to_string();
                }
                row["audioSha256"] = range.digest.as_str().into();
                #[cfg(windows)]
                {
                    row["sidecarSave"] = true.into();
                }
                if let Some(saved) = saved.get(&key).filter(|saved| {
                    saved.range_key == key && saved.audio_sha256 == range.digest
                        && recovery_transcript_content_valid(saved)
                }) {
                    if read_verified_recovery_audio(root, name, range, 0).is_ok() {
                        if let Some(review) = &saved.review {
                            row["review"] = review.as_str().into();
                        } else {
                            row["transcript"] = saved.text.as_str().into();
                        }
                    }
                }
                row
            } else {
                row
            };
            row.to_string()
        })
        .collect::<Vec<_>>()
        .join("\n"))
}

fn recovery_ranges(root: &Path, name: &str) -> Result<Vec<RecoveryRange>, String> {
    let dir = root.join(name);
    let state = read_bounded_session_artifact(
        root,
        &dir.join("session.json"),
        SessionArtifactLimits {
            max_bytes: 1024 * 1024,
            max_rows: None,
        },
    )?;
    let invalid = "invalid recovery ranges";
    let state: serde_json::Value = serde_json::from_slice(&state).map_err(|_| invalid)?;
    if state["session_id"] != name
        || state["capture_authority_backend"] != "sqlite_hwm_v1"
        || state["lifecycle_state"] != "complete_degraded"
    {
        return Err(invalid.into());
    }
    let count = state["record_incomplete_counts"]["review_required"]
        .as_u64()
        .ok_or(invalid)?;
    if count == 0 {
        return Ok(Vec::new());
    }
    let events = read_bounded_session_artifact(
        root,
        &dir.join("events.jsonl"),
        SessionArtifactLimits {
            max_bytes: 16 * 1024 * 1024,
            max_rows: Some(SESSION_TEXT_MAX_ROWS),
        },
    )?;
    let mut ranges = Vec::new();
    for line in events
        .split(|b| *b == b'\n')
        .filter(|line| !line.is_empty())
    {
        let row: serde_json::Value = serde_json::from_slice(line).map_err(|_| invalid)?;
        if row["event"] != "pending_final_terminal" || row["disposition"] != "untranscribed_audio" {
            continue;
        }
        let channel = row["channel"].as_str().ok_or(invalid)?;
        let start = row["audio_start_sample"].as_u64().ok_or(invalid)?;
        let end = row["audio_end_sample"].as_u64().ok_or(invalid)?;
        let digest = row["audio_sha256"].as_str().ok_or(invalid)?;
        if row["session_id"] != name
            || !matches!(channel, "mic" | "system")
            || start >= end
            || end
                > state["channel_sample_counts"][channel]
                    .as_u64()
                    .ok_or(invalid)?
            || end > 8 * 3600 * 16000
            || digest.len() != 64
            || !digest.bytes().all(|b| b.is_ascii_hexdigit())
        {
            return Err(invalid.into());
        }
        ranges.push(RecoveryRange {
            channel: channel.into(),
            start,
            end,
            digest: digest.into(),
        });
    }
    if ranges.len() as u64 != count {
        return Err(invalid.into());
    }
    Ok(ranges)
}

fn read_session_review_pcm(root: &Path, name: &str, index: usize) -> Result<Vec<u8>, String> {
    let journal = read_session_text_at(root, name, "asr_drops.jsonl")?;
    let line = journal
        .lines()
        .nth(index)
        .ok_or_else(|| "speech review range is unavailable".to_string())?;
    let row: serde_json::Value =
        serde_json::from_str(line).map_err(|_| "invalid speech review row".to_string())?;
    let quarantined = row["drop_reason"].as_str() == Some("third_language_probability")
        && row["third_language_gate"]["quarantined"].as_bool() == Some(true)
        && row["third_language_gate"]["outcome"].as_str() == Some("third_language_quarantined");
    let uncertain = matches!(
        row["drop_reason"].as_str(),
        Some(
            "speech_language_uncertain"
                | "speech_measurement_uncertain"
                | "prompt_echo"
                | "hallucination"
        )
    );
    if !uncertain && !quarantined {
        return Err("speech review range is unavailable".into());
    }
    read_session_channel_pcm_range(root, name, &row, "audio_start_s", "audio_end_s", 0, None)
}

fn read_session_channel_pcm_range(
    root: &Path,
    name: &str,
    row: &serde_json::Value,
    start_field: &str,
    end_field: &str,
    margin_samples: u64,
    citation: Option<&CitationAudioRange>,
) -> Result<Vec<u8>, String> {
    let session = root.join(name);
    let state_path = session.join("session.json");
    let state: serde_json::Value = serde_json::from_slice(&read_bounded_session_artifact(
        root,
        &state_path,
        SessionArtifactLimits {
            max_bytes: 1024 * 1024,
            max_rows: None,
        },
    )?)
    .map_err(|_| corrupt_artifact(&state_path, "invalid session state"))?;
    if state["session_id"].as_str() != Some(name)
        || !matches!(
            state["lifecycle_state"].as_str(),
            Some("complete" | "complete_degraded")
        )
        || state["capture_authority_backend"].as_str() != Some("sqlite_hwm_v1")
    {
        return Err("canonical session audio is unavailable".into());
    }

    let channel = row["channel"]
        .as_str()
        .filter(|channel| matches!(*channel, "mic" | "system"))
        .ok_or_else(|| "utterance channel is unavailable".to_string())?;
    let samples = state["channel_sample_counts"][channel]
        .as_u64()
        .filter(|samples| *samples <= 8 * 3600 * 16_000)
        .ok_or_else(|| "channel sample authority is unavailable".to_string())?;
    let sample_position = |seconds: Option<f64>| {
        seconds
            .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
            .map(|seconds| (seconds * 16_000.0).round())
            .filter(|sample| *sample >= 0.0 && *sample <= samples as f64)
            .map(|sample| sample as u64)
    };
    let sample_at = |field: &str| {
        sample_position(row[field].as_f64())
            .ok_or_else(|| "utterance sample bounds are unavailable".to_string())
    };
    let start = sample_at(start_field)?;
    let end = sample_at(end_field)?;
    if let Some(citation) = citation {
        if citation.channel != channel
            || sample_position(Some(citation.start_seconds)) != Some(start)
            || sample_position(Some(citation.end_seconds)) != Some(end)
        {
            return Err("cited range does not match the saved utterance".into());
        }
    }
    end.checked_sub(start)
        .filter(|length| (1..=30 * 16_000).contains(length))
        .ok_or_else(|| "utterance sample span is empty or too long".to_string())?;
    let start = start.saturating_sub(margin_samples);
    let end = end.saturating_add(margin_samples).min(samples);
    let length = (end - start) * 2;
    let mut path = session.join(format!("{channel}.pcm"));
    let header = if std::fs::symlink_metadata(&path)
        .is_err_and(|error| error.kind() == std::io::ErrorKind::NotFound)
    {
        path = session.join(format!("{channel}.wav"));
        Some(session_pcm_wav_header((samples * 2) as u32))
    } else {
        None
    };
    let header_size = header.as_ref().map_or(0, |bytes| bytes.len() as u64);
    let pcm = read_bounded_session_artifact_slice(
        root,
        &path,
        SessionArtifactLimits {
            max_bytes: SESSION_AUDIO_CLIP_MAX_BYTES,
            max_rows: None,
        },
        Some(SessionArtifactRange {
            offset: start * 2 + header_size,
            length,
            expected_size: samples * 2 + header_size,
            header,
        }),
        || {},
    )?;
    let mut wav = session_pcm_wav_header(pcm.len() as u32);
    wav.extend_from_slice(&pcm);
    Ok(wav)
}

fn session_pcm_wav_header(length: u32) -> Vec<u8> {
    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&(length + 36).to_le_bytes());
    header.extend_from_slice(
        b"WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\x00\x7d\0\0\x02\0\x10\0data",
    );
    header.extend_from_slice(&length.to_le_bytes());
    header
}

/// Reveal a single session folder in Finder.
#[tauri::command]
pub(crate) async fn open_session_dir(name: String) -> Result<String, String> {
    if !safe_session_name(&name) {
        return Err("invalid session name".into());
    }
    let dir = recordings_dir()?.join(&name);
    #[cfg(target_os = "macos")]
    {
        let status = Command::new("open")
            .arg(&dir)
            .status()
            .map_err(|e| format!("open: {e}"))?;
        if !status.success() {
            return Err(format!("`open` exited with {status}"));
        }
        Ok(dir.display().to_string())
    }
    #[cfg(target_os = "windows")]
    {
        let status = Command::new("explorer.exe")
            .arg(&dir)
            .status()
            .map_err(|e| format!("Explorer: {e}"))?;
        if !status.success() {
            return Err(format!("Explorer exited with {status}"));
        }
        Ok(dir.display().to_string())
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        Err("opening a session is unsupported on this platform".into())
    }
}

/// Filenames `open_session_artifact` may open. Deliberately excludes
/// `summary.json`/`diarization.txt`/etc: this command shells out to the OS
/// default app, so its allowlist is narrower than read_session_file's.
const OPEN_SESSION_ARTIFACT_ALLOWED: [&str; 5] = [
    "minutes.docx",
    "minutes-bilingual.docx",
    "open_items.xlsx",
    "summary.txt",
    "transcript.txt",
];

/// Open one derived meeting artifact (minutes/open items/summary/transcript)
/// with the OS default application. Path-traversal-safe like
/// read_session_file: name is validated and only a fixed allowlist of
/// filenames is permitted (END_OF_MEETING_UX §5.1).
#[tauri::command]
pub(crate) async fn open_session_artifact(name: String, file: String) -> Result<String, String> {
    if !OPEN_SESSION_ARTIFACT_ALLOWED.contains(&file.as_str()) {
        return Err(format!("file {file:?} not allowed"));
    }
    if !safe_session_name(&name) {
        return Err("invalid session name".into());
    }
    let base = recordings_dir()?;
    let session = base.join(&name);
    if crate::minutes_semantic_authority::is_minutes_member(&file) {
        return crate::minutes_semantic_authority::route_minutes_open_at(
            &base,
            &name,
            &file,
            open_artifact_path,
        );
    }
    if file == "open_items.xlsx" {
        let metadata = session_display_metadata(&session);
        if metadata.session_id.as_deref() != Some(name.as_str())
            || !open_items_state_allows_artifact(&metadata)
            || verified_open_items_receipt(&session, &name)
                != Some(OpenItemsReceiptOutcome::Complete)
        {
            return Err("open_items_semantics_refused".into());
        }
    }
    if file == "summary.txt" {
        return route_summary_open_at(&base, &name, open_artifact_path);
    }
    let path = session.join(&file);
    open_artifact_path(&path)
}

/// Recovery pair authority is checked immediately before pathname handover.
/// The OS opener still owns its ordinary pathname race; no snapshot is claimed.
fn route_summary_open_at(
    base: &Path,
    name: &str,
    opener: impl FnOnce(&Path) -> Result<String, String>,
) -> Result<String, String> {
    let session = base.join(name);
    let state_path = session.join("session.json");
    if state_path.exists() {
        let raw = read_bounded_session_artifact(
            base,
            &state_path,
            SessionArtifactLimits {
                max_bytes: 1024 * 1024,
                max_rows: None,
            },
        )
        .map_err(|_| "summary_semantics_refused".to_string())?;
        let state: serde_json::Value =
            serde_json::from_slice(&raw).map_err(|_| "summary_semantics_refused".to_string())?;
        if state.get("summary_recovery").is_some() {
            read_session_text_at(base, name, "summary.txt")
                .map_err(|_| "summary_semantics_refused".to_string())?;
        }
    }
    opener(&session.join("summary.txt"))
}

/// Platform mechanics only; candidate authority routing occurs before entry.
fn open_artifact_path(path: &Path) -> Result<String, String> {
    crate::platform::ipc::open_artifact_path(
        path,
        "opening a session artifact is unsupported on this platform",
    )
}

const KNOWLEDGE_SOURCE_EXTENSIONS: [&str; 12] = [
    "txt", "md", "markdown", "csv", "json", "html", "htm", "docx", "xlsx", "pptx", "pdf", "text",
];

fn knowledge_source_relative_allowed(relative: &Path) -> bool {
    let components: Vec<_> = relative.components().collect();
    if components.len() != 4 || components[1].as_os_str() != "sources" {
        return false;
    }
    let project = components[0].as_os_str().to_string_lossy();
    let source = components[2].as_os_str().to_string_lossy();
    let file = components[3].as_os_str().to_string_lossy();
    project.len() == 32
        && project
            .chars()
            .all(|character| character.is_ascii_hexdigit())
        && source.len() == 28
        && source.starts_with("src_")
        && source[4..]
            .chars()
            .all(|character| character.is_ascii_hexdigit())
        && file.starts_with("original.")
        && Path::new(file.as_ref())
            .extension()
            .and_then(|value| value.to_str())
            .is_some_and(|extension| KNOWLEDGE_SOURCE_EXTENSIONS.contains(&extension))
}

/// Open only a canonical managed knowledge-base original. The sidecar returns
/// this path after resolving an immutable source/segment id; this second
/// boundary prevents a forged WebSocket payload from turning `open` into a
/// general filesystem launcher.
#[tauri::command]
pub(crate) async fn open_knowledge_source(path: String) -> Result<String, String> {
    let root = application_support_dir()
        .ok_or_else(|| "cannot resolve Application Support".to_string())?
        .join("knowledge-base/projects")
        .canonicalize()
        .map_err(|e| format!("knowledge base unavailable: {e}"))?;
    let candidate = PathBuf::from(&path)
        .canonicalize()
        .map_err(|e| format!("knowledge source unavailable: {e}"))?;
    let relative = candidate
        .strip_prefix(&root)
        .map_err(|_| "knowledge source is outside Malbit's managed folder".to_string())?;
    if !candidate.is_file() || !knowledge_source_relative_allowed(relative) {
        return Err("knowledge source path is not an allowed managed original".into());
    }
    crate::platform::ipc::open_artifact_path(
        &candidate,
        "opening a knowledge source is unsupported on this platform",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "isolated-replay")]
    #[test]
    fn archive_replay_reports_no_host_permission_information() {
        for status in [capture_permission_status(), request_capture_permissions()] {
            assert_eq!(status.microphone, "unknown");
            assert_eq!(status.system_audio, "unknown");
        }
    }

    #[test]
    fn renderer_config_validates_types_ranges_and_keys() {
        let parsed = validate_renderer_config(
            r#"{"diarization_enabled":false,"vad_sensitivity":0.3,"llm_model":"qwen3:8b"}"#,
        )
        .unwrap();
        assert_eq!(parsed["diarization_enabled"], false);
        assert_eq!(parsed["vad_sensitivity"], 0.3);
        for payload in [
            r#"{"diarization_enabled":"0"}"#,
            r#"{"vad_sensitivity":1.1}"#,
            r#"{"source_lang":"fr"}"#,
            r#"{"llm_model":""}"#,
            r#"{"MALBIT_SIDECAR_TOKEN":"attacker"}"#,
        ] {
            assert!(validate_renderer_config(payload).is_err(), "{payload}");
        }
    }

    #[test]
    fn renderer_save_migrates_user_preferences_and_preserves_launcher_metadata() {
        let dir = scratch_dir("renderer-config-merge");
        let path = dir.join("config.json");
        std::fs::write(
            &path,
            serde_json::json!({
                "MALBIT_SIDECAR_DIR": "/opt/malbit/sidecar",
                "MALBIT_DIARIZE": "0",
                "MALBIT_TRANSLATION_MODEL": "local:model",
                "MALBIT_GLOSSARY_OVERRIDE_DIR": "/fixture/private-glossary",
                "future": {"shape": [1, 2, 3]},
            })
            .to_string(),
        )
        .unwrap();
        apply_renderer_config_at(&path, r#"{"debug_telemetry":true,"vad_sensitivity":0.3}"#)
            .unwrap();
        let after: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(after["MALBIT_SIDECAR_DIR"], "/opt/malbit/sidecar");
        assert_eq!(after["future"], serde_json::json!({"shape": [1, 2, 3]}));
        assert_eq!(after["diarization_enabled"], false);
        assert_eq!(after["llm_model"], "local:model");
        assert_eq!(after["glossary_path"], "/fixture/private-glossary");
        assert_eq!(after["debug_telemetry"], true);
        assert_eq!(after["vad_sensitivity"], 0.3);
        assert_eq!(after["include_my_voice"], true);
        assert_eq!(dir.read_dir().unwrap().count(), 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn invalid_renderer_save_leaves_the_original_file_untouched() {
        let dir = scratch_dir("renderer-config-refusal");
        let path = dir.join("config.json");
        let original = br#"{"debug_telemetry":false,"future":{"shape":1}}"#;
        std::fs::write(&path, original).unwrap();
        for payload in [
            r#"{"MALBIT_SIDECAR_DIR":"/tmp/attacker"}"#,
            r#"{"MALBIT_PRODUCTION":"0"}"#,
            r#"{"debug_telemetry":"1"}"#,
            r#"{"hud_opacity":-0.1}"#,
        ] {
            assert!(
                apply_renderer_config_at(&path, payload).is_err(),
                "{payload}"
            );
            assert_eq!(std::fs::read(&path).unwrap(), original);
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn renderer_save_repairs_malformed_json_and_persists_typed_defaults() {
        let dir = scratch_dir("renderer-config-malformed");
        let path = dir.join("config.json");
        std::fs::write(&path, b"not-json").unwrap();
        apply_renderer_config_at(&path, r#"{"debug_telemetry":true}"#).unwrap();
        let after: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(after.as_object().unwrap().len(), 16);
        assert_eq!(after["debug_telemetry"], true);
        assert_eq!(after["data_dir"], serde_json::Value::Null);
        assert_eq!(after["include_my_voice"], true);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn update_channel_preference_uses_its_own_sibling_file() {
        let dir = scratch_dir("update-channel");
        let path = dir.join("config.json");
        let original = br#"{"debug_telemetry":false,"future":{"shape":1}}"#;
        std::fs::write(&path, original).unwrap();
        assert_eq!(persist_update_channel_at(&path, "pilot").unwrap(), "pilot");
        assert_eq!(std::fs::read(&path).unwrap(), original);
        let sibling = crate::paths::update_channel_path(&path);
        let value: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sibling).unwrap()).unwrap();
        assert_eq!(value, serde_json::json!({"channel": "pilot"}));
        let before = std::fs::read(&sibling).unwrap();
        assert!(persist_update_channel_at(&path, "beta").is_err());
        assert_eq!(std::fs::read(&sibling).unwrap(), before);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Scratch directory helper, matching the idiom in `update_guard.rs`.
    fn scratch_dir(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("malbit-commands-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn minimal_session_wav(samples: &[i16]) -> Vec<u8> {
        let data_bytes = u32::try_from(samples.len() * 2).unwrap();
        let mut bytes = Vec::with_capacity(44 + data_bytes as usize);
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVE");
        bytes.extend_from_slice(b"fmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&16_000_u32.to_le_bytes());
        bytes.extend_from_slice(&32_000_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn passive_helper_identity_requires_executable_capability_and_hash() {
        let dir = scratch_dir("helper-health");
        let helper = dir.join("capture-helper");
        std::fs::write(
            &helper,
            b"binary-prefix capture_v3_durable_spool_v1 binary-suffix",
        )
        .unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&helper, std::fs::Permissions::from_mode(0o755)).unwrap();
        }

        let matched = capture_helper_identity(&helper, "capture_v3_durable_spool_v1");
        assert!(matched.present);
        assert!(matched.executable);
        assert!(matched.capability_present);
        assert_eq!(matched.sha256.as_deref().map(str::len), Some(64));

        let stale = capture_helper_identity(&helper, "capture_v3_network_v1");
        assert!(!stale.capability_present);
        let missing = capture_helper_identity(&dir.join("missing"), "capture_v3_durable_spool_v1");
        assert!(!missing.present);
        assert!(missing.sha256.is_none());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn knowledge_source_opener_accepts_only_managed_original_shape() {
        let valid = Path::new(
            "0123456789abcdef0123456789abcdef/sources/src_0123456789abcdef01234567/original.docx",
        );
        assert!(knowledge_source_relative_allowed(valid));
        assert!(!knowledge_source_relative_allowed(Path::new(
            "0123456789abcdef0123456789abcdef/sources/src_0123456789abcdef01234567/segments.jsonl",
        )));
        assert!(!knowledge_source_relative_allowed(Path::new(
            "../sources/src_0123456789abcdef01234567/original.docx",
        )));
        assert!(!knowledge_source_relative_allowed(Path::new(
            "0123456789abcdef0123456789abcdef/sources/src_not-an-id/original.docx",
        )));
    }

    // -- F-25: double-press start desync ----------------------------------

    #[test]
    fn a_second_start_under_a_new_session_is_refused_rather_than_desyncing() {
        // The exact audit scenario: the helper is streaming session A, the UI
        // (which has no pending state on Record) fires start again for session
        // B. The old code returned Ok(()) here WITHOUT updating
        // last_session_id, so the helper kept tagging frames "A" while the
        // sidecar opened "B" and the recording silently split in two.
        let decision = admit_capture_start(
            "mic",
            true,
            Some("session-A"),
            Some("session-B"),
            None,
            None,
        );
        match decision {
            CaptureStartAdmission::Conflict(reason) => {
                assert!(reason.contains("session-A"), "{reason}");
                assert!(reason.contains("session-B"), "{reason}");
                assert!(
                    reason.to_lowercase().contains("stop"),
                    "the refusal must tell the user what to do: {reason}"
                );
            }
            other => panic!("a session-changing double-press was admitted as {other:?}"),
        }
    }

    #[test]
    fn a_duplicate_start_for_the_same_session_stays_a_true_no_op() {
        // Idempotence is a documented property of these commands and several
        // callers rely on it; the fix must not turn a harmless repeat into an
        // error the UI would surface.
        assert_eq!(
            admit_capture_start(
                "mic",
                true,
                Some("session-A"),
                Some("session-A"),
                None,
                None
            ),
            CaptureStartAdmission::AlreadyRunning
        );
        // A caller that names no session adopts whatever is live -- the
        // pre-session-id behavior, preserved.
        assert_eq!(
            admit_capture_start("mic", true, Some("session-A"), None, None, None),
            CaptureStartAdmission::AlreadyRunning
        );
        // Same device, same session: still a no-op.
        assert_eq!(
            admit_capture_start(
                "mic",
                true,
                Some("A"),
                Some("A"),
                Some("BlackHole"),
                Some("BlackHole")
            ),
            CaptureStartAdmission::AlreadyRunning
        );
    }

    #[test]
    fn nothing_running_always_spawns_regardless_of_stale_supervisor_state() {
        // `stop_*` does not clear last_session_id, so a fresh start after a
        // stop sees a stale id. That must never be read as a conflict, or the
        // second meeting of the day could not be started at all.
        assert_eq!(
            admit_capture_start(
                "mic",
                false,
                Some("yesterdays-session"),
                Some("new"),
                None,
                None
            ),
            CaptureStartAdmission::Spawn
        );
        assert_eq!(
            admit_capture_start("system-audio", false, None, None, None, None),
            CaptureStartAdmission::Spawn
        );
    }

    #[test]
    fn a_live_helper_with_no_recorded_session_refuses_to_adopt_a_claim() {
        // Only reachable if a start raced a stop. Adopting the caller's id
        // would silently relabel an in-flight stream, which is the same class
        // of corruption as the original bug.
        assert!(matches!(
            admit_capture_start("mic", true, None, Some("session-B"), None, None),
            CaptureStartAdmission::Conflict(_)
        ));
    }

    #[test]
    fn switching_input_device_mid_stream_is_refused() {
        assert!(matches!(
            admit_capture_start("mic", true, Some("A"), Some("A"), None, Some("BlackHole")),
            CaptureStartAdmission::Conflict(_)
        ));
        assert!(matches!(
            admit_capture_start(
                "mic",
                true,
                Some("A"),
                Some("A"),
                Some("BlackHole"),
                Some("MacBook Pro Microphone")
            ),
            CaptureStartAdmission::Conflict(_)
        ));
    }

    // -- exact failed-start cleanup ---------------------------------------

    const ABORT_TEST_SESSION: &str = "11111111-2222-4333-8444-555555555555";

    fn empty_spool(base: &Path, sources: &[&str]) -> PathBuf {
        let session = base.join(ABORT_TEST_SESSION);
        let spool = session.join("helper-spool");
        std::fs::create_dir_all(&spool).unwrap();
        for source in sources {
            std::fs::File::create(spool.join(format!("{source}-epoch-0.pcm"))).unwrap();
            std::fs::File::create(spool.join(format!("{source}-epoch-0.pcm.frames"))).unwrap();
        }
        session
    }

    fn terminal_empty_session(base: &Path) -> PathBuf {
        let session = empty_spool(base, &["mic"]);
        std::fs::write(
            session.join("session.json"),
            serde_json::to_vec(&serde_json::json!({
                "session_id": ABORT_TEST_SESSION,
                "lifecycle_state": "complete_degraded",
                "channel_sample_counts": {"mic": 0, "system": 0}
            }))
            .unwrap(),
        )
        .unwrap();
        std::fs::write(session.join("events.jsonl"), b"state metadata\n").unwrap();
        for name in ["transcript.txt", "utterances.jsonl", "corrections.jsonl"] {
            std::fs::File::create(session.join(name)).unwrap();
        }
        session
    }

    #[test]
    fn failed_spawn_empty_bootstrap_is_removed_without_recursive_delete() {
        let base = scratch_dir("abort-empty-bootstrap");
        let session = empty_spool(&base, &[]);
        assert_eq!(
            inspect_aborted_capture_directory(&base, ABORT_TEST_SESSION),
            AbortedCaptureDirectoryDecision::DeleteBootstrap,
        );
        assert!(remove_proven_empty_capture_directory(
            &base,
            ABORT_TEST_SESSION,
        ));
        assert!(!session.exists());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn mic_spawn_then_system_failure_removes_both_zero_spools() {
        let base = scratch_dir("abort-dual-zero-spools");
        let session = empty_spool(&base, &["mic", "system"]);
        assert!(remove_proven_empty_capture_directory(
            &base,
            ABORT_TEST_SESSION,
        ));
        assert!(!session.exists());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn sidecar_root_files_without_manifest_are_retried_not_deleted() {
        let base = scratch_dir("abort-sidecar-mid-construction");
        let session = empty_spool(&base, &["mic"]);
        std::fs::File::create(session.join("transcript.txt")).unwrap();
        std::fs::write(session.join("events.jsonl"), b"starting\n").unwrap();
        assert_eq!(
            inspect_aborted_capture_directory(&base, ABORT_TEST_SESSION),
            AbortedCaptureDirectoryDecision::Retry,
        );
        assert!(!remove_proven_empty_capture_directory(
            &base,
            ABORT_TEST_SESSION,
        ));
        assert!(session.exists());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn terminal_zero_content_sidecar_session_is_removed() {
        let base = scratch_dir("abort-terminal-empty");
        let session = terminal_empty_session(&base);
        assert_eq!(
            inspect_aborted_capture_directory(&base, ABORT_TEST_SESSION),
            AbortedCaptureDirectoryDecision::DeleteTerminal,
        );
        assert!(remove_proven_empty_capture_directory(
            &base,
            ABORT_TEST_SESSION,
        ));
        assert!(!session.exists());
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn nonempty_helper_audio_is_evidence_and_is_preserved() {
        let base = scratch_dir("abort-preserve-audio");
        let session = empty_spool(&base, &["mic"]);
        std::fs::write(session.join("helper-spool/mic-epoch-0.pcm"), [1_u8, 2_u8]).unwrap();
        assert_eq!(
            inspect_aborted_capture_directory(&base, ABORT_TEST_SESSION),
            AbortedCaptureDirectoryDecision::Preserve,
        );
        assert!(!remove_proven_empty_capture_directory(
            &base,
            ABORT_TEST_SESSION,
        ));
        assert_eq!(
            std::fs::read(session.join("helper-spool/mic-epoch-0.pcm")).unwrap(),
            [1_u8, 2_u8],
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn content_that_appears_after_inspection_is_preserved_from_unlink() {
        let base = scratch_dir("abort-race-preserves-content");
        let original = terminal_empty_session(&base);
        let removed =
            quarantine_proven_empty_capture_directory(&base, ABORT_TEST_SESSION, |quarantine| {
                std::fs::write(quarantine.join("transcript.txt"), b"real words").unwrap();
            });
        assert!(!removed);
        assert_eq!(
            std::fs::read(original.join("transcript.txt")).unwrap(),
            b"real words"
        );
        let _ = std::fs::remove_dir_all(base);
    }

    #[test]
    fn unknown_or_symlinked_artifacts_are_never_cleanup_targets() {
        let base = scratch_dir("abort-preserve-unknown");
        let session = empty_spool(&base, &[]);
        std::fs::write(session.join("unexpected.bin"), b"evidence").unwrap();
        assert_eq!(
            inspect_aborted_capture_directory(&base, ABORT_TEST_SESSION),
            AbortedCaptureDirectoryDecision::Preserve,
        );
        assert!(!remove_proven_empty_capture_directory(
            &base,
            ABORT_TEST_SESSION,
        ));
        assert!(session.join("unexpected.bin").exists());
        let _ = std::fs::remove_dir_all(base);
    }

    // -- engine controls stay idle for their complete mutation ------------

    fn idle_sidecar_state() -> SidecarState {
        let closing = Arc::new(std::sync::atomic::AtomicBool::new(false));
        SidecarState {
            token: "test-token".into(),
            port: 8765,
            child: Arc::new(std::sync::Mutex::new(None)),
            shutting_down: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            audiocap: Arc::new(std::sync::Mutex::new(None)),
            mic_capture: Arc::new(std::sync::Mutex::new(None)),
            mic_sup: crate::supervisor::CaptureSupervision::new()
                .with_exit_pending(closing.clone()),
            system_sup: crate::supervisor::CaptureSupervision::new()
                .with_exit_pending(closing.clone()),
            screen_names: Arc::new(std::sync::Mutex::new(None)),
            names_sup: crate::supervisor::CaptureSupervision::new()
                .with_exit_pending(closing.clone()),
            capture_exit_pending: closing,
            capture_close: Mutex::new(crate::supervisor::CaptureCloseAdmission::default()),
            capture_session: Mutex::new(None),
        }
    }

    #[test]
    fn capture_stop_busy_lock_retains_reservation_until_explicit_retry() {
        let state = idle_sidecar_state(); // Empty slots only: no Child or OS operations.
        state.mic_sup.should_run.store(true, Ordering::SeqCst);
        let held = state.mic_capture.lock().unwrap();
        let started = Instant::now();
        assert!(stop_owned_captures(&state, true, false, None).is_err());
        assert!(started.elapsed() < crate::capture_owned_stop::STOP_BUDGET);
        assert!(state.mic_sup.stop_requested.load(Ordering::SeqCst));
        assert!(!state.mic_sup.should_run.load(Ordering::SeqCst));
        assert!(capture_start_not_stopping(&state.mic_sup).is_err());
        assert!(held.is_none());
        drop(held);
        assert!(stop_owned_captures(&state, true, false, None).is_ok());
        assert!(!state.mic_sup.stop_requested.load(Ordering::SeqCst));
        assert!(capture_start_not_stopping(&state.mic_sup).is_ok());
    }

    #[test]
    fn close_generation_rejects_stale_actions_and_failed_close_revokes_confirmation() {
        let state = idle_sidecar_state();
        let guard = CloseGuard::new();
        let first = next_close_prompt(&state, &guard, None, 1).unwrap();
        transition_close_confirmation(&state, &guard, first, false).unwrap();
        assert!(cancel_capture_close(&state, first, || guard.reset()).is_err());
        transition_close_confirmation(&state, &guard, first, true).unwrap();
        assert!(guard.confirmed.load(Ordering::SeqCst));
        // Same production rollback used by a failed native window lookup/close.
        let second = record_close_failure(&state, &guard, first).unwrap();
        assert!(second > first);
        assert!(!guard.confirmed.load(Ordering::SeqCst));
        assert!(state.capture_exit_pending.load(Ordering::SeqCst));
        assert!(transition_close_confirmation(&state, &guard, first, false).is_err());
        assert!(record_close_failure(&state, &guard, first).is_err());
        assert!(cancel_capture_close(&state, first, || guard.reset()).is_err());
        assert!(guard.pending());
        cancel_capture_close(&state, second, || guard.reset()).unwrap();
        assert!(!state.capture_exit_pending.load(Ordering::SeqCst));
        assert!(!guard.pending());
    }

    #[test]
    fn close_cancel_cannot_release_pending_stop_custody() {
        let state = idle_sidecar_state();
        let guard = CloseGuard::new();
        let generation = next_close_prompt(&state, &guard, None, 1).unwrap();
        state.mic_sup.stop_requested.store(true, Ordering::SeqCst);
        assert!(cancel_capture_close(&state, generation, || guard.reset()).is_err());
        assert!(guard.pending());
        assert!(state.capture_exit_pending.load(Ordering::SeqCst));
        assert!(capture_start_not_stopping(&state.mic_sup).is_err());
    }

    #[test]
    fn newer_native_close_invalidates_cancel_before_observation_or_prompt_emit() {
        let state = idle_sidecar_state();
        let guard = CloseGuard::new();
        let old = next_close_prompt(&state, &guard, None, 1).unwrap();
        reserve_capture_close(&state).unwrap(); // new native close, no event yet
        assert!(cancel_capture_close(&state, old, || guard.reset()).is_err());
        assert!(state.capture_exit_pending.load(Ordering::SeqCst));
        let new = next_close_prompt(&state, &guard, None, 2).unwrap();
        assert!(new > old);
        cancel_capture_close(&state, new, || guard.reset()).unwrap();
    }

    #[test]
    fn close_save_requires_exact_owned_manifest_durable_seal() {
        let id = "123e4567-e89b-12d3-a456-426614174000";
        for lifecycle in ["sealed", "finalizing", "complete", "complete_degraded"] {
            assert!(close_manifest_is_sealed(
                &close_sealed_manifest(id, lifecycle),
                id
            ));
            assert!(!close_manifest_is_sealed(
                &serde_json::json!({"session_id":id, "lifecycle_state":lifecycle}),
                id
            ));
        }
        for lifecycle in [
            "starting",
            "recording",
            "paused",
            "quiescing",
            "failed",
            "unknown",
        ] {
            assert!(!close_manifest_is_sealed(
                &serde_json::json!({"session_id":id, "lifecycle_state":lifecycle, "record_complete":true}),
                id
            ));
        }
        assert!(!close_manifest_is_sealed(
            &serde_json::json!({"session_id":"foreign", "lifecycle_state":"sealed"}),
            id
        ));
        assert!(!close_manifest_is_sealed(
            &serde_json::json!({"session_id":id, "state":"sealed"}),
            id
        ));
        assert!(!close_manifest_is_sealed(&serde_json::json!({}), id));
        for mutation in [
            "foreign_recorder",
            "version",
            "boolean_version",
            "extra",
            "missing",
        ] {
            let mut manifest = close_sealed_manifest(id, "complete_degraded");
            match mutation {
                "foreign_recorder" => {
                    manifest["audio_seal_receipt"]["recorder_incarnation"] =
                        serde_json::json!("123e4567-e89b-12d3-a456-426614174002")
                }
                "version" => manifest["audio_seal_receipt"]["version"] = serde_json::json!(2),
                "boolean_version" => {
                    manifest["audio_seal_receipt"]["version"] = serde_json::json!(true)
                }
                "extra" => manifest["audio_seal_receipt"]["unrecognized"] = serde_json::json!(true),
                _ => {
                    manifest
                        .as_object_mut()
                        .unwrap()
                        .remove("audio_seal_receipt");
                }
            }
            assert!(!close_manifest_is_sealed(&manifest, id));
        }
    }

    fn close_sealed_manifest(id: &str, lifecycle: &str) -> serde_json::Value {
        let incarnation = "123e4567-e89b-12d3-a456-426614174001";
        serde_json::json!({"session_id":id, "recorder_incarnation":incarnation, "lifecycle_state":lifecycle,
            "audio_seal_receipt":{"version":1,"session_id":id,"recorder_incarnation":incarnation}})
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn close_idle_observation_cannot_skip_failed_corrupt_or_receiptless_owned_session() {
        let id = "123e4567-e89b-12d3-a456-426614174000";
        for body in [
            Some(serde_json::json!({"session_id":id,"lifecycle_state":"failed"}).to_string()),
            Some("{corrupt".into()),
            Some(
                serde_json::json!({"session_id":id,"lifecycle_state":"complete_degraded"})
                    .to_string(),
            ),
            Some(serde_json::json!({"session_id":id,"lifecycle_state":"complete"}).to_string()),
            Some({
                let mut value = close_sealed_manifest(id, "complete");
                value["audio_seal_receipt"]["session_id"] =
                    serde_json::json!("123e4567-e89b-12d3-a456-426614174002");
                value.to_string()
            }),
            None,
        ] {
            let (root, path) = close_barrier_fixture("close-owned-refusal");
            match body {
                Some(body) => std::fs::write(&path, body).unwrap(),
                None => std::fs::remove_file(&path).unwrap(),
            }
            let state = idle_sidecar_state(); // Helpers already exited; no OS children.
            *state.capture_session.lock().unwrap() = Some(id.into());
            reserve_capture_close(&state).unwrap();
            let observed = crate::update_guard::observed_session_state(false, &root);
            assert!(observed.is_none()); // Existing updater policy skips these.
            let result =
                close_observation_with_owned_seal(&state, Ok(observed), || Ok(root.clone()));
            assert_eq!(
                close_decision_from_observation(
                    false,
                    result
                        .as_ref()
                        .map(|value| value.as_deref())
                        .map_err(String::as_str),
                    0
                ),
                CloseDecision::HoldForSeal
            );
            assert_eq!(
                close_decision_from_observation(
                    false,
                    result
                        .as_ref()
                        .map(|value| value.as_deref())
                        .map_err(String::as_str),
                    CLOSE_FORCE_PRESSES
                ),
                CloseDecision::ForceAfterRepeatedPresses
            );
            assert_eq!(
                close_decision_from_observation(
                    true,
                    result
                        .as_ref()
                        .map(|value| value.as_deref())
                        .map_err(String::as_str),
                    0
                ),
                CloseDecision::Allow
            );
            let _ = std::fs::remove_dir_all(root);
        }
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn close_owned_seal_allows_idle_without_reading_unrelated_corrupt_history() {
        let id = "123e4567-e89b-12d3-a456-426614174000";
        let (root, path) = close_barrier_fixture("close-owned-sealed");
        std::fs::write(&path, close_sealed_manifest(id, "complete").to_string()).unwrap();
        let unrelated = root.join("historical-broken");
        std::fs::create_dir(&unrelated).unwrap();
        std::fs::write(unrelated.join("session.json"), b"{corrupt").unwrap();
        let state = idle_sidecar_state();
        *state.capture_session.lock().unwrap() = Some(id.into());
        reserve_capture_close(&state).unwrap();
        let result =
            close_observation_with_owned_seal(&state, Ok(None), || Ok(root.clone())).unwrap();
        assert_eq!(
            close_decision(false, result.as_deref(), 0),
            CloseDecision::Allow
        );
        assert_eq!(
            close_observation_with_owned_seal(&state, Ok(Some("recording".into())), || panic!(
                "blocking observation must not be overridden"
            ))
            .unwrap()
            .as_deref(),
            Some("recording")
        );
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn close_without_owned_session_preserves_idle_without_resolving_a_root() {
        let state = idle_sidecar_state();
        reserve_capture_close(&state).unwrap();
        assert!(
            close_observation_with_owned_seal(&state, Ok(None), || panic!(
                "idle without ownership must not inspect historical manifests"
            ))
            .unwrap()
            .is_none()
        );
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn close_owned_identity_and_reservation_cannot_be_replaced_by_another_valid_session() {
        let id = "123e4567-e89b-12d3-a456-426614174000";
        let other = "123e4567-e89b-12d3-a456-426614174002";
        let (root, path) = close_barrier_fixture("close-owned-identity");
        let other_dir = root.join(other);
        std::fs::create_dir(&other_dir).unwrap();
        std::fs::write(
            other_dir.join("session.json"),
            close_sealed_manifest(other, "complete").to_string(),
        )
        .unwrap();
        let state = idle_sidecar_state();
        state.capture_close.lock().unwrap().session_id = Some(id.into());
        *state.capture_session.lock().unwrap() = Some(other.into());
        reserve_capture_close(&state).unwrap();
        // The current latch owns A; a later valid B cannot supply A's receipt.
        assert!(close_observation_with_owned_seal(&state, Ok(None), || Ok(root.clone())).is_err());
        std::fs::write(&path, close_sealed_manifest(id, "complete").to_string()).unwrap();
        for mutation in ["generation", "cancel", "identity"] {
            let state = idle_sidecar_state();
            *state.capture_session.lock().unwrap() = Some(id.into());
            reserve_capture_close(&state).unwrap();
            let result = close_observation_with_owned_seal(&state, Ok(None), || {
                let mut close = state.capture_close.lock().unwrap();
                match mutation {
                    "generation" => close.generation += 1,
                    "cancel" => state.capture_exit_pending.store(false, Ordering::SeqCst),
                    _ => close.session_id = Some(other.into()),
                }
                Ok(root.clone())
            });
            assert!(result.is_err(), "stale close accepted after {mutation}");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(any(unix, windows))]
    fn close_barrier_fixture(name: &str) -> (PathBuf, PathBuf) {
        let root = scratch_dir(name).canonicalize().unwrap();
        let session = root.join("123e4567-e89b-12d3-a456-426614174000");
        std::fs::create_dir(&session).unwrap();
        let path = session.join("session.json");
        std::fs::write(&path, b"{\"audio_seal_receipt\":{\"version\":1}}\n").unwrap();
        (root, path)
    }

    #[cfg(unix)]
    #[test]
    fn close_barrier_flushes_each_exact_held_generation_and_preserves_failures() {
        for failure in ["manifest", "session-directory", "recordings-root", "none"] {
            let (root, path) = close_barrier_fixture(&format!("close-barrier-{failure}"));
            let mut calls = Vec::new();
            let result = read_close_manifest_with_barrier_hooks(
                &root,
                &path,
                |_| Ok(()),
                |_| {},
                |file, stage| {
                    let expected = match stage {
                        "manifest" => path.as_path(),
                        "session-directory" => path.parent().unwrap(),
                        "recordings-root" => root.as_path(),
                        _ => panic!("unexpected durability stage"),
                    };
                    assert!(same_file_identity(
                        &file.metadata().unwrap(),
                        &std::fs::symlink_metadata(expected).unwrap()
                    ));
                    calls.push(stage.to_owned());
                    if stage == failure {
                        return Err(format!("injected-{stage}"));
                    }
                    file.sync_all().map_err(|error| error.to_string())
                },
            );
            if failure == "none" {
                assert!(result.is_ok());
                assert_eq!(calls, ["manifest", "session-directory", "recordings-root"]);
            } else {
                assert_eq!(result.unwrap_err(), format!("injected-{failure}"));
                assert_eq!(calls.last().unwrap(), failure);
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn close_barrier_rejects_replacement_or_rewrite_at_every_barrier() {
        for stage in [
            "opened",
            "validated",
            "manifest",
            "session-directory",
            "recordings-root",
        ] {
            for rewrite in [false, true] {
                let (root, path) =
                    close_barrier_fixture(&format!("close-mutation-{stage}-{rewrite}"));
                let result = read_close_manifest_with_barrier_hooks(
                    &root,
                    &path,
                    |_| Ok(()),
                    |boundary| {
                        if boundary == stage {
                            if rewrite {
                                std::fs::write(&path, b"changed generation").unwrap();
                            } else {
                                let replacement = path.with_extension("replacement");
                                std::fs::write(&replacement, std::fs::read(&path).unwrap())
                                    .unwrap();
                                std::fs::rename(&replacement, &path).unwrap();
                            }
                        }
                    },
                    |file, _| file.sync_all().map_err(|error| error.to_string()),
                );
                assert!(result.is_err(), "accepted {stage} rewrite={rewrite}");
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn close_barrier_rejects_parent_replacement_and_symlink_and_invalid_receipt() {
        use std::os::unix::fs::symlink;
        for symlink_replacement in [false, true] {
            let (root, path) =
                close_barrier_fixture(&format!("close-parent-{symlink_replacement}"));
            let session = path.parent().unwrap();
            let moved = root.join("moved-session");
            let result = read_close_manifest_with_barrier_hooks(
                &root,
                &path,
                |_| Ok(()),
                |stage| {
                    if stage == "validated" {
                        std::fs::rename(session, &moved).unwrap();
                        if symlink_replacement {
                            symlink(&moved, session).unwrap();
                        } else {
                            std::fs::create_dir(session).unwrap();
                            std::fs::write(
                                &path,
                                std::fs::read(moved.join("session.json")).unwrap(),
                            )
                            .unwrap();
                        }
                    }
                },
                |file, _| file.sync_all().map_err(|error| error.to_string()),
            );
            assert!(result.is_err());
        }
        let (root, path) = close_barrier_fixture("close-invalid-receipt");
        let mut calls = 0;
        let result = read_close_manifest_with_barrier_hooks(
            &root,
            &path,
            |_| Err("invalid receipt".into()),
            |_| {},
            |_, _| {
                calls += 1;
                Ok(())
            },
        );
        assert_eq!(result.unwrap_err(), "invalid receipt");
        assert_eq!(calls, 0);
    }

    #[cfg(unix)]
    #[test]
    fn close_barrier_rejects_recordings_root_replacement() {
        let (root, path) = close_barrier_fixture("close-root-replacement");
        let moved = root.with_extension("moved");
        let result = read_close_manifest_with_barrier_hooks(
            &root,
            &path,
            |_| Ok(()),
            |stage| {
                if stage == "validated" {
                    std::fs::rename(&root, &moved).unwrap();
                    std::fs::create_dir(&root).unwrap();
                    std::fs::create_dir(path.parent().unwrap()).unwrap();
                    std::fs::write(&path, b"replacement").unwrap();
                }
            },
            |file, _| file.sync_all().map_err(|error| error.to_string()),
        );
        assert!(result.is_err());
    }

    #[cfg(windows)]
    #[test]
    fn close_owned_seal_passes_the_windows_barrier_only_when_sealed() {
        let root = scratch_dir("close-windows-seal");
        let id = "123e4567-e89b-12d3-a456-426614174000";
        let session = root.join(id);
        std::fs::create_dir_all(&session).unwrap();
        assert!(
            require_owned_session_sealed(&root, id).is_err(),
            "missing manifest"
        );
        let mut manifest = close_sealed_manifest(id, "sealed");
        std::fs::write(session.join("session.json"), manifest.to_string()).unwrap();
        require_owned_session_sealed(&root, id).unwrap();
        manifest["lifecycle_state"] = "recording".into();
        std::fs::write(session.join("session.json"), manifest.to_string()).unwrap();
        assert!(require_owned_session_sealed(&root, id).is_err());
    }

    #[cfg(any(windows, unix))]
    #[test]
    fn a_helper_that_exited_after_a_failed_stop_no_longer_blocks_close() {
        let state = idle_sidecar_state();
        #[cfg(windows)]
        let mut command = std::process::Command::new("cmd");
        #[cfg(windows)]
        command.args(["/c", "exit", "40"]);
        #[cfg(unix)]
        let mut command = std::process::Command::new("false");
        let mut helper = command
            .stdin(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        helper.wait().unwrap();
        *state.mic_capture.lock().unwrap() = Some(helper);
        // The first Stop fails and so does every retry: the reported bug.
        for _ in 0..2 {
            assert!(stop_owned_captures(&state, true, true, None).is_err());
        }
        assert!(state.mic_sup.stop_requested.load(Ordering::SeqCst));
        // A duplicate Stop must not release the original caller's child between polls.
        let active = state.mic_sup.stop_operation.lock().unwrap();
        release_exited_capture_helpers(&state, true, true);
        assert!(state.mic_capture.lock().unwrap().is_some());
        assert!(state.mic_sup.stop_attempt.lock().unwrap().is_some());
        drop(active);
        release_exited_capture_helpers(&state, true, true);
        assert!(state.mic_capture.lock().unwrap().is_none());
        assert!(!state.mic_sup.stop_requested.load(Ordering::SeqCst));
        stop_owned_captures(&state, true, true, None).unwrap();
    }

    #[cfg(windows)]
    #[test]
    fn a_running_helper_keeps_its_custody_after_a_failed_stop() {
        let state = idle_sidecar_state();
        let helper = std::process::Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap();
        *state.mic_capture.lock().unwrap() = Some(helper);
        state.mic_sup.stop_requested.store(true, Ordering::SeqCst);
        *state.mic_sup.stop_attempt.lock().unwrap() = Some(crate::capture_owned_stop::OwnedStop {
            identity: crate::capture_owned_stop::StopIdentity {
                child_id: 0,
                session: None,
                epoch: 0,
            },
            writer: None,
            error: Some("synthetic".into()),
        });
        release_exited_capture_helpers(&state, true, true);
        assert!(state.mic_sup.stop_requested.load(Ordering::SeqCst));
        let mut helper = state.mic_capture.lock().unwrap().take().unwrap();
        helper.kill().unwrap();
        helper.wait().unwrap();
    }

    #[cfg(not(any(unix, windows)))]
    #[test]
    fn close_barrier_explicitly_refuses_unsupported_native_flush_boundary() {
        assert!(read_close_manifest_with_barrier(
            Path::new("C:\\sessions"),
            Path::new("C:\\sessions\\id\\session.json"),
            |_| Ok(())
        )
        .unwrap_err()
        .contains("unsupported"));
    }

    #[test]
    fn close_generation_keeps_its_session_after_native_lane_identity_clears() {
        let state = idle_sidecar_state();
        let guard = CloseGuard::new();
        let first_id = "123e4567-e89b-12d3-a456-426614174000";
        let later_id = "123e4567-e89b-12d3-a456-426614174001";
        *state.capture_session.lock().unwrap() = Some(first_id.into());
        let first = next_close_prompt(&state, &guard, None, 1).unwrap();
        assert!(state.mic_sup.last_session_id.lock().unwrap().is_none());
        assert!(state.system_sup.last_session_id.lock().unwrap().is_none());
        *state.capture_session.lock().unwrap() = Some(later_id.into());
        let second = record_close_failure(&state, &guard, first).unwrap();
        assert_eq!(
            state.capture_close.lock().unwrap().session_id.as_deref(),
            Some(first_id)
        );
        assert!(!close_manifest_is_sealed(
            &close_sealed_manifest(later_id, "sealed"),
            first_id
        ));
        cancel_capture_close(&state, second, || guard.reset()).unwrap();
        let third = next_close_prompt(&state, &guard, None, 1).unwrap();
        assert!(third > second);
        assert_eq!(
            state.capture_close.lock().unwrap().session_id.as_deref(),
            Some(later_id)
        );
    }

    #[test]
    fn active_capture_allows_a_validated_meeting_detection_patch() {
        let root = scratch_dir("detection-capture-write");
        let path = root.join("config.json");
        let state = idle_sidecar_state();
        state.mic_sup.should_run.store(true, Ordering::SeqCst);
        let detection = crate::config::validate_patch(r#"{"auto_detect_meetings":false}"#).unwrap();
        let lease = renderer_config_capture_lease_in(&state, &root, &detection).unwrap();
        assert!(lease.is_none());
        apply_renderer_config_patch_at(&path, detection).unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["auto_detect_meetings"], false);
        let mixed =
            crate::config::validate_patch(r#"{"auto_detect_meetings":true,"hud_opacity":0.8}"#)
                .unwrap();
        assert!(renderer_config_capture_lease_in(&state, &root, &mixed).is_err());
        assert!(crate::config::validate_patch(r#"{"auto_detect_meetings":"0"}"#).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn active_capture_allows_only_a_validated_opacity_patch() {
        let root = scratch_dir("opacity-capture-write");
        let path = root.join("config.json");
        let state = idle_sidecar_state();
        state.mic_sup.should_run.store(true, Ordering::SeqCst);
        let opacity = crate::config::validate_patch(r#"{"hud_opacity":0.7}"#).unwrap();
        let lease = renderer_config_capture_lease_in(&state, &root, &opacity).unwrap();
        assert!(lease.is_none());
        apply_renderer_config_patch_at(&path, opacity).unwrap();
        let saved: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert_eq!(saved["hud_opacity"], 0.7);
        let original = std::fs::read(&path).unwrap();
        for payload in [
            r#"{"hud_opacity":0.8,"debug_telemetry":true}"#,
            r#"{"llm_model":"other:model"}"#,
            r#"{}"#,
        ] {
            let patch = crate::config::validate_patch(payload).unwrap();
            assert!(renderer_config_capture_lease_in(&state, &root, &patch).is_err());
        }
        assert!(crate::config::validate_patch(r#"{"hud_opacity":1.1}"#).is_err());
        assert!(crate::config::validate_patch(r#"{"hud_opacity":"0.7"}"#).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), original);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn engine_mutation_lease_refuses_start_intent_and_blocking_ledger_states() {
        let root = scratch_dir("engine-mutation-capture-state");
        let state = idle_sidecar_state();
        state.mic_sup.should_run.store(true, Ordering::SeqCst);
        assert!(capture_idle_lease_in(&state, &root, "capture active").is_err());

        state.mic_sup.should_run.store(false, Ordering::SeqCst);
        let session = root.join("live-session");
        std::fs::create_dir_all(&session).unwrap();
        std::fs::write(
            session.join("session.json"),
            br#"{"lifecycle_state":"starting"}"#,
        )
        .unwrap();
        assert!(capture_idle_lease_in(&state, &root, "capture active").is_err());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn engine_mutation_lease_holds_both_start_choke_points_until_drop() {
        let root = scratch_dir("engine-mutation-locks");
        let state = idle_sidecar_state();
        let lease = capture_idle_lease_in(&state, &root, "capture active").unwrap();
        assert!(state.mic_capture.try_lock().is_err());
        assert!(state.audiocap.try_lock().is_err());
        drop(lease);
        assert!(state.mic_capture.try_lock().is_ok());
        assert!(state.audiocap.try_lock().is_ok());
        let _ = std::fs::remove_dir_all(root);
    }

    // -- F-20: close-while-recording --------------------------------------

    #[test]
    fn closing_while_a_session_is_live_is_held_for_sealing() {
        for state in crate::update_guard::BLOCKING_SESSION_STATES {
            assert_eq!(
                close_decision(false, Some(state), 0),
                CloseDecision::HoldForSeal,
                "the window closed during session state {state:?} with no seal handshake"
            );
        }
    }

    #[test]
    fn closing_when_idle_is_never_obstructed() {
        assert_eq!(close_decision(false, None, 0), CloseDecision::Allow);
        for terminal in ["idle", "complete", "complete_degraded", "failed"] {
            assert_eq!(
                close_decision(false, Some(terminal), 0),
                CloseDecision::Allow,
                "a terminal session state {terminal:?} blocked an ordinary close"
            );
        }
    }

    #[test]
    fn unavailable_close_observation_does_not_claim_idle_or_disable_the_escape() {
        for presses in 0..CLOSE_FORCE_PRESSES {
            assert_eq!(
                close_decision_from_observation(false, Err("managed policy unreadable"), presses),
                CloseDecision::HoldForSeal
            );
        }
        assert_eq!(
            close_decision_from_observation(
                false,
                Err("managed policy unreadable"),
                CLOSE_FORCE_PRESSES
            ),
            CloseDecision::ForceAfterRepeatedPresses
        );
        assert_eq!(
            close_decision_from_observation(true, Err("managed policy unreadable"), 0),
            CloseDecision::Allow
        );
        assert_eq!(
            close_decision_from_observation(false, Ok(None), 0),
            CloseDecision::Allow
        );
    }

    #[test]
    fn a_confirmed_close_goes_through_even_mid_seal() {
        // The frontend calls confirm_close_window AFTER its stop-and-seal flow
        // finishes -- at which point the session is typically still `sealed` or
        // `finalizing` on disk. If confirmation did not outrank the lifecycle
        // state, the app could never be closed at the end of a meeting.
        for state in crate::update_guard::BLOCKING_SESSION_STATES {
            assert_eq!(close_decision(true, Some(state), 0), CloseDecision::Allow);
        }
    }

    #[test]
    fn repeated_presses_force_the_close_so_a_wedged_ui_cannot_trap_the_user() {
        // Press-count, not elapsed time: a user who thinks about the dialog for
        // a minute must not lose their recording, but three further deliberate
        // presses are unambiguous.
        for presses in 0..CLOSE_FORCE_PRESSES {
            assert_eq!(
                close_decision(false, Some("recording"), presses),
                CloseDecision::HoldForSeal,
                "press {presses} forced a close too early"
            );
        }
        assert_eq!(
            close_decision(false, Some("recording"), CLOSE_FORCE_PRESSES),
            CloseDecision::ForceAfterRepeatedPresses
        );
    }

    #[test]
    fn the_dialog_is_told_the_true_number_of_presses_remaining() {
        // Walk the real sequence: press 1 raises the prompt, and the forcing
        // press is CLOSE_FORCE_PRESSES + 1. The countdown shown to the user
        // must reach 0 on exactly the press that forces, or the dialog is
        // lying about how close the user is to losing an unsealed recording.
        let mut presses = 0_u32;
        let mut announced = Vec::new();
        loop {
            match close_decision(false, Some("recording"), presses) {
                CloseDecision::HoldForSeal => {
                    announced.push(presses_until_force(presses));
                    presses += 1;
                }
                CloseDecision::ForceAfterRepeatedPresses => break,
                CloseDecision::Allow => panic!("a live session allowed the close"),
            }
            assert!(presses < 100, "the force path is unreachable");
        }
        assert_eq!(
            announced,
            vec![CLOSE_FORCE_PRESSES, CLOSE_FORCE_PRESSES - 1, 1],
            "the countdown shown to the user does not match when the force actually fires"
        );
        // The last prompt says "1 more press", and the very next press forces.
        assert_eq!(*announced.last().unwrap(), 1);
        assert_eq!(presses, CLOSE_FORCE_PRESSES);
    }

    // -- F-21 / F-22: session browser scaling + storage ---------------------

    #[test]
    fn session_paging_is_clamped_in_both_directions() {
        assert_eq!(
            session_page_bounds(None, None),
            (SESSION_LIST_DEFAULT_LIMIT, 0)
        );
        assert_eq!(session_page_bounds(Some(25), Some(50)), (25, 50));
        // A caller asking for everything still gets a bounded page.
        assert_eq!(
            session_page_bounds(Some(usize::MAX), None),
            (SESSION_LIST_MAX_LIMIT, 0)
        );
        // Zero would return an empty page forever; clamp it to something useful.
        assert_eq!(session_page_bounds(Some(0), None), (1, 0));
    }

    #[test]
    fn session_created_at_parser_normalizes_offsets_and_rejects_invalid_dates() {
        assert_eq!(
            rfc3339_sort_nanos("2026-08-11T12:00:00Z"),
            rfc3339_sort_nanos("2026-08-11T07:00:00-05:00"),
            "equivalent instants with different offsets sorted differently"
        );
        assert!(
            rfc3339_sort_nanos("2026-08-11T12:00:00.1234567899+00:00")
                > rfc3339_sort_nanos("2026-08-11T12:00:00.123456788Z"),
            "fractional seconds were not retained in the ordering key"
        );
        assert!(rfc3339_sort_nanos("2026-02-29T12:00:00Z").is_none());
        assert!(rfc3339_sort_nanos("2026-08-11T12:00:00").is_none());
        assert!(rfc3339_sort_nanos("not-a-date").is_none());
    }

    #[test]
    fn transcript_wall_clock_is_not_misreported_as_elapsed_duration() {
        let dir = scratch_dir("session-wall-clock-duration");
        let transcript = dir.join("transcript.txt");
        std::fs::write(
            &transcript,
            "[08:55:54] Speaker 1 (ko): first\n    -> first\n\
             [09:47:55] Speaker 1 (ko): last\n    -> last\n",
        )
        .unwrap();
        assert_eq!(transcript_duration_seconds(&transcript), Some(3_121));

        std::fs::write(
            &transcript,
            "[23:59:50] Speaker 1 (ko): first\n    -> first\n\
             [00:00:10] Speaker 1 (ko): last\n    -> last\n",
        )
        .unwrap();
        assert_eq!(transcript_duration_seconds(&transcript), Some(20));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn session_manifest_metadata_is_bounded_and_fail_closed() {
        let dir = scratch_dir("session-created-at-manifest");
        std::fs::write(
            dir.join("session.json"),
            r#"{"created_at":"2026-08-11T12:34:56.123456+00:00","mode":"meeting","language_policy":"auto","channel_sample_counts":{"mic":49938560,"system":49941390},"post_jobs":{"summary":"deferred","meeting_memory":"complete","minutes":"disabled","unknown":"failed","archive":7}}"#,
        ).unwrap();
        let metadata = session_display_metadata(&dir);
        assert_eq!(
            metadata.created_at.as_deref(),
            Some("2026-08-11T12:34:56.123456+00:00")
        );
        assert!(metadata.created_sort_nanos.is_some());
        assert_eq!(metadata.mode.as_deref(), Some("meeting"));
        assert_eq!(metadata.duration_seconds, Some(3_122));
        assert_eq!(
            metadata.post_jobs.get("summary").map(String::as_str),
            Some("deferred")
        );
        assert_eq!(
            metadata.post_jobs.get("meeting_memory").map(String::as_str),
            Some("complete")
        );
        assert_eq!(
            metadata.post_jobs.len(),
            2,
            "unknown, disabled, and non-string rows leaked"
        );

        std::fs::write(
            dir.join("session.json"),
            vec![b' '; SESSION_MANIFEST_MAX_BYTES as usize + 1],
        )
        .unwrap();
        assert_eq!(
            session_display_metadata(&dir),
            SessionDisplayMetadata::default()
        );

        #[cfg(unix)]
        {
            let outside = dir.join("outside.json");
            std::fs::write(&outside, r#"{"created_at":"2099-01-01T00:00:00Z"}"#).unwrap();
            std::fs::remove_file(dir.join("session.json")).unwrap();
            std::os::unix::fs::symlink(&outside, dir.join("session.json")).unwrap();
            assert_eq!(
                session_display_metadata(&dir),
                SessionDisplayMetadata::default()
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_transcript_review_status_requires_matching_session_identity() {
        let dir = scratch_dir("transcript-review-display");
        let session_id = dir.file_name().unwrap().to_str().unwrap();
        for (id, count, expected) in [
            (session_id, 4, true),
            (session_id, 0, false),
            ("foreign", 4, false),
        ] {
            std::fs::write(
                dir.join("session.json"),
                serde_json::to_vec(&serde_json::json!({
                    "session_id": id,
                    "record_incomplete_counts": {"review_required": count}
                }))
                .unwrap(),
            )
            .unwrap();
            assert_eq!(
                session_display_metadata(&dir).transcript_needs_review,
                expected
            );
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn framed_session_state_suppresses_legacy_display_metadata() {
        let dir = scratch_dir("framed-session-display");
        std::fs::write(
            dir.join("session.json"),
            serde_json::to_vec(&serde_json::json!({
                "session_id": dir.file_name().unwrap().to_str().unwrap(),
                "lifecycle_state": "complete",
                "post_jobs": {"summary": "complete"}
            }))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            session_display_metadata(&dir).lifecycle_state.as_deref(),
            Some("complete")
        );

        std::fs::write(dir.join("ordinary-state.frames"), b"MBS2").unwrap();
        assert_eq!(
            session_display_metadata(&dir),
            SessionDisplayMetadata::default()
        );
        std::fs::remove_file(dir.join("ordinary-state.frames")).unwrap();
        assert_eq!(
            session_display_metadata(&dir).lifecycle_state.as_deref(),
            Some("complete")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_summary_authority_never_erases_pending_or_unknown_status() {
        let dir = scratch_dir("summary-choice-authority");
        for status in [
            "queued", "blocked", "running", "deferred", "complete", "failed", "disabled", "future",
        ] {
            std::fs::write(
                dir.join("session.json"),
                serde_json::to_vec(&serde_json::json!({
                    "post_jobs": {"summary": status}
                }))
                .unwrap(),
            )
            .unwrap();
            assert_eq!(
                session_display_metadata(&dir)
                    .post_jobs
                    .get("summary")
                    .map(String::as_str),
                Some(status)
            );
        }
        for status in [
            serde_json::json!(false),
            serde_json::json!([]),
            serde_json::json!({}),
            serde_json::json!("x".repeat(65)),
        ] {
            std::fs::write(
                dir.join("session.json"),
                serde_json::to_vec(&serde_json::json!({
                    "post_jobs": {"summary": status}
                }))
                .unwrap(),
            )
            .unwrap();
            assert_eq!(
                session_display_metadata(&dir)
                    .post_jobs
                    .get("summary")
                    .map(String::as_str),
                Some("<invalid>")
            );
        }
        std::fs::write(dir.join("session.json"), b"{\"post_jobs\":{}}").unwrap();
        assert!(!session_display_metadata(&dir)
            .post_jobs
            .contains_key("summary"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_summary_disabled_is_terminal_nonwork_metadata() {
        let dir = scratch_dir("summary-disabled-metadata");
        std::fs::write(
            dir.join("session.json"),
            r#"{
            "post_jobs":{"summary":"disabled","minutes":"disabled","archive":"unknown"}
        }"#,
        )
        .unwrap();
        let metadata = session_display_metadata(&dir);
        assert_eq!(
            metadata.post_jobs.get("summary").map(String::as_str),
            Some("disabled")
        );
        assert!(!metadata.post_jobs.contains_key("minutes"));
        assert!(!metadata.post_jobs.contains_key("archive"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saved_open_capture_recovery_is_displayed_without_completion_authority() {
        let root = scratch_dir("open-capture-recovery-list");
        // Exact persisted facts from the genuine owned SIGKILL forensic run.
        // This is a display projection, never a grant to resume/seal capture.
        let name = "64e4738b-58cc-4c44-86fc-ec8fba4453f8";
        let session = root.join(name);
        std::fs::create_dir(&session).unwrap();
        let state = serde_json::to_vec(&serde_json::json!({
            "session_id":name, "lifecycle_state":"recording", "post_jobs":{},
            "capture_authority_backend":"sparse_segmented_v3",
            "capture_sparse_v3_recovery":{
                "status":"open_requires_terminal_authority", "generation":4,
                "tip_sha256":"c64ed7630434d2b8a252aa463ae19ec9da6c5516e72860d3a6cfb944fc022f6b", "initial_lifecycle":"OPEN",
                "power_loss_contract":false
            }
        })).unwrap();
        std::fs::write(session.join("session.json"), &state).unwrap();
        let wire =
            serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap();
        assert_eq!(
            wire[0]["capture_recovery_status"],
            "open_requires_terminal_authority"
        );
        assert_eq!(wire[0]["lifecycle_state"], "recording");
        assert_eq!(wire[0]["post_jobs"], serde_json::json!({}));
        assert_eq!(std::fs::read(session.join("session.json")).unwrap(), state);
        assert_eq!(std::fs::read_dir(&session).unwrap().count(), 1);
        let valid: serde_json::Value = serde_json::from_slice(&state).unwrap();
        for (field, bad) in [
            ("status", serde_json::json!("sealed")),
            ("status", serde_json::json!("unknown")),
            ("initial_lifecycle", serde_json::json!("SEALED")),
            ("generation", serde_json::json!(-1)),
            ("generation", serde_json::json!(4.0)),
            ("generation", serde_json::json!("4")),
            ("tip_sha256", serde_json::json!("C".repeat(64))),
            ("tip_sha256", serde_json::json!("g".repeat(64))),
            ("tip_sha256", serde_json::json!("c".repeat(63))),
        ] {
            let mut invalid = valid.clone();
            invalid["capture_sparse_v3_recovery"][field] = bad;
            std::fs::write(
                session.join("session.json"),
                serde_json::to_vec(&invalid).unwrap(),
            )
            .unwrap();
            let rows =
                serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap();
            assert!(
                rows[0]["capture_recovery_status"].is_null(),
                "accepted invalid {field}"
            );
        }
        for (field, bad) in [
            ("session_id", serde_json::json!("another-session")),
            (
                "capture_authority_backend",
                serde_json::json!("sqlite_hwm_v1"),
            ),
            ("capture_sparse_v3_recovery", serde_json::Value::Null),
        ] {
            let mut invalid = valid.clone();
            invalid[field] = bad;
            std::fs::write(
                session.join("session.json"),
                serde_json::to_vec(&invalid).unwrap(),
            )
            .unwrap();
            let rows =
                serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap();
            assert!(
                rows[0]["capture_recovery_status"].is_null(),
                "accepted invalid {field}"
            );
        }
        let mut missing = valid.clone();
        missing
            .as_object_mut()
            .unwrap()
            .remove("capture_sparse_v3_recovery");
        std::fs::write(
            session.join("session.json"),
            serde_json::to_vec(&missing).unwrap(),
        )
        .unwrap();
        assert!(session_display_metadata(&session)
            .capture_recovery_status
            .is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn saved_meeting_list_invalidates_review_after_annotation_changes() {
        let root = scratch_dir("review-revision");
        let session = root.join("2026-10-05_10-00-00");
        std::fs::create_dir(&session).unwrap();
        let revision = || {
            list_sessions_at(&root, Some(10), Some(0)).unwrap()[0]
                .recovery_revision
                .clone()
        };
        let reviews = session.join(RECOVERY_TRANSCRIPTS_FILE);
        for events_present in [false, true] {
            if events_present {
                std::fs::write(session.join("events.jsonl"), "{}\n").unwrap();
            }
            let original = revision();
            assert_eq!(original.is_some(), events_present);
            std::fs::write(&reviews, "{}").unwrap();
            let saved = revision();
            assert_ne!(original, saved);
            assert_eq!(saved, revision());
            std::fs::write(&reviews, r#"{"version":2}"#).unwrap();
            assert_ne!(saved, revision());
            std::fs::remove_file(&reviews).unwrap();
            assert_eq!(original, revision());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn saved_meeting_list_distinguishes_repaired_files_from_unchanged_jobs() {
        let root = scratch_dir("repaired-files");
        let session = root.join("2026-10-05_10-00-00");
        std::fs::create_dir(&session).unwrap();
        let snapshot = || {
            serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap()
        };
        for (file, field) in [
            ("summary.txt", "summary_revision"),
            ("summary.json", "summary_json_revision"),
            ("transcript.txt", "transcript_revision"),
            ("events.jsonl", "recovery_revision"),
            ("session.json", "manifest_revision"),
            ("asr_drops.jsonl", "drops_revision"),
        ] {
            let path = session.join(file);
            std::fs::write(&path, "draft").unwrap();
            let before = snapshot();
            assert!(before[0][field].is_string());
            assert_eq!(before[0][field], snapshot()[0][field]);
            std::fs::write(&path, "final").unwrap();
            std::fs::File::options()
                .write(true)
                .open(&path)
                .unwrap()
                .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(100000))
                .unwrap();
            assert_ne!(before[0][field], snapshot()[0][field]);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn saved_meeting_list_exposes_only_valid_optional_requests_and_lifecycle() {
        let root = scratch_dir("optional-request-list");
        let session = root.join("2026-10-05_10-00-00");
        std::fs::create_dir(&session).unwrap();
        std::fs::write(
            session.join("session.json"),
            r#"{
            "session_id":"2026-10-05_10-00-00",
            "lifecycle_state":"complete",
            "post_jobs":{"minutes":"deferred"},
            "post_job_requests":{"minutes":"request-1","open_items":7,
                "meeting_memory":" ","unknown":"request-2"}
        }"#,
        )
        .unwrap();
        let rows = list_sessions_at(&root, Some(10), Some(0)).unwrap();
        let wire = serde_json::to_value(&rows).unwrap();
        assert_eq!(wire[0]["lifecycle_state"], "complete");
        assert_eq!(
            wire[0]["post_job_requests"],
            serde_json::json!({"minutes":"request-1"})
        );
        for state in [
            "starting",
            "recording",
            "paused",
            "quiescing",
            "sealed",
            "finalizing",
            "complete",
            "complete_degraded",
            "failed",
        ] {
            std::fs::write(
                session.join("session.json"),
                serde_json::to_vec(&serde_json::json!({
                    "session_id":"2026-10-05_10-00-00", "lifecycle_state":state
                }))
                .unwrap(),
            )
            .unwrap();
            let wire =
                serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap();
            assert_eq!(wire[0]["lifecycle_state"], state);
        }
        std::fs::write(
            session.join("session.json"),
            r#"{
            "session_id":"another-meeting","lifecycle_state":"complete",
            "post_job_requests":{"minutes":"wrong-meeting-request"}
        }"#,
        )
        .unwrap();
        let wire =
            serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap();
        assert!(wire[0]["lifecycle_state"].is_null());
        assert_eq!(wire[0]["post_job_requests"], serde_json::json!({}));
        std::fs::write(
            session.join("session.json"),
            r#"{
            "lifecycle_state":"unknown","post_job_requests":false
        }"#,
        )
        .unwrap();
        let wire =
            serde_json::to_value(list_sessions_at(&root, Some(10), Some(0)).unwrap()).unwrap();
        assert!(wire[0]["lifecycle_state"].is_null());
        assert_eq!(wire[0]["post_job_requests"], serde_json::json!({}));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn legacy_session_date_does_not_advance_when_recovery_touches_directory() {
        let base = scratch_dir("legacy-session-date");
        let name = "74d6fd6d-0e6c-4264-81d3-20caa926fe30";
        let session = base.join(name);
        std::fs::create_dir(&session).unwrap();
        let audio = session.join("audio.wav");
        std::fs::write(&audio, b"old capture evidence").unwrap();
        let capture_epoch = 1_700_000_000;
        std::fs::File::options()
            .write(true)
            .open(&audio)
            .unwrap()
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(capture_epoch))
            .unwrap();
        let before = session_directory_entries(&base).unwrap()[0].1;
        assert_eq!(before, capture_epoch);

        // Simulate startup recovery creating a manifest on a later day. The
        // legacy display fallback must remain anchored to core capture birth.
        std::fs::write(
            session.join("session.json"),
            r#"{"updated_at":"2026-09-28T13:55:54Z","lifecycle_state":"complete_degraded"}"#,
        )
        .unwrap();
        let after = session_directory_entries(&base).unwrap()[0].1;
        assert_eq!(after, before, "recovery relabeled an old legacy meeting");
        std::fs::remove_dir_all(&base).unwrap();
    }

    fn verified_open_items_config(dir: &Path) -> serde_json::Value {
        serde_json::json!({
            "schema": 1,
            "route": "post_job",
            "feature_flag": "1",
            "model": "qwen-test",
            "model_digest": "a".repeat(64),
            "model_digest_verified": true,
            "translation_model": null,
            "translation_model_digest": null,
            "translation_model_digest_verified": null,
            "extract_prompt_sha256": "b".repeat(64),
            "extract_schema_sha256": "c".repeat(64),
            "reconcile_prompt_sha256": "d".repeat(64),
            "reconcile_schema_sha256": "e".repeat(64),
            "consistency_runs": 2,
            "max_output_tokens": 2048,
            "runtime_limit_seconds": 900,
            "document_languages": "en",
            "external_path": dir.join("external.xlsx").display().to_string(),
            "generator_build": "test-build",
        })
    }

    fn verified_open_items_provenance() -> serde_json::Value {
        serde_json::json!({
            "selected_transcript": "transcript.txt",
            "sources": {
                "session.json": {"present": true, "sha256": "4".repeat(64), "size": 2},
                "utterances.jsonl": {"present": true, "sha256": "5".repeat(64), "size": 2},
                "transcript.txt": {"present": true, "sha256": "6".repeat(64), "size": 2},
                "decisions.jsonl": {"present": false, "sha256": null, "size": 0}
            },
            "model_receipt": {
                "model": "qwen-test",
                "model_digest": "a".repeat(64),
                "model_digest_verified": true,
                "extract_attempts": 2,
                "reconcile_attempts": 1,
                "started_at": "1.0",
                "completed_at": "2.0"
            }
        })
    }

    fn write_verified_open_items_fixture(dir: &Path) {
        let session_id = dir.file_name().unwrap().to_string_lossy().to_string();
        let workbook = b"PK\x03\x04bounded workbook fixture";
        let metrics = b"{}\n";
        let config = verified_open_items_config(dir);
        let provenance = verified_open_items_provenance();
        std::fs::write(dir.join("open_items.xlsx"), workbook).unwrap();
        std::fs::write(dir.join("open_items_metrics.json"), metrics).unwrap();
        let receipt = serde_json::json!({
            "schema": 1,
            "phase": "committed",
            "session_id": session_id,
            "generation_sha256": "1".repeat(64),
            "computed_sha256": "2".repeat(64),
            "config_sha256": sha256_hex(&canonical_json_bytes(&config).unwrap()),
            "config": config,
            "provenance_sha256": sha256_hex(&canonical_json_bytes(&provenance).unwrap()),
            "provenance": provenance,
            "model": "qwen-test",
            "model_digest": "a".repeat(64),
            "model_digest_verified": true,
            "outcome": "complete",
            "ledger_batch_id": null,
            "ledger_after_sha256": "3".repeat(64),
            "external_path": dir.join("external.xlsx").display().to_string(),
            "external_sha256": sha256_hex(workbook),
            "external_size": workbook.len(),
            "session_workbook_sha256": sha256_hex(workbook),
            "session_workbook_size": workbook.len(),
            "metrics_sha256": sha256_hex(metrics),
            "metrics_size": metrics.len(),
        });
        std::fs::write(
            dir.join("open_items_receipt.json"),
            canonical_json_bytes(&receipt).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn open_items_requires_an_exact_receipt_and_exact_owned_bytes() {
        let dir = scratch_dir("open-items-receipt");
        let session_id = dir.file_name().unwrap().to_string_lossy().to_string();
        write_verified_open_items_fixture(&dir);
        assert_eq!(
            verified_open_items_receipt(&dir, &session_id),
            Some(OpenItemsReceiptOutcome::Complete)
        );

        std::fs::write(dir.join("open_items.xlsx"), b"changed").unwrap();
        assert_eq!(verified_open_items_receipt(&dir, &session_id), None);
        write_verified_open_items_fixture(&dir);

        let raw = std::fs::read(dir.join("open_items_receipt.json")).unwrap();
        let mut receipt: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        receipt["provenance"]["sources"]["session.json"] = serde_json::json!({
            "present": false,
            "sha256": null,
            "size": 0,
        });
        receipt["provenance_sha256"] = serde_json::json!(sha256_hex(
            &canonical_json_bytes(&receipt["provenance"]).unwrap()
        ));
        std::fs::write(
            dir.join("open_items_receipt.json"),
            canonical_json_bytes(&receipt).unwrap(),
        )
        .unwrap();
        assert_eq!(
            verified_open_items_receipt(&dir, &session_id),
            None,
            "a coherently rehashed but semantically invalid source inventory was accepted"
        );
        write_verified_open_items_fixture(&dir);

        let raw = std::fs::read(dir.join("open_items_receipt.json")).unwrap();
        let mut receipt: serde_json::Value = serde_json::from_slice(&raw).unwrap();
        receipt["unknown"] = serde_json::json!(true);
        std::fs::write(
            dir.join("open_items_receipt.json"),
            canonical_json_bytes(&receipt).unwrap(),
        )
        .unwrap();
        assert_eq!(verified_open_items_receipt(&dir, &session_id), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn open_items_accepts_a_verified_no_items_receipt_without_a_workbook() {
        let dir = scratch_dir("open-items-no-items-receipt");
        let session_id = dir.file_name().unwrap().to_string_lossy().to_string();
        let metrics = b"{}\n";
        let config = verified_open_items_config(&dir);
        let provenance = verified_open_items_provenance();
        std::fs::write(dir.join("open_items_metrics.json"), metrics).unwrap();
        let mut receipt = serde_json::json!({
            "schema": 1,
            "phase": "committed",
            "session_id": session_id,
            "generation_sha256": "1".repeat(64),
            "computed_sha256": "2".repeat(64),
            "config_sha256": sha256_hex(&canonical_json_bytes(&config).unwrap()),
            "config": config,
            "provenance_sha256": sha256_hex(&canonical_json_bytes(&provenance).unwrap()),
            "provenance": provenance,
            "model": "qwen-test",
            "model_digest": "a".repeat(64),
            "model_digest_verified": true,
            "outcome": "skipped_no_items",
            "ledger_batch_id": null,
            "ledger_after_sha256": "3".repeat(64),
            "external_path": null,
            "external_sha256": null,
            "external_size": 0,
            "session_workbook_sha256": null,
            "session_workbook_size": 0,
            "metrics_sha256": sha256_hex(metrics),
            "metrics_size": metrics.len(),
        });
        std::fs::write(
            dir.join("open_items_receipt.json"),
            canonical_json_bytes(&receipt).unwrap(),
        )
        .unwrap();

        assert_eq!(
            verified_open_items_receipt(&dir, &session_id),
            Some(OpenItemsReceiptOutcome::SkippedNoItems)
        );
        std::fs::write(dir.join("open_items.xlsx"), b"human workbook").unwrap();
        assert_eq!(verified_open_items_receipt(&dir, &session_id), None);
        std::fs::remove_file(dir.join("open_items.xlsx")).unwrap();

        receipt["outcome"] = serde_json::json!("skipped_disabled");
        receipt["config"]["feature_flag"] = serde_json::json!("0");
        receipt["config_sha256"] = serde_json::json!(sha256_hex(
            &canonical_json_bytes(&receipt["config"]).unwrap()
        ));
        std::fs::write(
            dir.join("open_items_receipt.json"),
            canonical_json_bytes(&receipt).unwrap(),
        )
        .unwrap();
        assert_eq!(
            verified_open_items_receipt(&dir, &session_id),
            Some(OpenItemsReceiptOutcome::SkippedDisabled)
        );
        receipt["outcome"] = serde_json::json!("skipped_no_items");
        std::fs::write(
            dir.join("open_items_receipt.json"),
            canonical_json_bytes(&receipt).unwrap(),
        )
        .unwrap();
        assert_eq!(
            verified_open_items_receipt(&dir, &session_id),
            None,
            "feature-disabled provenance was accepted as a no-items result"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn open_items_rejects_symlink_fifo_and_hardlinked_artifacts_without_blocking() {
        let dir = scratch_dir("open-items-unsafe-artifact");
        let session_id = dir.file_name().unwrap().to_string_lossy().to_string();
        write_verified_open_items_fixture(&dir);
        let workbook = dir.join("open_items.xlsx");
        let outside = dir.join("outside.xlsx");
        std::fs::rename(&workbook, &outside).unwrap();
        std::os::unix::fs::symlink(&outside, &workbook).unwrap();
        assert_eq!(verified_open_items_receipt(&dir, &session_id), None);

        std::fs::remove_file(&workbook).unwrap();
        std::fs::hard_link(&outside, &workbook).unwrap();
        assert_eq!(verified_open_items_receipt(&dir, &session_id), None);

        std::fs::remove_file(&workbook).unwrap();
        use std::os::unix::ffi::OsStrExt as _;
        let path = std::ffi::CString::new(workbook.as_os_str().as_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(path.as_ptr(), 0o600) }, 0);
        assert_eq!(verified_open_items_receipt(&dir, &session_id), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_complete_or_absent_legacy_state_allows_a_verified_open_items_file() {
        let dir = scratch_dir("open-items-state-gate");
        let session_id = dir.file_name().unwrap().to_string_lossy().to_string();
        write_verified_open_items_fixture(&dir);
        let legacy = session_display_metadata(&dir);
        assert!(open_items_state_allows_artifact(&legacy));
        for status in [
            "queued", "blocked", "running", "deferred", "failed", "disabled", "unknown",
        ] {
            std::fs::write(
                dir.join("session.json"),
                serde_json::to_vec(&serde_json::json!({
                    "session_id": session_id,
                    "post_jobs": {"open_items": status},
                }))
                .unwrap(),
            )
            .unwrap();
            let metadata = session_display_metadata(&dir);
            assert_eq!(
                verified_open_items_receipt(&dir, &session_id),
                Some(OpenItemsReceiptOutcome::Complete)
            );
            assert!(!open_items_state_allows_artifact(&metadata));
        }
        std::fs::write(
            dir.join("session.json"),
            serde_json::to_vec(&serde_json::json!({
                "session_id": session_id,
                "post_jobs": {"open_items": "complete"},
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(open_items_state_allows_artifact(&session_display_metadata(
            &dir
        )));

        std::fs::write(
            dir.join("session.json"),
            serde_json::to_vec(&serde_json::json!({
                "session_id": session_id,
                "post_jobs": {"open_items": 7},
            }))
            .unwrap(),
        )
        .unwrap();
        assert!(!open_items_state_allows_artifact(
            &session_display_metadata(&dir)
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_preview_reads_the_head_of_a_transcript_not_all_of_it() {
        // F-21: the old code did a full read_to_string of every session's
        // transcript to build a ~90-char label. This transcript is far larger
        // than the head bound, so a preview that still resolves proves only the
        // head was needed.
        let dir = scratch_dir("preview");
        let path = dir.join("transcript.txt");
        let mut body = String::from("# Malbit transcript\n\n");
        body.push_str("[00:00:01] (Speaker 1): the first spoken line of the meeting\n");
        body.push_str(&"[00:00:02] (Speaker 2): filler line\n".repeat(200_000));
        assert!(body.len() > 50 * PREVIEW_HEAD_BYTES);
        std::fs::write(&path, &body).unwrap();

        assert_eq!(
            transcript_preview(&path),
            "the first spoken line of the meeting"
        );
        // A missing transcript is an empty preview, not an error.
        assert_eq!(transcript_preview(&dir.join("absent.txt")), "");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_partial_trailing_line_is_never_shown_as_content() {
        // The head cut can land mid-line and mid-UTF-8. Showing that fragment
        // would put a truncated word (or a replacement character) in the
        // browser as if it were what was said.
        let dir = scratch_dir("preview-partial");
        let path = dir.join("transcript.txt");
        // No complete `[`-prefixed line fits inside the head window: the first
        // one starts just past it, so the only candidate is a partial line.
        let mut body = "x".repeat(PREVIEW_HEAD_BYTES - 40);
        body.push('\n');
        body.push_str("[00:00:01] (Speaker 1): 안녕하세요 여러분 반갑습니다\n");
        std::fs::write(&path, &body).unwrap();
        let preview = transcript_preview(&path);
        assert!(
            !preview.contains('\u{fffd}'),
            "a mangled partial line leaked into the preview: {preview:?}"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn session_size_is_recursive_and_includes_clips() {
        // F-22: `clips/` is usually the bulk of a session and the old
        // top-level-only sum excluded it entirely.
        let dir = scratch_dir("size");
        let session = dir.join("2026-08-08_meeting");
        std::fs::create_dir_all(session.join("clips")).unwrap();
        std::fs::write(session.join("transcript.txt"), vec![b'a'; 100]).unwrap();
        std::fs::write(session.join("clips/utt_1.wav"), vec![0_u8; 4_000]).unwrap();
        std::fs::write(session.join("clips/utt_2.wav"), vec![0_u8; 6_000]).unwrap();

        let (bytes, truncated) = recursive_dir_size(&session);
        assert!(!truncated);
        assert_eq!(bytes, 10_100, "clips/ was excluded from the session size");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_size_cache_notices_a_clip_written_into_a_subdirectory() {
        // The session folder's own mtime does NOT change when a file is added
        // inside clips/, so a cache keyed on that alone would go permanently
        // stale for exactly the directory F-22 is about.
        let dir = scratch_dir("size-cache");
        let session = dir.join("live-session");
        std::fs::create_dir_all(session.join("clips")).unwrap();
        std::fs::write(session.join("clips/utt_1.wav"), vec![0_u8; 1_000]).unwrap();

        let name = "malbit-test-live-session";
        let (first, _) = cached_session_size(name, &session);
        assert_eq!(first, 1_000);
        let signature_before = session_size_signature(&session);

        // Written within the same wall-clock second as the first walk, on
        // purpose: a second-resolution signature would not notice this, and a
        // live meeting writes clips far faster than once a second.
        std::fs::write(session.join("clips/utt_2.wav"), vec![0_u8; 2_000]).unwrap();
        assert_ne!(
            session_size_signature(&session),
            signature_before,
            "adding a clip did not change the cache signature"
        );
        assert_eq!(cached_session_size(name, &session).0, 3_000);
        // A repeat call with nothing changed is served from cache and agrees.
        assert_eq!(cached_session_size(name, &session).0, 3_000);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_size_walk_does_not_follow_symlinks_out_of_the_session() {
        // Otherwise a symlink could bill an unrelated tree to a session, or a
        // link back into it could loop forever.
        #[cfg(unix)]
        {
            let dir = scratch_dir("size-symlink");
            let session = dir.join("session");
            let elsewhere = dir.join("elsewhere");
            std::fs::create_dir_all(&session).unwrap();
            std::fs::create_dir_all(&elsewhere).unwrap();
            std::fs::write(elsewhere.join("huge.bin"), vec![0_u8; 500_000]).unwrap();
            std::fs::write(session.join("transcript.txt"), vec![b'a'; 10]).unwrap();
            std::os::unix::fs::symlink(&elsewhere, session.join("clips")).unwrap();
            // Self-referential link: the loop case.
            std::os::unix::fs::symlink(&session, session.join("self")).unwrap();

            let (bytes, _) = recursive_dir_size(&session);
            assert!(
                bytes < 1_000,
                "the walk followed a symlink and counted {bytes} bytes"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn storage_pressure_tracks_real_meeting_footprint() {
        const GIB: u64 = 1024 * 1024 * 1024;
        // Measured 2026-11-08: a real meeting costs ~0.34 GB/hour on disk, so
        // the 8-hour maximum dual-capture session is ~5.4 GB. Below 6 GiB is
        // "low"; below 2 GiB is "critical". Model staging has its own capacity check.
        assert_eq!(storage_pressure(Some((1000 * GIB, 500 * GIB))), "ok");
        assert_eq!(storage_pressure(Some((128 * GIB, 20 * GIB))), "ok");
        // 15 GiB is ~40 hours of meetings: not a warning condition.
        assert_eq!(storage_pressure(Some((128 * GIB, 15 * GIB))), "ok");
        assert_eq!(storage_pressure(Some((128 * GIB, 6 * GIB))), "ok");
        assert_eq!(storage_pressure(Some((128 * GIB, 5 * GIB))), "low");
        assert_eq!(storage_pressure(Some((128 * GIB, GIB))), "critical");
        // Percentage of a large volume is irrelevant to a meeting's needs:
        // 100 GiB free on an 8 TB disk is ~300 hours of recording.
        assert_eq!(storage_pressure(Some((8000 * GIB, 400 * GIB))), "ok");
        assert_eq!(storage_pressure(Some((8000 * GIB, 100 * GIB))), "ok");
        // Unknown must be distinguishable from full.
        assert_eq!(storage_pressure(None), "unknown");
        assert_eq!(storage_pressure(Some((0, 0))), "unknown");
    }

    #[test]
    fn the_session_index_is_newest_first_and_stably_ordered() {
        // UUID-like folder names and directory mtimes are not meeting dates.
        // Paging must follow immutable session.json created_at, with the name
        // only breaking exact ties.
        let dir = scratch_dir("index");
        for (name, created_at) in [
            ("a-old", "2026-01-01T00:00:00Z"),
            ("z-new", "2026-08-11T12:00:00Z"),
            ("c-tie", "2026-08-10T12:00:00Z"),
            ("b-tie", "2026-08-10T12:00:00+00:00"),
        ] {
            let session = dir.join(name);
            std::fs::create_dir_all(&session).unwrap();
            std::fs::write(
                session.join("session.json"),
                serde_json::json!({"created_at": created_at}).to_string(),
            )
            .unwrap();
        }
        std::fs::write(dir.join("stray-file.txt"), "not a session").unwrap();

        let index = session_directory_index(&dir).unwrap();
        assert_eq!(
            index.len(),
            4,
            "a non-directory entry was listed as a session"
        );
        assert_eq!(
            index
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>(),
            vec!["z-new", "b-tie", "c-tie", "a-old"]
        );
        let repeat = session_directory_index(&dir).unwrap();
        assert_eq!(index, repeat);
        for pair in index.windows(2) {
            assert!(
                pair[0].sort_nanos > pair[1].sort_nanos
                    || (pair[0].sort_nanos == pair[1].sort_nanos && pair[0].name < pair[1].name),
                "ordering is not newest-first-then-name: {pair:?}"
            );
        }
        assert_eq!(
            index[0].metadata.created_at.as_deref(),
            Some("2026-08-11T12:00:00Z")
        );

        #[cfg(unix)]
        {
            let elsewhere = scratch_dir("index-symlink-target");
            std::os::unix::fs::symlink(&elsewhere, dir.join("linked-session")).unwrap();
            assert_eq!(session_directory_entries(&dir).unwrap().len(), 4);
            std::fs::remove_dir_all(&elsewhere).unwrap();
        }
        // A missing recordings dir is an empty list, not an error.
        assert!(session_directory_index(&dir.join("nope"))
            .unwrap()
            .is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn silent_e2e_native_session_fixture_receipt() {
        // This is the native/Tauri half of scripts/silent_e2e.py.  It drives
        // the exact helper used by the list_sessions command, but against a
        // copied repository fixture so neither a WebView nor a user's archive
        // is needed.  The marker is parsed into the harness's final receipt.
        let root = scratch_dir("silent-e2e-native-session");
        let session_id = "silent-e2e-session-v1";
        let session = root.join(session_id);
        std::fs::create_dir_all(&session).unwrap();
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("sidecar/tests/fixtures/silent_e2e_session");
        for name in ["session.json", "transcript.txt", "utterances.jsonl"] {
            std::fs::copy(fixture.join(name), session.join(name)).unwrap();
        }

        let rows = list_sessions_at(&root, Some(10), Some(0)).unwrap();
        assert_eq!(rows.len(), 1);
        let row = &rows[0];
        assert_eq!(row.name, session_id);
        assert_eq!(row.created_at.as_deref(), Some("2026-09-28T12:00:00Z"));
        assert_eq!(row.mode.as_deref(), Some("meeting"));
        assert_eq!(row.language.as_deref(), Some("auto"));
        assert!(row.has_transcript);
        assert!(!row.has_audio);
        assert!(row.preview.is_empty());
        println!(
            "MALBIT_SILENT_E2E_NATIVE_RECEIPT={}",
            serde_json::json!({
                "schema": "malbit.silent-e2e-native.v1",
                "session_count": rows.len(),
                "session_id": row.name,
                "created_at": row.created_at,
                "mode": row.mode,
                "language": row.language,
                "has_transcript": row.has_transcript,
                "has_audio": row.has_audio,
                "preview": row.preview,
            })
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    // -- F-17: review resume ------------------------------------------------

    #[test]
    fn saving_twice_projects_to_one_current_claim_not_two_contradictions() {
        // The audit's exact scenario: review a line, save, reopen the session,
        // fix it differently, save again. Before F-17 both rows sat in the file
        // with nothing indicating which one the human meant.
        let log = concat!(
            r#"{"utt_id":"u1","error_side":"mt","corrected_mt":"첫 번째 수정","revision":0,"row_id":"r1"}"#,
            "\n",
            r#"{"utt_id":"u2","error_side":"asr","corrected_asr":"other line","revision":0,"row_id":"r2"}"#,
            "\n",
            r#"{"utt_id":"u1","error_side":"mt","corrected_mt":"두 번째 수정","revision":1,"row_id":"r3","supersedes":"r1"}"#,
            "\n",
        );
        let projected = project_corrections(log);
        assert_eq!(projected.latest.len(), 2, "an utterance projected twice");
        let (_, u1) = projected.latest.iter().find(|(id, _)| id == "u1").unwrap();
        assert_eq!(u1["corrected_mt"], "두 번째 수정");
        assert_eq!(u1["supersedes"], "r1");
        // The history is still visible: the UI can say "revised once".
        assert_eq!(projected.revisions.get("u1"), Some(&2));
        assert_eq!(projected.revisions.get("u2"), Some(&1));
        assert_eq!(projected.highest_revision.get("u1"), Some(&1));
        assert_eq!(projected.malformed, 0);
    }

    #[test]
    fn rows_written_by_the_sidecar_project_correctly_alongside_ours() {
        // sidecar/corrections.py is a second, concurrent writer of this same
        // file and its rows carry no row_id/revision at all. They must project
        // as revision 0 with file order as the tiebreak -- i.e. exactly what a
        // naive "last line wins" reader would conclude.
        let log = concat!(
            r#"{"utt_id":"u1","error_side":"asr","corrected_asr":"from the sidecar","note":"","ts":"2026-08-08T10:00:00"}"#,
            "\n",
            r#"{"utt_id":"u1","error_side":"asr","corrected_asr":"later sidecar row","note":"","ts":"2026-08-08T10:05:00"}"#,
            "\n",
        );
        let projected = project_corrections(log);
        assert_eq!(projected.latest.len(), 1);
        assert_eq!(projected.latest[0].1["corrected_asr"], "later sidecar row");
        assert_eq!(projected.highest_revision.get("u1"), Some(&0));
        // ...and our next append would therefore be revision 1, superseding it.
        assert_eq!(projected.revisions.get("u1"), Some(&2));
    }

    #[test]
    fn a_high_revision_row_wins_even_when_an_older_row_is_appended_after_it() {
        // Two clients (this app and the sidecar's wrap-up) can interleave
        // writes. Revision, not raw line order, is the authority when they
        // disagree; line order only breaks ties.
        let log = concat!(
            r#"{"utt_id":"u1","corrected_mt":"revision two","revision":2,"row_id":"r9"}"#,
            "\n",
            r#"{"utt_id":"u1","corrected_mt":"stale unversioned row"}"#,
            "\n",
        );
        let projected = project_corrections(log);
        assert_eq!(projected.latest[0].1["corrected_mt"], "revision two");
        assert_eq!(projected.highest_revision.get("u1"), Some(&2));
    }

    #[test]
    fn malformed_lines_are_counted_rather_than_silently_dropped() {
        let log = concat!(
            "{not json\n",
            "\n",
            r#"["an array, not an object"]"#,
            "\n",
            r#"{"error_side":"mt","corrected_mt":"no utt_id"}"#,
            "\n",
            r#"{"utt_id":"   ","corrected_mt":"blank utt_id"}"#,
            "\n",
            r#"{"utt_id":"good","corrected_mt":"fine"}"#,
            "\n",
        );
        let projected = project_corrections(log);
        assert_eq!(projected.latest.len(), 1);
        assert_eq!(projected.malformed, 4);
        // An empty log is empty, not malformed.
        assert_eq!(project_corrections(""), ProjectedCorrections::default());
    }

    #[test]
    fn an_oversized_corrections_file_is_refused_rather_than_read_whole() {
        let dir = scratch_dir("corrections-bound");
        let path = dir.join("corrections.jsonl");
        std::fs::write(&path, vec![b'x'; (CORRECTIONS_MAX_BYTES + 1) as usize]).unwrap();
        let error = read_corrections_raw(&path).unwrap_err();
        assert!(error.contains("session artifact oversized"), "{error}");
        // A missing file reads as empty, so a first-ever correction still works.
        assert_eq!(read_corrections_raw(&dir.join("absent.jsonl")).unwrap(), "");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn session_text_reads_are_bounded_by_bytes_rows_and_utf8() {
        let root = scratch_dir("session-text-bounds");
        let name = "2026-09-20_12-00-00";
        let session = root.join(name);
        std::fs::create_dir_all(&session).unwrap();

        std::fs::write(session.join("summary.txt"), b"bounded summary\n").unwrap();
        assert_eq!(
            read_session_text_at(&root, name, "summary.txt").unwrap(),
            "bounded summary\n"
        );

        std::fs::write(
            session.join("summary.txt"),
            vec![b'x'; SESSION_SUMMARY_MAX_BYTES as usize + 1],
        )
        .unwrap();
        let oversized = read_session_text_at(&root, name, "summary.txt").unwrap_err();
        assert!(
            oversized.contains("session artifact oversized"),
            "{oversized}"
        );

        std::fs::write(
            session.join("transcript.txt"),
            "x\n".repeat(SESSION_TEXT_MAX_ROWS + 1),
        )
        .unwrap();
        let too_many_rows = read_session_text_at(&root, name, "transcript.txt").unwrap_err();
        assert!(too_many_rows.contains("100001 rows"), "{too_many_rows}");
        assert!(
            too_many_rows.contains("100000-row limit"),
            "{too_many_rows}"
        );

        std::fs::write(session.join("diarization.txt"), [0xff, 0xfe]).unwrap();
        let corrupt = read_session_text_at(&root, name, "diarization.txt").unwrap_err();
        assert!(corrupt.contains("session artifact corrupt"), "{corrupt}");
        assert!(corrupt.contains("invalid UTF-8"), "{corrupt}");

        let unavailable = read_session_text_at(&root, name, "summary.json").unwrap_err();
        assert!(
            unavailable.contains("session artifact unavailable"),
            "{unavailable}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn citation_audio_reads_canonical_pcm_with_clamped_half_second_margins() {
        let root = scratch_dir("session-citation-audio");
        let name = "2026-12-08_12-00-01";
        let session = root.join(name);
        std::fs::create_dir_all(session.join("clips")).unwrap();
        let state = serde_json::json!({
            "session_id": name,
            "lifecycle_state": "complete",
            "capture_authority_backend": "sqlite_hwm_v1",
            "channel_sample_counts": {"system": 48_000, "mic": 48_000},
        });
        std::fs::write(session.join("session.json"), state.to_string()).unwrap();
        let samples: Vec<i16> = (0..48_000).map(|sample| sample as i16).collect();
        let pcm: Vec<u8> = samples
            .iter()
            .flat_map(|sample| sample.to_le_bytes())
            .collect();
        std::fs::write(session.join("system.pcm"), pcm).unwrap();
        std::fs::write(session.join("mic.pcm"), vec![0; 48_000 * 2]).unwrap();
        std::fs::write(
            session.join("clips/utt_2.wav"),
            minimal_session_wav(&[-1, -2]),
        )
        .unwrap();
        for (start, end, expected_start, expected_end) in [
            (1.0, 2.0, 8_000, 40_000),
            (0.125, 0.25, 0, 12_000),
            (2.75, 3.0, 36_000, 48_000),
        ] {
            let row = serde_json::json!({
                "id": "utt_2", "session_id": name, "channel": "system",
                "audio_start": start, "audio_end": end,
            });
            std::fs::write(session.join("utterances.jsonl"), format!("{row}\n")).unwrap();
            let citation = CitationAudioRange {
                channel: "system".into(),
                start_seconds: start,
                end_seconds: end,
            };
            assert_eq!(
                read_session_audio_at(&root, name, "citation-audio/utt_2.wav", Some(&citation))
                    .unwrap(),
                minimal_session_wav(&samples[expected_start..expected_end]),
            );
            assert_eq!(
                read_session_audio_at(&root, name, "clips/utt_2.wav", None).unwrap(),
                minimal_session_wav(&[-1, -2]),
            );
        }
        let path = "citation-audio/utt_2.wav";
        let citation: CitationAudioRange = serde_json::from_value(serde_json::json!({
            "channel": "system", "startSeconds": 1.0, "endSeconds": 2.0,
        }))
        .unwrap();
        assert_eq!(
            read_session_audio_at(&root, name, path, None).unwrap_err(),
            "missing citation audio range"
        );
        for (channel, start, end) in [
            ("mic", 1.0, 2.0),
            ("system", 1.5, 2.0),
            ("system", 1.0, 2.5),
        ] {
            let row = serde_json::json!({
                "id": "utt_2", "session_id": name, "channel": channel,
                "audio_start": start, "audio_end": end,
            });
            std::fs::write(session.join("utterances.jsonl"), format!("{row}\n")).unwrap();
            assert_eq!(
                read_session_audio_at(&root, name, path, Some(&citation)).unwrap_err(),
                "cited range does not match the saved utterance"
            );
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn citation_audio_refuses_unproved_identity_channel_and_sample_bounds() {
        let root = scratch_dir("session-citation-refusal");
        let name = "2026-12-08_12-00-02";
        let session = root.join(name);
        std::fs::create_dir_all(session.join("clips")).unwrap();
        let mut state = serde_json::json!({
            "session_id": name,
            "lifecycle_state": "complete",
            "capture_authority_backend": "sqlite_hwm_v1",
            "channel_sample_counts": {"system": 6, "mic": 0},
        });
        let state_path = session.join("session.json");
        std::fs::write(&state_path, state.to_string()).unwrap();
        let row = serde_json::json!({
            "id": "utt_2", "session_id": name, "channel": "system",
            "audio_start": 2.0 / 16000.0, "audio_end": 5.0 / 16000.0,
        });
        let manifest = session.join("utterances.jsonl");
        std::fs::write(&manifest, format!("{row}\n")).unwrap();
        std::fs::write(session.join("clips/utt_2.wav"), minimal_session_wav(&[-1])).unwrap();
        let citation = CitationAudioRange {
            channel: "system".into(),
            start_seconds: 2.0 / 16_000.0,
            end_seconds: 5.0 / 16_000.0,
        };
        let read_citation = |path| read_session_audio_at(&root, name, path, Some(&citation));
        // A legacy clip cannot stand in for missing canonical channel audio.
        assert!(read_citation("citation-audio/utt_2.wav").is_err());
        let pcm: Vec<u8> = [100_i16, 200, 300, 400, 500, 600]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        std::fs::write(session.join("system.pcm"), &pcm).unwrap();
        assert_eq!(
            read_citation("citation-audio/utt_2.wav").unwrap(),
            minimal_session_wav(&[100, 200, 300, 400, 500, 600]),
        );
        std::fs::write(&manifest, format!("{row}\n{row}\n")).unwrap();
        assert!(read_citation("citation-audio/utt_2.wav").is_err());
        for (field, value) in [
            ("session_id", serde_json::json!("other-session")),
            ("channel", serde_json::json!("mic")),
            ("audio_start", serde_json::json!(-0.1)),
            ("audio_end", serde_json::json!(1.0)),
        ] {
            let mut invalid = row.clone();
            invalid[field] = value;
            std::fs::write(&manifest, format!("{invalid}\n")).unwrap();
            assert!(read_citation("citation-audio/utt_2.wav").is_err());
        }
        state["channel_sample_counts"]["system"] = serde_json::json!(32 * 16_000);
        std::fs::write(&state_path, state.to_string()).unwrap();
        let mut too_long = row.clone();
        too_long["audio_start"] = serde_json::json!(0.0);
        too_long["audio_end"] = serde_json::json!(31.0);
        std::fs::write(&manifest, format!("{too_long}\n")).unwrap();
        assert!(read_session_audio_at(
            &root,
            name,
            "citation-audio/utt_2.wav",
            Some(&CitationAudioRange {
                channel: "system".into(),
                start_seconds: 0.0,
                end_seconds: 31.0,
            })
        )
        .unwrap_err()
        .contains("too long"));
        for path in [
            "citation-audio/../utt_2.wav",
            "citation-audio/a/b.wav",
            "citation-audio/bad.id.wav",
        ] {
            assert!(read_citation(path).is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn missing_session_clip_reads_only_the_saved_utterance_range() {
        let root = scratch_dir("session-audio-range");
        let name = "2026-09-20_12-00-01";
        let session = root.join(name);
        std::fs::create_dir_all(&session).unwrap();
        let state = serde_json::json!({
            "session_id": name,
            "lifecycle_state": "complete",
            "capture_authority_backend": "sqlite_hwm_v1",
            "channel_sample_counts": {"system": 6, "mic": 0},
        });
        std::fs::write(session.join("session.json"), state.to_string()).unwrap();
        let row = serde_json::json!({
            "id": "utt_2", "session_id": name, "channel": "system",
            "audio_start": 2.0 / 16000.0, "audio_end": 5.0 / 16000.0,
        });
        std::fs::write(session.join("utterances.jsonl"), format!("{row}\n")).unwrap();
        let pcm: Vec<u8> = [100_i16, 200, 300, 400, 500, 600]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        std::fs::write(session.join("system.pcm"), &pcm).unwrap();
        assert_eq!(
            read_session_audio_at(&root, name, "clips/utt_2.wav", None).unwrap(),
            minimal_session_wav(&[300, 400, 500]),
        );
        assert!(read_session_audio_at(&root, name, "clips/other.wav", None).is_err());
        assert!(!session.join("clips").exists());
        std::fs::remove_file(session.join("system.pcm")).unwrap();
        let mut channel_wav = minimal_session_wav(&[100, 200, 300, 400, 500, 600]);
        std::fs::write(session.join("system.wav"), &channel_wav).unwrap();
        assert_eq!(
            read_session_audio_at(&root, name, "clips/utt_2.wav", None).unwrap(),
            minimal_session_wav(&[300, 400, 500]),
        );
        channel_wav[24] = 0;
        std::fs::write(session.join("system.wav"), channel_wav).unwrap();
        assert!(read_session_audio_at(&root, name, "clips/utt_2.wav", None).is_err());
        std::fs::write(
            session.join("system.wav"),
            minimal_session_wav(&[100, 200, 300, 400, 500, 600]),
        )
        .unwrap();
        std::fs::write(session.join("utterances.jsonl"), format!("{row}\n{row}\n")).unwrap();
        assert!(read_session_audio_at(&root, name, "clips/utt_2.wav", None).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(any(unix, windows))]
    #[test]
    fn recovery_review_content_is_explicit_and_never_mixed_with_words() {
        let decode = |text: &str, review: Option<serde_json::Value>| {
            let mut value = serde_json::json!({
                "rangeKey": "system-1-3", "audioSha256": "0".repeat(64), "text": text,
            });
            if let Some(review) = review {
                value["review"] = review;
            }
            serde_json::from_value::<RecoveryTranscript>(value)
        };
        let legacy = decode(" heard words ", None).unwrap();
        assert!(recovery_transcript_content_valid(&legacy));
        assert!(serde_json::to_value(legacy).unwrap().get("review").is_none());
        assert!(!recovery_transcript_content_valid(&decode(" ", None).unwrap()));
        for verdict in ["no_speech", "unintelligible"] {
            let row = decode("", Some(verdict.into())).unwrap();
            assert!(recovery_transcript_content_valid(&row));
            assert_eq!(serde_json::to_value(row).unwrap()["review"], verdict);
            for text in [" ", "invented words"] {
                assert!(!recovery_transcript_content_valid(&decode(text, Some(verdict.into())).unwrap()));
            }
        }
        for verdict in ["", "unknown", " no_speech", "NO_SPEECH"] {
            assert!(!recovery_transcript_content_valid(&decode("", Some(verdict.into())).unwrap()));
        }
        for value in [serde_json::Value::Null, true.into(), 1.into()] {
            assert!(decode("heard words", Some(value)).is_err());
        }
    }

    #[test]
    fn recovery_ranges_expose_only_verified_session_bounds() {
        let root = scratch_dir("review-recovery");
        let name = "123e4567-e89b-12d3-a456-426614174000";
        let session = root.join(name);
        std::fs::create_dir_all(&session).unwrap();
        let state = serde_json::json!({
            "session_id": name, "lifecycle_state": "complete_degraded",
            "capture_authority_backend": "sqlite_hwm_v1",
            "record_incomplete_counts": {"review_required": 1},
            "channel_sample_counts": {"system": 4}
        });
        std::fs::write(session.join("session.json"), state.to_string()).unwrap();
        let pcm = [10u8, 0, 20, 0, 30, 0, 40, 0];
        std::fs::write(session.join("system.pcm"), pcm).unwrap();
        let event = serde_json::json!({
            "event":"pending_final_terminal","session_id":name,"channel":"system",
            "disposition":"untranscribed_audio","audio_start_sample":1,"audio_end_sample":3,
            "audio_sha256":format!("{:x}",Sha256::digest(&pcm[2..6])), "detail":"private"
        });
        let journal = session.join("events.jsonl");
        std::fs::write(&journal, format!("{{}}\n{event}\n")).unwrap();
        assert!(read_session_text_at(&root, name, "events.jsonl").is_err());
        let text = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
        let row: serde_json::Value = serde_json::from_str(&text).unwrap();
        let mut expected = serde_json::json!({"channel":"system","start":1,"end":3});
        if cfg!(any(unix, windows)) {
            expected["audioSha256"] = event["audio_sha256"].clone();
        }
        if cfg!(windows) {
            expected["sidecarSave"] = true.into();
        }
        assert_eq!(row, expected);
        #[cfg(any(unix, windows))]
        {
            let annotations = session.join(RECOVERY_TRANSCRIPTS_FILE);
            for verdict in ["no_speech", "unintelligible"] {
                let review = serde_json::json!({
                    "system-1-3": {"rangeKey":"system-1-3", "audioSha256":event["audio_sha256"],
                        "text":"", "review":verdict}
                });
                std::fs::write(&annotations, review.to_string()).unwrap();
                let raw = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
                let reopened: serde_json::Value = serde_json::from_str(&raw).unwrap();
                assert_eq!(reopened["review"], verdict);
                assert!(reopened.get("transcript").is_none());
            }
            std::fs::remove_file(annotations).unwrap();
        }
        #[cfg(windows)]
        {
            let annotations = session.join(RECOVERY_TRANSCRIPTS_FILE);
            let text = "공급 압력을 확인합니다.";
            let annotation = serde_json::json!({
                "system-1-3": {"rangeKey":"system-1-3","audioSha256":event["audio_sha256"],"text":text}
            });
            let view = || {
                let raw = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
                serde_json::from_str::<serde_json::Value>(&raw).unwrap()
            };
            std::fs::write(&annotations, annotation.to_string()).unwrap();
            assert_eq!(view()["transcript"], text);
            assert!(read_session_text_at(&root, name, RECOVERY_TRANSCRIPTS_FILE).is_err());

            let alias = root.join("other-annotations.json");
            std::fs::hard_link(&annotations, &alias).unwrap();
            assert_eq!(view(), expected);
            std::fs::remove_file(alias).unwrap();
            assert_eq!(view()["transcript"], text);

            std::fs::write(&annotations, "malformed").unwrap();
            assert_eq!(view(), expected);
            std::fs::write(&annotations, vec![b' '; RECOVERY_TRANSCRIPTS_MAX_BYTES as usize + 1]).unwrap();
            assert_eq!(view(), expected);
            std::fs::write(&annotations, annotation.to_string()).unwrap();
        }
        let read = || read_session_audio_at(&root, name, "recovery-audio/system-1-3.wav", None);
        assert_eq!(read().unwrap(), minimal_session_wav(&[20, 30]));
        let read_context =
            || read_session_audio_at(&root, name, "recovery-context/system-1-3.wav", None);
        assert_eq!(
            read_context().unwrap(),
            minimal_session_wav(&[10, 20, 30, 40]),
        );
        for path in [
            "recovery-audio/system-0-3.wav",
            "recovery-context/system-0-3.wav",
            "recovery-context/mic-1-3.wav",
        ] {
            assert!(read_session_audio_at(&root, name, path, None).is_err());
        }
        #[cfg(unix)]
        {
            let save = |key: &str, digest: &str, text: &str| {
                save_recovery_transcript_at(&root, name, RecoveryTranscript {
                    range_key: key.into(),
                    audio_sha256: digest.into(),
                    text: text.into(),
                    review: None,
                })
            };
            let digest = event["audio_sha256"].as_str().unwrap();
            assert!(save("system-1-3", &"0".repeat(64), "Wrong digest").is_err());
            assert!(save("system-0-3", digest, "Wrong range").is_err());
            assert!(save("system-1-3", digest, " ").is_err());
            assert!(save("system-1-3", digest, &"가".repeat(1366)).is_err());
            assert!(!session.join(RECOVERY_TRANSCRIPTS_FILE).exists());
            let transcript_path = session.join("transcript.txt");
            std::fs::write(&transcript_path, "Original transcript").unwrap();
            let saved = save("system-1-3", digest, "  공급 압력을 확인합니다.  ").unwrap();
            assert_eq!(saved.text, "공급 압력을 확인합니다.");
            let saved = save("system-1-3", digest, "공급 압력을 재확인합니다.").unwrap();
            let raw = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
            let shown: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(shown["transcript"], saved.text);
            assert_eq!(shown["audioSha256"], digest);
            assert!(shown.get("review").is_none());
            let save_review = |review: &str, text: &str| {
                save_recovery_transcript_at(&root, name, RecoveryTranscript {
                    range_key: "system-1-3".into(), audio_sha256: digest.into(),
                    text: text.into(), review: Some(review.into()),
                })
            };
            let view = || {
                serde_json::from_str::<serde_json::Value>(
                    &read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap(),
                ).unwrap()
            };
            for verdict in ["no_speech", "unintelligible"] {
                let saved = save_review(verdict, "").unwrap();
                assert_eq!(saved.review.as_deref(), Some(verdict));
                assert!(saved.text.is_empty());
                let reopened = view();
                assert_eq!(reopened["review"], verdict);
                assert!(reopened.get("transcript").is_none());
            }
            let annotation_path = session.join(RECOVERY_TRANSCRIPTS_FILE);
            let valid_review = std::fs::read(&annotation_path).unwrap();
            // A text-only build must fail closed instead of dropping decisions on rewrite.
            assert!(serde_json::from_slice::<RecoveryTranscripts>(&valid_review).is_err());
            let mut file: serde_json::Value = serde_json::from_slice(&valid_review).unwrap();
            assert_eq!(file["version"], 2);
            assert_eq!(file["reviews"]["system-1-3"]["review"], "unintelligible");
            file["version"] = 3.into();
            std::fs::write(&annotation_path, file.to_string()).unwrap();
            assert!(save("system-1-3", digest, "Overwrite").is_err());
            assert_eq!(std::fs::read_to_string(&annotation_path).unwrap(), file.to_string());
            std::fs::write(&annotation_path, &valid_review).unwrap();
            for (review, text) in [("other", ""), ("no_speech", " "), ("unintelligible", "words")] {
                assert!(save_review(review, text).is_err());
                assert_eq!(std::fs::read(&annotation_path).unwrap(), valid_review);
            }
            let saved = save("system-1-3", digest, "  Heard after all.  ").unwrap();
            assert!(saved.review.is_none());
            assert!(serde_json::to_value(&saved).unwrap().get("review").is_none());
            let reopened = view();
            assert_eq!(reopened["transcript"], "Heard after all.");
            assert!(reopened.get("review").is_none());
            save_review("no_speech", "").unwrap();
            let valid_review = std::fs::read(&annotation_path).unwrap();
            for (review, text, hash) in [("other", "", digest), ("no_speech", "words", digest),
                ("unintelligible", "", "bad-digest")] {
                let invalid = serde_json::json!({
                    "system-1-3": {"rangeKey":"system-1-3", "audioSha256":hash,
                        "text":text, "review":review}
                });
                std::fs::write(&annotation_path, invalid.to_string()).unwrap();
                let reopened = view();
                assert!(reopened.get("review").is_none());
                assert!(reopened.get("transcript").is_none());
            }
            std::fs::write(&annotation_path, valid_review).unwrap();
            assert_eq!(std::fs::read_to_string(transcript_path).unwrap(), "Original transcript");
            assert_eq!(std::fs::read_to_string(session.join("session.json")).unwrap(), state.to_string());
            assert_eq!(std::fs::read_to_string(&journal).unwrap(), format!("{{}}\n{event}\n"));
            assert!(!session.join("corrections.jsonl").exists());
            assert!(read_session_text_at(&root, name, RECOVERY_TRANSCRIPTS_FILE).is_err());
            let annotations = session.join(RECOVERY_TRANSCRIPTS_FILE);
            let valid = std::fs::read(&annotations).unwrap();
            std::fs::write(&annotations, "malformed").unwrap();
            assert!(save("system-1-3", digest, "Another edit").is_err());
            assert_eq!(std::fs::read_to_string(&annotations).unwrap(), "malformed");
            std::fs::write(annotations, valid).unwrap();
        }
        std::fs::write(session.join("system.pcm"), [0u8; 8]).unwrap();
        assert_eq!(read().unwrap_err(), "recovery audio changed");
        assert_eq!(read_context().unwrap_err(), "recovery audio changed");
        #[cfg(windows)]
        {
            let raw = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
            let shown: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(shown, expected);
        }
        #[cfg(unix)]
        {
            let raw = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
            let shown: serde_json::Value = serde_json::from_str(&raw).unwrap();
            assert!(shown.get("transcript").is_none());
            assert!(shown.get("review").is_none());
            assert!(save_recovery_transcript_at(&root, name, RecoveryTranscript {
                range_key: "system-1-3".into(),
                audio_sha256: event["audio_sha256"].as_str().unwrap().into(),
                text: "Replaced audio".into(),
                review: None,
            }).is_err());
        }
        let mut duplicate = state.clone();
        duplicate["record_incomplete_counts"]["review_required"] = 2.into();
        std::fs::write(session.join("session.json"), duplicate.to_string()).unwrap();
        std::fs::write(&journal, format!("{event}\n{event}\n")).unwrap();
        let lines = read_session_text_at(&root, name, "recovery_ranges.jsonl").unwrap();
        assert_eq!(lines.lines().count(), 2);
        assert!(!lines.contains("audioSha256"));
        std::fs::write(session.join("session.json"), state.to_string()).unwrap();
        std::fs::write(&journal, event.to_string()).unwrap();
        let oversized = [pcm.as_slice(), &[50, 0]].concat();
        std::fs::write(session.join("system.pcm"), oversized).unwrap();
        assert!(read_context().is_err());
        std::fs::write(&journal, event.to_string().replace(name, "other")).unwrap();
        assert!(read_session_text_at(&root, name, "recovery_ranges.jsonl").is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn saved_uncertain_speech_reads_only_its_journal_span() {
        let root = scratch_dir("session-review-audio");
        let name = "2026-09-20_12-00-02";
        let session = root.join(name);
        std::fs::create_dir_all(&session).unwrap();
        let mut state = serde_json::json!({
            "session_id": name,
            "lifecycle_state": "complete_degraded",
            "capture_authority_backend": "sqlite_hwm_v1",
            "channel_sample_counts": {"system": 6, "mic": 0},
        });
        let state_path = session.join("session.json");
        std::fs::write(&state_path, state.to_string()).unwrap();
        let mut row = serde_json::json!({
            "channel": "system", "drop_reason": "speech_language_uncertain",
            "audio_start_s": 2.0 / 16000.0, "audio_end_s": 5.0 / 16000.0,
        });
        let journal = session.join("asr_drops.jsonl");
        std::fs::write(&journal, format!("{{}}\n{row}\n")).unwrap();
        let pcm: Vec<u8> = [100_i16, 200, 300, 400, 500, 600]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        std::fs::write(session.join("system.pcm"), &pcm).unwrap();
        assert_eq!(
            read_session_audio_at(&root, name, "review-audio/1.wav", None).unwrap(),
            minimal_session_wav(&[300, 400, 500]),
        );
        assert!(read_session_audio_at(&root, name, "review-audio/0.wav", None).is_err());
        assert!(read_session_audio_at(&root, name, "review-audio/2.wav", None).is_err());
        assert!(read_session_audio_at(&root, name, "review-audio/1/extra.wav", None).is_err());

        state["lifecycle_state"] = "recording".into();
        std::fs::write(&state_path, state.to_string()).unwrap();
        assert!(read_session_audio_at(&root, name, "review-audio/1.wav", None).is_err());
        state["lifecycle_state"] = "complete_degraded".into();
        std::fs::write(&state_path, state.to_string()).unwrap();

        for reason in ["speech_measurement_uncertain", "prompt_echo", "hallucination"] {
            row["drop_reason"] = reason.into();
            std::fs::write(&journal, format!("{{}}\n{row}\n")).unwrap();
            assert_eq!(
                read_session_audio_at(&root, name, "review-audio/1.wav", None).unwrap(),
                minimal_session_wav(&[300, 400, 500]),
            );
        }

        row["drop_reason"] = "third_language_probability".into();
        std::fs::write(&journal, format!("{{}}\n{row}\n")).unwrap();
        assert!(read_session_audio_at(&root, name, "review-audio/1.wav", None).is_err());
        row["third_language_gate"] = serde_json::json!({
            "quarantined": true, "outcome": "third_language_quarantined"
        });
        std::fs::write(&journal, format!("{{}}\n{row}\n")).unwrap();
        assert_eq!(
            read_session_audio_at(&root, name, "review-audio/1.wav", None).unwrap(),
            minimal_session_wav(&[300, 400, 500]),
        );
        row["channel"] = "mic".into();
        std::fs::write(&journal, format!("{{}}\n{row}\n")).unwrap();
        assert!(read_session_audio_at(&root, name, "review-audio/1.wav", None).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_audio_reads_are_regular_contained_and_bounded() {
        let root = scratch_dir("session-audio-bounds");
        let name = "2026-09-20_12-00-01";
        let clips = root.join(name).join("clips");
        std::fs::create_dir_all(&clips).unwrap();

        let wav = minimal_session_wav(&[0, 1, -1, i16::MAX]);
        std::fs::write(clips.join("u1.wav"), &wav).unwrap();
        assert_eq!(
            read_session_audio_at(&root, name, "clips/u1.wav", None).unwrap(),
            wav
        );

        std::fs::write(
            clips.join("huge.wav"),
            vec![0_u8; SESSION_AUDIO_CLIP_MAX_BYTES as usize + 1],
        )
        .unwrap();
        let oversized = read_session_audio_at(&root, name, "clips/huge.wav", None).unwrap_err();
        assert!(
            oversized.contains("session artifact oversized"),
            "{oversized}"
        );
        assert!(read_session_audio_at(&root, name, "../outside.wav", None).is_err());
        assert!(read_session_audio_at(&root, name, "clips/nested/u1.wav", None).is_err());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_audio_refuses_non_wave_bytes() {
        let root = scratch_dir("session-audio-malformed");
        let name = "2026-09-20_12-00-01-malformed";
        let clips = root.join(name).join("clips");
        std::fs::create_dir_all(&clips).unwrap();
        let mut malformed = minimal_session_wav(&[1, 2]);
        malformed[0..4].copy_from_slice(b"NOPE");
        std::fs::write(clips.join("malformed.wav"), malformed).unwrap();

        let error = read_session_audio_at(&root, name, "clips/malformed.wav", None).unwrap_err();
        assert!(error.contains("session artifact corrupt"), "{error}");
        assert!(error.contains("RIFF/WAVE"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_audio_refuses_truncated_chunks() {
        let root = scratch_dir("session-audio-truncated");
        let name = "2026-09-20_12-00-01-truncated";
        let clips = root.join(name).join("clips");
        std::fs::create_dir_all(&clips).unwrap();
        let mut truncated = minimal_session_wav(&[1, 2]);
        truncated[40..44].copy_from_slice(&6_u32.to_le_bytes());
        std::fs::write(clips.join("truncated.wav"), truncated).unwrap();

        let error = read_session_audio_at(&root, name, "clips/truncated.wav", None).unwrap_err();
        assert!(error.contains("session artifact corrupt"), "{error}");
        assert!(error.contains("truncated WAV chunk"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_audio_refuses_riff_length_mismatch() {
        let root = scratch_dir("session-audio-length-mismatch");
        let name = "2026-09-20_12-00-01-length-mismatch";
        let clips = root.join(name).join("clips");
        std::fs::create_dir_all(&clips).unwrap();
        let mut mismatched = minimal_session_wav(&[1, 2]);
        let wrong_length = u32::try_from(mismatched.len() - 6).unwrap();
        mismatched[4..8].copy_from_slice(&wrong_length.to_le_bytes());
        std::fs::write(clips.join("mismatch.wav"), mismatched).unwrap();

        let error = read_session_audio_at(&root, name, "clips/mismatch.wav", None).unwrap_err();
        assert!(error.contains("session artifact corrupt"), "{error}");
        assert!(error.contains("RIFF length mismatch"), "{error}");
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn session_reads_refuse_symlinks_hardlinks_and_symlinked_parents() {
        use std::os::unix::fs::symlink;

        let root = scratch_dir("session-read-links");
        let name = "2026-09-20_12-00-02";
        let session = root.join(name);
        let clips = session.join("clips");
        std::fs::create_dir_all(&clips).unwrap();
        let outside = root.join("outside.txt");
        std::fs::write(&outside, b"outside").unwrap();

        symlink(&outside, session.join("summary.txt")).unwrap();
        let symlink_error = read_session_text_at(&root, name, "summary.txt").unwrap_err();
        assert!(
            symlink_error.contains("symbolic links are refused"),
            "{symlink_error}"
        );

        std::fs::hard_link(&outside, session.join("transcript.txt")).unwrap();
        let hardlink_error = read_session_text_at(&root, name, "transcript.txt").unwrap_err();
        assert!(
            hardlink_error.contains("hard-linked files are refused"),
            "{hardlink_error}"
        );

        std::fs::remove_dir_all(&clips).unwrap();
        let outside_clips = root.join("outside-clips");
        std::fs::create_dir_all(&outside_clips).unwrap();
        std::fs::write(outside_clips.join("u1.wav"), b"RIFF outside").unwrap();
        symlink(&outside_clips, &clips).unwrap();
        let parent_error = read_session_audio_at(&root, name, "clips/u1.wav", None).unwrap_err();
        assert!(
            parent_error.contains("not a real directory"),
            "{parent_error}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn session_read_refuses_path_replacement_after_open() {
        let root = scratch_dir("session-read-replacement");
        let name = "2026-09-20_12-00-03";
        let session = root.join(name);
        std::fs::create_dir_all(&session).unwrap();
        let path = session.join("summary.txt");
        let replacement = session.join("replacement.txt");
        let displaced = session.join("displaced.txt");
        std::fs::write(&path, b"original").unwrap();
        std::fs::write(&replacement, b"replaced").unwrap();

        let error = read_bounded_session_artifact_with_hook(
            &root,
            &path,
            SessionArtifactLimits {
                max_bytes: 1024,
                max_rows: Some(10),
            },
            || {
                std::fs::rename(&path, &displaced).unwrap();
                std::fs::rename(&replacement, &path).unwrap();
            },
        )
        .unwrap_err();
        assert!(
            error.contains("file or path changed while being read"),
            "{error}"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn session_read_refuses_parent_replacement_after_open() {
        use std::os::unix::fs::symlink;

        let root = scratch_dir("session-read-parent-replacement");
        let name = "2026-09-20_12-00-04";
        let session = root.join(name);
        let displaced = root.join("displaced-session");
        std::fs::create_dir_all(&session).unwrap();
        let path = session.join("summary.txt");
        std::fs::write(&path, b"original").unwrap();

        let error = read_bounded_session_artifact_with_hook(
            &root,
            &path,
            SessionArtifactLimits {
                max_bytes: 1024,
                max_rows: Some(10),
            },
            || {
                std::fs::rename(&session, &displaced).unwrap();
                symlink(&displaced, &session).unwrap();
            },
        )
        .unwrap_err();
        assert!(error.contains("not a real directory"), "{error}");
        std::fs::remove_file(&session).unwrap();
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn the_corrections_payload_matches_what_the_review_ui_parses() {
        // src/lib/services.ts::readSessionCorrections reads `latest[uttId]` for
        // the row and `revisions[uttId]` for the "revised before" badge. This
        // pins that contract on the Rust side so the two halves cannot drift.
        let log = concat!(
            r#"{"utt_id":"u1","error_side":"mt","corrected_mt":"first","revision":0,"row_id":"r1"}"#,
            "\n",
            r#"{"utt_id":"u1","error_side":"mt","corrected_mt":"second","revision":1,"row_id":"r2","supersedes":"r1"}"#,
            "\n",
            r#"{"utt_id":"u2","error_side":"none","corrected_asr":"a","corrected_mt":"b"}"#,
            "\n",
            "{broken\n",
        );
        let payload = corrections_payload(&project_corrections(log));

        assert_eq!(payload["latest"]["u1"]["corrected_mt"], "second");
        assert_eq!(payload["latest"]["u1"]["error_side"], "mt");
        assert_eq!(payload["latest"]["u2"]["error_side"], "none");
        assert_eq!(payload["revisions"]["u1"], 2);
        assert_eq!(payload["revisions"]["u2"], 1);
        assert_eq!(payload["malformed_lines"], 1);
        assert_eq!(
            payload["order"].as_array().unwrap(),
            &vec![serde_json::json!("u1"), serde_json::json!("u2")]
        );
        // Every key the frontend touches must exist even for an empty session,
        // so "nothing saved yet" parses as {} rather than as a backend failure.
        let empty = corrections_payload(&project_corrections(""));
        for key in ["latest", "order", "revisions", "malformed_lines"] {
            assert!(!empty[key].is_null(), "{key} missing from an empty payload");
        }
        assert_eq!(empty["latest"].as_object().unwrap().len(), 0);
    }

    #[test]
    fn corrections_stay_on_the_read_allowlist_for_the_frontend() {
        // The dedicated projection command is the good path, but the raw file
        // must stay readable too -- the audit noted it was already allowed and
        // simply never used.
        assert!(READ_SESSION_FILE_ALLOWED.contains(&"corrections.jsonl"));
    }

    // -- F-07: the advertised minimum macOS --------------------------------

    #[test]
    fn sanitize_keeps_safe_chars_and_unicode() {
        assert_eq!(
            sanitize_filename("Meeting 2026-07-01 (KOR)"),
            "Meeting 2026-07-01 (KOR)"
        );
        assert_eq!(sanitize_filename("회의록 transcript"), "회의록 transcript");
    }

    #[test]
    fn sanitize_neutralizes_separators_and_hidden_files() {
        let s = sanitize_filename("../../etc/passwd");
        assert!(!s.contains('/') && !s.starts_with('.'), "got {s:?}");
        let s = sanitize_filename("a\\b:c*d?e\nf");
        assert!(
            !s.contains('\\') && !s.contains(':') && !s.contains('\n'),
            "got {s:?}"
        );
        assert_eq!(sanitize_filename(".hidden"), "hidden");
        assert_eq!(sanitize_filename(""), "transcript");
        assert_eq!(sanitize_filename("   "), "transcript");
    }

    #[test]
    fn sanitize_caps_length() {
        let long = "x".repeat(500);
        assert_eq!(sanitize_filename(&long).chars().count(), 120);
    }

    #[test]
    fn split_filename_variants() {
        assert_eq!(
            split_filename("transcript.md"),
            ("transcript".into(), "md".into())
        );
        assert_eq!(split_filename("no_ext"), ("no_ext".into(), "txt".into()));
        assert_eq!(
            split_filename("trailing."),
            ("trailing".into(), "txt".into())
        );
        assert_eq!(split_filename("a.tar.gz"), ("a.tar".into(), "gz".into()));
    }

    #[test]
    fn diagnostics_redact_posix_windows_and_unc_paths() {
        for path in [
            "/Users/alice/meeting",
            r"C:\Users\alice\meeting",
            "D:/private/meeting",
            r"\\server\private\meeting",
        ] {
            assert!(
                looks_like_private_path(path),
                "path was not detected: {path}"
            );
        }
        let scrubbed = scrub_config(
            r#"{"MALBIT_RECORDINGS_DIR":"C:\\Users\\alice\\meeting","MALBIT_LEAN":"1"}"#,
        );
        assert_eq!(scrubbed["MALBIT_RECORDINGS_DIR"], "<redacted>");
        assert_eq!(scrubbed["MALBIT_LEAN"], "1");
        let content_bearing = scrub_config(
            r#"{"MALBIT_MT_CONTEXT":"private customer vocabulary","MALBIT_STT_KO_PROMPT":"secret phrase","MALBIT_DOC_COMPANY":"Customer A"}"#,
        );
        for key in [
            "MALBIT_MT_CONTEXT",
            "MALBIT_STT_KO_PROMPT",
            "MALBIT_DOC_COMPANY",
        ] {
            assert_eq!(
                content_bearing[key], "<redacted>",
                "{key} leaked from config"
            );
        }
    }

    #[test]
    fn scrub_log_redacts_hangul_and_repr_payloads_but_keeps_telemetry() {
        // sec-06: a debug print shaped like sidecar/stt.py's
        // `f"[stt] collapsed phrase loop -> {text!r}"` -- by the time it
        // hits a log line, `{text!r}` is already a quoted Python repr of
        // real ASR text. Neither this line, nor a bare unquoted Hangul
        // phrase, has any of the old CONTENT_MARKERS substrings, so the
        // fragile denylist let both straight through.
        let line = "[stt] collapsed phrase loop -> '안녕하세요, 회의를 시작하겠습니다' session_id=42 state=recording";
        let scrubbed = scrub_log(line);
        assert!(
            !scrubbed.chars().any(is_cjk_char),
            "Hangul survived scrubbing: {scrubbed:?}"
        );
        assert!(
            !scrubbed.contains("안녕하세요"),
            "quoted payload survived scrubbing: {scrubbed:?}"
        );
        assert!(
            scrubbed.contains("session_id=42"),
            "structural telemetry was dropped: {scrubbed:?}"
        );
        assert!(
            scrubbed.contains("state=recording"),
            "structural telemetry was dropped: {scrubbed:?}"
        );
        assert!(
            scrubbed.contains("<redacted>"),
            "no redaction marker present: {scrubbed:?}"
        );
    }

    #[test]
    fn scrub_log_leaves_unterminated_apostrophes_alone() {
        // A stray contraction apostrophe with no matching close quote on the
        // line must not eat the rest of the line looking for one.
        let line = "Ollama isn't ready yet session_id=7";
        let scrubbed = scrub_log(line);
        assert_eq!(scrubbed, line);
    }

    #[test]
    fn copied_support_summary_is_content_free_and_names_completeness() {
        let mut incident = CaptureIncident::new("helper_exit", "restart_scheduled")
            .source("mic")
            .session(Some("123e4567-e89b-12d3-a456-426614174000"))
            .error(11, "capture-callback-stalled");
        incident.ts_unix_ms = 123;
        let commit = "a".repeat(40);
        let fingerprint = "b".repeat(64);
        let build = SupportBuildIdentity::new(&commit, &fingerprint, Some(true), ("pilot", true));
        let summary = content_free_support_summary(
            &build,
            &serde_json::json!({"family": "macos", "version": "26.0"}),
            "low",
            Some(15 * 1024 * 1024 * 1024),
            Some(&incident),
            IncidentLedgerSummary {
                files: 1,
                rows: 7,
                malformed_rows: 2,
            },
        );
        assert!(summary.contains("Capture incidents: 7 valid, 2 rejected"));
        assert!(summary.contains(&format!("Build commit: {commit}")));
        assert!(summary.contains(&format!("Source fingerprint: {fingerprint}")));
        assert!(summary.contains("Source state: dirty"));
        assert!(summary.contains("Update channel: pilot (configured)"));
        assert!(summary.contains("code=11"));
        assert!(summary.contains("no transcript"));
        assert!(summary.contains("Support destination: not configured"));
        assert!(
            !summary.contains("123e4567"),
            "session UUID belongs in the ZIP, not clipboard copy"
        );
        assert!(!summary.contains("/Users/"));
        assert_eq!(
            serde_json::to_value(build).unwrap(),
            serde_json::json!({
                "commit": commit,
                "source_fingerprint_sha256": fingerprint,
                "source_dirty": true,
                "update_channel": "pilot",
                "update_channel_configured": true,
            })
        );
    }

    #[test]
    fn support_build_identity_omits_malformed_digests_and_reports_default_channel() {
        let commit = format!("/Users/{}", "a".repeat(33));
        let fingerprint = format!("{}\n", "b".repeat(63));
        let build = SupportBuildIdentity::new(&commit, &fingerprint, None, ("stable", false));
        let summary = content_free_support_summary(
            &build,
            &serde_json::Value::Null,
            "unknown",
            None,
            None,
            IncidentLedgerSummary::default(),
        );
        assert!(summary.contains("Build commit: unknown"));
        assert!(summary.contains("Source fingerprint: unknown"));
        assert!(summary.contains("Source state: unknown"));
        assert!(summary.contains("Update channel: stable (default)"));
        assert_eq!(
            serde_json::to_value(build).unwrap(),
            serde_json::json!({
                "commit": null,
                "source_fingerprint_sha256": null,
                "source_dirty": null,
                "update_channel": "stable",
                "update_channel_configured": false,
            })
        );
    }

    #[test]
    fn generic_log_export_never_selects_the_raw_incident_ledger() {
        for name in [
            "capture-incidents.jsonl",
            "capture-incidents.1.jsonl",
            "capture-incidents.2.jsonl",
        ] {
            assert!(is_raw_incident_ledger_name(name));
        }
        assert!(!is_raw_incident_ledger_name("sidecar.log"));
        assert!(!is_raw_incident_ledger_name("capture-incidents.txt"));
    }

    #[test]
    fn create_unique_file_suffixes_instead_of_overwriting() {
        let dir = std::env::temp_dir().join(format!("malbit-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (p1, _) = create_unique_file(&dir, "t", "txt").unwrap();
        let (p2, _) = create_unique_file(&dir, "t", "txt").unwrap();
        let (p3, _) = create_unique_file(&dir, "t", "txt").unwrap();
        assert_eq!(p1.file_name().unwrap(), "t.txt");
        assert_eq!(p2.file_name().unwrap(), "t (1).txt");
        assert_eq!(p3.file_name().unwrap(), "t (2).txt");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    // F4 PR-3 (2026-08-03): safe_session_name and the read_session_file/
    // open_session_artifact allowlists are the path-traversal boundary for
    // two commands the renderer calls with a session name it derived from
    // disk listings -- worth a direct regression lock now that the
    // allowlist has changed twice in one week (R4's open_session_artifact,
    // then summary.json for F4). Neither prior change carried a test.
    #[test]
    fn safe_session_name_rejects_traversal_and_separators() {
        assert!(!safe_session_name(""));
        assert!(!safe_session_name("../evil"));
        assert!(!safe_session_name("a/../../etc"));
        assert!(!safe_session_name("a/b"));
        assert!(!safe_session_name("a\\b"));
    }

    #[test]
    fn safe_session_name_accepts_a_real_session_directory_name() {
        assert!(safe_session_name("2026-08-03_09-00-00"));
    }

    #[test]
    fn read_session_file_allowlist_accepts_every_documented_artifact_and_nothing_else() {
        // Explicit expected members, not a self-referential loop over the
        // array under test -- this is what actually catches a future
        // accidental removal (e.g. "summary.json" dropped again).
        for file in [
            "transcript.txt",
            "summary.txt",
            "summary.json",
            "diarization.txt",
            "utterances.jsonl",
            "corrections.jsonl",
            "asr_drops.jsonl",
        ] {
            assert!(
                READ_SESSION_FILE_ALLOWED.contains(&file),
                "{file:?} should be allowed"
            );
        }
        for file in ["../evil.txt", "summary.docx", "config.json", ""] {
            assert!(
                !READ_SESSION_FILE_ALLOWED.contains(&file),
                "{file:?} should not be allowed"
            );
        }
    }

    #[test]
    fn open_session_artifact_allowlist_accepts_every_documented_artifact_and_nothing_else() {
        for file in [
            "minutes.docx",
            "minutes-bilingual.docx",
            "open_items.xlsx",
            "summary.txt",
            "transcript.txt",
        ] {
            assert!(
                OPEN_SESSION_ARTIFACT_ALLOWED.contains(&file),
                "{file:?} should be allowed"
            );
        }
        for file in ["summary.json", "../evil.txt", "diarization.txt", ""] {
            assert!(
                !OPEN_SESSION_ARTIFACT_ALLOWED.contains(&file),
                "{file:?} should not be allowed"
            );
        }
    }
}

#[cfg(all(test, unix))]
mod summary_recovery_pair_tests {
    use super::*;

    // Synthetic persisted receipt boundary, not sealed-generation admission proof.

    // Exact Python persisted fields; current preferred source is part of
    // receipt authority, not merely the bytes named by an older receipt.

    #[test]
    fn bounded_reader_refuses_regular_to_fifo_before_open() {
        use std::os::unix::ffi::OsStrExt as _;
        use std::os::unix::fs::FileTypeExt as _;
        const ROOT_ENV: &str = "MALBIT_READER_FIFO_TEST_ROOT";
        const TOKEN_ENV: &str = "MALBIT_READER_FIFO_TEST_TOKEN";
        if let Some(root) = std::env::var_os(ROOT_ENV) {
            // Child entry is confined to its parent's unique disposable root.
            let root = PathBuf::from(root);
            let token = std::env::var(TOKEN_ENV).unwrap();
            assert!(uuid::Uuid::parse_str(&token).is_ok());
            assert_eq!(root.parent(), Some(std::env::temp_dir().as_path()));
            assert_eq!(
                root.file_name().unwrap().to_str().unwrap(),
                format!("malbit-fifo-reader-{token}")
            );
            assert!(!std::fs::symlink_metadata(&root)
                .unwrap()
                .file_type()
                .is_symlink());
            let path = root.join("session").join("summary.txt");
            let replace = path.clone();
            SESSION_ARTIFACT_PRE_OPEN.with(|slot| {
                *slot.borrow_mut() = Some(Box::new(move || {
                    std::fs::remove_file(&replace).unwrap();
                    let name = std::ffi::CString::new(replace.as_os_str().as_bytes()).unwrap();
                    assert_eq!(unsafe { libc::mkfifo(name.as_ptr(), 0o600) }, 0);
                }));
            });
            // Even the intentionally vulnerable baseline cannot leave a
            // blocked reader indefinitely if its test parent is interrupted.
            let (cancel, receiver) = std::sync::mpsc::channel();
            let watchdog = std::thread::spawn(move || {
                if receiver
                    .recv_timeout(std::time::Duration::from_secs(2))
                    .is_err()
                {
                    unsafe { libc::_exit(78) }
                }
            });
            let result = read_bounded_session_artifact_with_hook(
                &root,
                &path,
                SessionArtifactLimits {
                    max_bytes: 1024,
                    max_rows: None,
                },
                || panic!("FIFO passed post-open regular-file validation"),
            );
            let _ = cancel.send(());
            watchdog.join().unwrap();
            assert!(result.unwrap_err().contains("expected a regular file"));
            assert!(std::fs::symlink_metadata(&path)
                .unwrap()
                .file_type()
                .is_fifo());
            return;
        }
        let token = uuid::Uuid::new_v4().to_string();
        let root = std::env::temp_dir().join(format!("malbit-fifo-reader-{token}"));
        std::fs::create_dir(&root).unwrap();
        std::fs::create_dir(root.join("session")).unwrap();
        std::fs::write(
            root.join("session").join("summary.txt"),
            "Regular input before inspection",
        )
        .unwrap();
        struct OwnedReaderChild {
            child: std::process::Child,
            no_signals: bool,
            failed: bool,
            reaped: bool,
        }
        impl OwnedReaderChild {
            fn fatal(&mut self, stage: &str, error: &std::io::Error) {
                use std::io::Write as _;
                self.failed = true;
                self.no_signals = true;
                // Diagnostic IO cannot unwind and release uncertain custody.
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "FATAL original reader child retained after {stage}: {error}"
                );
            }
            fn poll(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
                let result = self.child.try_wait();
                if let Err(error) = &result {
                    self.fatal("try_wait", error);
                }
                result
            }
            fn wait_original(&mut self) -> std::io::Result<std::process::ExitStatus> {
                match self.child.wait() {
                    Ok(status) => {
                        self.reaped = true;
                        Ok(status)
                    }
                    Err(error) => {
                        self.fatal("wait", &error);
                        Err(error)
                    }
                }
            }
            fn retain_until_terminal(&mut self) {
                // On any authority error, keep this exact Child/frame alive,
                // observe only, and never voluntarily exit with unknown custody.
                while !self.reaped {
                    if let Ok(Some(_)) = self.poll() {
                        if self.wait_original().is_ok() {
                            return;
                        }
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
            }
        }
        impl Drop for OwnedReaderChild {
            fn drop(&mut self) {
                if self.reaped {
                    return;
                }
                if !self.no_signals {
                    if let Ok(None) = self.poll() {
                        if let Err(error) = self.child.kill() {
                            self.fatal("kill", &error);
                        }
                    }
                }
                self.retain_until_terminal();
            }
        }
        let mut child = OwnedReaderChild {
            child: std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "commands::summary_recovery_pair_tests::bounded_reader_refuses_regular_to_fifo_before_open",
                    "--nocapture", "--test-threads=1"])
                .env(ROOT_ENV, &root).env(TOKEN_ENV, token)
                .stdout(std::process::Stdio::inherit()).stderr(std::process::Stdio::inherit())
                .spawn().unwrap(),
            no_signals: false, failed: false, reaped: false,
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let status = loop {
            if child
                .poll()
                .expect("original child wait error; custody retained")
                .is_some()
            {
                break child
                    .wait_original()
                    .expect("positive original wait unavailable; custody retained");
            }
            assert!(
                std::time::Instant::now() < deadline,
                "owned FIFO reader child exceeded bounded deadline"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        assert!(
            !child.failed,
            "original reader custody failure remains fatal after later retirement"
        );
        assert!(
            status.success(),
            "owned FIFO reader child refused or hit its watchdog: {status}"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }
}
