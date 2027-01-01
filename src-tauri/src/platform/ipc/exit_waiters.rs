//! Non-macOS native exit waiter dispatch and original-child custody.
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;
use tauri::Manager;

use super::WhisperRetirement;
use crate::meeting_detection_owner::MeetingDetectionOwner;
use crate::supervisor::{
    retire_whisper_for_exit, shutdown_child, shutdown_sidecar_child, OllamaState, SidecarState,
    WhisperState,
};
use crate::{meeting_detection_owner, sidecar_retirement};

#[cfg(not(target_os = "macos"))]
static SIDECAR_EXIT_PENDING: AtomicBool = AtomicBool::new(false);
#[cfg(not(target_os = "macos"))]
static SIDECAR_EXIT_COMPLETE: AtomicBool = AtomicBool::new(false);
#[cfg(not(target_os = "macos"))]
static OLLAMA_EXIT_PENDING: AtomicBool = AtomicBool::new(false);
#[cfg(not(target_os = "macos"))]
static OLLAMA_EXIT_COMPLETE: AtomicBool = AtomicBool::new(false);
#[cfg(not(target_os = "macos"))]
static MEETING_DETECTION_EXIT_PENDING: AtomicBool = AtomicBool::new(false);
#[cfg(not(target_os = "macos"))]
static WHISPER_EXIT_PENDING: AtomicBool = AtomicBool::new(false);
#[cfg(not(target_os = "macos"))]
static WHISPER_EXIT_COMPLETE: AtomicBool = AtomicBool::new(false);

#[cfg(not(target_os = "macos"))]
pub(crate) fn defer_exit_for_ollama(
    app: &tauri::AppHandle,
    state: &OllamaState,
    code: Option<i32>,
) -> bool {
    use crate::platform::ipc::{retire_ollama_exit_slot, retry_owned_exit};

    if OLLAMA_EXIT_COMPLETE.load(Ordering::SeqCst) {
        return false;
    }
    // The manager uses this same shared flag. Stop replacement before waiting
    // for its owner lock and retiring the original child.
    if let Some(sidecar) = app.try_state::<SidecarState>() {
        sidecar.shutting_down.store(true, Ordering::SeqCst);
    }
    if OLLAMA_EXIT_PENDING.swap(true, Ordering::SeqCst) {
        return true;
    }
    let child = Arc::clone(&state.child);
    #[cfg(target_os = "macos")]
    let broker = state.broker.clone();
    let app = app.clone();
    if let Err(error) = std::thread::Builder::new()
        .name("ollama-exit-waiter".into())
        .spawn(move || {
            retry_owned_exit("Ollama", || {
                #[cfg(target_os = "macos")]
                if let Some(broker) = &broker {
                    broker.shutdown()?;
                }
                retire_ollama_exit_slot(&child, &OLLAMA_EXIT_COMPLETE, shutdown_child)
            });
            OLLAMA_EXIT_PENDING.store(false, Ordering::SeqCst);
            app.exit(code.unwrap_or(0));
        })
    {
        OLLAMA_EXIT_PENDING.store(false, Ordering::SeqCst);
        eprintln!("[tauri] Ollama exit waiter unavailable: {error}");
    }
    true
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn defer_exit_for_whisper(
    app: &tauri::AppHandle,
    state: &WhisperState,
    code: Option<i32>,
) -> bool {
    if WHISPER_EXIT_COMPLETE.load(Ordering::SeqCst) {
        return false;
    }
    state.shutting_down.store(true, Ordering::SeqCst);
    state.ready.store(false, Ordering::SeqCst);
    if WHISPER_EXIT_PENDING.swap(true, Ordering::SeqCst) {
        return true;
    }
    let state = WhisperState {
        child: Arc::clone(&state.child),
        ready: Arc::clone(&state.ready),
        shutting_down: Arc::clone(&state.shutting_down),
        port: state.port,
    };
    let app = app.clone();
    if let Err(error) = std::thread::Builder::new()
        .name("whisper-exit-waiter".into())
        .spawn(move || {
            let mut last_reason = None;
            loop {
                match retire_whisper_for_exit(&state) {
                    WhisperRetirement::Retired => {
                        WHISPER_EXIT_COMPLETE.store(true, Ordering::SeqCst);
                        WHISPER_EXIT_PENDING.store(false, Ordering::SeqCst);
                        app.exit(code.unwrap_or(0));
                        return;
                    }
                    WhisperRetirement::Pending(reason) => {
                        if last_reason != Some(reason) {
                            eprintln!("[tauri] Whisper exit pending: {reason}");
                            last_reason = Some(reason);
                        }
                    }
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        })
    {
        WHISPER_EXIT_PENDING.store(false, Ordering::SeqCst);
        eprintln!("[tauri] Whisper exit waiter unavailable: {error}");
    }
    true
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn defer_exit_for_meeting_detection(
    app: &tauri::AppHandle,
    owner: &MeetingDetectionOwner,
    code: Option<i32>,
) {
    if MEETING_DETECTION_EXIT_PENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let owner = owner.clone();
    let app = app.clone();
    if let Err(error) = std::thread::Builder::new()
        .name("meeting-detection-exit-waiter".into())
        .spawn(move || {
            while owner.shutdown() == meeting_detection_owner::Retirement::Pending {
                std::thread::sleep(Duration::from_millis(100));
            }
            MEETING_DETECTION_EXIT_PENDING.store(false, Ordering::SeqCst);
            app.exit(code.unwrap_or(0));
        })
    {
        MEETING_DETECTION_EXIT_PENDING.store(false, Ordering::SeqCst);
        eprintln!("[tauri] meeting-detection exit waiter unavailable: {error}");
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn defer_exit_for_sidecar(
    app: &tauri::AppHandle,
    state: &SidecarState,
    code: Option<i32>,
) -> bool {
    use crate::platform::ipc::retry_owned_exit;

    if SIDECAR_EXIT_COMPLETE.load(Ordering::SeqCst) {
        return false;
    }
    state.shutting_down.store(true, Ordering::SeqCst);
    if SIDECAR_EXIT_PENDING.swap(true, Ordering::SeqCst) {
        return true;
    }
    let child = Arc::clone(&state.child);
    let token = state.token.clone();
    let port = state.port;
    let app = app.clone();
    // Never hold the event loop or its locks while Python flushes. The slot
    // remains owned across the operation and retries never re-enable supervisor
    // replacement.
    if let Err(error) = std::thread::Builder::new()
        .name("sidecar-exit-waiter".into())
        .spawn(move || {
            retry_owned_exit("sidecar", || {
                let mut guard = match child.lock() {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
                sidecar_retirement::retire_slot(&mut *guard, |child| {
                    shutdown_sidecar_child(child, &token, port)
                })?;
                drop(guard);
                Ok(())
            });
            SIDECAR_EXIT_COMPLETE.store(true, Ordering::SeqCst);
            SIDECAR_EXIT_PENDING.store(false, Ordering::SeqCst);
            app.exit(code.unwrap_or(0));
        })
    {
        SIDECAR_EXIT_PENDING.store(false, Ordering::SeqCst);
        eprintln!("[tauri] sidecar exit waiter unavailable: {error}");
    }
    true
}
