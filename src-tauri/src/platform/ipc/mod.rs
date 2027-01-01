//! Native local transport mechanisms. Endpoint authentication stays with callers.
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub(crate) use macos::{listener_pid_on_port, process_field};
#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub(crate) use unix::{
    bind_owner_socket, install_termination_handlers, require_current_user_peer,
    spawn_termination_watcher,
};
#[cfg(target_os = "windows")]
mod windows;

#[cfg(any(not(target_os = "macos"), test))]
use std::sync::atomic::Ordering;
use std::sync::{atomic::AtomicBool, Mutex};

#[cfg(any(not(target_os = "macos"), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhisperRetirement {
    Retired,
    Pending(&'static str),
}

// One bounded observation/cancellation request. A successful kill is not a
// terminal wait, and neither errors nor poisoned custody authorize clearing.
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn retire_whisper_slot<C>(
    slot: &Mutex<Option<C>>,
    ready: &AtomicBool,
    shutting_down: &AtomicBool,
    observe: impl FnOnce(&mut C) -> std::io::Result<bool>,
    cancel: impl FnOnce(&mut C) -> std::io::Result<()>,
) -> WhisperRetirement {
    shutting_down.store(true, Ordering::SeqCst);
    ready.store(false, Ordering::SeqCst);
    let mut guard = match slot.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::WouldBlock) => return WhisperRetirement::Pending("slot busy"),
        Err(std::sync::TryLockError::Poisoned(_)) => {
            return WhisperRetirement::Pending("slot poisoned; original retained")
        }
    };
    let Some(child) = guard.as_mut() else {
        return WhisperRetirement::Retired;
    };
    match observe(child) {
        Ok(true) => {
            *guard = None;
            WhisperRetirement::Retired
        }
        Ok(false) => match cancel(child) {
            Ok(()) => WhisperRetirement::Pending("cancellation requested; terminal wait pending"),
            Err(_) => WhisperRetirement::Pending("cancellation failed; original retained"),
        },
        Err(_) => WhisperRetirement::Pending("terminal wait unknown; original retained"),
    }
}

#[cfg(any(not(target_os = "macos"), test))]
use crate::sidecar_retirement;
#[cfg(any(not(target_os = "macos"), test))]
use std::time::Duration;

#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn retry_owned_exit(name: &str, mut retire: impl FnMut() -> Result<(), String>) {
    let mut last_error = None;
    loop {
        match retire() {
            Ok(()) => return,
            Err(error) => {
                if last_error.as_ref() != Some(&error) {
                    eprintln!("[tauri] {name} exit pending; custody retained: {error}");
                    last_error = Some(error);
                }
            }
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn retire_ollama_exit_slot<T>(
    child: &Mutex<Option<T>>,
    complete: &AtomicBool,
    retire: impl FnOnce(&mut T) -> Result<(), String>,
) -> Result<(), String> {
    let mut guard = match child.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    sidecar_retirement::retire_slot(&mut *guard, retire)?;
    complete.store(true, Ordering::SeqCst);
    Ok(())
}

/// Invoke the native desktop opener only after the caller resolves authority.
pub(crate) fn open_artifact_path(
    path: &std::path::Path,
    _unsupported: &str,
) -> Result<String, String> {
    #[cfg(target_os = "macos")]
    return macos::open_artifact_path(path);
    #[cfg(target_os = "windows")]
    return windows::open_artifact_path(path);
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = path;
        Err(_unsupported.into())
    }
}

/// Check the local bootstrap endpoint with the native custody requirement.
#[cfg(target_os = "macos")]
pub(crate) fn ollama_boot_endpoint_ready(
    owner: &Mutex<Option<std::process::Child>>,
    binary: &std::path::Path,
    port: u16,
    stopping: &AtomicBool,
    reachable: impl FnOnce(u16) -> bool,
) -> bool {
    startup_endpoint_ready_for_profile(
        crate::policy::runtime_profile(),
        owner,
        binary,
        port,
        stopping,
        reachable,
    )
}

#[cfg(target_os = "macos")]
fn startup_endpoint_ready_for_profile(
    profile: crate::policy::RuntimeProfile,
    owner: &Mutex<Option<std::process::Child>>,
    binary: &std::path::Path,
    port: u16,
    stopping: &AtomicBool,
    reachable: impl FnOnce(u16) -> bool,
) -> bool {
    if profile != crate::policy::RuntimeProfile::Strict {
        return reachable(port);
    }
    // Retirement shares this original Child slot. Hold it through the
    // native identity and same-socket proof; never adopt a reconstructed PID.
    let mut owner = match owner.lock() {
        Ok(owner) => owner,
        Err(poisoned) => poisoned.into_inner(),
    };
    owner.as_mut().is_some_and(|child| {
        binary.parent().is_some_and(|root| {
            crate::supervisor::owned_ollama_startup_ready(
                child,
                binary,
                &root.join("lib/ollama/llama-server"),
                port,
                stopping,
            )
        })
    })
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn ollama_boot_endpoint_ready(
    _: &Mutex<Option<std::process::Child>>,
    _: &std::path::Path,
    port: u16,
    _: &AtomicBool,
    reachable: impl FnOnce(u16) -> bool,
) -> bool {
    reachable(port)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn process_probe_reads_only_the_requested_process_field() {
        let pid = i32::try_from(std::process::id()).unwrap();
        assert_eq!(process_field(pid, "pid"), Some(pid.to_string()));
        assert_eq!(process_field(pid, "not-a-supported-process-field"), None);
    }

    #[test]
    fn ollama_startup_uses_plain_reachability_only_for_the_development_profile() {
        use crate::policy::RuntimeProfile;
        use std::path::Path;

        let owner = Mutex::new(None);
        let stopping = AtomicBool::new(false);
        let binary = Path::new("/synthetic/ollama");
        assert!(!startup_endpoint_ready_for_profile(
            RuntimeProfile::Strict,
            &owner,
            binary,
            18_765,
            &stopping,
            |_| panic!("strict startup must not fall back to plain reachability"),
        ));
        assert!(startup_endpoint_ready_for_profile(
            RuntimeProfile::Development,
            &owner,
            binary,
            18_765,
            &stopping,
            |port| port == 18_765,
        ));
    }
}

#[cfg(test)]
mod retirement_tests {
    use super::{retire_whisper_slot, WhisperRetirement};
    use std::sync::{atomic::AtomicBool, Mutex};

    #[test]
    fn original_slot_is_released_only_after_terminal_observation() {
        let slot = Mutex::new(Some(7));
        let ready = AtomicBool::new(true);
        let shutting_down = AtomicBool::new(false);
        assert!(matches!(
            retire_whisper_slot(&slot, &ready, &shutting_down, |_| Ok(false), |_| Ok(())),
            WhisperRetirement::Pending(_)
        ));
        assert_eq!(*slot.lock().unwrap(), Some(7));
        assert_eq!(
            retire_whisper_slot(
                &slot,
                &ready,
                &shutting_down,
                |_| Ok(true),
                |_| panic!("terminal owner must not be signalled")
            ),
            WhisperRetirement::Retired,
        );
        assert!(slot.lock().unwrap().is_none());
    }
}

#[cfg(not(target_os = "macos"))]
pub(crate) mod exit_waiters;
