//! Unregistered private process primitives, not bundle or IPC authority.
//! Only a genuinely LIVE guardian may anchor later group operations.
#[cfg(target_os = "macos")]
mod darwin {
    use std::ffi::c_int;
    extern "C" {
        fn setsid() -> c_int;
        fn signal(number: c_int, handler: usize) -> usize;
    }
    const SIGTERM: c_int = 15;
    const SIG_ERR: usize = usize::MAX;

    pub(super) fn reader_term_default() -> std::io::Result<()> {
        if unsafe { signal(SIGTERM, 0) } == SIG_ERR { Err(std::io::Error::last_os_error()) }
        else { Ok(()) }
    }
    pub(super) fn guardian_term_ignore() -> std::io::Result<()> {
        // SIGCHLD default (Darwin20): do not inherit explicit auto-reap policy.
        if unsafe { signal(20, 0) } == SIG_ERR { return Err(std::io::Error::last_os_error()); }
        if unsafe { signal(SIGTERM, 1) } == SIG_ERR { Err(std::io::Error::last_os_error()) }
        else { Ok(()) }
    }
    pub(super) fn new_session() -> std::io::Result<()> {
        if unsafe { setsid() } < 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
    }
}

/// Call only in the isolated reader process, before blocking account lookup.
pub(super) fn reader_term_default() -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    { darwin::reader_term_default() }
    #[cfg(not(target_os = "macos"))]
    { Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "account platform refused")) }
}
pub(super) fn guardian_signals() -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    { darwin::guardian_term_ignore() }
    #[cfg(not(target_os = "macos"))]
    { Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "account platform refused")) }
}

/// Attach before spawning a guardian, with no process_group(0) combination.
/// The closure performs only async-signal-safe setsid/signal, no locks or allocs.
pub(super) fn prepare_guardian(command: &mut std::process::Command) -> std::io::Result<()> {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::process::CommandExt;
        unsafe { command.pre_exec(|| { darwin::new_session()?; darwin::guardian_term_ignore() }) };
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    { let _ = command; Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "account platform refused")) }
}
