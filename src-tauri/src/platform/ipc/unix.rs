use std::fs;
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileTypeExt, MetadataExt, PermissionsExt};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;

// The handler only latches a request; graceful exit runs off the signal stack.
static TERM_SIGNAL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

extern "C" fn on_term_signal(_sig: libc::c_int) {
    TERM_SIGNAL.store(true, std::sync::atomic::Ordering::SeqCst);
}

fn take_termination_request() -> bool {
    TERM_SIGNAL.swap(false, std::sync::atomic::Ordering::SeqCst)
}

pub(crate) fn install_termination_handlers() {
    let handler = on_term_signal as extern "C" fn(libc::c_int);
    // SAFETY: registering an async-signal-safe handler for termination signals.
    unsafe {
        libc::signal(libc::SIGTERM, handler as libc::sighandler_t);
        libc::signal(libc::SIGINT, handler as libc::sighandler_t);
        libc::signal(libc::SIGHUP, handler as libc::sighandler_t);
    }
}

pub(crate) fn spawn_termination_watcher(on_terminate: impl Fn() + Send + 'static) {
    std::thread::spawn(move || loop {
        if take_termination_request() {
            // Managed termination uses the preventable capture/close boundary.
            // SIGKILL cannot be intercepted.
            on_terminate();
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    });
}

pub(crate) fn bind_owner_socket(path: &Path) -> io::Result<UnixListener> {
    let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let root = fs::symlink_metadata(parent)?;
    if !root.is_dir() || root.uid() != unsafe { libc::geteuid() } || root.mode() & 0o7777 != 0o700 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "IPC root must be owner-only 0700",
        ));
    }
    let listener = UnixListener::bind(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    let socket = fs::symlink_metadata(path)?;
    if !socket.file_type().is_socket()
        || socket.uid() != unsafe { libc::geteuid() }
        || socket.mode() & 0o7777 != 0o600
    {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "IPC socket must be owner-only 0600",
        ));
    }
    Ok(listener)
}

pub(crate) fn require_current_user_peer(stream: &UnixStream) -> io::Result<()> {
    #[cfg(target_os = "macos")]
    let uid = {
        let mut uid = 0;
        let mut gid = 0;
        if unsafe { libc::getpeereid(stream.as_raw_fd(), &mut uid, &mut gid) } != 0 {
            return Err(io::Error::last_os_error());
        }
        uid
    };
    #[cfg(target_os = "linux")]
    let uid = {
        let mut credentials: libc::ucred = unsafe { std::mem::zeroed() };
        let mut length = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
        if unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_PEERCRED,
                &mut credentials as *mut _ as *mut libc::c_void,
                &mut length,
            )
        } != 0
        {
            return Err(io::Error::last_os_error());
        }
        credentials.uid
    };
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    return Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "native IPC peer credentials unavailable",
    ));
    #[cfg(any(target_os = "macos", target_os = "linux"))]
    if uid != unsafe { libc::geteuid() } {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "IPC peer is a different account",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owner_socket_and_real_peer_credentials() {
        let root = std::env::temp_dir().join(format!(
            "mi{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        ));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o700)).unwrap();
        let path = root.join("s");
        let listener = bind_owner_socket(&path).unwrap();
        assert_eq!(fs::symlink_metadata(&path).unwrap().mode() & 0o777, 0o600);
        let client = UnixStream::connect(&path).unwrap();
        let (server, _) = listener.accept().unwrap();
        require_current_user_peer(&client).unwrap();
        require_current_user_peer(&server).unwrap();
        drop((client, server, listener));
        fs::remove_file(path).unwrap();
        fs::remove_dir(root).unwrap();
    }

    #[test]
    fn permissive_root_is_refused_without_binding() {
        let root = std::env::temp_dir().join(format!(
            "mi{}",
            &uuid::Uuid::new_v4().simple().to_string()[..12]
        ));
        fs::create_dir(&root).unwrap();
        fs::set_permissions(&root, fs::Permissions::from_mode(0o755)).unwrap();
        let path = root.join("s");
        assert_eq!(
            bind_owner_socket(&path).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(!path.exists());
        fs::remove_dir(root).unwrap();
    }
}

#[cfg(test)]
mod termination_tests {
    use super::{on_term_signal, take_termination_request};

    #[test]
    fn termination_requests_coalesce_and_drain_once() {
        assert!(!take_termination_request());
        on_term_signal(libc::SIGTERM);
        on_term_signal(libc::SIGINT);
        on_term_signal(libc::SIGHUP);
        assert!(take_termination_request());
        assert!(!take_termination_request());
    }
}
