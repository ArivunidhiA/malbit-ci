//! Shared runtime network admission. Every native TCP dial validates its IP.
use std::io;
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

pub(crate) fn connect_timeout(address: &SocketAddr, timeout: Duration) -> io::Result<TcpStream> {
    if !address.ip().is_loopback() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "Malbit runtime permits only loopback connections",
        ));
    }
    TcpStream::connect_timeout(address, timeout)
}

pub(crate) fn require_offline_runtime() -> Result<(), String> {
    Err(
        "Network updates are disabled in the local-only runtime. Install local artifacts offline."
            .into(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_remote_before_connect() {
        let remote = "192.0.2.1:443".parse().unwrap();
        assert_eq!(
            connect_timeout(&remote, Duration::from_millis(1))
                .unwrap_err()
                .kind(),
            io::ErrorKind::PermissionDenied
        );
        assert!(require_offline_runtime().is_err());
    }

    #[test]
    fn connects_to_real_loopback_listener() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let client = connect_timeout(&address, Duration::from_secs(1)).unwrap();
        let (_peer, _) = listener.accept().unwrap();
        drop(client);
    }
}
