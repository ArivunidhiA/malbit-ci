//! Strict macOS startup proof for the original retained Child and TCP socket.
//! This is a readiness boundary; subsequent SDK connections need their own proof.
use std::ffi::{c_char, CString};
use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::os::fd::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn malbit_owned_ollama_process_identity(
        pid: i32,
        executable: *const c_char,
        out: *mut u64,
        capacity: i32,
    ) -> i32;
    fn malbit_owned_ollama_group_owned(
        pid: i32,
        daemon: *const c_char,
        runner: *const c_char,
        sec: u64,
        usec: u64,
        cap: i32,
        out: *mut u64,
        capacity: i32,
    ) -> i32;
    fn malbit_owned_ollama_connected_socket_owned(
        pid: i32,
        port: u16,
        executable: *const c_char,
        sec: u64,
        usec: u64,
        fd: i32,
        client_port: u16,
        out: *mut u64,
        capacity: i32,
    ) -> i32;
    fn malbit_owned_ollama_member_identity_equal(
        before: *const u64,
        after: *const u64,
        capacity: i32,
    ) -> i32;
}
const REQUEST: &[u8] = b"GET /api/version HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
const GROUP_CAP: usize = 16;
const GROUP_WORDS: usize = 1 + 7 * GROUP_CAP;
const DEADLINE: Duration = Duration::from_millis(500);
const MAX_RAW: usize = 16_384;

fn require(ok: bool) -> Result<(), ()> {
    if ok {
        Ok(())
    } else {
        Err(())
    }
}
fn active(child: &mut Child, stopping: &AtomicBool, deadline: Instant) -> Result<(), ()> {
    require(!stopping.load(Ordering::SeqCst) && Instant::now() < deadline)?;
    require(child.try_wait().map_err(|_| ())?.is_none())
}
fn group(
    pid: i32,
    daemon: &CString,
    runner: &CString,
    birth: [u64; 2],
) -> Result<[u64; GROUP_WORDS], ()> {
    let mut out = [0; GROUP_WORDS];
    let observed = unsafe {
        malbit_owned_ollama_group_owned(
            pid,
            daemon.as_ptr(),
            runner.as_ptr(),
            birth[0],
            birth[1],
            GROUP_CAP as i32,
            out.as_mut_ptr(),
            GROUP_WORDS as i32,
        )
    };
    #[cfg(test)]
    if observed != 1 {
        eprintln!(
            "owned Ollama group observation refused: code={observed} errno={:?}",
            std::io::Error::last_os_error().raw_os_error()
        );
    }
    require(observed == 1)?;
    Ok(out)
}
fn same_process_group(before: &[u64; GROUP_WORDS], after: &[u64; GROUP_WORDS]) -> bool {
    let count = before[0] as usize;
    count > 0
        && count <= GROUP_CAP
        && before[0] == after[0]
        && (0..count).all(|index| {
            let at = 1 + index * 7;
            (unsafe {
                malbit_owned_ollama_member_identity_equal(
                    before[at..].as_ptr(),
                    after[at..].as_ptr(),
                    7,
                )
            }) == 1
        })
}
fn path(value: &Path) -> Result<CString, ()> {
    // These are the already admitted launch names. Never resolve a newly
    // retargeted alias after spawn into a different expected executable.
    require(
        value.is_absolute()
            && value.components().all(|part| {
                matches!(
                    part,
                    std::path::Component::RootDir | std::path::Component::Normal(_)
                )
            }),
    )?;
    CString::new(value.as_os_str().as_bytes()).map_err(|_| ())
}

pub(super) fn ready(
    child: &mut Child,
    daemon: &Path,
    runner: &Path,
    port: u16,
    stopping: &AtomicBool,
) -> bool {
    probe(child, daemon, runner, port, stopping).is_ok()
}

pub(super) struct OwnedSocket {
    pub(super) stream: TcpStream,
    pub(super) birth: [u64; 2],
    pub(super) pid: u32,
    pub(super) deadline: Instant,
}

pub(super) fn connect_owned(
    child: &mut Child,
    daemon: &Path,
    runner: &Path,
    port: u16,
    stopping: &AtomicBool,
) -> Result<OwnedSocket, ()> {
    require(port > 1024 && port != 11434)?;
    let deadline = Instant::now() + DEADLINE;
    active(child, stopping, deadline)?;
    let daemon = path(daemon)?;
    let runner = path(runner)?;
    let pid: i32 = child.id().try_into().map_err(|_| ())?;
    let mut original = [0; 4];
    let identity = unsafe {
        malbit_owned_ollama_process_identity(pid, daemon.as_ptr(), original.as_mut_ptr(), 4)
    };
    #[cfg(test)]
    if identity != 1 {
        eprintln!("owned Ollama original identity refused: code={identity}");
    }
    require(identity == 1)?;
    require(original[..2] == [pid as u64, pid as u64])?;
    let birth = [original[2], original[3]];
    group(pid, &daemon, &runner, birth)?;
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let stream = crate::network_guard::connect_timeout(
        &address,
        deadline.saturating_duration_since(Instant::now()),
    )
    .map_err(|_error| {
        #[cfg(test)]
        eprintln!(
            "owned Ollama loopback connection refused: {:?}",
            _error.kind()
        );
    })?;
    let no_sigpipe = 1_i32;
    require(
        unsafe {
            libc::setsockopt(
                stream.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_NOSIGPIPE,
                (&no_sigpipe as *const i32).cast(),
                std::mem::size_of_val(&no_sigpipe) as u32,
            )
        } == 0,
    )?;
    stream.set_nonblocking(true).map_err(|_| ())?;
    require(
        stream.local_addr().map_err(|_| ())?.ip() == Ipv4Addr::LOCALHOST
            && stream.peer_addr().map_err(|_| ())? == address,
    )?;
    Ok(OwnedSocket {
        stream,
        birth,
        pid: pid as u32,
        deadline,
    })
}

pub(super) fn write_owned_request(
    child: &mut Child,
    executables: (&Path, &Path),
    birth: [u64; 2],
    stream: &mut TcpStream,
    expected_port: u16,
    bytes: &[u8],
    stopping: &AtomicBool,
) -> Result<Option<usize>, ()> {
    let (daemon, runner) = executables;
    active(child, stopping, Instant::now() + DEADLINE)?;
    let daemon = path(daemon)?;
    let runner = path(runner)?;
    let pid: i32 = child.id().try_into().map_err(|_| ())?;
    let local = stream.local_addr().map_err(|_| ())?;
    let peer = stream.peer_addr().map_err(|_| ())?;
    require(
        local.ip() == Ipv4Addr::LOCALHOST
            && peer.ip() == Ipv4Addr::LOCALHOST
            && local.port() > 1024
            && peer.port() > 1024
            && local.port() != 11434
            && expected_port > 1024
            && expected_port != 11434
            && peer.port() == expected_port
            && !bytes.is_empty(),
    )?;
    let before = group(pid, &daemon, &runner, birth)?;
    let fd = stream.as_raw_fd();
    let mut first = [0; 12];
    let observed = unsafe {
        malbit_owned_ollama_connected_socket_owned(
            pid,
            peer.port(),
            daemon.as_ptr(),
            birth[0],
            birth[1],
            fd,
            local.port(),
            first.as_mut_ptr(),
            12,
        )
    };
    if observed == 2 {
        return Ok(None);
    }
    require(observed == 1)?;
    let after = group(pid, &daemon, &runner, birth)?;
    let mut second = [0; 12];
    require(
        same_process_group(&before, &after)
            && unsafe {
                malbit_owned_ollama_connected_socket_owned(
                    pid,
                    peer.port(),
                    daemon.as_ptr(),
                    birth[0],
                    birth[1],
                    fd,
                    local.port(),
                    second.as_mut_ptr(),
                    12,
                )
            } == 1
            && first == second
            && second[..10]
                == [
                    pid as u64,
                    pid as u64,
                    birth[0],
                    birth[1],
                    std::process::id() as u64,
                    fd as u64,
                    local.port() as u64,
                    peer.port() as u64,
                    0x7f000001,
                    0x7f000001,
                ]
            && second[11] == 1,
    )?;
    // Keep this exact nonblocking write adjacent to the final kernel proof.
    match stream.write(bytes) {
        Ok(0) => Err(()),
        Ok(count) => Ok(Some(count)),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
        Err(_) => Err(()),
    }
}

fn probe(
    child: &mut Child,
    daemon: &Path,
    runner: &Path,
    port: u16,
    stopping: &AtomicBool,
) -> Result<(), ()> {
    let mut connection = connect_owned(child, daemon, runner, port, stopping)?;
    let deadline = connection.deadline;
    let mut sent = 0;
    while sent < REQUEST.len() {
        active(child, stopping, deadline)?;
        if let Some(count) = write_owned_request(
            child,
            (daemon, runner),
            connection.birth,
            &mut connection.stream,
            port,
            &REQUEST[sent..],
            stopping,
        )? {
            sent += count;
        } else {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    let stream = &mut connection.stream;
    let mut raw = Vec::new();
    let mut buffer = [0; 1024];
    loop {
        active(child, stopping, deadline)?;
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                require(raw.len() + count <= MAX_RAW)?;
                raw.extend_from_slice(&buffer[..count]);
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5))
            }
            Err(_) => return Err(()),
        }
    }
    active(child, stopping, deadline)?;
    group(
        connection.pid as i32,
        &path(daemon)?,
        &path(runner)?,
        connection.birth,
    )?;
    version_response(&raw)
}

fn line<'a>(raw: &'a [u8], at: &mut usize) -> Result<&'a [u8], ()> {
    let end = raw
        .get(*at..)
        .and_then(|v| v.windows(2).position(|v| v == b"\r\n"))
        .map(|v| *at + v)
        .ok_or(())?;
    let value = &raw[*at..end];
    *at = end + 2;
    Ok(value)
}
fn version_response(raw: &[u8]) -> Result<(), ()> {
    require(raw.len() <= MAX_RAW)?;
    let mut at = 0;
    let status = line(raw, &mut at)?;
    require(
        (status.starts_with(b"HTTP/1.1 200 ") || status.starts_with(b"HTTP/1.0 200 "))
            && status.iter().all(|b| (32..=126).contains(b)),
    )?;
    let mut names = Vec::new();
    let mut length = None;
    let mut chunked = false;
    loop {
        let header = line(raw, &mut at)?;
        require(at <= 8192)?;
        if header.is_empty() {
            break;
        }
        let colon = header.iter().position(|b| *b == b':').ok_or(())?;
        let name = header[..colon].to_ascii_lowercase();
        require(
            !name.is_empty()
                && name.iter().all(|b| b.is_ascii_alphanumeric() || *b == b'-')
                && !names.contains(&name),
        )?;
        let value = std::str::from_utf8(&header[colon + 1..])
            .map_err(|_| ())?
            .trim_matches([' ', '\t']);
        require(value.bytes().all(|b| (32..=126).contains(&b)))?;
        if name == b"content-length" {
            require(!value.is_empty() && value.bytes().all(|b| b.is_ascii_digit()))?;
            length = Some(value.parse::<usize>().map_err(|_| ())?);
        }
        if name == b"transfer-encoding" {
            require(value.eq_ignore_ascii_case("chunked"))?;
            chunked = true;
        }
        if name == b"content-encoding" {
            require(value.eq_ignore_ascii_case("identity"))?;
        }
        names.push(name);
    }
    require(!(chunked && length.is_some()))?;
    let body = if chunked {
        let mut body = Vec::new();
        loop {
            let size = line(raw, &mut at)?;
            require(!size.is_empty() && size.iter().all(u8::is_ascii_hexdigit))?;
            let size = usize::from_str_radix(std::str::from_utf8(size).map_err(|_| ())?, 16)
                .map_err(|_| ())?;
            require(size <= 4096 - body.len())?;
            if size == 0 {
                require(line(raw, &mut at)?.is_empty() && at == raw.len())?;
                break;
            }
            let end = at
                .checked_add(size)
                .filter(|end| *end <= raw.len())
                .ok_or(())?;
            body.extend_from_slice(&raw[at..end]);
            at = end;
            require(raw.get(at..at + 2) == Some(b"\r\n"))?;
            at += 2;
        }
        body
    } else {
        let body = raw.get(at..).ok_or(())?;
        require(body.len() <= 4096 && length.is_none_or(|length| length == body.len()))?;
        body.to_vec()
    };
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Version {
        version: String,
    }
    let value: Version = serde_json::from_slice(&body).map_err(|_| ())?;
    require(
        !value.version.is_empty()
            && value.version.len() <= 128
            && value.version.bytes().all(|b| (33..=126).contains(&b)),
    )
}

#[cfg(test)]
mod tests {
    #[test]
    fn incidental_tcp_roster_change_is_not_a_process_generation_change() {
        let mut before = [0; super::GROUP_WORDS];
        before[0] = 1;
        before[1..8].copy_from_slice(&[100, 10, 100, 1, 0, 0, 1]);
        let mut after = before;
        after[7] = 2;
        for field in 1..7 {
            let mut foreign = before;
            foreign[field] += 1;
            assert!(!super::same_process_group(&before, &foreign));
        }
        assert!(
            super::same_process_group(&before, &after),
            "an owned accept/close changed TCP count without changing the process generation"
        );
    }
    #[test]
    fn request_bytes_refuse_a_foreign_listener_after_startup() {
        use std::process::{Child, Command, Stdio};
        struct Original(Child);
        impl Drop for Original {
            fn drop(&mut self) {
                let _ = self.0.kill();
                self.0.wait().expect("original fixture wait");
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
        let mut original = Original(command.spawn().unwrap());
        let daemon = super::path(std::path::Path::new("/bin/sleep")).unwrap();
        let mut identity = [0; 4];
        assert_eq!(
            unsafe {
                super::malbit_owned_ollama_process_identity(
                    original.0.id() as i32,
                    daemon.as_ptr(),
                    identity.as_mut_ptr(),
                    4,
                )
            },
            1
        );
        let mut channel = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        assert!(
            super::write_owned_request(
                &mut original.0,
                (
                    std::path::Path::new("/bin/sleep"),
                    std::path::Path::new("/bin/cat")
                ),
                [identity[2], identity[3]],
                &mut channel,
                port,
                b"private request",
                &std::sync::atomic::AtomicBool::new(false)
            )
            .is_err(),
            "later request bytes reached an unproved listener"
        );
    }
    #[test]
    fn version_parser_accepts_bounded_content_length_and_chunked() {
        for raw in [b"HTTP/1.1 200 OK\r\nContent-Length: 19\r\n\r\n{\"version\":\"1.2.3\"}".as_slice(),
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n13\r\n{\"version\":\"1.2.3\"}\r\n0\r\n\r\n"] {
            assert!(super::version_response(raw).is_ok());
        }
    }
    #[test]
    fn version_parser_refuses_redirect_ambiguous_framing_and_invalid_json() {
        for raw in [b"HTTP/1.1 307 Redirect\r\n\r\n{\"version\":\"1.2.3\"}".as_slice(),
            b"HTTP/1.1 200 OK\r\nContent-Length: 19\r\nContent-Length: 19\r\n\r\n{\"version\":\"1.2.3\"}",
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 19\r\n\r\n{\"version\":\"1.2.3\"}",
            b"HTTP/1.1 200 OK\r\n\r\n{\"version\":\"\"}", b"HTTP/1.1 200 OK\r\n\r\n{\"version\":\"1\",\"extra\":1}",
            b"HTTP/1.1 200 OK\r\n\r\n{\"version\":\"1\",\"version\":\"2\"}"] {
            assert!(super::version_response(raw).is_err());
        }
    }
}
