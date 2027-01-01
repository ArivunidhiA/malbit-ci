//! Private sidecar-to-owned-Ollama byte transport. Every upstream write is
//! adjacent to a fresh native process/group/same-socket proof.
use super::ollama_startup_owned;
#[cfg(any(feature = "owned-ollama-control-candidate", test))]
use crate::{
    OLLAMA_BROKER_OPEN_STREAM, OLLAMA_BROKER_REFUSE_STREAM, OLLAMA_BROKER_TRANSFER_STREAM,
};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream};
use std::os::fd::AsRawFd;
#[cfg(any(feature = "owned-ollama-control-candidate", test))]
use std::os::fd::FromRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
#[cfg(test)]
use std::os::unix::net::UnixListener;
use std::os::unix::net::UnixStream;
#[cfg(any(feature = "owned-ollama-control-candidate", test))]
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Child;
#[cfg(any(feature = "owned-ollama-control-candidate", test))]
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

unsafe extern "C" {
    fn malbit_owned_ollama_unix_peer_pid(fd: i32, out: *mut i32) -> i32;
}
const MAX_CONNECTIONS: usize = 16;
const BUFFER_BYTES: usize = 64 * 1024;
// Matches the strict sidecar SDK's default read deadline; progress resets it,
// so a long, actively streaming generation has no short total deadline.
const NO_PROGRESS: Duration = Duration::from_secs(300);
// Explicit shutdown wakes the listener and streams. The shared stopping flag
// can also be set independently of the broker, so recheck it while idle.
const STOP_FLAG_CHECK: Duration = Duration::from_secs(1);

fn socket_event(fd: &impl AsRawFd, events: libc::c_short) -> libc::pollfd {
    libc::pollfd {
        fd: fd.as_raw_fd(),
        events,
        revents: 0,
    }
}

fn wait_for_socket_events(events: &mut [libc::pollfd], timeout: Duration) -> std::io::Result<()> {
    // Each caller keeps the owning socket descriptors alive for the wait.
    let timeout_ms = timeout.as_millis().clamp(1, i32::MAX as u128) as i32;
    let result = unsafe {
        libc::poll(
            events.as_mut_ptr(),
            events.len() as libc::nfds_t,
            timeout_ms,
        )
    };
    if result < 0 {
        let error = std::io::Error::last_os_error();
        if error.kind() != std::io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    if events
        .iter()
        .any(|event| event.revents & libc::POLLNVAL != 0)
    {
        return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
    }
    Ok(())
}

fn downstream_closed(stream: &UnixStream) -> Result<bool, ()> {
    let mut byte = 0_u8;
    let count = unsafe {
        libc::recv(
            stream.as_raw_fd(),
            (&mut byte as *mut u8).cast(),
            1,
            libc::MSG_PEEK | libc::MSG_DONTWAIT,
        )
    };
    if count >= 0 {
        return Ok(count == 0);
    }
    let error = std::io::Error::last_os_error();
    if error.kind() == std::io::ErrorKind::WouldBlock
        || error.kind() == std::io::ErrorKind::Interrupted
    {
        Ok(false)
    } else {
        Err(())
    }
}

fn no_progress_expired(last: Instant, now: Instant) -> bool {
    now.duration_since(last) >= NO_PROGRESS
}

struct Worker {
    cancel: Arc<AtomicBool>,
    downstream: UnixStream,
    upstream: Arc<Mutex<Option<TcpStream>>>,
    handle: JoinHandle<()>,
}

#[derive(Clone, Copy)]
enum ControlRole {
    #[cfg(any(feature = "owned-ollama-control-candidate", test))]
    Sidecar,
}

struct BrokerControl {
    shutdown: UnixStream,
    revoked: Arc<AtomicBool>,
    handle: JoinHandle<()>,
}

impl BrokerControl {
    fn stop(self) {
        self.revoked.store(true, Ordering::SeqCst);
        let _ = self.shutdown.shutdown(Shutdown::Both);
        let _ = self.handle.join();
    }
}

#[cfg(any(feature = "owned-ollama-control-candidate", test))]
fn reply_control(channel: &UnixStream, stream: Option<&UnixStream>) -> std::io::Result<()> {
    let mut marker = if stream.is_some() {
        OLLAMA_BROKER_TRANSFER_STREAM
    } else {
        OLLAMA_BROKER_REFUSE_STREAM
    };
    let mut io = libc::iovec {
        iov_base: (&mut marker as *mut u8).cast(),
        iov_len: 1,
    };
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    let mut ancillary = [0usize; 4];
    message.msg_iov = &mut io;
    message.msg_iovlen = 1;
    unsafe {
        if let Some(stream) = stream {
            let fd = stream.as_raw_fd();
            let size = std::mem::size_of_val(&fd) as u32;
            message.msg_control = ancillary.as_mut_ptr().cast();
            message.msg_controllen = libc::CMSG_SPACE(size);
            let header = message.msg_control.cast::<libc::cmsghdr>();
            (*header).cmsg_len = libc::CMSG_LEN(size);
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            std::ptr::write_unaligned(libc::CMSG_DATA(header).cast::<i32>(), fd);
        }
        match libc::sendmsg(channel.as_raw_fd(), &message, libc::MSG_DONTWAIT) {
            1 => Ok(()),
            -1 => Err(std::io::Error::last_os_error()),
            _ => Err(std::io::ErrorKind::WriteZero.into()),
        }
    }
}

struct WorkerSockets {
    downstream: UnixStream,
    upstream: Arc<Mutex<Option<TcpStream>>>,
}
impl Drop for WorkerSockets {
    fn drop(&mut self) {
        let _ = self.downstream.shutdown(Shutdown::Both);
        let upstream = match self.upstream.lock() {
            Ok(value) => value,
            Err(error) => error.into_inner(),
        };
        if let Some(stream) = upstream.as_ref() {
            let _ = stream.shutdown(Shutdown::Both);
        }
    }
}

struct PathListener {
    root: PathBuf,
    root_handle: File,
    root_identity: (u64, u64),
    socket: PathBuf,
    socket_identity: (u64, u64),
    listener: Mutex<Option<JoinHandle<()>>>,
    listener_wake: UnixStream,
    cleaned: AtomicBool,
}

pub(crate) struct OllamaBroker {
    pathname: Option<PathListener>,
    sidecar_control: Mutex<Option<BrokerControl>>,
    workers: Mutex<Vec<Worker>>,
    // Lock order is gate -> sidecar/ollama owner. Retirement takes this gate
    // before an original Child lock; streams never hold an owner while idle.
    gate: Mutex<()>,
    closed: AtomicBool,
    paused: AtomicBool,
    failed: AtomicBool,
    stopping: Arc<AtomicBool>,
    sidecar_failed: Arc<AtomicBool>,
    sidecar: Arc<Mutex<Option<Child>>>,
    ollama: Arc<Mutex<Option<Child>>>,
    daemon: PathBuf,
    runner: PathBuf,
    port: u16,
    #[cfg(test)]
    peer_wait_observed: Mutex<Option<std::sync::mpsc::Sender<()>>>,
}

impl OllamaBroker {
    pub(crate) fn start(
        sidecar: Arc<Mutex<Option<Child>>>,
        ollama: Arc<Mutex<Option<Child>>>,
        stopping: Arc<AtomicBool>,
        sidecar_failed: Arc<AtomicBool>,
        port: u16,
        daemon: PathBuf,
        runner: PathBuf,
    ) -> Result<Arc<Self>, String> {
        Self::start_with_transport(
            sidecar,
            ollama,
            stopping,
            sidecar_failed,
            port,
            (daemon, runner),
            cfg!(feature = "owned-ollama-control-candidate"),
        )
    }

    fn start_with_transport(
        sidecar: Arc<Mutex<Option<Child>>>,
        ollama: Arc<Mutex<Option<Child>>>,
        stopping: Arc<AtomicBool>,
        sidecar_failed: Arc<AtomicBool>,
        port: u16,
        executables: (PathBuf, PathBuf),
        inherited_only: bool,
    ) -> Result<Arc<Self>, String> {
        let (daemon, runner) = executables;
        if port <= 1024 || port == 11434 || !daemon.is_absolute() || !runner.is_absolute() {
            return Err("invalid owned Ollama broker endpoint".into());
        }
        let build = |pathname| {
            Arc::new(Self {
                pathname,
                sidecar_control: Mutex::new(None),
                workers: Mutex::new(Vec::new()),
                gate: Mutex::new(()),
                closed: AtomicBool::new(false),
                paused: AtomicBool::new(true),
                failed: AtomicBool::new(false),
                stopping,
                sidecar_failed,
                sidecar,
                ollama,
                daemon,
                runner,
                port,
                #[cfg(test)]
                peer_wait_observed: Mutex::new(None),
            })
        };
        if inherited_only {
            return Ok(build(None));
        }
        let root =
            Path::new("/private/tmp").join(format!("malbit-ob-{}", uuid::Uuid::new_v4().simple()));
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .map_err(|e| e.to_string())?;
        let socket = root.join("s");
        let prepared = (|| {
            if root.canonicalize().map_err(|e| e.to_string())? != root {
                return Err("broker root is not canonical".to_string());
            }
            let root_handle = OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY | libc::O_CLOEXEC)
                .open(&root)
                .map_err(|e| e.to_string())?;
            let listener =
                crate::platform::ipc::bind_owner_socket(&socket).map_err(|e| e.to_string())?;
            listener.set_nonblocking(true).map_err(|e| e.to_string())?;
            let (listener_wake, wake) = UnixStream::pair().map_err(|e| e.to_string())?;
            let r = root_handle.metadata().map_err(|e| e.to_string())?;
            let s = fs::symlink_metadata(&socket).map_err(|e| e.to_string())?;
            let broker = build(Some(PathListener {
                root: root.clone(),
                root_handle,
                root_identity: (r.dev(), r.ino()),
                socket: socket.clone(),
                socket_identity: (s.dev(), s.ino()),
                listener: Mutex::new(None),
                listener_wake,
                cleaned: AtomicBool::new(false),
            }));
            let weak = Arc::downgrade(&broker);
            let handle = std::thread::Builder::new()
                .name("ollama-broker".into())
                .spawn(move || loop {
                    let mut events = [
                        socket_event(&listener, libc::POLLIN),
                        socket_event(&wake, libc::POLLIN),
                    ];
                    let ready = wait_for_socket_events(&mut events, STOP_FLAG_CHECK);
                    let Some(broker) = weak.upgrade() else {
                        return;
                    };
                    if broker.closed.load(Ordering::SeqCst)
                        || broker.stopping.load(Ordering::SeqCst)
                        || events[1].revents != 0
                    {
                        return;
                    }
                    if ready.is_err() || events[0].revents & (libc::POLLERR | libc::POLLHUP) != 0 {
                        broker.failed.store(true, Ordering::SeqCst);
                        return;
                    }
                    if events[0].revents & libc::POLLIN == 0 {
                        continue;
                    }
                    match listener.accept() {
                        Ok((stream, _)) => {
                            broker.accept(stream);
                        }
                        Err(e)
                            if matches!(
                                e.kind(),
                                std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                            ) => {}
                        Err(_) => {
                            broker.failed.store(true, Ordering::SeqCst);
                            return;
                        }
                    }
                })
                .map_err(|e| e.to_string())?;
            *broker
                .pathname
                .as_ref()
                .expect("pathname transport initialized")
                .listener
                .lock()
                .map_err(|_| "broker listener lock poisoned")? = Some(handle);
            Ok(broker)
        })();
        // A failed setup leaves its fresh private namespace for inspection;
        // never unlink a name whose final ownership was not admitted.
        prepared
    }

    pub(crate) fn socket_path(&self) -> Option<&Path> {
        self.pathname.as_ref().map(|state| state.socket.as_path())
    }

    #[cfg(any(feature = "owned-ollama-control-candidate", test))]
    pub(crate) fn prepare_control(command: &mut Command) -> std::io::Result<UnixStream> {
        let (parent, child) = UnixStream::pair()?;
        let descriptor = unsafe { libc::fcntl(child.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 10) };
        if descriptor < 0 {
            return Err(std::io::Error::last_os_error());
        }
        let inherited = unsafe { UnixStream::from_raw_fd(descriptor) };
        command.env("MALBIT_OLLAMA_BROKER_CONTROL_FD", descriptor.to_string());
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
        Ok(parent)
    }

    #[cfg(any(feature = "owned-ollama-control-candidate", test))]
    pub(crate) fn bind_sidecar_control(
        self: &Arc<Self>,
        channel: UnixStream,
        child: &Child,
    ) -> std::io::Result<()> {
        self.bind_control(channel, child, ControlRole::Sidecar)
    }

    #[cfg(any(feature = "owned-ollama-control-candidate", test))]
    fn bind_control(
        self: &Arc<Self>,
        mut channel: UnixStream,
        child: &Child,
        role: ControlRole,
    ) -> std::io::Result<()> {
        let pid = child.id();
        let shutdown = channel.try_clone()?;
        let no_sigpipe: libc::c_int = 1;
        if unsafe {
            libc::setsockopt(
                channel.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_NOSIGPIPE,
                (&no_sigpipe as *const libc::c_int).cast(),
                std::mem::size_of_val(&no_sigpipe) as _,
            )
        } < 0
        {
            return Err(std::io::Error::last_os_error());
        }
        let mut slot = match role {
            ControlRole::Sidecar => &self.sidecar_control,
        }
        .lock()
        .map_err(|_| std::io::Error::other("control lock poisoned"))?;
        if self.closed.load(Ordering::SeqCst) || self.stopping.load(Ordering::SeqCst) {
            return Err(std::io::ErrorKind::NotConnected.into());
        }
        if let Some(prior) = slot.take() {
            prior.stop();
        }
        let revoked = Arc::new(AtomicBool::new(false));
        let worker_revoked = Arc::clone(&revoked);
        let weak = Arc::downgrade(self);
        let handle = std::thread::Builder::new()
            .name("ollama-broker-control".into())
            .spawn(move || {
                let mut request = [0];
                while channel.read_exact(&mut request).is_ok()
                    && request == [OLLAMA_BROKER_OPEN_STREAM]
                {
                    let Some(broker) = weak.upgrade() else {
                        break;
                    };
                    if worker_revoked.load(Ordering::SeqCst) || broker.closed.load(Ordering::SeqCst)
                    {
                        break;
                    }
                    let Ok((server, client)) = UnixStream::pair() else {
                        break;
                    };
                    let mut reply = None;
                    // Wait for spawn publication without holding the retirement gate.
                    if broker
                        .wait_for_peer(pid, &worker_revoked, Some((role, &worker_revoked)))
                        .is_ok()
                    {
                        let deadline = Instant::now() + Duration::from_millis(500);
                        if let Ok(_gate) = broker.worker_gate(&worker_revoked, Some(deadline)) {
                            let _ =
                                broker.with_stream_peer(pid, Some((role, &worker_revoked)), || {
                                    if broker
                                        .spawn_stream(
                                            server,
                                            pid,
                                            Some((role, Arc::clone(&worker_revoked))),
                                        )
                                        .is_ok()
                                    {
                                        reply = Some(reply_control(&channel, Some(&client)));
                                    }
                                    Ok(())
                                });
                        }
                    }
                    if reply
                        .unwrap_or_else(|| reply_control(&channel, None))
                        .is_err()
                    {
                        break;
                    }
                }
                worker_revoked.store(true, Ordering::SeqCst);
                let _ = channel.shutdown(Shutdown::Both);
            })?;
        *slot = Some(BrokerControl {
            shutdown,
            revoked,
            handle,
        });
        Ok(())
    }

    fn peer_guard(&self, pid: u32) -> Result<MutexGuard<'_, Option<Child>>, ()> {
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            if self.closed.load(Ordering::SeqCst)
                || self.failed.load(Ordering::SeqCst)
                || self.paused.load(Ordering::SeqCst)
                || self.stopping.load(Ordering::SeqCst)
                || self.sidecar_failed.load(Ordering::SeqCst)
                || Instant::now() >= deadline
            {
                return Err(());
            }
            match self.sidecar.try_lock() {
                Ok(mut slot) => {
                    if self.sidecar_failed.load(Ordering::SeqCst) {
                        return Err(());
                    }
                    let child = slot.as_mut().ok_or(())?;
                    if child.id() != pid || child.try_wait().map_err(|_| ())?.is_some() {
                        return Err(());
                    }
                    return Ok(slot);
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    #[cfg(test)]
                    if let Ok(mut observed) = self.peer_wait_observed.lock() {
                        if let Some(observed) = observed.take() {
                            let _ = observed.send(());
                        }
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => return Err(()),
            }
        }
    }

    fn with_peer<T>(&self, pid: u32, action: impl FnOnce() -> Result<T, ()>) -> Result<T, ()> {
        if self.closed.load(Ordering::SeqCst)
            || self.failed.load(Ordering::SeqCst)
            || self.paused.load(Ordering::SeqCst)
            || self.stopping.load(Ordering::SeqCst)
        {
            return Err(());
        }
        let _peer = self.peer_guard(pid)?;
        action()
    }

    fn with_stream_peer<T>(
        &self,
        pid: u32,
        control: Option<(ControlRole, &AtomicBool)>,
        action: impl FnOnce() -> Result<T, ()>,
    ) -> Result<T, ()> {
        let Some(control) = control else {
            return self.with_peer(pid, action);
        };
        match control.0 {
            #[cfg(any(feature = "owned-ollama-control-candidate", test))]
            ControlRole::Sidecar => {
                let _peer = self.peer_guard(pid)?;
                if self.cancelled(control.1) {
                    return Err(());
                }
                action()
            }
        }
    }

    fn wait_for_peer(
        &self,
        pid: u32,
        cancel: &AtomicBool,
        control: Option<(ControlRole, &AtomicBool)>,
    ) -> Result<(), ()> {
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            if self.cancelled(cancel) || Instant::now() >= deadline {
                return Err(());
            }
            if self.with_stream_peer(pid, control, || Ok(())).is_ok() {
                return Ok(());
            }
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn accept(self: &Arc<Self>, stream: UnixStream) {
        if crate::platform::ipc::require_current_user_peer(&stream).is_err() {
            return;
        }
        let mut peer = 0;
        if unsafe { malbit_owned_ollama_unix_peer_pid(stream.as_raw_fd(), &mut peer) } != 1
            || peer <= 0
        {
            return;
        }
        let Ok(_gate) = self.gate.lock() else {
            self.failed.store(true, Ordering::SeqCst);
            return;
        };
        if self.closed.load(Ordering::SeqCst)
            || self.paused.load(Ordering::SeqCst)
            || self.stopping.load(Ordering::SeqCst)
        {
            return;
        }
        let _ = self.spawn_stream(stream, peer as u32, None);
    }

    fn spawn_stream(
        self: &Arc<Self>,
        stream: UnixStream,
        peer: u32,
        control: Option<(ControlRole, Arc<AtomicBool>)>,
    ) -> Result<(), ()> {
        let mut workers = self.workers.lock().map_err(|_| {
            self.failed.store(true, Ordering::SeqCst);
        })?;
        let mut index = 0;
        while index < workers.len() {
            if workers[index].handle.is_finished() {
                if workers.swap_remove(index).handle.join().is_err() {
                    self.failed.store(true, Ordering::SeqCst);
                }
            } else {
                index += 1;
            }
        }
        if workers.len() >= MAX_CONNECTIONS {
            return Err(());
        }
        stream.set_nonblocking(true).map_err(|_| ())?;
        let downstream = stream.try_clone().map_err(|_| ())?;
        let worker_downstream = stream.try_clone().map_err(|_| ())?;
        let cancel = Arc::new(AtomicBool::new(false));
        let upstream = Arc::new(Mutex::new(None));
        let worker_cancel = Arc::clone(&cancel);
        let worker_upstream = Arc::clone(&upstream);
        let broker = Arc::clone(self);
        let handle = std::thread::Builder::new()
            .name("ollama-broker-stream".into())
            .spawn(move || {
                let _sockets = WorkerSockets {
                    downstream: worker_downstream,
                    upstream: Arc::clone(&worker_upstream),
                };
                let _ = broker.pump(
                    stream,
                    peer,
                    &worker_cancel,
                    &worker_upstream,
                    control
                        .as_ref()
                        .map(|(role, revoked)| (*role, revoked.as_ref())),
                );
            })
            .map_err(|_| {
                self.failed.store(true, Ordering::SeqCst);
            })?;
        workers.push(Worker {
            cancel,
            downstream,
            upstream,
            handle,
        });
        Ok(())
    }

    fn cancelled(&self, cancel: &AtomicBool) -> bool {
        cancel.load(Ordering::SeqCst)
            || self.closed.load(Ordering::SeqCst)
            || self.paused.load(Ordering::SeqCst)
            || self.failed.load(Ordering::SeqCst)
            || self.stopping.load(Ordering::SeqCst)
    }

    fn worker_gate(
        &self,
        cancel: &AtomicBool,
        deadline: Option<Instant>,
    ) -> Result<MutexGuard<'_, ()>, ()> {
        loop {
            if self.cancelled(cancel) || deadline.is_some_and(|deadline| Instant::now() >= deadline)
            {
                return Err(());
            }
            match self.gate.try_lock() {
                Ok(guard) => return Ok(guard),
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(5))
                }
                Err(_) => return Err(()),
            }
        }
    }

    fn pump(
        &self,
        mut downstream: UnixStream,
        peer: u32,
        cancel: &AtomicBool,
        registration: &Mutex<Option<TcpStream>>,
        control: Option<(ControlRole, &AtomicBool)>,
    ) -> Result<(), ()> {
        // Initial and recovery spawn publish the original Child immediately
        // after spawn admission. Wait only for that exact peer, before connect.
        self.wait_for_peer(peer, cancel, control).map_err(|_| {
            #[cfg(test)]
            eprintln!("broker refusal: initial peer");
        })?;
        let mut connection = {
            let _gate = self.worker_gate(cancel, None)?;
            if self.cancelled(cancel) {
                return Err(());
            }
            self.with_stream_peer(peer, control, || {
                let mut slot = self.ollama.try_lock().map_err(|_| {
                    #[cfg(test)]
                    eprintln!("broker refusal: connect owner lock");
                })?;
                let child = slot.as_mut().ok_or(())?;
                let connection = ollama_startup_owned::connect_owned(
                    child,
                    &self.daemon,
                    &self.runner,
                    self.port,
                    &self.stopping,
                )?;
                *registration.lock().map_err(|_| ())? =
                    Some(connection.stream.try_clone().map_err(|_| ())?);
                Ok(connection)
            })
            .map_err(|_| {
                #[cfg(test)]
                eprintln!("broker refusal: initial owned connection");
            })?
        };
        let mut request = Vec::with_capacity(BUFFER_BYTES);
        let mut response = Vec::with_capacity(BUFFER_BYTES);
        let mut server_eof = false;
        let mut first_write = true;
        let mut last_progress = Instant::now();
        loop {
            if self.cancelled(cancel)
                || control.is_some_and(|(_, revoked)| revoked.load(Ordering::SeqCst))
            {
                #[cfg(test)]
                eprintln!("broker refusal: generation cancelled");
                return Err(());
            }
            if downstream_closed(&downstream).map_err(|_| {
                #[cfg(test)]
                eprintln!("broker refusal: downstream peek");
            })? {
                #[cfg(test)]
                eprintln!("broker completion: downstream closed");
                let _ = connection.stream.shutdown(Shutdown::Both);
                return Ok(());
            }
            if no_progress_expired(last_progress, Instant::now()) {
                return Err(());
            }
            let mut progressed = false;
            if request.is_empty() {
                let mut block = [0; BUFFER_BYTES];
                match downstream.read(&mut block) {
                    Ok(0) => {
                        #[cfg(test)]
                        eprintln!("broker completion: downstream EOF read");
                        let _ = connection.stream.shutdown(Shutdown::Both);
                        return Ok(());
                    }
                    Ok(count) => {
                        request.extend_from_slice(&block[..count]);
                        progressed = true;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(_error) => {
                        #[cfg(test)]
                        eprintln!("broker refusal: downstream I/O {:?}", _error.kind());
                        return Err(());
                    }
                }
            }
            if !request.is_empty() {
                let _gate = self.worker_gate(cancel, None)?;
                if self.cancelled(cancel) {
                    return Err(());
                }
                let written = self
                    .with_stream_peer(peer, control, || {
                        let mut slot = self.ollama.try_lock().map_err(|_| {
                            #[cfg(test)]
                            eprintln!("broker refusal: write owner lock");
                        })?;
                        let child = slot
                            .as_mut()
                            .filter(|c| c.id() == connection.pid)
                            .ok_or(())?;
                        ollama_startup_owned::write_owned_request(
                            child,
                            (&self.daemon, &self.runner),
                            connection.birth,
                            &mut connection.stream,
                            self.port,
                            &request,
                            &self.stopping,
                        )
                        .map_err(|_| {
                            #[cfg(test)]
                            eprintln!("broker refusal: native write proof");
                        })
                    })
                    .map_err(|_| {
                        #[cfg(test)]
                        eprintln!("broker refusal: request role/write");
                    })?;
                if let Some(count) = written {
                    request.drain(..count);
                    progressed = true;
                    first_write = false;
                } else if first_write && Instant::now() >= connection.deadline {
                    #[cfg(test)]
                    eprintln!("broker refusal: initial owned socket publication deadline");
                    return Err(());
                }
            }
            if !server_eof && response.is_empty() {
                let mut block = [0; BUFFER_BYTES];
                match connection.stream.read(&mut block) {
                    Ok(0) => {
                        server_eof = true;
                    }
                    Ok(count) => {
                        #[cfg(test)]
                        eprintln!("broker read {count} upstream response bytes");
                        response.extend_from_slice(&block[..count]);
                        progressed = true;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(_error) => {
                        #[cfg(test)]
                        eprintln!("broker refusal: upstream read {:?}", _error.kind());
                        return Err(());
                    }
                }
            }
            if !response.is_empty() {
                match self
                    .with_stream_peer(peer, control, || Ok(downstream.write(&response)))
                    .map_err(|_| {
                        #[cfg(test)]
                        eprintln!("broker refusal: response peer");
                    })? {
                    Ok(0) => return Err(()),
                    Ok(count) => {
                        #[cfg(test)]
                        eprintln!("broker forwarded {count} downstream response bytes");
                        response.drain(..count);
                        progressed = true;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {}
                    Err(_error) => {
                        #[cfg(test)]
                        eprintln!("broker refusal: downstream I/O {:?}", _error.kind());
                        return Err(());
                    }
                }
            }
            // An upstream close ends this tunnel after all response bytes drain.
            // The SDK opens a freshly proved upstream connection for reconnects.
            if server_eof && response.is_empty() {
                #[cfg(test)]
                eprintln!("broker completion: upstream EOF");
                let _ = downstream.shutdown(Shutdown::Both);
                return Ok(());
            }
            if progressed {
                last_progress = Instant::now();
            } else if !request.is_empty() {
                // The native write proof can be pending on a writable TCP fd.
                // A bounded retry avoids spinning on that readiness signal.
                std::thread::sleep(Duration::from_millis(5));
            } else {
                let downstream_events = libc::POLLIN
                    | if response.is_empty() {
                        0
                    } else {
                        libc::POLLOUT
                    };
                let mut upstream_event = socket_event(&connection.stream, libc::POLLIN);
                if !response.is_empty() {
                    // Poll ignores negative descriptors. Read upstream only
                    // after the buffered response can be drained downstream.
                    upstream_event.fd = -1;
                }
                let mut events = [socket_event(&downstream, downstream_events), upstream_event];
                let timeout = NO_PROGRESS
                    .saturating_sub(last_progress.elapsed())
                    .min(STOP_FLAG_CHECK);
                wait_for_socket_events(&mut events, timeout).map_err(|_error| {
                    #[cfg(test)]
                    eprintln!("broker refusal: socket poll {:?}", _error.kind());
                })?;
            }
        }
    }

    fn cancel_connections(&self) -> Result<(), String> {
        self.paused.store(true, Ordering::SeqCst);
        let workers = std::mem::take(
            &mut *self
                .workers
                .lock()
                .map_err(|_| "broker worker lock poisoned")?,
        );
        for worker in workers.iter() {
            worker.cancel.store(true, Ordering::SeqCst);
            let _ = worker.downstream.shutdown(Shutdown::Both);
            let upstream = match worker.upstream.lock() {
                Ok(upstream) => upstream,
                Err(error) => {
                    self.failed.store(true, Ordering::SeqCst);
                    error.into_inner()
                }
            };
            if let Some(stream) = upstream.as_ref() {
                let _ = stream.shutdown(Shutdown::Both);
            }
        }
        for worker in workers {
            if worker.handle.join().is_err() {
                self.failed.store(true, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    pub(crate) fn retirement_gate(&self) -> Result<MutexGuard<'_, ()>, String> {
        let guard = self.owner_gate()?;
        self.cancel_connections()?;
        Ok(guard)
    }

    pub(crate) fn owner_gate(&self) -> Result<MutexGuard<'_, ()>, String> {
        self.gate
            .lock()
            .map_err(|_| "broker owner gate poisoned".into())
    }

    pub(crate) fn cancel_generation(&self) -> Result<(), String> {
        self.cancel_connections()
    }

    pub(crate) fn resume_generation(&self) -> Result<(), String> {
        if self.failed.load(Ordering::SeqCst) || self.closed.load(Ordering::SeqCst) {
            return Err("failed broker cannot admit another generation".into());
        }
        self.paused.store(false, Ordering::SeqCst);
        Ok(())
    }

    pub(crate) fn shutdown(&self) -> Result<(), String> {
        self.closed.store(true, Ordering::SeqCst);
        for slot in [&self.sidecar_control] {
            if let Some(control) = slot
                .lock()
                .map_err(|_| "broker control lock poisoned")?
                .take()
            {
                control.stop();
            }
        }
        if let Some(pathname) = &self.pathname {
            let _ = pathname.listener_wake.shutdown(Shutdown::Write);
        }
        {
            let _gate = self.retirement_gate()?;
        }
        if let Some(pathname) = &self.pathname {
            if let Some(handle) = pathname
                .listener
                .lock()
                .map_err(|_| "broker listener lock poisoned")?
                .take()
            {
                if handle.join().is_err() {
                    self.failed.store(true, Ordering::SeqCst);
                }
            }
        }
        let workers = std::mem::take(
            &mut *self
                .workers
                .lock()
                .map_err(|_| "broker worker lock poisoned")?,
        );
        for worker in workers {
            if worker.handle.join().is_err() {
                self.failed.store(true, Ordering::SeqCst);
            }
        }
        if self.failed.load(Ordering::SeqCst) {
            eprintln!("[tauri] Ollama broker stopped after a worker failure");
        }
        let Some(pathname) = &self.pathname else {
            return Ok(());
        };
        if pathname.cleaned.load(Ordering::SeqCst) {
            let absent = |path: &Path| {
                matches!(fs::symlink_metadata(path), Err(error)
                if error.kind() == std::io::ErrorKind::NotFound)
            };
            return if absent(&pathname.root) && absent(&pathname.socket) {
                Ok(())
            } else {
                Err("cleaned broker namespace was replaced".into())
            };
        }
        let held = pathname.root_handle.metadata().map_err(|e| e.to_string())?;
        let root = fs::symlink_metadata(&pathname.root).map_err(|e| e.to_string())?;
        let socket = fs::symlink_metadata(&pathname.socket).map_err(|e| e.to_string())?;
        if (held.dev(), held.ino()) != pathname.root_identity
            || (root.dev(), root.ino()) != pathname.root_identity
            || root.uid() != unsafe { libc::geteuid() }
            || root.mode() & 0o777 != 0o700
            || (socket.dev(), socket.ino()) != pathname.socket_identity
            || socket.uid() != unsafe { libc::geteuid() }
            || socket.mode() & 0o777 != 0o600
        {
            return Err("broker namespace changed; cleanup retained".into());
        }
        fs::remove_file(&pathname.socket).map_err(|e| e.to_string())?;
        fs::remove_dir(&pathname.root).map_err(|e| e.to_string())?;
        pathname.cleaned.store(true, Ordering::SeqCst);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "owned-ollama-control-candidate")]
    #[test]
    fn strict_candidate_start_has_no_pathname_namespace() {
        let broker = OllamaBroker::start(
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            63269,
            PathBuf::from("/bin/sleep"),
            PathBuf::from("/bin/cat"),
        )
        .unwrap();
        assert!(broker.pathname.is_none());
        assert!(broker.socket_path().is_none());
        broker.shutdown().unwrap();
        broker.shutdown().unwrap();
    }

    fn empty_broker() -> Arc<OllamaBroker> {
        OllamaBroker::start_with_transport(
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            63269,
            (PathBuf::from("/bin/sleep"), PathBuf::from("/bin/cat")),
            false,
        )
        .unwrap()
    }
    #[test]
    fn inherited_control_waits_for_ordinary_owner_gate_contention() {
        let broker = empty_broker();
        let (parent, mut client) = UnixStream::pair().unwrap();
        let mut child = Command::new("/bin/sleep").arg("30").spawn().unwrap();
        broker.bind_sidecar_control(parent, &child).unwrap();
        *broker.sidecar.lock().unwrap() = Some(child);
        broker.resume_generation().unwrap();

        let gate = broker.owner_gate().unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        client.write_all(&[OLLAMA_BROKER_OPEN_STREAM]).unwrap();
        let mut marker = [0];
        let prolonged = client.read_exact(&mut marker).map(|()| marker);

        broker.cancel_generation().unwrap();
        client.write_all(&[OLLAMA_BROKER_OPEN_STREAM]).unwrap();
        let paused = client.read_exact(&mut marker).map(|()| marker);
        broker.resume_generation().unwrap();

        client
            .set_read_timeout(Some(Duration::from_millis(100)))
            .unwrap();
        client.write_all(&[OLLAMA_BROKER_OPEN_STREAM]).unwrap();
        let while_held = client.read(&mut marker);
        drop(gate);
        let reply = if while_held.is_err() {
            client
                .set_read_timeout(Some(Duration::from_secs(1)))
                .unwrap();
            client.read_exact(&mut marker)
        } else {
            Ok(())
        };

        broker.shutdown().unwrap();
        child = broker.sidecar.lock().unwrap().take().unwrap();
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(prolonged.unwrap(), [OLLAMA_BROKER_REFUSE_STREAM]);
        assert_eq!(paused.unwrap(), [OLLAMA_BROKER_REFUSE_STREAM]);
        assert!(
            matches!(
                while_held,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
                    || error.kind() == std::io::ErrorKind::TimedOut
            ),
            "control replied before the owner gate was released: {marker:?}"
        );
        reply.unwrap();
        assert_eq!(marker, [OLLAMA_BROKER_TRANSFER_STREAM]);
    }

    #[test]
    fn cancellation_joins_every_worker_despite_poisoned_upstream_lock() {
        let broker = empty_broker();
        broker.resume_generation().unwrap();
        let joined = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let _gate = broker.owner_gate().unwrap();
        for poison in [true, false] {
            let (downstream, _other) = UnixStream::pair().unwrap();
            let upstream = Arc::new(Mutex::new(None));
            if poison {
                let cloned = Arc::clone(&upstream);
                assert!(std::thread::spawn(move || {
                    let _guard = cloned.lock().unwrap();
                    panic!("inert poison");
                })
                .join()
                .is_err());
            }
            let cancel = Arc::new(AtomicBool::new(false));
            let worker_cancel = Arc::clone(&cancel);
            let finished = Arc::clone(&joined);
            let worker_broker = Arc::clone(&broker);
            let handle = std::thread::spawn(move || {
                assert!(worker_broker.worker_gate(&worker_cancel, None).is_err());
                finished.fetch_add(1, Ordering::SeqCst);
            });
            broker.workers.lock().unwrap().push(Worker {
                cancel,
                downstream,
                upstream,
                handle,
            });
        }
        broker.cancel_generation().unwrap();
        assert_eq!(joined.load(Ordering::SeqCst), 2);
        assert!(broker.workers.lock().unwrap().is_empty());
        drop(_gate);
        // The failure rejects new traffic, while known terminal closure still
        // permits safe app shutdown after every original worker was joined.
        assert!(broker.resume_generation().is_err());
        broker.shutdown().unwrap();
    }
    #[test]
    fn stalled_transfer_has_a_progress_deadline_and_detects_disconnected_client() {
        let last = Instant::now();
        assert!(!no_progress_expired(last, last + Duration::from_secs(299)));
        assert!(no_progress_expired(last, last + Duration::from_secs(300)));
        let (stream, client) = UnixStream::pair().unwrap();
        assert!(!downstream_closed(&stream).unwrap());
        drop(client);
        assert!(downstream_closed(&stream).unwrap());
    }
    #[test]
    fn namespace_replacement_cannot_masquerade_as_completed_cleanup() {
        use std::os::unix::fs::symlink;
        let broker = empty_broker();
        broker.shutdown().unwrap();
        symlink("missing-target", &broker.pathname.as_ref().unwrap().root).unwrap();
        assert!(broker.shutdown().is_err());
        fs::remove_file(&broker.pathname.as_ref().unwrap().root).unwrap();
        let broker = empty_broker();
        fs::remove_file(&broker.pathname.as_ref().unwrap().socket).unwrap();
        symlink("missing-target", &broker.pathname.as_ref().unwrap().socket).unwrap();
        assert!(broker.shutdown().is_err());
        fs::remove_file(&broker.pathname.as_ref().unwrap().socket).unwrap();
        fs::remove_dir(&broker.pathname.as_ref().unwrap().root).unwrap();
    }
    #[test]
    fn supervisor_peer_lock_contention_waits_for_the_same_original() {
        let broker = empty_broker();
        broker.resume_generation().unwrap();
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        *broker.sidecar.lock().unwrap() = Some(child);
        let (observed, busy) = std::sync::mpsc::channel();
        *broker.peer_wait_observed.lock().unwrap() = Some(observed);
        let owner = broker.sidecar.lock().unwrap();
        let waiting = Arc::clone(&broker);
        let request = std::thread::spawn(move || waiting.peer_guard(pid).is_ok());
        let observed_contention = busy.recv_timeout(Duration::from_secs(1)).is_ok();
        drop(owner);
        let accepted = request.join().unwrap();
        child = broker.sidecar.lock().unwrap().take().unwrap();
        let _ = child.kill();
        child.wait().unwrap();
        broker.shutdown().unwrap();
        assert!(
            observed_contention && accepted,
            "ordinary owner observation rejected the original peer"
        );
    }
    #[test]
    fn held_peer_guard_blocks_retirement_until_the_write_boundary_ends() {
        let broker = empty_broker();
        broker.resume_generation().unwrap();
        let mut command = std::process::Command::new("/bin/sleep");
        command.arg("30");
        let child = command.spawn().unwrap();
        let pid = child.id();
        *broker.sidecar.lock().unwrap() = Some(child);
        let peer = broker.peer_guard(pid).unwrap();
        let (started, start) = std::sync::mpsc::channel();
        let (completed, complete) = std::sync::mpsc::channel();
        let sidecar = Arc::clone(&broker.sidecar);
        let retirement = std::thread::spawn(move || {
            started.send(()).unwrap();
            let original = sidecar.lock().unwrap().take().unwrap();
            completed.send(original).unwrap();
        });
        start.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(matches!(
            complete.try_recv(),
            Err(std::sync::mpsc::TryRecvError::Empty)
        ));
        drop(peer);
        let mut original = complete.recv_timeout(Duration::from_secs(1)).unwrap();
        retirement.join().unwrap();
        let _ = original.kill();
        original.wait().unwrap();
        broker.shutdown().unwrap();
    }
    #[test]
    fn custody_retained_sidecar_failure_revokes_an_existing_peer() {
        let broker = empty_broker();
        broker.resume_generation().unwrap();
        let mut child = std::process::Command::new("/bin/sleep")
            .arg("30")
            .spawn()
            .unwrap();
        let pid = child.id();
        *broker.sidecar.lock().unwrap() = Some(child);
        assert!(broker.peer_guard(pid).is_ok());
        broker.sidecar_failed.store(true, Ordering::SeqCst);
        assert!(broker.peer_guard(pid).is_err());
        assert!(broker.with_peer(pid, || Ok(())).is_err());
        child = broker.sidecar.lock().unwrap().take().unwrap();
        let _ = child.kill();
        child.wait().unwrap();
        broker.shutdown().unwrap();
    }
    #[test]
    fn foreign_peer_cannot_take_a_worker_slot_while_awaiting_authority() {
        let broker = empty_broker();
        broker.resume_generation().unwrap();
        let path = broker.pathname.as_ref().unwrap().root.join("peer");
        let listener = UnixListener::bind(&path).unwrap();
        let _caller = UnixStream::connect(&path).unwrap();
        let (incoming, _) = listener.accept().unwrap();
        broker.accept(incoming);
        let allocated = broker.workers.lock().unwrap().len();
        drop(listener);
        fs::remove_file(path).unwrap();
        broker.shutdown().unwrap();
        assert_eq!(allocated, 0);
    }
    #[test]
    fn unix_peer_must_be_the_held_sidecar_process() {
        let broker = empty_broker();
        broker.resume_generation().unwrap();
        let mut stream = UnixStream::connect(broker.socket_path().unwrap()).unwrap();
        // On macOS setting SO_RCVTIMEO after the broker rejects the peer
        // can return EINVAL. Polling also handles an already closed peer.
        let mut events = [socket_event(&stream, libc::POLLIN)];
        wait_for_socket_events(&mut events, Duration::from_secs(2)).unwrap();
        assert_ne!(events[0].revents & (libc::POLLIN | libc::POLLHUP), 0);
        let mut byte = [0];
        assert_eq!(stream.read(&mut byte).unwrap(), 0);
        broker.shutdown().unwrap();
    }
    fn publish_marker(marker: &Path, contents: impl AsRef<[u8]>) {
        // The parent treats existence as readiness. Publish only complete data.
        let pending = marker.with_extension("pending");
        fs::write(&pending, contents).unwrap();
        fs::rename(&pending, marker).unwrap();
    }

    #[test]
    #[ignore = "silent original-owned broker fixture helper"]
    fn broker_fixture_process() {
        let mode = std::env::var("MALBIT_BROKER_FIXTURE_MODE").unwrap();
        let marker = PathBuf::from(std::env::var_os("MALBIT_BROKER_FIXTURE_MARKER").unwrap());
        if mode == "http" {
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            publish_marker(&marker, listener.local_addr().unwrap().port().to_string());
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                eprintln!("HTTP fixture accepted broker connection");
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut header = Vec::new();
                let mut byte = [0];
                while !header.ends_with(b"\r\n\r\n") {
                    assert!(header.len() < 8192);
                    stream.read_exact(&mut byte).unwrap();
                    header.push(byte[0]);
                }
                let header = String::from_utf8(header).unwrap();
                let length = header
                    .lines()
                    .find_map(|line| {
                        line.to_ascii_lowercase()
                            .strip_prefix("content-length:")
                            .map(|value| value.trim().parse::<usize>().unwrap())
                    })
                    .unwrap_or(0);
                assert!(length <= 16384);
                let mut body = vec![0; length];
                stream.read_exact(&mut body).unwrap();
                eprintln!("HTTP fixture received complete request");
                let body = if header.starts_with("GET /api/tags ") {
                    b"{\"models\":[]}".as_slice()
                } else {
                    assert!(header.starts_with("POST /api/chat "));
                    b"{\"message\":{\"role\":\"assistant\",\"content\":\"one\"},\"done\":false}\n{\"message\":{\"role\":\"assistant\",\"content\":\"two\"},\"done\":true}\n".as_slice()
                };
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
                stream.write_all(body).unwrap();
                eprintln!("HTTP fixture sent complete response");
                // Content-Length completes the response. Keep the connection
                // open until the client consumes it and closes the tunnel.
                assert_eq!(stream.read(&mut byte).unwrap(), 0);
            }
            let mut input = [0];
            let _ = std::io::stdin().read(&mut input);
        } else if mode == "server" {
            let listener = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
            publish_marker(&marker, listener.local_addr().unwrap().port().to_string());
            let (mut stream, _) = listener.accept().unwrap();
            let mut block = [0; 1024];
            loop {
                let count = stream.read(&mut block).unwrap();
                if count == 0 {
                    break;
                }
                stream.write_all(&block[..count]).unwrap();
            }
        } else {
            let socket = std::env::var_os("MALBIT_BROKER_FIXTURE_SOCKET").unwrap();
            let mut stream = UnixStream::connect(socket).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            publish_marker(&marker.with_extension("connected"), b"connected");
            for body in [b"first".as_slice(), b"second"] {
                stream.write_all(body).unwrap();
                let mut echoed = vec![0; body.len()];
                stream.read_exact(&mut echoed).unwrap();
                assert_eq!(echoed, body);
            }
            publish_marker(&marker, b"firstsecond");
            let mut input = [0];
            let _ = std::io::stdin().read(&mut input);
        }
    }
    fn wait_marker(path: &Path) {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !path.exists() {
            assert!(
                Instant::now() < deadline,
                "fixture marker deadline for {:?}; sdk stderr={}; server stderr={}",
                path.file_name(),
                fs::read_to_string(path.with_file_name("sdk.stderr")).unwrap_or_default(),
                fs::read_to_string(path.with_file_name("server.stderr")).unwrap_or_default(),
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    fn fixture(mode: &str, marker: &Path, socket: Option<&Path>) -> Child {
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "supervisor::ollama_request_broker::tests::broker_fixture_process",
                "--ignored",
                "--nocapture",
            ])
            .env("MALBIT_BROKER_FIXTURE_MODE", mode)
            .env("MALBIT_BROKER_FIXTURE_MARKER", marker)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null());
        if let Some(socket) = socket {
            command.env("MALBIT_BROKER_FIXTURE_SOCKET", socket);
        }
        if mode == "http" {
            command.stderr(File::create(marker.with_extension("stderr")).unwrap());
        }
        crate::platform::prepare_child(&mut command);
        if mode == "http" || mode == "server" {
            super::super::prepare_ollama_child_fds(&mut command).unwrap();
        }
        command.spawn().unwrap()
    }
    #[test]
    fn installed_sdk_list_and_stream_use_the_real_owned_broker() {
        installed_sdk_journey(false);
    }
    #[test]
    fn inherited_control_sdk_is_independent_of_a_saturated_pathname_queue() {
        installed_sdk_journey(true);
    }

    fn installed_sdk_journey(inherited: bool) {
        struct Originals(Vec<Arc<Mutex<Option<Child>>>>);
        impl Drop for Originals {
            fn drop(&mut self) {
                for slot in &self.0 {
                    if let Some(mut child) = slot.lock().unwrap().take() {
                        let pid = child.id();
                        let _ = child.kill();
                        let status = child.wait().expect("original combined fixture wait");
                        assert_eq!(unsafe { libc::kill(-(pid as i32), 0) }, -1);
                        assert_eq!(
                            std::io::Error::last_os_error().raw_os_error(),
                            Some(libc::ESRCH)
                        );
                        println!("combined fixture original pid={pid} wait={status} group=absent");
                    }
                }
            }
        }
        let root = Path::new("/private/tmp").join(format!(
            "malbit-sdk-broker-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir(&root).unwrap();
        let server_marker = root.join("server");
        let owner = Arc::new(Mutex::new(Some(fixture("http", &server_marker, None))));
        let sidecar = Arc::new(Mutex::new(None));
        let originals = Originals(vec![Arc::clone(&owner), Arc::clone(&sidecar)]);
        wait_marker(&server_marker);
        let port = fs::read_to_string(&server_marker).unwrap().parse().unwrap();
        assert_ne!(port, 11434);
        let executable = std::env::current_exe().unwrap().canonicalize().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let broker = OllamaBroker::start_with_transport(
            Arc::clone(&sidecar),
            Arc::clone(&owner),
            Arc::clone(&shutdown),
            Arc::new(AtomicBool::new(false)),
            port,
            (executable, PathBuf::from("/bin/cat")),
            inherited && cfg!(feature = "owned-ollama-control-candidate"),
        )
        .unwrap();
        if inherited && cfg!(feature = "owned-ollama-control-candidate") {
            assert!(
                broker.socket_path().is_none(),
                "candidate exposed pathname listener"
            );
        }
        broker.resume_generation().unwrap();
        let repo = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let result = root.join("sdk-result");
        let stdout = root.join("sdk.stdout");
        let stderr = root.join("sdk.stderr");
        let code = r#"import os,sys,time
sys.path.insert(0,sys.argv[1])
from ollama_broker_transport import install_control_from_env
install_control_from_env()
import ollama_client
c=ollama_client.client(sys.argv[2])
out=sys.argv[3]
def mark(s, text):
    path=out+s
    with open(path+'.pending','w') as f:
        f.write(text)
    os.replace(path+'.pending',path)
def wait(s):
    end=time.monotonic()+3
    while not os.path.exists(out+s):
        assert time.monotonic()<end
        time.sleep(.005)
assert c.list().models == []
if sys.argv[4]=='inherited':
    mark('.listed','listed')
    wait('.paused')
    try:
        c.list()
    except ConnectionError:
        mark('.refused','refused')
    else:
        raise AssertionError('cancelled generation admitted a fresh request')
    wait('.resumed')
parts=list(c.chat(model='fixture',messages=[{'role':'user','content':'hello'}],stream=True))
assert ''.join(p.message.content for p in parts) == 'onetwo'
c.close()
mark('','list+stream passed')
sys.stdin.buffer.read(1)
"#;
        let mut command = std::process::Command::new(repo.join("sidecar/.venv312/bin/python"));
        command
            .args(["-B", "-c", code])
            .arg(repo.join("sidecar"))
            .arg(format!("http://127.0.0.1:{port}"))
            .arg(&result)
            .arg(if inherited { "inherited" } else { "pathname" })
            .env("MALBIT_PRODUCTION", "1")
            .env("MALBIT_FORBID_REAL_MODELS", "1")
            .env("MALBIT_OLLAMA_BROKER_CONTROL_FD", "pathname")
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("HTTP_PROXY", "http://proxy.invalid:8080")
            .stdin(std::process::Stdio::piped())
            .stdout(File::create(&stdout).unwrap())
            .stderr(File::create(&stderr).unwrap());
        if let Some(socket) = broker.socket_path() {
            command.env(
                crate::startup_context::ENVIRONMENT_NAME,
                crate::startup_context::environment(
                    crate::startup_context::StartupPaths {
                        ollama_broker_socket: Some(socket),
                        ..Default::default()
                    },
                    None,
                    None,
                    None,
                ),
            );
        }
        let mut flood = Vec::new();
        let decoy_path = root.join("decoy");
        let decoy = if inherited {
            let listener = UnixListener::bind(&decoy_path).unwrap();
            for _ in 0..1024 {
                match UnixStream::connect(&decoy_path) {
                    Ok(peer) => flood.push(peer),
                    Err(error) => {
                        assert_eq!(error.kind(), std::io::ErrorKind::ConnectionRefused);
                        break;
                    }
                }
            }
            assert!(
                !flood.is_empty() && flood.len() < 1024,
                "decoy backlog did not saturate"
            );
            command.env(
                crate::startup_context::ENVIRONMENT_NAME,
                crate::startup_context::environment(
                    crate::startup_context::StartupPaths {
                        ollama_broker_socket: Some(&decoy_path),
                        ..Default::default()
                    },
                    None,
                    None,
                    None,
                ),
            );
            Some(listener)
        } else {
            None
        };
        let control = inherited.then(|| {
            let control = OllamaBroker::prepare_control(&mut command).unwrap();
            // Give the test SDK a valid but saturated pathname. It must
            // select the inherited control even when both are supplied.
            command.env(
                crate::startup_context::ENVIRONMENT_NAME,
                crate::startup_context::environment(
                    crate::startup_context::StartupPaths {
                        ollama_broker_socket: Some(&decoy_path),
                        ..Default::default()
                    },
                    None,
                    None,
                    None,
                ),
            );
            control
        });
        crate::platform::prepare_child(&mut command);
        let child = command.spawn().unwrap();
        drop(command);
        if let Some(control) = control {
            broker.bind_sidecar_control(control, &child).unwrap();
        }
        *sidecar.lock().unwrap() = Some(child);
        let phase = |suffix: &str| root.join(format!("sdk-result.{suffix}"));
        if inherited {
            wait_marker(&phase("listed"));
            {
                let _retirement = broker.retirement_gate().unwrap();
                assert!(broker.workers.lock().unwrap().is_empty());
                publish_marker(&phase("paused"), b"paused");
                wait_marker(&phase("refused"));
            }
            broker.resume_generation().unwrap();
            publish_marker(&phase("resumed"), b"resumed");
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while !result.exists() {
            let status = sidecar
                .lock()
                .unwrap()
                .as_mut()
                .unwrap()
                .try_wait()
                .unwrap();
            assert!(
                status.is_none() && Instant::now() < deadline,
                "SDK fixture failed: {:?}; stderr={}; backend={}",
                status,
                fs::read_to_string(&stderr).unwrap(),
                fs::read_to_string(server_marker.with_extension("stderr")).unwrap()
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(fs::read_to_string(&result).unwrap(), "list+stream passed");
        assert_eq!(fs::read(&stderr).unwrap(), b"");
        {
            let _retirement = broker.retirement_gate().unwrap();
            assert!(broker.workers.lock().unwrap().is_empty());
        }
        broker.shutdown().unwrap();
        drop(originals);
        if let Some(decoy) = decoy {
            for suffix in ["listed", "paused", "refused", "resumed"] {
                fs::remove_file(phase(suffix)).unwrap();
            }
            drop(flood);
            drop(decoy);
            fs::remove_file(decoy_path).unwrap();
        }
        for file in [
            server_marker.with_extension("stderr"),
            server_marker,
            result,
            stdout,
            stderr,
        ] {
            fs::remove_file(file).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }
    #[test]
    fn broker_streams_only_for_original_peers_and_joins_before_retirement() {
        struct Originals(Vec<Arc<Mutex<Option<Child>>>>);
        impl Drop for Originals {
            fn drop(&mut self) {
                for slot in &self.0 {
                    if let Some(mut child) = slot.lock().unwrap().take() {
                        let _ = child.kill();
                        child.wait().expect("original fixture wait");
                    }
                }
            }
        }
        let root = Path::new("/private/tmp").join(format!(
            "malbit-broker-test-{}",
            uuid::Uuid::new_v4().simple()
        ));
        fs::create_dir(&root).unwrap();
        let server_marker = root.join("server");
        let owner = Arc::new(Mutex::new(Some(fixture("server", &server_marker, None))));
        let sidecar = Arc::new(Mutex::new(None));
        let _originals = Originals(vec![Arc::clone(&owner), Arc::clone(&sidecar)]);
        wait_marker(&server_marker);
        let port = fs::read_to_string(&server_marker).unwrap().parse().unwrap();
        assert_ne!(port, 11434);
        let executable = std::env::current_exe().unwrap().canonicalize().unwrap();
        let broker = OllamaBroker::start_with_transport(
            Arc::clone(&sidecar),
            Arc::clone(&owner),
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
            port,
            (executable, PathBuf::from("/bin/cat")),
            false,
        )
        .unwrap();
        broker.resume_generation().unwrap();
        let client_marker = root.join("client");
        let client = fixture(
            "client",
            &client_marker,
            Some(broker.socket_path().unwrap()),
        );
        // Connect and send before publication. No upstream connection is allowed
        // until this exact original sidecar slot has been published.
        wait_marker(&client_marker.with_extension("connected"));
        *sidecar.lock().unwrap() = Some(client);
        wait_marker(&client_marker);
        assert_eq!(fs::read(&client_marker).unwrap(), b"firstsecond");
        {
            let _retirement = broker.retirement_gate().unwrap();
            assert!(broker.workers.lock().unwrap().is_empty());
        }
        broker.shutdown().unwrap();
        assert!(!broker.pathname.as_ref().unwrap().root.exists());
        for file in [
            server_marker,
            client_marker.with_extension("connected"),
            client_marker,
        ] {
            fs::remove_file(file).unwrap();
        }
        fs::remove_dir(root).unwrap();
    }
}
