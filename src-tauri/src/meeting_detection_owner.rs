//! Explicitly enabled metadata observer. This module has no capture authority.

use crate::meeting_detection::{Observation, Policy, Suppression};
use std::io::Read;
use std::path::PathBuf;
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const FRESH_MS: u64 = 2_500;
const POLL: Duration = Duration::from_millis(100);

#[derive(Clone, Copy)]
struct Clock {
    #[cfg(target_os = "macos")]
    start: u64,
    #[cfg(target_os = "macos")]
    scale: (u32, u32),
    #[cfg(not(target_os = "macos"))]
    start: Instant,
}

#[cfg(target_os = "macos")]
#[repr(C)]
struct Timebase {
    numer: u32,
    denom: u32,
}

#[cfg(target_os = "macos")]
extern "C" {
    fn mach_continuous_time() -> u64;
    fn mach_timebase_info(info: *mut Timebase) -> i32;
}

impl Clock {
    fn new() -> Self {
        #[cfg(target_os = "macos")]
        {
            let mut scale = Timebase { numer: 0, denom: 0 };
            let _ = unsafe { mach_timebase_info(&mut scale) };
            Self {
                start: unsafe { mach_continuous_time() },
                scale: (scale.numer, scale.denom),
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            Self {
                start: Instant::now(),
            }
        }
    }

    fn elapsed_ms(self) -> u64 {
        #[cfg(target_os = "macos")]
        {
            // Continuous monotonic time includes sleep; std Instant's macOS
            // clock can pause across suspend and cannot expire stale evidence.
            if self.scale.1 == 0 {
                return u64::MAX;
            }
            let ticks = unsafe { mach_continuous_time() }.saturating_sub(self.start);
            ((ticks as u128 * self.scale.0 as u128) / self.scale.1 as u128 / 1_000_000)
                .min(u64::MAX as u128) as u64
        }
        #[cfg(not(target_os = "macos"))]
        {
            self.start.elapsed().as_millis().min(u64::MAX as u128) as u64
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Detail {
    Disabled,
    Unsupported,
    Starting,
    Observing,
    Suppressed,
    Unavailable,
    HelperMissing,
    SpawnFailed,
    InvalidFrame,
    Stale,
    Exited,
    Stopping,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum BrowserPortal {
    Unknown,
    // Reserved serialized states for native portal adapters; keep the wire shape.
    #[allow(dead_code)]
    Open,
    #[allow(dead_code)]
    Left,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct MeetingDetectionStatus {
    pub(crate) revision: u64,
    pub(crate) available: bool,
    pub(crate) enabled: bool,
    pub(crate) prompt: bool,
    pub(crate) generation: u64,
    pub(crate) portal: BrowserPortal,
    pub(crate) detail: Detail,
}

#[derive(serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum MeetingDetectionAction {
    Dismiss,
    Snooze,
}

pub(crate) struct Snapshot {
    pub(crate) suppression: Suppression,
    pub(crate) excluded: Vec<u32>,
}

type Observe = Arc<dyn Fn() -> Result<Snapshot, ()> + Send + Sync>;
type Emit = Arc<dyn Fn(MeetingDetectionStatus) + Send + Sync>;

#[derive(Default)]
struct Publication {
    sink: Option<Emit>,
    pending: Option<MeetingDetectionStatus>,
    emitting: bool,
    close_when_drained: bool,
}

/// Called with Core locked, so status revision and enqueue order share the
/// same authority as mutations. Neither observer nor sink runs under a lock.
fn queue_status(core: &mut Core, publication: &Mutex<Publication>) -> MeetingDetectionStatus {
    if core.last_published.as_ref() != Some(&core.status) {
        core.status.revision = core.status.revision.saturating_add(1);
        core.last_published = Some(core.status.clone());
        publication
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .pending = Some(core.status.clone());
    }
    core.status.clone()
}

fn drain_publication(publication: &Mutex<Publication>) {
    let mut state = publication.lock().unwrap_or_else(|p| p.into_inner());
    if state.emitting {
        return;
    }
    state.emitting = true;
    loop {
        let Some(sink) = state.sink.clone() else {
            state.emitting = false;
            return;
        };
        let Some(status) = state.pending.take() else {
            state.emitting = false;
            if state.close_when_drained {
                state.sink = None;
            }
            return;
        };
        drop(state);
        sink(status);
        state = publication.lock().unwrap_or_else(|p| p.into_inner());
    }
}

#[derive(Default)]
struct Wire {
    frame: Vec<u8>,
    last_frame: Option<u64>,
}

impl Wire {
    fn push(&mut self, byte: u8, now: u64) -> Result<Option<Observation>, ()> {
        if self.frame.len() == 256 {
            return Err(());
        }
        self.frame.push(byte);
        if byte != b'\n' {
            return Ok(None);
        }
        // The native emitter is one snapshot/second. Bursts are not fresh
        // periodic evidence and must never satisfy the policy debounce.
        if self
            .last_frame
            .is_some_and(|last| now.saturating_sub(last) < 250)
        {
            return Err(());
        }
        let observation = Observation::parse_frame(&self.frame)?;
        #[cfg(target_os = "macos")]
        let observation = {
            use crate::platform::meeting::PlatformMeetingDetector;
            let signal = crate::platform::meeting::macos::MacosMeetingDetector::new(&self.frame)
                .sample()
                .map_err(|_| ())?;
            observation.with_signal(signal)
        };
        self.frame.clear();
        self.last_frame = Some(now);
        Ok(Some(observation))
    }
}

struct OwnedChild {
    child: Child,
    output: ChildStdout,
}

impl OwnedChild {
    #[cfg(unix)]
    fn retain(mut child: Child) -> Result<Self, Child> {
        use std::os::fd::AsRawFd;
        let Some(output) = child.stdout.take() else {
            return Err(child);
        };
        let fd = output.as_raw_fd();
        // This pipe belongs only to the retained child; nonblocking reads
        // prevent a partial frame or inherited writer from blocking teardown.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            return Err(child);
        }
        Ok(Self { child, output })
    }
}

struct Core {
    policy: Policy,
    status: MeetingDetectionStatus,
    last_published: Option<MeetingDetectionStatus>,
    child: Option<OwnedChild>,
    // A failed pipe/containment admission still retains its exact child.
    rejected: Option<Child>,
    path: Option<PathBuf>,
    excluded: Vec<u32>,
    wire: Wire,
    started_ms: u64,
    last_tick: Option<u64>,
    needs_start: bool,
    retry_at: u64,
    retry_attempt: usize,
    sleeping: bool,
}

impl Default for Core {
    fn default() -> Self {
        Self {
            policy: Policy::default(),
            status: MeetingDetectionStatus {
                revision: 0,
                available: false,
                enabled: false,
                prompt: false,
                generation: 0,
                portal: BrowserPortal::Unknown,
                detail: if cfg!(target_os = "macos") {
                    Detail::Disabled
                } else {
                    Detail::Unsupported
                },
            },
            child: None,
            last_published: None,
            rejected: None,
            path: None,
            excluded: Vec::new(),
            wire: Wire::default(),
            started_ms: 0,
            last_tick: None,
            needs_start: false,
            retry_at: 0,
            retry_attempt: 0,
            sleeping: false,
        }
    }
}

/// Returns false without dropping custody if the OS has not reaped the child
/// within the fixed bound. No PID supplied by a caller is ever signaled.
fn reap(child: &mut Child) -> bool {
    if matches!(child.try_wait(), Ok(Some(_))) {
        return true;
    }
    // kill targets this still-unreaped direct Child only. The metadata helper
    // does not spawn descendants. No process-group adoption or PID discovery.
    let _ = child.kill();
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        if matches!(child.try_wait(), Ok(Some(_))) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

impl Core {
    fn power_event(&mut self, event: crate::platform::power::PowerEvent, now: u64) {
        use crate::platform::power::PowerEvent;
        self.fence(Detail::Starting);
        self.stop_child();
        self.sleeping = event == PowerEvent::WillSleep;
        self.needs_start = self.status.enabled && !self.sleeping;
        self.retry_attempt = 0;
        self.retry_at = now.saturating_add(if self.sleeping { 0 } else { 1_500 });
    }

    fn fence(&mut self, detail: Detail) {
        self.policy.reset_source();
        self.status.generation = self.policy.generation();
        self.status.available = false;
        self.status.prompt = false;
        self.status.detail = detail;
        self.wire = Wire::default();
        self.last_tick = None;
    }

    fn stop_child(&mut self) -> bool {
        if let Some(child) = self.child.as_mut() {
            if !reap(&mut child.child) {
                self.status.detail = Detail::Stopping;
                return false;
            }
        }
        self.child = None;
        if let Some(child) = self.rejected.as_mut() {
            if !reap(child) {
                self.status.detail = Detail::Stopping;
                return false;
            }
        }
        self.rejected = None;
        true
    }

    fn fault(&mut self, detail: Detail) {
        self.needs_start = self.status.enabled;
        let delay = [1_000, 2_000, 5_000][self.retry_attempt.min(2)];
        self.retry_attempt = self.retry_attempt.saturating_add(1);
        self.retry_at = self
            .last_tick
            .unwrap_or(self.started_ms)
            .saturating_add(delay);
        self.fence(detail);
        self.stop_child();
    }

    fn accept(&mut self, observation: Observation, now: u64, suppression: Suppression) {
        let suppressed = suppression.recording || suppression.pending || suppression.finalizing;
        if !observation.matches_generation(self.policy.generation()) {
            return;
        }
        if suppressed || !observation.is_available() {
            self.status.prompt = false;
        }
        if observation.is_available() {
            self.retry_attempt = 0;
        }
        self.status.available = observation.is_available();
        self.status.detail = if !observation.is_available() {
            Detail::Unavailable
        } else if suppressed {
            Detail::Suppressed
        } else {
            Detail::Observing
        };
        if self.policy.observe(observation, now, suppression).is_some() {
            self.status.prompt = true;
        } else if self.policy.episode_ended(now) {
            self.status.prompt = false;
        }
    }

    #[cfg(target_os = "macos")]
    fn start(&mut self, now: u64) {
        let Some(path) = &self.path else {
            self.fault(Detail::HelperMissing);
            return;
        };
        let excluded = self
            .excluded
            .iter()
            .map(u32::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let mut command = Command::new(path);
        command
            .env_clear()
            .args([
                "--enable",
                "--generation",
                &self.policy.generation().to_string(),
                "--owner-pid",
                &std::process::id().to_string(),
                "--exclude-pids",
                &excluded,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        crate::platform::prepare_child(&mut command);
        match command.spawn() {
            Ok(child) => {
                if crate::platform::contain_child(&child).is_err() {
                    self.rejected = Some(child);
                    self.fault(Detail::SpawnFailed);
                    return;
                }
                match OwnedChild::retain(child) {
                    Ok(child) => self.child = Some(child),
                    Err(child) => {
                        self.rejected = Some(child);
                        self.fault(Detail::SpawnFailed);
                        return;
                    }
                }
                self.needs_start = false;
                self.started_ms = now;
                self.last_tick = Some(now);
                self.status.detail = Detail::Starting;
            }
            Err(_) => self.fault(Detail::SpawnFailed),
        }
    }

    fn tick(&mut self, now: u64, snapshot: Result<Snapshot, ()>) {
        if !self.status.enabled {
            self.stop_child();
            return;
        }
        if self.sleeping || now < self.retry_at {
            return;
        }
        let Ok(mut snapshot) = snapshot else {
            self.fault(Detail::Suppressed);
            return;
        };
        snapshot.excluded.push(std::process::id());
        snapshot.excluded.sort_unstable();
        snapshot.excluded.dedup();
        if snapshot.excluded.len() > 64 || snapshot.excluded.iter().any(|pid| *pid <= 1) {
            self.fault(Detail::Unavailable);
            return;
        }
        if self.excluded != snapshot.excluded && self.child.is_some() {
            self.fence(Detail::Starting);
            self.needs_start = true;
            if !self.stop_child() {
                return;
            }
        }
        self.excluded = snapshot.excluded;
        if self
            .last_tick
            .is_some_and(|last| now < last || now - last > FRESH_MS)
        {
            self.last_tick = Some(now);
            self.fault(Detail::Stale);
            return;
        }
        self.last_tick = Some(now);
        if self.needs_start {
            if !self.stop_child() {
                return;
            }
            #[cfg(target_os = "macos")]
            self.start(now);
        }
        if self.child.is_none() {
            return;
        }
        let suppressed = snapshot.suppression.recording
            || snapshot.suppression.pending
            || snapshot.suppression.finalizing;
        if suppressed {
            self.status.prompt = false;
            self.status.detail = Detail::Suppressed;
            self.policy.suppress();
        }
        let mut bytes = [0; 256];
        // One bounded read/tick; the frame rate bound rejects buffered floods.
        let result = self.child.as_mut().unwrap().output.read(&mut bytes);
        match result {
            Ok(0) => {
                self.fault(Detail::Exited);
                return;
            }
            Ok(count) => {
                for &byte in &bytes[..count] {
                    match self.wire.push(byte, now) {
                        Ok(Some(observation)) => {
                            if !observation.matches_generation(self.policy.generation()) {
                                self.fault(Detail::InvalidFrame);
                                return;
                            }
                            self.accept(observation, now, snapshot.suppression)
                        }
                        Ok(None) => (),
                        Err(()) => {
                            self.fault(Detail::InvalidFrame);
                            return;
                        }
                    }
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => (),
            Err(_) => {
                self.fault(Detail::Exited);
                return;
            }
        }
        if now.saturating_sub(self.wire.last_frame.unwrap_or(self.started_ms)) > FRESH_MS {
            self.last_tick = Some(now);
            self.fault(Detail::Stale);
            return;
        }
        if !matches!(self.child.as_mut().unwrap().child.try_wait(), Ok(None)) {
            self.fault(Detail::Exited);
        }
    }
}

#[derive(Clone)]
pub(crate) struct MeetingDetectionOwner {
    core: Arc<Mutex<Core>>,
    worker: Arc<Mutex<Option<JoinHandle<()>>>>,
    shutdown: Arc<AtomicBool>,
    worker_failed: Arc<AtomicBool>,
    clock: Clock,
    publication: Arc<Mutex<Publication>>,
}

impl Default for MeetingDetectionOwner {
    fn default() -> Self {
        Self {
            core: Arc::new(Mutex::new(Core::default())),
            worker: Arc::new(Mutex::new(None)),
            shutdown: Arc::new(AtomicBool::new(false)),
            worker_failed: Arc::new(AtomicBool::new(false)),
            clock: Clock::new(),
            publication: Arc::new(Mutex::new(Publication::default())),
        }
    }
}

impl MeetingDetectionOwner {
    pub(crate) fn power_event(&self, event: crate::platform::power::PowerEvent) {
        let mut core = self.core.lock().unwrap_or_else(|p| p.into_inner());
        let now = self.clock.elapsed_ms();
        core.power_event(event, now);
        queue_status(&mut core, &self.publication);
        drop(core);
        drain_publication(&self.publication);
    }

    pub(crate) fn status(&self) -> MeetingDetectionStatus {
        self.core
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .status
            .clone()
    }

    pub(crate) fn set_enabled(
        &self,
        enabled: bool,
        path: Option<PathBuf>,
        observe: Observe,
        emit: Emit,
    ) -> MeetingDetectionStatus {
        let mut worker = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        let mut core = self.core.lock().unwrap_or_else(|p| p.into_inner());
        if self.shutdown.load(Ordering::SeqCst) || !cfg!(target_os = "macos") {
            return core.status.clone();
        }
        self.publication
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .sink = Some(emit);
        if core.status.enabled != enabled {
            core.policy.set_enabled(enabled);
            core.status.enabled = enabled;
            core.status.generation = core.policy.generation();
            core.status.available = false;
            core.status.prompt = false;
            core.status.detail = if enabled {
                Detail::Starting
            } else {
                Detail::Disabled
            };
            core.path = path;
            core.needs_start = enabled;
            core.retry_at = 0;
            core.retry_attempt = 0;
            core.wire = Wire::default();
            core.last_tick = None;
            if !enabled {
                core.stop_child();
            }
        }
        let status = queue_status(&mut core, &self.publication);
        drop(core);
        if enabled && worker.is_none() {
            let core = Arc::clone(&self.core);
            let shutdown = Arc::clone(&self.shutdown);
            let clock = self.clock;
            let publication = Arc::clone(&self.publication);
            *worker = Some(std::thread::spawn(move || {
                while !shutdown.load(Ordering::SeqCst) {
                    let (enabled, generation) = {
                        let state = core.lock().unwrap_or_else(|p| p.into_inner());
                        (state.status.enabled, state.status.generation)
                    };
                    // OFF performs neither helper nor lifecycle/property reads.
                    let snapshot = if enabled { observe() } else { Err(()) };
                    let mut state = core.lock().unwrap_or_else(|p| p.into_inner());
                    if shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    // A lifecycle read may race disable/re-enable. Never let
                    // an earlier worker observation enter the new generation.
                    if state.status.generation != generation {
                        drop(state);
                        std::thread::sleep(POLL);
                        continue;
                    }
                    state.tick(clock.elapsed_ms(), snapshot);
                    queue_status(&mut state, &publication);
                    drop(state);
                    drain_publication(&publication);
                    std::thread::sleep(POLL);
                }
            }));
        }
        drop(worker);
        drain_publication(&self.publication);
        status
    }

    pub(crate) fn action(
        &self,
        action: MeetingDetectionAction,
        generation: u64,
    ) -> MeetingDetectionStatus {
        let mut core = self.core.lock().unwrap_or_else(|p| p.into_inner());
        if core.status.enabled && core.status.generation == generation {
            match action {
                MeetingDetectionAction::Dismiss => core.policy.dismiss(),
                MeetingDetectionAction::Snooze => core.policy.snooze(self.clock.elapsed_ms()),
            }
            core.status.prompt = false;
        }
        let status = queue_status(&mut core, &self.publication);
        drop(core);
        drain_publication(&self.publication);
        status
    }

    pub(crate) fn shutdown(&self) -> Retirement {
        self.shutdown_with(Core::stop_child)
    }

    // The injected operation permits refusal/late-confirmation tests without
    // launching a helper. Production always uses the exact retained Child slots.
    fn shutdown_with(&self, retire: impl FnOnce(&mut Core) -> bool) -> Retirement {
        self.shutdown.store(true, Ordering::SeqCst);
        let mut core = self.core.lock().unwrap_or_else(|p| p.into_inner());
        core.policy.set_enabled(false);
        core.status.enabled = false;
        core.needs_start = false;
        core.fence(Detail::Disabled);
        let children_retired = retire(&mut core);
        drop(core);
        let mut worker = self.worker.lock().unwrap_or_else(|p| p.into_inner());
        if worker.as_ref().is_some_and(JoinHandle::is_finished) {
            if let Some(thread) = worker.take() {
                if thread.join().is_err() {
                    self.worker_failed.store(true, Ordering::SeqCst);
                    eprintln!("[meeting-detection] observer worker failed during retirement");
                }
            }
        }
        let retired =
            children_retired && worker.is_none() && !self.worker_failed.load(Ordering::SeqCst);
        let mut core = self.core.lock().unwrap_or_else(|p| p.into_inner());
        core.status.detail = if retired {
            Detail::Disabled
        } else {
            Detail::Stopping
        };
        self.publication
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .close_when_drained = retired;
        queue_status(&mut core, &self.publication);
        drop(core);
        drop(worker);
        drain_publication(&self.publication);
        if retired {
            Retirement::Retired
        } else {
            Retirement::Pending
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Retirement {
    Pending,
    Retired,
}

#[cfg(test)]
mod tests {
    use super::*;

    // Exercise the caller's explicit Pending -> Retired contract within the
    // existing bound. A pending observation never authorizes discarding a worker.
    fn finish_shutdown(owner: &MeetingDetectionOwner, mut result: Retirement, deadline: Instant) {
        while result == Retirement::Pending {
            assert!(
                Instant::now() < deadline,
                "observer retirement remained pending"
            );
            std::thread::yield_now();
            result = owner.shutdown();
        }
        assert_eq!(result, Retirement::Retired);
        assert!(owner.worker.lock().unwrap().is_none());
    }

    #[test]
    fn shutdown_refusal_remains_pending_until_late_confirmation() {
        let owner = MeetingDetectionOwner::default();
        assert!(owner.core.lock().unwrap().child.is_none());
        assert!(owner.core.lock().unwrap().rejected.is_none());
        assert_eq!(owner.shutdown_with(|_| false), Retirement::Pending);
        assert!(owner.shutdown.load(Ordering::SeqCst));
        assert_eq!(owner.status().detail, Detail::Stopping);
        assert!(!owner.status().enabled && !owner.status().prompt);
        assert_eq!(owner.shutdown_with(|_| true), Retirement::Retired);
        assert_eq!(owner.status().detail, Detail::Disabled);
    }

    #[test]
    fn shutdown_requires_original_worker_terminal_and_joined() {
        let owner = MeetingDetectionOwner::default();
        let deadline = Instant::now() + Duration::from_secs(1);
        let (entered, observed) = std::sync::mpsc::channel();
        let (release, wait) = std::sync::mpsc::channel();
        *owner.worker.lock().unwrap() = Some(std::thread::spawn(move || {
            entered.send(()).unwrap();
            wait.recv().unwrap();
        }));
        observed
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .unwrap();
        let original = owner.worker.lock().unwrap().as_ref().unwrap().thread().id();
        let result = owner.shutdown();
        assert_eq!(result, Retirement::Pending);
        assert_eq!(owner.status().detail, Detail::Stopping);
        assert_eq!(
            owner.worker.lock().unwrap().as_ref().unwrap().thread().id(),
            original
        );
        release.send(()).unwrap();
        finish_shutdown(&owner, result, deadline);
    }

    #[test]
    fn shutdown_worker_panic_cannot_become_retirement_on_retry() {
        let owner = MeetingDetectionOwner::default();
        *owner.worker.lock().unwrap() =
            Some(std::thread::spawn(|| panic!("inert observer failure")));
        let deadline = Instant::now() + Duration::from_secs(1);
        while !owner.worker.lock().unwrap().as_ref().unwrap().is_finished() {
            assert!(Instant::now() < deadline, "inert worker did not terminate");
            std::thread::yield_now();
        }
        assert_eq!(owner.shutdown_with(|_| true), Retirement::Pending);
        assert!(owner.worker_failed.load(Ordering::SeqCst));
        assert_eq!(owner.shutdown_with(|_| true), Retirement::Pending);
        assert_eq!(owner.status().detail, Detail::Stopping);
    }

    fn delayed_publication(operation: &str) {
        let owner = MeetingDetectionOwner::default();
        {
            let mut core = owner.core.lock().unwrap();
            core.policy.set_enabled(true);
            core.status.enabled = true;
            core.status.generation = 1;
            core.status.prompt = true;
        }
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let emitted = Arc::new(Mutex::new(Vec::new()));
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let emit: Emit = {
            let (entered, release, emitted, calls) = (
                entered.clone(),
                release.clone(),
                emitted.clone(),
                calls.clone(),
            );
            Arc::new(move |status| {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    entered.wait();
                    release.wait();
                }
                emitted.lock().unwrap().push(status);
            })
        };
        owner.publication.lock().unwrap().sink = Some(emit.clone());
        let old = {
            let mut core = owner.core.lock().unwrap();
            queue_status(&mut core, &owner.publication)
        };
        let delayed = {
            let publication = owner.publication.clone();
            std::thread::spawn(move || drain_publication(&publication))
        };
        entered.wait();
        let reply = match operation {
            "dismiss" => owner.action(MeetingDetectionAction::Dismiss, 1),
            "snooze" => owner.action(MeetingDetectionAction::Snooze, 1),
            "disable" => owner.set_enabled(false, None, Arc::new(snapshot), emit),
            "shutdown" => {
                owner.shutdown();
                owner.status()
            }
            _ => unreachable!(),
        };
        assert!(reply.revision > old.revision);
        release.wait();
        delayed.join().unwrap();
        let statuses = emitted.lock().unwrap();
        assert!(
            !statuses.last().unwrap().prompt,
            "old worker resurrected a cleared prompt after {operation}"
        );
        assert!(statuses
            .windows(2)
            .all(|pair| pair[0].revision < pair[1].revision));
        if operation == "shutdown" {
            assert!(owner.publication.lock().unwrap().sink.is_none());
        }
    }

    #[test]
    fn delayed_worker_publication_cannot_resurrect_dismissed_prompt() {
        delayed_publication("dismiss");
    }

    #[test]
    fn delayed_worker_publication_cannot_resurrect_snoozed_disabled_or_shutdown_prompt() {
        for operation in ["snooze", "disable", "shutdown"] {
            delayed_publication(operation);
        }
    }

    #[test]
    fn publication_callback_can_reenter_action_without_deadlocking() {
        let owner = MeetingDetectionOwner::default();
        {
            let mut core = owner.core.lock().unwrap();
            core.policy.set_enabled(true);
            core.status.enabled = true;
            core.status.generation = 1;
            core.status.prompt = true;
        }
        let output = Arc::new(Mutex::new(Vec::new()));
        let nested = owner.clone();
        let values = output.clone();
        owner.publication.lock().unwrap().sink = Some(Arc::new(move |status| {
            values.lock().unwrap().push(status.clone());
            if status.prompt {
                nested.action(MeetingDetectionAction::Snooze, status.generation);
            }
        }));
        queue_status(&mut owner.core.lock().unwrap(), &owner.publication);
        drain_publication(&owner.publication);
        let output = output.lock().unwrap();
        assert_eq!(output.len(), 2);
        assert!(output[0].prompt && !output[1].prompt);
        assert!(output[1].revision > output[0].revision);
    }

    fn active(generation: u64) -> Observation {
        Observation::parse(&[
            ("version", "1"),
            ("generation", &generation.to_string()),
            ("state", "active"),
            ("app_kind", "unknown"),
        ])
        .unwrap()
    }

    fn snapshot() -> Result<Snapshot, ()> {
        Ok(Snapshot {
            excluded: vec![std::process::id()],
            suppression: Suppression::default(),
        })
    }

    #[test]
    fn default_off_and_disable_do_not_read_sources_or_launch_worker() {
        let owner = MeetingDetectionOwner::default();
        let count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let observations = Arc::clone(&count);
        let status = owner.set_enabled(
            false,
            None,
            Arc::new(move || {
                observations.fetch_add(1, Ordering::SeqCst);
                snapshot()
            }),
            Arc::new(|_| ()),
        );
        assert!(!status.enabled && !status.prompt);
        assert_eq!(count.load(Ordering::SeqCst), 0);
        assert!(owner.worker.lock().unwrap().is_none());
        assert!(owner.core.lock().unwrap().child.is_none());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn explicit_enable_missing_helper_is_unavailable_and_reuses_one_worker() {
        let owner = MeetingDetectionOwner::default();
        owner.set_enabled(true, None, Arc::new(snapshot), Arc::new(|_| ()));
        let first = owner.worker.lock().unwrap().as_ref().unwrap().thread().id();
        owner.set_enabled(true, None, Arc::new(snapshot), Arc::new(|_| ()));
        assert_eq!(
            owner.worker.lock().unwrap().as_ref().unwrap().thread().id(),
            first
        );
        let deadline = Instant::now() + Duration::from_secs(1);
        while owner.status().detail == Detail::Starting && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(owner.status().detail, Detail::HelperMissing);
        assert!(!owner.status().available && !owner.status().prompt);
        assert!(owner.core.lock().unwrap().child.is_none());
        let result = owner.shutdown();
        if result == Retirement::Pending {
            assert_eq!(
                owner.worker.lock().unwrap().as_ref().unwrap().thread().id(),
                first
            );
        }
        finish_shutdown(&owner, result, deadline);
    }

    #[test]
    fn visible_prompt_survives_brief_mic_idle_and_clears_after_episode_ends() {
        let owner = MeetingDetectionOwner::default();
        let mut core = owner.core.lock().unwrap();
        core.policy.set_enabled(true);
        let generation = core.policy.generation();
        let idle = Observation::parse(&[
            ("version", "1"),
            ("generation", &generation.to_string()),
            ("state", "idle"),
            ("app_kind", "none"),
        ])
        .unwrap();
        let clear = Suppression::default();

        core.accept(active(generation), 0, clear);
        core.accept(active(generation), 3_000, clear);
        assert!(core.status.prompt);
        core.accept(idle, 4_000, clear);
        assert!(core.status.prompt);
        core.accept(active(generation), 5_000, clear);
        assert!(core.status.prompt);
        core.accept(idle, 6_000, clear);
        core.accept(idle, 15_999, clear);
        assert!(core.status.prompt);
        core.accept(idle, 16_000, clear);
        assert!(!core.status.prompt);
        core.accept(active(generation), 17_000, clear);
        core.accept(active(generation), 20_000, clear);
        assert!(core.status.prompt);
    }

    #[test]
    fn generations_actions_and_authoritative_suppression_fence_prompt() {
        let owner = MeetingDetectionOwner::default();
        {
            let mut core = owner.core.lock().unwrap();
            core.policy.set_enabled(true);
            core.status.enabled = true;
            core.status.generation = core.policy.generation();
            let generation = core.policy.generation();
            core.accept(active(generation), 0, Suppression::default());
            assert!(!core.status.prompt);
            core.accept(active(generation), 3_000, Suppression::default());
            assert!(core.status.prompt);
        }
        assert!(owner.action(MeetingDetectionAction::Dismiss, 0).prompt);
        assert!(!owner.action(MeetingDetectionAction::Snooze, 1).prompt);
        let mut core = owner.core.lock().unwrap();
        for suppression in [
            Suppression {
                recording: true,
                ..Default::default()
            },
            Suppression {
                pending: true,
                ..Default::default()
            },
            Suppression {
                finalizing: true,
                ..Default::default()
            },
        ] {
            core.status.prompt = true;
            core.accept(active(1), 4_000, suppression);
            assert!(!core.status.prompt);
            assert_eq!(core.status.detail, Detail::Suppressed);
        }
        core.fence(Detail::Stale);
        core.accept(active(1), 9_000_000, Suppression::default());
        assert!(!core.status.prompt);
        assert_eq!(core.status.detail, Detail::Stale);
    }

    #[cfg(unix)]
    fn synthetic_child(code: &str) -> OwnedChild {
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", code])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        crate::platform::prepare_child(&mut command);
        let child = command.spawn().unwrap();
        crate::platform::contain_child(&child).unwrap();
        OwnedChild::retain(child).unwrap_or_else(|mut child| {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("retain fixture")
        })
    }

    #[cfg(unix)]
    fn core_with_child(code: &str) -> Core {
        let mut core = Core::default();
        core.policy.set_enabled(true);
        core.status.enabled = true;
        core.status.generation = core.policy.generation();
        core.excluded = vec![std::process::id()];
        core.child = Some(synthetic_child(code));
        core
    }

    #[cfg(unix)]
    #[test]
    fn synthetic_partial_stall_and_eof_invalidate_and_reap_exact_child() {
        let mut core = core_with_child("printf ' '; exec /bin/sleep 30");
        let pid = core.child.as_ref().unwrap().child.id();
        core.status.prompt = true;
        core.tick(FRESH_MS + 1, snapshot());
        assert!(!core.status.prompt);
        assert_eq!(core.status.detail, Detail::Stale);
        assert!(core.child.is_none());
        let mut status = 0;
        assert_eq!(
            unsafe { libc::waitpid(pid as i32, &mut status, libc::WNOHANG) },
            -1
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ECHILD)
        );

        let mut exited = core_with_child("exit 0");
        let deadline = Instant::now() + Duration::from_secs(1);
        while exited.child.is_some() && Instant::now() < deadline {
            exited.tick(0, snapshot());
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(exited.child.is_none());
        assert!(!exited.status.prompt);
        assert_eq!(exited.status.detail, Detail::Exited);
    }

    #[cfg(unix)]
    #[test]
    fn synthetic_invalid_and_wrong_generation_frames_fail_closed() {
        for code in [
            "printf '%s\\n' '{}'; exec /bin/sleep 30",
            r#"printf '%s\n' '{"app_kind":"unknown","generation":"0","state":"active","version":"1"}'; exec /bin/sleep 30"#,
        ] {
            let mut core = core_with_child(code);
            core.status.prompt = true;
            let deadline = Instant::now() + Duration::from_secs(1);
            while core.child.is_some() && Instant::now() < deadline {
                core.tick(0, snapshot());
                std::thread::sleep(Duration::from_millis(10));
            }
            assert!(core.child.is_none());
            assert!(!core.status.prompt && !core.status.available);
            assert_eq!(core.status.detail, Detail::InvalidFrame);
        }
    }

    #[cfg(unix)]
    #[test]
    fn exclusion_change_reaps_before_restart_and_disable_shutdown_reap() {
        let mut core = core_with_child("exec /bin/sleep 30");
        let old_generation = core.policy.generation();
        core.status.prompt = true;
        core.tick(
            0,
            Ok(Snapshot {
                excluded: vec![std::process::id(), 2],
                suppression: Suppression::default(),
            }),
        );
        assert!(core.child.is_none());
        assert!(!core.status.prompt);
        assert!(core.policy.generation() > old_generation);
        assert_eq!(core.status.detail, Detail::HelperMissing);
        let owner = MeetingDetectionOwner::default();
        *owner.core.lock().unwrap() = core_with_child("exec /bin/sleep 30");
        owner.set_enabled(false, None, Arc::new(snapshot), Arc::new(|_| ()));
        assert!(owner.core.lock().unwrap().child.is_none());
        *owner.core.lock().unwrap() = core_with_child("exec /bin/sleep 30");
        owner.shutdown();
        assert!(owner.core.lock().unwrap().child.is_none());
        assert!(!owner.status().enabled);
    }

    #[test]
    fn supervisor_power_sleep_clock_jump_and_wake_fences_old_frames() {
        let mut core = Core::default();
        core.policy.set_enabled(true);
        core.status.enabled = true;
        let old = core.policy.generation();
        core.power_event(crate::platform::power::PowerEvent::WillSleep, 0);
        core.tick(300_000, snapshot());
        assert!(core.sleeping);
        assert!(!core.needs_start);
        core.power_event(crate::platform::power::PowerEvent::DidWake, 300_000);
        assert!(core.needs_start);
        assert_eq!(core.retry_at, 301_500);
        core.accept(active(old), 301_500, Suppression::default());
        assert!(!core.status.prompt);
        assert_eq!(core.status.detail, Detail::Starting);
        core.tick(301_499, snapshot());
        assert_eq!(core.status.detail, Detail::Starting);
    }

    #[test]
    fn supervisor_power_stale_fault_retries_with_capped_backoff() {
        let mut core = Core::default();
        core.status.enabled = true;
        core.policy.set_enabled(true);
        core.last_tick = Some(0);
        core.tick(300_000, snapshot());
        assert_eq!(core.status.detail, Detail::Stale);
        assert!(core.needs_start, "stale must schedule recovery");
        assert_eq!(core.retry_at, 301_000);
        for (now, delay) in [(301_000, 2_000), (303_000, 5_000), (308_000, 5_000)] {
            core.last_tick = Some(now);
            core.fault(Detail::Exited);
            assert_eq!(core.retry_at, now + delay);
        }
    }

    #[test]
    fn framing_is_bounded_and_rejects_bursts() {
        let mut wire = Wire::default();
        let frame = b"{\"app_kind\":\"unknown\",\"generation\":\"1\",\"state\":\"active\",\"version\":\"1\",\"mic_in_use\":true,\"speaker_in_use\":true,\"camera_in_use\":false}\n";
        for byte in &frame[..frame.len() - 1] {
            assert!(wire.push(*byte, 0).unwrap().is_none());
        }
        assert!(wire.push(b'\n', 0).unwrap().is_some());
        assert!(frame
            .iter()
            .try_for_each(|byte| wire.push(*byte, 0).map(|_| ()))
            .is_err());
        let mut oversized = Wire::default();
        for _ in 0..256 {
            assert!(oversized.push(b' ', 0).unwrap().is_none());
        }
        assert!(oversized.push(b'\n', 0).is_err());
    }
}
