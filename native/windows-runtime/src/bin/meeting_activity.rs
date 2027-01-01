//! Explicitly invoked metadata diagnostic foundation; host remains unsupported.
//! Does not open an audio stream or inspect audio/process/window content.

#[path = "../meeting_activity_metadata.rs"]
mod metadata;

#[cfg(not(target_os = "windows"))]
fn main() { std::process::exit(2); }

#[cfg(target_os = "windows")]
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Ok(config) = metadata::Configuration::parse(&args) else { std::process::exit(2); };
    let code = match adapter::run(&config) {
        Ok(()) => 0,
        Err(()) => {
            // Deliberately no HRESULT, process/device identity or API payload.
            let _ = adapter::emit(metadata::Activity::Unavailable, config.generation);
            1
        }
    };
    std::process::exit(code);
}

#[cfg(target_os = "windows")]
mod adapter {
    use super::metadata::{self, Activity, Configuration, ProcessInstance, SessionMetadata,
        SessionState, MAX_ENDPOINTS, MAX_SESSIONS};
    use std::io::Write;
    use std::mem::size_of;
    use std::sync::{Arc, Mutex, atomic::{AtomicBool, Ordering}};
    use std::time::Duration;
    use windows::core::{implement, Interface, IUnknown, PCWSTR, Ref};
    use windows::Win32::Foundation::{CloseHandle, FILETIME, HANDLE, PROPERTYKEY, WAIT_TIMEOUT};
    use windows::Win32::Media::Audio::{
        eCapture, AudioSessionStateActive, AudioSessionStateInactive, AudioSessionStateExpired,
        DEVICE_STATE, DEVICE_STATE_ACTIVE, EDataFlow, ERole, IAudioSessionControl,
        IAudioSessionControl2, IAudioSessionManager2, IAudioSessionNotification,
        IAudioSessionNotification_Impl, IMMDeviceEnumerator, IMMNotificationClient,
        IMMNotificationClient_Impl, MMDeviceEnumerator,
    };
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CoUninitialize,
        CLSCTX_ALL, COINIT_MULTITHREADED};
    use windows::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot,
        Process32FirstW, Process32NextW, PROCESSENTRY32W, TH32CS_SNAPPROCESS};
    use windows::Win32::System::SystemInformation::GetTickCount64;
    use windows::Win32::System::Threading::{GetCurrentProcessId, GetProcessTimes,
        OpenProcess, WaitForSingleObject, PROCESS_QUERY_LIMITED_INFORMATION, PROCESS_SYNCHRONIZE};

    struct OwnedHandle(HANDLE);
    impl Drop for OwnedHandle {
        fn drop(&mut self) { unsafe { let _ = CloseHandle(self.0); } }
    }

    struct Com;
    impl Drop for Com { fn drop(&mut self) { unsafe { CoUninitialize(); } } }

    fn process_created(handle: HANDLE) -> Result<u64, ()> {
        let (mut created, mut exited, mut kernel, mut user) =
            (FILETIME::default(), FILETIME::default(), FILETIME::default(), FILETIME::default());
        unsafe { GetProcessTimes(handle, &mut created, &mut exited, &mut kernel, &mut user) }
            .map_err(|_| ())?;
        Ok((u64::from(created.dwHighDateTime) << 32) | u64::from(created.dwLowDateTime))
    }

    fn parent_matches(owner: u32) -> Result<bool, ()> {
        let snapshot = OwnedHandle(unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) }
            .map_err(|_| ())?);
        let mut entry = PROCESSENTRY32W { dwSize: size_of::<PROCESSENTRY32W>() as u32,
            ..Default::default() };
        unsafe { Process32FirstW(snapshot.0, &mut entry) }.map_err(|_| ())?;
        // Bound the OS process metadata walk. No executable-name field is read.
        for _ in 0..65_536 {
            if entry.th32ProcessID == unsafe { GetCurrentProcessId() } {
                return Ok(entry.th32ParentProcessID == owner);
            }
            if unsafe { Process32NextW(snapshot.0, &mut entry) }.is_err() { break; }
        }
        Err(())
    }

    struct Exclusion {
        instance: ProcessInstance,
        handle: OwnedHandle,
    }
    impl Exclusion {
        fn open(instance: ProcessInstance) -> Result<Self, ()> {
            let handle = OwnedHandle(unsafe {
                OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE, false, instance.pid)
            }.map_err(|_| ())?);
            if process_created(handle.0)? != instance.created { return Err(()); }
            let result = Self { instance, handle };
            if !result.alive() { return Err(()); }
            Ok(result)
        }
        fn alive(&self) -> bool {
            unsafe { WaitForSingleObject(self.handle.0, 0) == WAIT_TIMEOUT }
        }
    }

    // WASAPI notifications and the owner execute in the same COM MTA. This
    // wrapper only transfers retained session references inside that apartment;
    // no interface is accessed from an uninitialized Rust worker thread.
    struct MtaSession(IAudioSessionControl);
    unsafe impl Send for MtaSession {}

    struct Inbox {
        sessions: Mutex<Vec<MtaSession>>,
        invalid: AtomicBool,
        topology_changed: AtomicBool,
        closed: AtomicBool,
    }
    impl Inbox {
        fn new() -> Self {
            Self { sessions: Mutex::new(Vec::with_capacity(MAX_SESSIONS)),
                invalid: AtomicBool::new(false), topology_changed: AtomicBool::new(false),
                closed: AtomicBool::new(false) }
        }
    }

    #[implement(IAudioSessionNotification)]
    struct SessionNotifications { inbox: Arc<Inbox> }
    impl IAudioSessionNotification_Impl for SessionNotifications_Impl {
        fn OnSessionCreated(&self, session: Ref<'_, IAudioSessionControl>) -> windows::core::Result<()> {
            if self.inbox.closed.load(Ordering::SeqCst) { return Ok(()); }
            // Never wait in a callback, or discard a session and claim complete.
            if let (Some(session), Ok(mut pending)) = (session.as_ref(), self.inbox.sessions.try_lock()) {
                if pending.len() < MAX_SESSIONS {
                    pending.push(MtaSession(session.clone())); // AddRef before returning.
                    return Ok(());
                }
            }
            self.inbox.invalid.store(true, Ordering::SeqCst);
            Ok(())
        }
    }

    #[implement(IMMNotificationClient)]
    struct EndpointNotifications { inbox: Arc<Inbox> }
    impl EndpointNotifications {
        fn changed(&self) { self.inbox.topology_changed.store(true, Ordering::SeqCst); }
    }
    impl IMMNotificationClient_Impl for EndpointNotifications_Impl {
        fn OnDeviceStateChanged(&self, _: &PCWSTR, _: DEVICE_STATE) -> windows::core::Result<()> {
            self.changed(); Ok(())
        }
        fn OnDeviceAdded(&self, _: &PCWSTR) -> windows::core::Result<()> { self.changed(); Ok(()) }
        fn OnDeviceRemoved(&self, _: &PCWSTR) -> windows::core::Result<()> { self.changed(); Ok(()) }
        fn OnDefaultDeviceChanged(&self, _: EDataFlow, _: ERole, _: &PCWSTR) -> windows::core::Result<()> {
            self.changed(); Ok(())
        }
        fn OnPropertyValueChanged(&self, _: &PCWSTR, _: &PROPERTYKEY) -> windows::core::Result<()> {
            self.changed(); Ok(())
        }
    }

    struct Session {
        identity: IUnknown,
        control: IAudioSessionControl2,
    }

    struct Monitor {
        enumerator: IMMDeviceEnumerator,
        endpoints: IMMNotificationClient,
        notifications: IAudioSessionNotification,
        managers: Vec<IAudioSessionManager2>,
        sessions: Vec<Session>,
        inbox: Arc<Inbox>,
    }
    impl Monitor {
        fn new() -> Result<Self, ()> {
            let enumerator: IMMDeviceEnumerator = unsafe {
                CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)
            }.map_err(|_| ())?;
            let inbox = Arc::new(Inbox::new());
            let endpoints: IMMNotificationClient = EndpointNotifications { inbox: inbox.clone() }.into();
            let notifications: IAudioSessionNotification = SessionNotifications { inbox: inbox.clone() }.into();
            unsafe { enumerator.RegisterEndpointNotificationCallback(&endpoints) }.map_err(|_| ())?;
            Ok(Self { enumerator, endpoints, notifications, managers: Vec::new(),
                sessions: Vec::with_capacity(MAX_SESSIONS), inbox })
        }

        fn retain_session(&mut self, control: IAudioSessionControl) -> Result<(), ()> {
            let identity: IUnknown = control.cast().map_err(|_| ())?;
            if self.sessions.iter().any(|session| session.identity == identity) { return Ok(()); }
            if self.sessions.len() == MAX_SESSIONS { return Err(()); }
            self.sessions.push(Session { identity, control: control.cast().map_err(|_| ())? });
            Ok(())
        }

        fn initialize(&mut self) -> Result<(), ()> {
            let devices = unsafe { self.enumerator.EnumAudioEndpoints(eCapture, DEVICE_STATE_ACTIVE) }
                .map_err(|_| ())?;
            let count = unsafe { devices.GetCount() }.map_err(|_| ())?;
            if count == 0 || count > MAX_ENDPOINTS { return Err(()); }
            for index in 0..count {
                let device = unsafe { devices.Item(index) }.map_err(|_| ())?;
                let manager: IAudioSessionManager2 = unsafe { device.Activate(CLSCTX_ALL, None) }
                    .map_err(|_| ())?;
                unsafe { manager.RegisterSessionNotification(&self.notifications) }.map_err(|_| ())?;
                self.managers.push(manager.clone()); // Retain before any later fallible call.
                let enumerator = unsafe { manager.GetSessionEnumerator() }.map_err(|_| ())?;
                let count = unsafe { enumerator.GetCount() }.map_err(|_| ())?; // Enables callbacks.
                if count < 0 || count as usize > MAX_SESSIONS { return Err(()); }
                for index in 0..count {
                    self.retain_session(unsafe { enumerator.GetSession(index) }.map_err(|_| ())?)?;
                }
            }
            self.drain_notifications()
        }

        fn drain_notifications(&mut self) -> Result<(), ()> {
            let pending = {
                let mut pending = self.inbox.sessions.lock().map_err(|_| ())?;
                std::mem::replace(&mut *pending, Vec::with_capacity(MAX_SESSIONS))
            };
            for session in pending { self.retain_session(session.0)?; }
            if self.inbox.invalid.load(Ordering::SeqCst)
                || self.inbox.topology_changed.load(Ordering::SeqCst) { return Err(()); }
            Ok(())
        }

        fn snapshot(&mut self, excluded: &[u32]) -> Result<Activity, ()> {
            self.drain_notifications()?;
            let mut rows = Vec::with_capacity(self.sessions.len());
            for session in &self.sessions {
                let mut pid = 0;
                // Preserve the positive shared-session HRESULT; the generated
                // Result<u32> convenience method would erase this distinction.
                let status = unsafe {
                    (Interface::vtable(&session.control).GetProcessId)(session.control.as_raw(), &mut pid)
                };
                let state = unsafe { session.control.GetState() }.map_err(|_| ())?;
                let state = if state == AudioSessionStateActive { SessionState::Active }
                    else if state == AudioSessionStateInactive { SessionState::Inactive }
                    else if state == AudioSessionStateExpired { SessionState::Expired }
                    else { SessionState::Unknown };
                rows.push(SessionMetadata { single_process_pid: metadata::single_process_pid(status.0, pid), state });
            }
            // A concurrent callback/topology change makes this sample partial.
            let complete = !self.inbox.invalid.load(Ordering::SeqCst)
                && !self.inbox.topology_changed.load(Ordering::SeqCst)
                && self.inbox.sessions.lock().map_err(|_| ())?.is_empty();
            Ok(metadata::classify_snapshot(complete, true, &rows, excluded))
        }

        fn shutdown(self) -> Result<(), ()> {
            self.inbox.closed.store(true, Ordering::SeqCst);
            let mut complete = true;
            for manager in &self.managers {
                complete &= unsafe { manager.UnregisterSessionNotification(&self.notifications) }.is_ok();
            }
            complete &= unsafe { self.enumerator.UnregisterEndpointNotificationCallback(&self.endpoints) }.is_ok();
            if !complete {
                // Endpoint registration does not AddRef. Keep its callback and
                // all referenced state alive until this helper exits on error.
                std::mem::forget(self);
                return Err(());
            }
            Ok(())
        }
    }

    pub fn emit(activity: Activity, generation: u64) -> Result<(), ()> {
        let frame = activity.frame(generation);
        std::io::stdout().lock().write_all(frame.as_bytes()).map_err(|_| ())
    }

    pub fn run(config: &Configuration) -> Result<(), ()> {
        if !parent_matches(config.owner)? { return Err(()); }
        let exclusions: Vec<Exclusion> = config.excluded.iter().copied()
            .map(Exclusion::open).collect::<Result<_, _>>()?;
        let mut excluded: Vec<u32> = exclusions.iter().map(|entry| entry.instance.pid).collect();
        excluded.push(unsafe { GetCurrentProcessId() });
        // Admission and exact process-instance checks precede COM/device work.
        unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) }.ok().map_err(|_| ())?;
        let com = Com;
        let mut monitor = Monitor::new()?;
        let result: Result<(), ()> = (|| {
            monitor.initialize()?;
            let mut last_tick = unsafe { GetTickCount64() };
            loop {
                if !exclusions.iter().all(Exclusion::alive) { return Err(()); }
                let now = unsafe { GetTickCount64() };
                if now < last_tick || now - last_tick > 2500 { return Err(()); }
                let activity = monitor.snapshot(&excluded)?;
                if !exclusions.iter().all(Exclusion::alive) { return Err(()); }
                let completed = unsafe { GetTickCount64() };
                let activity = metadata::admit_snapshot(activity, now, completed);
                emit(activity, config.generation)?;
                last_tick = now;
                std::thread::sleep(Duration::from_secs(1));
            }
        })();
        let cleanup = monitor.shutdown();
        if cleanup.is_err() {
            // Failed unregistration retains live COM objects until process
            // exit; do not tear their apartment down underneath callbacks.
            std::mem::forget(com);
        }
        result.and(cleanup)
    }
}
