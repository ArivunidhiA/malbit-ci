//! Native power notifications. Consumers own pause/resume policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PowerEvent {
    WillSleep,
    DidWake,
}

#[cfg(target_os = "macos")]
mod macos {
    use super::PowerEvent;
    use objc2::runtime::{AnyObject, ClassBuilder, Sel};
    use objc2::{class, msg_send, sel};
    use std::sync::{Arc, OnceLock};
    type Sink = Arc<dyn Fn(PowerEvent) + Send + Sync>;
    static SINK: OnceLock<Sink> = OnceLock::new();
    extern "C-unwind" fn sleep(_: &AnyObject, _: Sel, _: *mut AnyObject) {
        if let Some(sink) = SINK.get() {
            sink(PowerEvent::WillSleep);
        }
    }
    extern "C-unwind" fn wake(_: &AnyObject, _: Sel, _: *mut AnyObject) {
        if let Some(sink) = SINK.get() {
            sink(PowerEvent::DidWake);
        }
    }
    pub(super) fn subscribe(sink: Sink) -> Result<(), String> {
        if SINK.set(sink).is_err() {
            return Err("power observer already registered".into());
        }
        // [omitted]-lifetime observer: retained until process exit. Notification
        // delivery occurs on NSWorkspace's owning run loop; callbacks do no I/O.
        unsafe {
            let mut builder = ClassBuilder::new(c"MalbitPowerObserver", class!(NSObject))
                .ok_or("power observer class unavailable")?;
            builder.add_method(sel!(willSleep:), sleep as extern "C-unwind" fn(_, _, _));
            builder.add_method(sel!(didWake:), wake as extern "C-unwind" fn(_, _, _));
            let observer: *mut AnyObject = msg_send![builder.register(), new];
            let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            let center: *mut AnyObject = msg_send![workspace, notificationCenter];
            for (name, selector) in [
                (c"NSWorkspaceWillSleepNotification", sel!(willSleep:)),
                (c"NSWorkspaceDidWakeNotification", sel!(didWake:)),
            ] {
                let name: *mut AnyObject =
                    msg_send![class!(NSString), stringWithUTF8String: name.as_ptr()];
                let _: () = msg_send![center, addObserver: observer, selector: selector, name: name, object: std::ptr::null::<AnyObject>()];
            }
        }
        Ok(())
    }
}

pub(crate) fn subscribe(
    sink: std::sync::Arc<dyn Fn(PowerEvent) + Send + Sync>,
) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    return macos::subscribe(sink);
    #[cfg(not(target_os = "macos"))]
    {
        let _ = sink;
        Err("native power adapter not yet qualified on this platform".into())
    }
}
