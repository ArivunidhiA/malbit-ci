//! Parent-owned keydown target. The speech helper never chooses where text lands.
use std::ffi::c_void;
use std::time::{Duration, Instant};
type Ref = *const c_void;
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Range {
    location: isize,
    length: isize,
}
#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXIsProcessTrusted() -> bool;
    fn AXUIElementCreateSystemWide() -> Ref;
    #[cfg(test)]
    fn AXUIElementCreateApplication(pid: i32) -> Ref;
    fn AXUIElementGetTypeID() -> usize;
    fn AXUIElementSetMessagingTimeout(element: Ref, seconds: f32) -> i32;
    fn AXUIElementGetPid(element: Ref, pid: *mut i32) -> i32;
    fn AXUIElementCopyAttributeValue(element: Ref, attribute: Ref, value: *mut Ref) -> i32;
    fn AXUIElementIsAttributeSettable(element: Ref, attribute: Ref, value: *mut u8) -> i32;
    fn AXUIElementSetAttributeValue(element: Ref, attribute: Ref, value: Ref) -> i32;
    fn AXValueGetTypeID() -> usize;
    fn AXValueGetValue(value: Ref, kind: i32, output: *mut Range) -> bool;
}
#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFRelease(value: Ref);
    fn CFEqual(a: Ref, b: Ref) -> bool;
    fn CFGetTypeID(value: Ref) -> usize;
    fn CFStringGetTypeID() -> usize;
    fn CFStringCreateWithBytes(
        allocator: Ref,
        bytes: *const u8,
        count: isize,
        encoding: u32,
        external: bool,
    ) -> Ref;
}
struct Owned(Ref);
// AXUIElement and immutable CFString references support use across threads; the
// session mutex serializes access to this target and its lifetime.
unsafe impl Send for Owned {}
impl Drop for Owned {
    fn drop(&mut self) {
        unsafe { CFRelease(self.0) }
    }
}
impl Owned {
    fn new(value: Ref) -> Option<Self> {
        (!value.is_null()).then_some(Self(value))
    }
    fn string(value: &str) -> Option<Self> {
        Self::new(unsafe {
            CFStringCreateWithBytes(
                std::ptr::null(),
                value.as_ptr(),
                value.len() as isize,
                0x08000100,
                false,
            )
        })
    }
    fn attribute(&self, name: &str) -> Option<Self> {
        let name = Self::string(name)?;
        let mut value = std::ptr::null();
        (unsafe { AXUIElementCopyAttributeValue(self.0, name.0, &mut value) } == 0)
            .then(|| Self::new(value))
            .flatten()
    }
}
pub(super) struct Target {
    element: Owned,
    pid: i32,
    value: Owned,
    range: Range,
}
impl Target {
    pub(super) fn capture(expected_pid: i32) -> Option<Self> {
        if !unsafe { AXIsProcessTrusted() } {
            return None;
        }
        let system = Owned::new(unsafe { AXUIElementCreateSystemWide() })?;
        // A system-wide timeout is process-wide per the SDK. Dictation is the
        // parent's only AX caller, and this is reached only after explicit opt-in.
        if unsafe { AXUIElementSetMessagingTimeout(system.0, 0.05) } != 0 {
            return None;
        }
        let element = system.attribute("AXFocusedUIElement")?;
        if unsafe { CFGetTypeID(element.0) != AXUIElementGetTypeID() } {
            return None;
        }
        if unsafe { AXUIElementSetMessagingTimeout(element.0, 0.05) } != 0 {
            return None;
        }
        let mut pid = 0;
        if unsafe { AXUIElementGetPid(element.0, &mut pid) } != 0
            || expected_pid <= 0
            || pid != expected_pid
        {
            return None;
        }
        let secure = Owned::string("AXSecureTextField")?;
        if element
            .attribute("AXSubrole")
            .is_some_and(|subrole| unsafe { CFEqual(subrole.0, secure.0) })
        {
            return None;
        }
        let value = element.attribute("AXValue")?;
        if unsafe { CFGetTypeID(value.0) != CFStringGetTypeID() } {
            return None;
        }
        let selected = element.attribute("AXSelectedTextRange")?;
        let mut range = Range::default();
        if unsafe {
            CFGetTypeID(selected.0) != AXValueGetTypeID()
                || !AXValueGetValue(selected.0, 4, &mut range)
        } {
            return None;
        }
        let selected_text = Owned::string("AXSelectedText")?;
        let mut settable = 0;
        if unsafe { AXUIElementIsAttributeSettable(element.0, selected_text.0, &mut settable) } != 0
            || settable == 0
        {
            return None;
        }
        Some(Self {
            element,
            pid,
            value,
            range,
        })
    }
    fn matches(&self, other: &Self) -> bool {
        self.pid == other.pid
            && unsafe {
                CFEqual(self.element.0, other.element.0) && CFEqual(self.value.0, other.value.0)
            }
            && self.range.location == other.range.location
            && self.range.length == other.range.length
    }
    pub(super) fn unchanged(&self) -> bool {
        Self::capture(self.pid).is_some_and(|current| self.matches(&current))
    }
    pub(super) fn insert(&self, text: &str, deadline: Instant) -> bool {
        if text.trim().is_empty() || !self.unchanged() {
            return false;
        }
        let Some(attribute) = Owned::string("AXSelectedText") else {
            return false;
        };
        let Some(text) = Owned::string(text) else {
            return false;
        };
        deadline.saturating_duration_since(Instant::now()) >= Duration::from_millis(50)
            && unsafe { AXUIElementSetAttributeValue(self.element.0, attribute.0, text.0) == 0 }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn target(element: Ref) -> Target {
        Target {
            element: Owned::new(element).unwrap(),
            pid: std::process::id() as i32,
            value: Owned::string("same text").unwrap(),
            range: Range {
                location: 0,
                length: 0,
            },
        }
    }
    #[test]
    fn messaging_timeouts_can_be_bounded_without_reading_a_field_or_prompting() {
        let system = Owned::new(unsafe { AXUIElementCreateSystemWide() }).unwrap();
        let application =
            Owned::new(unsafe { AXUIElementCreateApplication(std::process::id() as i32) }).unwrap();
        assert_eq!(unsafe { AXUIElementSetMessagingTimeout(system.0, 0.05) }, 0);
        assert_eq!(
            unsafe { AXUIElementSetMessagingTimeout(application.0, 0.05) },
            0
        );
    }
    #[test]
    fn same_process_and_content_do_not_authorize_a_different_ax_element() {
        let application =
            target(unsafe { AXUIElementCreateApplication(std::process::id() as i32) });
        let different_element = target(unsafe { AXUIElementCreateSystemWide() });
        assert!(
            !application.matches(&different_element),
            "same PID/content must not replace keydown identity"
        );
    }
    #[test]
    fn separately_created_references_to_the_same_ax_element_match() {
        let first = target(unsafe { AXUIElementCreateApplication(std::process::id() as i32) });
        let same = target(unsafe { AXUIElementCreateApplication(std::process::id() as i32) });
        assert!(first.matches(&same));
    }
}
