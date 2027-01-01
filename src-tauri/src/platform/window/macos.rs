use objc2_app_kit::{NSWindow, NSWindowCollectionBehavior as Behavior};
use tauri::Manager;

// tao's visibleOnAllWorkspaces toggles CanJoinAllSpaces. AppKit also needs
// FullScreenAuxiliary to render the HUD over a full-screen Space.
fn add_fullscreen_auxiliary_behavior(current: Behavior) -> Behavior {
    current | Behavior::FullScreenAuxiliary | Behavior::CanJoinAllSpaces
}

pub(crate) fn configure_hud(app: &tauri::App) {
    let Some(window) = app.get_webview_window("main") else {
        return;
    };
    let Ok(ns_window_ptr) = window.ns_window() else {
        eprintln!(
            "[tauri] MAC-01: could not obtain ns_window handle, skipping fullscreen-auxiliary fix"
        );
        return;
    };
    if ns_window_ptr.is_null() {
        return;
    }
    // The native handle is only used from AppKit's main thread.
    let ptr = ns_window_ptr as usize;
    let _ = window.run_on_main_thread(move || {
        let ns_window: &NSWindow = unsafe { &*(ptr as *mut NSWindow) };
        let current = ns_window.collectionBehavior();
        ns_window.setCollectionBehavior(add_fullscreen_auxiliary_behavior(current));
    });
}

pub(crate) fn handle_application_event(app: &tauri::AppHandle, event: &tauri::RunEvent) {
    let tauri::RunEvent::Reopen { .. } = event else {
        return;
    };
    // The borderless HUD is hidden, so restore it when the Dock icon is clicked.
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.set_focus();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fullscreen_auxiliary_behavior_adds_bits_without_clearing_existing() {
        let existing = Behavior::CanJoinAllSpaces | Behavior::Managed;
        let updated = add_fullscreen_auxiliary_behavior(existing);
        assert!(updated.contains(Behavior::FullScreenAuxiliary));
        assert!(updated.contains(existing));
    }

    #[test]
    fn fullscreen_auxiliary_behavior_is_idempotent() {
        let once = add_fullscreen_auxiliary_behavior(Behavior::empty());
        assert!(once.contains(Behavior::FullScreenAuxiliary | Behavior::CanJoinAllSpaces));
        assert_eq!(once, add_fullscreen_auxiliary_behavior(once));
    }
}
