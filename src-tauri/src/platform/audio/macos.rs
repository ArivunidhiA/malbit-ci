use super::{AudioChannel, PlatformAudio};
use std::{path::Path, process::Command};
pub(crate) const CAPTURE_STOP_BUDGET: std::time::Duration = std::time::Duration::from_millis(1400);
pub struct MacosAudio;
pub(super) fn mic_rebind_already_debounced(exit_code: i32, reason: &str) -> bool {
    // The mic helper debounces this route change before requesting recovery.
    // It exits with 9 only after admitting clean EOS for the old epoch.
    exit_code == 9 && reason == "device-changed"
}

impl PlatformAudio for MacosAudio {
    fn command(&self, _channel: AudioChannel, helper: &Path) -> Command {
        // Helper selects Core Audio process taps on >=14.2, legacy SCK below.
        Command::new(helper)
    }
}
