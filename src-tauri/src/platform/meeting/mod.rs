//! Metadata-only native detector contract. No capture authority.
pub(crate) use crate::meeting_detection::MeetingSignal;

pub(crate) trait PlatformMeetingDetector {
    fn sample(&mut self) -> Result<MeetingSignal, String>;
}

#[cfg(target_os = "macos")]
pub(crate) mod macos;
