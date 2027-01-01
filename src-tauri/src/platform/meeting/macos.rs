//! Decoder for the supervised macOS metadata helper's bounded snapshots.
use super::{MeetingSignal, PlatformMeetingDetector};

pub(crate) struct MacosMeetingDetector<'a> {
    frame: &'a [u8],
}
impl<'a> MacosMeetingDetector<'a> {
    pub(crate) fn new(frame: &'a [u8]) -> Self {
        Self { frame }
    }
}
impl PlatformMeetingDetector for MacosMeetingDetector<'_> {
    fn sample(&mut self) -> Result<MeetingSignal, String> {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Frame {
            version: String,
            generation: String,
            state: String,
            app_kind: String,
            mic_in_use: bool,
            speaker_in_use: bool,
            camera_in_use: bool,
        }
        if self.frame.len() > 256 || self.frame.last() != Some(&b'\n') {
            return Err("invalid meeting snapshot framing".into());
        }
        let frame: Frame =
            serde_json::from_slice(self.frame).map_err(|_| "invalid meeting snapshot")?;
        if frame.version != "1"
            || frame.generation.parse::<u64>().is_err()
            || !matches!(frame.state.as_str(), "active" | "idle" | "unavailable")
        {
            return Err("invalid meeting snapshot metadata".into());
        }
        Ok(MeetingSignal {
            active_app: match frame.app_kind.as_str() {
                "zoom" | "teams" | "meet" | "webex" | "slack" | "facetime" => Some(frame.app_kind),
                "unknown" | "none" | "browser" | "multiple" => None,
                _ => return Err("invalid meeting application category".into()),
            },
            mic_in_use: frame.mic_in_use,
            speaker_in_use: frame.speaker_in_use,
            camera_in_use: frame.camera_in_use,
            calendar_event_title: None,
            confidence: 0.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn platform_meeting_adapter_requires_complete_native_metadata() {
        let incomplete = b"{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\"}\n";
        assert!(MacosMeetingDetector::new(incomplete).sample().is_err());
        for camera in [true, false] {
            let frame = format!("{{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\",\"mic_in_use\":true,\"speaker_in_use\":false,\"camera_in_use\":{camera}}}\n");
            let signal = MacosMeetingDetector::new(frame.as_bytes())
                .sample()
                .unwrap();
            assert!(signal.mic_in_use);
            assert_eq!(signal.camera_in_use, camera);
            assert!(signal.calendar_event_title.is_none());
        }
    }
}
