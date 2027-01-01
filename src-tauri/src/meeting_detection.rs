//! Metadata-only meeting prompt policy. No capture, I/O, or native API access.
//! Timing values below are policy defaults pending packaged-product qualification.
//! Observe-only: the future adapter must supply bounded periodic snapshots or
//! integrate a timer plus freshness expiry. A single active edge never prompts.

const DEBOUNCE_MS: u64 = 3_000;
const END_EPISODE_MS: u64 = 10_000;
const SNOOZE_MS: u64 = 30 * 60 * 1_000;

/// Local OS metadata; calendar context is optional and never grants capture.
#[derive(Clone, Debug, Default)]
pub(crate) struct MeetingSignal {
    pub(crate) active_app: Option<String>,
    pub(crate) mic_in_use: bool,
    pub(crate) speaker_in_use: bool,
    pub(crate) camera_in_use: bool,
    // Optional adapter metadata; never grants capture or affects corroboration.
    #[allow(dead_code)]
    pub(crate) calendar_event_title: Option<String>,
    // Preserve the metadata contract without turning confidence into authority.
    #[allow(dead_code)]
    pub(crate) confidence: f32,
}

impl MeetingSignal {
    fn corroborated(&self) -> bool {
        // A running application or calendar entry alone is not evidence of a call.
        self.mic_in_use && (self.speaker_in_use || self.camera_in_use || self.active_app.is_some())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Activity {
    Active,
    Idle,
    Unavailable,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AppKind {
    None,
    Unknown,
    Zoom,
    Teams,
    Meet,
    Webex,
    Slack,
    FaceTime,
    Browser,
    Multiple,
}

/// Fixed-size metadata after validation. Transport readers must bound their
/// buffers before passing a complete JSONL frame to `parse_frame`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Observation {
    generation: u64,
    activity: Activity,
    _app_kind: AppKind,
}

impl Observation {
    pub(crate) fn with_signal(mut self, signal: MeetingSignal) -> Self {
        if self.activity != Activity::Unavailable {
            self.activity = if signal.corroborated() {
                Activity::Active
            } else {
                Activity::Idle
            };
        }
        self
    }

    pub(crate) fn matches_generation(&self, generation: u64) -> bool {
        self.generation == generation
    }

    pub(crate) fn is_available(&self) -> bool {
        self.activity != Activity::Unavailable
    }

    /// Admit one complete Swift JSONL frame. The 256-byte limit includes LF.
    /// Deserialize directly to fields: a generic JSON object would erase
    /// duplicate keys before the metadata policy could reject them.
    pub(crate) fn parse_frame(frame: &[u8]) -> Result<Self, ()> {
        if frame.is_empty() || frame.len() > 256 || frame.last() != Some(&b'\n') {
            return Err(());
        }
        let body = &frame[..frame.len() - 1];
        if body.iter().any(|byte| matches!(byte, b'\n' | b'\r'))
            || body.iter().find(|byte| !byte.is_ascii_whitespace()) != Some(&b'{')
        {
            return Err(());
        }
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            version: String,
            generation: String,
            state: String,
            app_kind: String,
            #[serde(default)]
            mic_in_use: Option<bool>,
            #[serde(default)]
            speaker_in_use: Option<bool>,
            #[serde(default)]
            camera_in_use: Option<bool>,
        }
        let fields: Fields = serde_json::from_slice(body).map_err(|_| ())?;
        let state = if let Some(mic) = fields.mic_in_use {
            let signal = MeetingSignal {
                mic_in_use: mic,
                speaker_in_use: fields.speaker_in_use.ok_or(())?,
                camera_in_use: fields.camera_in_use.ok_or(())?,
                active_app: match fields.app_kind.as_str() {
                    "zoom" | "teams" | "webex" | "meet" | "slack" | "facetime" => {
                        Some(fields.app_kind.clone())
                    }
                    _ => None,
                },
                ..Default::default()
            };
            if fields.state == "unavailable" {
                "unavailable"
            } else if signal.corroborated() {
                "active"
            } else {
                "idle"
            }
        } else {
            &fields.state
        };
        let app = if fields.mic_in_use.is_none() || state == "active" {
            fields.app_kind.as_str()
        } else {
            "none"
        };
        Self::parse(&[
            ("version", &fields.version),
            ("generation", &fields.generation),
            ("state", state),
            ("app_kind", app),
        ])
    }

    pub(crate) fn parse(fields: &[(&str, &str)]) -> Result<Self, ()> {
        if fields.len() != 4 {
            return Err(());
        }
        let mut version = None;
        let mut generation = None;
        let mut activity = None;
        let mut app = None;
        for &(key, value) in fields {
            if key.len() > 10 || value.len() > 20 {
                return Err(());
            }
            match key {
                "version" if version.is_none() && value == "1" => version = Some(()),
                "generation"
                    if generation.is_none()
                        && !value.is_empty()
                        && value.bytes().all(|b| b.is_ascii_digit()) =>
                {
                    generation = Some(value.parse::<u64>().map_err(|_| ())?);
                }
                "state" if activity.is_none() => {
                    activity = Some(match value {
                        "active" => Activity::Active,
                        "idle" => Activity::Idle,
                        "unavailable" => Activity::Unavailable,
                        _ => return Err(()),
                    })
                }
                "app_kind" if app.is_none() => {
                    app = Some(match value {
                        "none" => AppKind::None,
                        "unknown" => AppKind::Unknown,
                        "zoom" => AppKind::Zoom,
                        "teams" => AppKind::Teams,
                        "meet" => AppKind::Meet,
                        "webex" => AppKind::Webex,
                        "slack" => AppKind::Slack,
                        "facetime" => AppKind::FaceTime,
                        "browser" => AppKind::Browser,
                        "multiple" => AppKind::Multiple,
                        _ => return Err(()),
                    })
                }
                _ => return Err(()),
            }
        }
        version.ok_or(())?;
        let activity = activity.ok_or(())?;
        let app = app.ok_or(())?;
        if (activity == Activity::Active) == (app == AppKind::None) {
            return Err(());
        }
        Ok(Self {
            generation: generation.ok_or(())?,
            activity,
            _app_kind: app,
        })
    }
}

#[cfg(test)]
mod fusion_tests {
    use super::*;
    #[test]
    fn platform_meeting_native_frames_require_sustained_dual_audio() {
        let mut policy = Policy::default();
        policy.set_enabled(true);
        for (time, mic, speaker, expected) in [
            (0, false, true, false),
            (1_000, true, true, false),
            (3_999, true, true, false),
            (4_000, true, true, true),
        ] {
            let frame = format!("{{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\",\"mic_in_use\":{mic},\"speaker_in_use\":{speaker},\"camera_in_use\":false}}\n");
            let observation = Observation::parse_frame(frame.as_bytes()).unwrap();
            assert_eq!(
                policy
                    .observe(observation, time, Suppression::default())
                    .is_some(),
                expected
            );
        }
    }

    #[test]
    fn platform_meeting_rejects_playback_and_requires_corroboration() {
        let mut signal = MeetingSignal {
            speaker_in_use: true,
            ..Default::default()
        };
        assert!(!signal.corroborated());
        signal.mic_in_use = true;
        assert!(signal.corroborated());
        signal.speaker_in_use = false;
        assert!(!signal.corroborated());
        signal.active_app = Some("zoom".into());
        assert!(signal.corroborated());
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Suppression {
    pub(crate) recording: bool,
    pub(crate) pending: bool,
    pub(crate) finalizing: bool,
}

/// This intent carries no recording authority and cannot start capture.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PromptIntent;

#[derive(Default)]
pub(crate) struct Policy {
    enabled: bool,
    generation: u64,
    last_ms: Option<u64>,
    active_since: Option<u64>,
    idle_since: Option<u64>,
    handled: bool,
    snooze_until: Option<u64>,
}

impl Policy {
    pub(crate) fn generation(&self) -> u64 {
        self.generation
    }

    /// Fence callbacks across helper restart, suspend/resume, or device rebuild.
    /// Preserve consent and snooze, but require fresh activity evidence.
    pub(crate) fn reset_source(&mut self) {
        let next = self.generation.checked_add(1);
        self.generation = next.unwrap_or(u64::MAX);
        self.enabled &= next.is_some();
        self.active_since = None;
        self.idle_since = None;
        self.handled = false;
    }

    pub(crate) fn set_enabled(&mut self, enabled: bool) {
        if self.enabled == enabled {
            return;
        }
        // Never wrap back into an old helper generation. Exhaustion fails off.
        let next = self.generation.checked_add(1);
        *self = Self {
            generation: next.unwrap_or(u64::MAX),
            enabled: enabled && next.is_some(),
            ..Self::default()
        };
    }

    fn accept_time(&mut self, now_ms: u64) -> bool {
        if self.last_ms.is_some_and(|last| now_ms < last) {
            self.active_since = None;
            self.idle_since = None;
            return false;
        }
        self.last_ms = Some(now_ms);
        true
    }

    pub(crate) fn episode_ended(&self, now_ms: u64) -> bool {
        self.idle_since
            .is_some_and(|since| now_ms.saturating_sub(since) >= END_EPISODE_MS)
    }

    pub(crate) fn dismiss(&mut self) {
        self.handled = true;
    }

    pub(crate) fn suppress(&mut self) {
        self.active_since = None;
        self.idle_since = None;
    }

    pub(crate) fn snooze(&mut self, now_ms: u64) {
        if !self.enabled || !self.accept_time(now_ms) {
            return;
        }
        self.snooze_until = Some(now_ms.saturating_add(SNOOZE_MS));
        self.active_since = None;
        self.handled = false;
    }

    /// Caller supplies elapsed milliseconds from one monotonic clock, never
    /// wall time. A stale generation cannot mutate the current episode.
    pub(crate) fn observe(
        &mut self,
        observation: Observation,
        now_ms: u64,
        suppression: Suppression,
    ) -> Option<PromptIntent> {
        if !self.enabled || observation.generation != self.generation || !self.accept_time(now_ms) {
            return None;
        }
        if suppression.recording || suppression.pending || suppression.finalizing {
            self.suppress();
            return None;
        }
        match observation.activity {
            Activity::Unavailable => {
                self.active_since = None;
                self.idle_since = None;
                return None;
            }
            Activity::Idle => {
                self.active_since = None;
                self.idle_since.get_or_insert(now_ms);
                if self.episode_ended(now_ms) {
                    self.handled = false;
                }
                return None;
            }
            Activity::Active => self.idle_since = None,
        }
        if self.handled || self.snooze_until.is_some_and(|until| now_ms < until) {
            self.active_since = None;
            return None;
        }
        let since = *self.active_since.get_or_insert(now_ms);
        if now_ms - since < DEBOUNCE_MS {
            return None;
        }
        self.handled = true;
        Some(PromptIntent)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_admits_swift_frames_and_preserves_policy_on_rejection() {
        let valid = b"{\"app_kind\":\"unknown\",\"generation\":\"1\",\"state\":\"active\",\"version\":\"1\"}\n";
        let mut policy = Policy::default();
        let observation = Observation::parse_frame(valid).unwrap();
        assert_eq!(policy.observe(observation, 0, Suppression::default()), None);
        policy.set_enabled(true);
        assert_eq!(policy.observe(observation, 0, Suppression::default()), None);
        for invalid in [
            "", "\n", "{}\n", "{}", "{}\n{}\n", "{\n}\n",
            "[\"1\",\"1\",\"active\",\"unknown\"]\n",
            "{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\"}{}\n",
            "{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\"}\r\n",
            "{\"version\":\"1\",\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\"}\n",
            "{\"version\":1,\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\"}\n",
            "{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"none\"}\n",
            "{\"version\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\",\"title\":\"private\"}\n",
        ] {
            assert!(Observation::parse_frame(invalid.as_bytes()).is_err(), "{invalid:?}");
        }
        // Rejected input cannot reset the existing debounce or advance its time.
        assert_eq!(policy.last_ms, Some(0));
        assert_eq!(policy.active_since, Some(0));
        assert_eq!(
            policy.observe(observation, 3_000, Suppression::default()),
            Some(PromptIntent)
        );
        let mut boundary = valid.to_vec();
        boundary.splice(0..0, std::iter::repeat_n(b' ', 256 - valid.len()));
        assert_eq!(boundary.len(), 256);
        assert!(Observation::parse_frame(&boundary).is_ok());
        boundary.insert(0, b' ');
        assert!(Observation::parse_frame(&boundary).is_err());
        assert!(Observation::parse_frame(&[0xff, b'\n']).is_err());
    }

    #[test]
    fn wire_rejects_wrong_types_duplicates_and_invalid_metadata() {
        let valid = serde_json::json!({"version":"1", "generation":"1", "state":"active", "app_kind":"unknown"});
        for key in ["version", "generation", "state", "app_kind"] {
            for value in [
                serde_json::json!(1),
                serde_json::json!(null),
                serde_json::json!(false),
                serde_json::json!([]),
                serde_json::json!({}),
            ] {
                let mut fields = valid.clone();
                fields[key] = value;
                let frame = fields.to_string() + "\n";
                assert!(Observation::parse_frame(frame.as_bytes()).is_err());
            }
            let duplicate = format!("{{\"{key}\":{},{}\n", valid[key], &valid.to_string()[1..]);
            assert!(Observation::parse_frame(duplicate.as_bytes()).is_err());
        }
        for (key, values) in [
            ("version", vec!["", "2"]),
            (
                "generation",
                vec!["", "-1", "+1", " 1", "18446744073709551616"],
            ),
            ("state", vec!["", "recording", "idle", "unavailable"]),
            ("app_kind", vec!["", "none", "/private", "unknown\n"]),
        ] {
            for value in values {
                let mut fields = valid.clone();
                fields[key] = serde_json::json!(value);
                let frame = fields.to_string() + "\n";
                assert!(Observation::parse_frame(frame.as_bytes()).is_err());
            }
        }
        for state in ["idle", "unavailable"] {
            let frame = format!("{{\"version\":\"1\",\"generation\":\"18446744073709551615\",\"state\":\"{state}\",\"app_kind\":\"none\"}}\n");
            assert!(Observation::parse_frame(frame.as_bytes()).is_ok());
        }
        let escaped_duplicate = b"{\"version\":\"1\",\"\\u0076ersion\":\"1\",\"generation\":\"1\",\"state\":\"active\",\"app_kind\":\"unknown\"}\n";
        assert!(Observation::parse_frame(escaped_duplicate).is_err());
    }

    fn active(generation: u64) -> Observation {
        Observation::parse(&[
            ("version", "1"),
            ("generation", &generation.to_string()),
            ("state", "active"),
            ("app_kind", "zoom"),
        ])
        .unwrap()
    }

    #[test]
    fn contract_rejects_content_and_invalid_metadata() {
        for fields in [
            vec![
                ("version", "1"),
                ("generation", "1"),
                ("state", "active"),
                ("title", "private"),
            ],
            vec![
                ("version", "2"),
                ("generation", "1"),
                ("state", "active"),
                ("app_kind", "zoom"),
            ],
            vec![
                ("version", "1"),
                ("generation", "1"),
                ("state", "active"),
                ("app_kind", "/private"),
            ],
            vec![
                ("version", "1"),
                ("generation", "1"),
                ("state", "idle"),
                ("app_kind", "zoom"),
            ],
            vec![
                ("version", "1"),
                ("generation", "1"),
                ("state", "active"),
                ("app_kind", "zoom"),
                ("path", "secret"),
            ],
        ] {
            assert!(Observation::parse(&fields).is_err());
        }
        for generation in [
            "",
            "-1",
            "+1",
            " 1",
            "18446744073709551616",
            "000000000000000000001",
        ] {
            assert!(Observation::parse(&[
                ("version", "1"),
                ("generation", generation),
                ("state", "active"),
                ("app_kind", "zoom")
            ])
            .is_err());
        }
        assert!(Observation::parse(&[
            ("version", "1"),
            ("version", "1"),
            ("state", "active"),
            ("app_kind", "zoom")
        ])
        .is_err());
    }

    #[test]
    fn consent_generation_and_disable_fence_events() {
        let mut p = Policy::default();
        assert_eq!(p.observe(active(0), 0, Suppression::default()), None);
        p.set_enabled(true);
        let generation = p.generation();
        assert_eq!(
            p.observe(active(generation - 1), 0, Suppression::default()),
            None
        );
        assert_eq!(
            p.observe(active(generation), 0, Suppression::default()),
            None
        );
        assert!(p
            .observe(active(generation), 3_000, Suppression::default())
            .is_some());
        p.set_enabled(false);
        assert_eq!(
            p.observe(active(generation), 9_000, Suppression::default()),
            None
        );
        p.set_enabled(true);
        assert_eq!(
            p.observe(active(generation), 12_000, Suppression::default()),
            None
        );
    }

    #[test]
    fn debounce_dismiss_and_episode_end() {
        let mut p = Policy::default();
        p.set_enabled(true);
        let g = p.generation();
        assert_eq!(p.observe(active(g), 0, Suppression::default()), None);
        assert_eq!(p.observe(active(g), 2_999, Suppression::default()), None);
        assert_eq!(
            p.observe(active(g), 3_000, Suppression::default()),
            Some(PromptIntent)
        );
        p.dismiss();
        assert_eq!(p.observe(active(g), 4_000, Suppression::default()), None);
        let idle = Observation::parse(&[
            ("version", "1"),
            ("generation", &g.to_string()),
            ("state", "idle"),
            ("app_kind", "none"),
        ])
        .unwrap();
        p.observe(idle, 5_000, Suppression::default());
        p.observe(idle, 15_000, Suppression::default());
        assert_eq!(p.observe(active(g), 16_000, Suppression::default()), None);
        assert_eq!(
            p.observe(active(g), 19_000, Suppression::default()),
            Some(PromptIntent)
        );
    }

    #[test]
    fn snooze_clock_regression_and_suppression_require_fresh_debounce() {
        let mut p = Policy::default();
        p.set_enabled(true);
        let g = p.generation();
        p.observe(active(g), 100, Suppression::default());
        assert_eq!(p.observe(active(g), 99, Suppression::default()), None);
        assert_eq!(p.observe(active(g), 3_099, Suppression::default()), None);
        p.snooze(3_100);
        assert_eq!(p.observe(active(g), 3_101, Suppression::default()), None);
        for block in [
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
            assert_eq!(p.observe(active(g), 2_000_000, block), None);
        }
        assert_eq!(
            p.observe(active(g), 2_000_001, Suppression::default()),
            None
        );
        assert_eq!(
            p.observe(active(g), 2_003_001, Suppression::default()),
            Some(PromptIntent)
        );
    }

    #[test]
    fn snooze_expiry_and_unavailable_do_not_skip_debounce() {
        let mut p = Policy::default();
        p.set_enabled(true);
        let g = p.generation();
        p.snooze(0);
        assert_eq!(
            p.observe(active(g), SNOOZE_MS - 1, Suppression::default()),
            None
        );
        assert_eq!(
            p.observe(active(g), SNOOZE_MS, Suppression::default()),
            None
        );
        let unavailable = Observation::parse(&[
            ("version", "1"),
            ("generation", &g.to_string()),
            ("state", "unavailable"),
            ("app_kind", "none"),
        ])
        .unwrap();
        p.observe(unavailable, SNOOZE_MS + 2_999, Suppression::default());
        assert_eq!(
            p.observe(active(g), SNOOZE_MS + 3_000, Suppression::default()),
            None
        );
        assert_eq!(
            p.observe(active(g), SNOOZE_MS + 6_000, Suppression::default()),
            Some(PromptIntent)
        );
        assert_eq!(
            p.observe(active(g), SNOOZE_MS + 9_000, Suppression::default()),
            None
        );
    }

    #[test]
    fn stale_idle_cannot_clear_dismissal_and_generation_never_wraps() {
        let mut p = Policy::default();
        p.set_enabled(true);
        let g = p.generation();
        p.dismiss();
        let idle = Observation::parse(&[
            ("version", "1"),
            ("generation", "0"),
            ("state", "idle"),
            ("app_kind", "none"),
        ])
        .unwrap();
        p.observe(idle, 0, Suppression::default());
        p.observe(idle, 10_000, Suppression::default());
        assert_eq!(p.observe(active(g), 20_000, Suppression::default()), None);
        p.generation = u64::MAX;
        p.set_enabled(false);
        p.set_enabled(true);
        assert!(!p.enabled);
        assert_eq!(p.generation(), u64::MAX);
    }

    #[test]
    fn source_reset_fences_callbacks_without_revoking_consent_or_snooze() {
        let mut p = Policy::default();
        p.set_enabled(true);
        let old = p.generation();
        p.observe(active(old), 0, Suppression::default());
        p.snooze(1);
        p.reset_source();
        assert!(p.enabled);
        assert_eq!(
            p.observe(active(old), 9_000_000, Suppression::default()),
            None
        );
        let fresh = p.generation();
        assert_eq!(p.observe(active(fresh), 2, Suppression::default()), None);
        assert_eq!(
            p.observe(active(fresh), SNOOZE_MS + 1, Suppression::default()),
            None
        );
        assert_eq!(
            p.observe(active(fresh), SNOOZE_MS + 3_001, Suppression::default()),
            Some(PromptIntent)
        );
    }
}
