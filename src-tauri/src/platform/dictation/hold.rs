//! Press/release admission for a global key with possible auto-repeat.
pub(super) fn dictation_locale(value: Option<&str>) -> Result<&'static str, &'static str> {
    match value {
        None | Some("ko-KR") => Ok("ko-KR"),
        Some("en-US") => Ok("en-US"),
        Some(_) => Err("MALBIT_DICTATION_LOCALE must be ko-KR or en-US"),
    }
}

#[derive(Default)]
pub(super) struct HoldKey {
    down: bool,
}
impl HoldKey {
    pub(super) fn press(&mut self) -> bool {
        !std::mem::replace(&mut self.down, true)
    }
    pub(super) fn release(&mut self) -> bool {
        std::mem::take(&mut self.down)
    }
}
// The parent reports this only after its AX insertion succeeds. Observation
// follows insertion, so this remains an upper bound rather than exact latency.
pub(super) fn insertion_upper_bound(
    released_at: Option<std::time::Instant>,
    successful_exit: bool,
    observed_at: std::time::Instant,
) -> Option<std::time::Duration> {
    if !successful_exit {
        return None;
    }
    observed_at.checked_duration_since(released_at?)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dictation_language_defaults_to_korean_and_accepts_explicit_english() {
        assert_eq!(dictation_locale(None), Ok("ko-KR"));
        assert_eq!(dictation_locale(Some("ko-KR")), Ok("ko-KR"));
        assert_eq!(dictation_locale(Some("en-US")), Ok("en-US"));
        for invalid in ["", "ko", "en", "EN-US", "en-US ", "fr-FR"] {
            assert!(dictation_locale(Some(invalid)).is_err(), "{invalid:?}");
        }
    }

    #[test]
    fn successful_exit_reports_release_to_insertion_upper_bound() {
        let release = std::time::Instant::now();
        assert_eq!(
            insertion_upper_bound(
                Some(release),
                true,
                release + std::time::Duration::from_millis(1025)
            ),
            Some(std::time::Duration::from_millis(1025))
        );
    }

    #[test]
    fn failed_cancelled_or_unreleased_sessions_do_not_report_insertion_timing() {
        let release = std::time::Instant::now();
        let observed = release + std::time::Duration::from_secs(2);
        assert_eq!(insertion_upper_bound(Some(release), false, observed), None);
        assert_eq!(insertion_upper_bound(None, true, observed), None);
        assert_eq!(insertion_upper_bound(Some(observed), true, release), None);
    }

    #[test]
    fn repeated_press_does_not_start_another_capture() {
        let mut key = HoldKey::default();
        assert!(key.press());
        assert!(!key.press());
        assert!(key.release());
        assert!(!key.release());
        assert!(key.press());
    }
}
