//! Capture command admission while the original child slot remains locked.

pub(crate) fn capture_start_slot_running<T, E>(
    poll: Option<Result<Option<T>, E>>,
) -> Result<bool, E> {
    match poll {
        None => Ok(false),
        Some(result) => result.map(|status| status.is_none()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_and_confirmed_terminal_slots_allow_start() {
        assert_eq!(capture_start_slot_running::<(), ()>(None), Ok(false));
        assert_eq!(
            capture_start_slot_running::<(), ()>(Some(Ok(Some(())))),
            Ok(false)
        );
    }

    #[test]
    fn live_slot_remains_occupied() {
        assert_eq!(
            capture_start_slot_running::<(), ()>(Some(Ok(None))),
            Ok(true)
        );
    }

    #[test]
    fn poll_error_is_preserved_for_required_capture_start() {
        assert_eq!(
            capture_start_slot_running::<(), _>(Some(Err("original poll failure"))),
            Err("original poll failure"),
        );
    }

    #[test]
    fn optional_names_replacement_requires_a_confirmed_vacancy() {
        for poll in [Some(Err("poll failure")), Some(Ok(None))] {
            let mut slot = Some("original child");
            let mut spawns = 0;
            if matches!(capture_start_slot_running::<(), _>(poll), Ok(false)) {
                spawns += 1;
                slot = Some("replacement child");
            }
            assert_eq!(slot, Some("original child"));
            assert_eq!(spawns, 0);
        }
        for poll in [None, Some(Ok(Some(())))] {
            assert!(matches!(
                capture_start_slot_running::<(), ()>(poll),
                Ok(false)
            ));
        }
    }
}
