//! Child-slot intent admission, evaluated only after acquiring custody.
use std::sync::MutexGuard;

pub(crate) fn replacement_slot_available<T, E>(poll: Result<Option<T>, E>) -> bool {
    matches!(poll, Ok(Some(_)))
}

pub(crate) fn with_current_slot<C, R>(
    mut slot: MutexGuard<'_, Option<C>>,
    still_current: impl FnOnce() -> bool,
    operation: impl FnOnce(&mut Option<C>) -> R,
) -> Option<R> {
    if !still_current() {
        return None;
    }
    Some(operation(&mut slot))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{mpsc, Arc, Mutex};

    #[test]
    fn replacement_requires_confirmed_terminal_poll() {
        assert!(!replacement_slot_available::<(), _>(Err(
            "synthetic poll error"
        )));
        assert!(!replacement_slot_available::<(), ()>(Ok(None)));
        assert!(replacement_slot_available::<_, ()>(Ok(Some(()))));
    }

    #[test]
    fn empty_slot_remains_available_without_polling() {
        let slot: Option<()> = None;
        assert!(slot
            .as_ref()
            .is_none_or(|_| { panic!("empty slot must not poll") }));
    }

    #[test]
    fn stop_while_waiting_for_slot_prevents_poll_and_removal() {
        let slot = Arc::new(Mutex::new(Some(7)));
        let held = slot.lock().unwrap();
        let current = Arc::new(AtomicBool::new(true));
        let polls = Arc::new(AtomicUsize::new(0));
        let (passed_tx, passed_rx) = mpsc::channel();
        let worker = {
            let (slot, current, polls) = (slot.clone(), current.clone(), polls.clone());
            std::thread::spawn(move || {
                assert!(current.load(Ordering::SeqCst));
                passed_tx.send(()).unwrap();
                let guard = slot.lock().unwrap();
                with_current_slot(
                    guard,
                    || current.load(Ordering::SeqCst),
                    |slot| {
                        polls.fetch_add(1, Ordering::SeqCst);
                        slot.take()
                    },
                )
            })
        };
        passed_rx.recv().unwrap();
        current.store(false, Ordering::SeqCst);
        drop(held);
        assert_eq!(worker.join().unwrap(), None);
        assert_eq!(polls.load(Ordering::SeqCst), 0);
        assert_eq!(*slot.lock().unwrap(), Some(7));
    }

    #[test]
    fn stale_restart_does_not_evaluate_availability_or_consume_replacement() {
        let slot = Mutex::new(Some(7));
        let mut replacement = Some(8);
        let mut polls = 0;
        let result = with_current_slot(
            slot.lock().unwrap(),
            || false,
            |slot| {
                polls += 1;
                *slot = replacement.take();
                true
            },
        );
        assert_eq!(result, None);
        assert_eq!(polls, 0);
        assert_eq!(replacement, Some(8));
        assert_eq!(*slot.lock().unwrap(), Some(7));
    }

    #[test]
    fn current_operation_retains_lock_and_runs_once() {
        let slot = Mutex::new(Some(7));
        let mut predicates = 0;
        let result = with_current_slot(
            slot.lock().unwrap(),
            || {
                predicates += 1;
                true
            },
            |value| {
                assert!(matches!(
                    slot.try_lock(),
                    Err(std::sync::TryLockError::WouldBlock)
                ));
                value.take()
            },
        );
        assert_eq!(result, Some(Some(7)));
        assert_eq!(predicates, 1);
        assert_eq!(*slot.lock().unwrap(), None);
    }
}
