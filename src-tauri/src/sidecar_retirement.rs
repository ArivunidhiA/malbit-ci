//! Retirement policy used by the real sidecar owner. Unknown means retain.
use std::time::{Duration, Instant};

pub(crate) trait Operations {
    /// Consumes/caches the original Child's terminal wait, never a PID probe.
    fn terminal(&mut self) -> Result<bool, String>;
    fn group_empty(&mut self) -> bool;
    fn request_shutdown(&mut self) -> Result<(), String>;
    fn signal(&mut self, force: bool) -> Result<(), String>;
    fn pause(&mut self) {
        std::thread::sleep(Duration::from_millis(25));
    }
}

pub(crate) fn retire_slot<T>(
    slot: &mut Option<T>,
    retire: impl FnOnce(&mut T) -> Result<(), String>,
) -> Result<(), String> {
    if let Some(child) = slot.as_mut() {
        retire(child)?;
    }
    *slot = None;
    Ok(())
}

pub(crate) fn complete(ops: &mut impl Operations) -> Result<bool, String> {
    complete_by(ops, Instant::now())
}

fn complete_by(ops: &mut impl Operations, deadline: Instant) -> Result<bool, String> {
    if !ops.terminal()? {
        return Ok(false);
    }
    // A helper may be unwinding as the original Child is reaped. Keep the
    // same owner and use the remaining grace to observe the group. Terminal
    // proof forbids sending another signal to the former process group.
    while !ops.group_empty() {
        if Instant::now() >= deadline {
            return Err(
                "sidecar original exited but descendants remain or are unknown; custody retained"
                    .into(),
            );
        }
        ops.pause();
    }
    Ok(true)
}

#[cfg(test)]
pub(crate) fn retire(ops: &mut impl Operations, grace: Duration) -> Result<(), String> {
    retire_bounded(ops, grace, grace)
}

pub(crate) fn retire_bounded(
    ops: &mut impl Operations,
    grace: Duration,
    force: Duration,
) -> Result<(), String> {
    let started = Instant::now();
    let graceful_deadline = started + grace;
    let hard_deadline = graceful_deadline + force;
    retire_before(ops, graceful_deadline, hard_deadline)
}

pub(crate) fn retire_before(
    ops: &mut impl Operations,
    graceful_deadline: Instant,
    hard_deadline: Instant,
) -> Result<(), String> {
    if complete_by(ops, graceful_deadline)? {
        return Ok(());
    }
    // Preserve Python's authenticated flush before escalating. A failed
    // transport does not itself establish process retirement.
    if ops.request_shutdown().is_err() {
        if complete_by(ops, graceful_deadline)? {
            return Ok(());
        }
        ops.signal(false)?;
    }
    let deadline = graceful_deadline;
    loop {
        if complete_by(ops, deadline)? {
            return Ok(());
        }
        if Instant::now() >= deadline {
            break;
        }
        ops.pause();
    }
    // The immediately preceding consuming poll proved the original live.
    // Never signal after terminal status, even if its former group persists.
    ops.signal(true)?;
    let deadline = hard_deadline;
    loop {
        if complete_by(ops, deadline)? {
            return Ok(());
        }
        if Instant::now() >= deadline {
            return Err("sidecar retirement deadline; custody retained".into());
        }
        ops.pause();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    struct Fake {
        polls: VecDeque<Result<bool, String>>,
        empty: bool,
        signals: Vec<bool>,
        fail_signal: bool,
        drain_on_pause: bool,
    }
    impl Operations for Fake {
        fn terminal(&mut self) -> Result<bool, String> {
            self.polls.pop_front().expect("unexpected original poll")
        }
        fn group_empty(&mut self) -> bool {
            self.empty
        }
        fn request_shutdown(&mut self) -> Result<(), String> {
            Ok(())
        }
        fn signal(&mut self, force: bool) -> Result<(), String> {
            self.signals.push(force);
            if self.fail_signal {
                Err("signal fault".into())
            } else {
                Ok(())
            }
        }
        fn pause(&mut self) {
            assert!(self.drain_on_pause, "zero-budget test must not sleep");
            self.empty = true;
        }
    }
    fn fake(polls: Vec<Result<bool, String>>, empty: bool) -> Fake {
        Fake {
            polls: polls.into(),
            empty,
            signals: vec![],
            fail_signal: false,
            drain_on_pause: false,
        }
    }
    #[test]
    fn unknown_wait_never_signals_or_completes() {
        let mut ops = fake(vec![Err("wait fault".into())], true);
        assert_eq!(retire(&mut ops, Duration::ZERO), Err("wait fault".into()));
        assert!(ops.signals.is_empty());
    }
    #[test]
    fn terminal_original_with_descendants_never_resignals_group() {
        let mut ops = fake(vec![Ok(true)], false);
        assert!(retire(&mut ops, Duration::ZERO)
            .unwrap_err()
            .contains("descendants"));
        assert!(ops.signals.is_empty());
    }
    #[test]
    fn terminal_original_can_wait_for_its_group_to_finish_without_signalling() {
        let mut ops = fake(vec![Ok(true)], false);
        ops.drain_on_pause = true;
        assert_eq!(retire(&mut ops, Duration::from_secs(1)), Ok(()));
        assert!(ops.signals.is_empty());
    }
    #[test]
    fn force_without_consumed_terminal_wait_is_not_success() {
        let mut ops = fake(vec![Ok(false), Ok(false), Ok(false)], true);
        assert!(retire(&mut ops, Duration::ZERO)
            .unwrap_err()
            .contains("deadline"));
        assert_eq!(ops.signals, [true]);
    }
    #[test]
    fn force_error_retains_original_failure() {
        let mut ops = fake(vec![Ok(false), Ok(false)], true);
        ops.fail_signal = true;
        assert_eq!(retire(&mut ops, Duration::ZERO), Err("signal fault".into()));
    }
    #[test]
    fn success_requires_terminal_and_empty_group() {
        let mut ops = fake(vec![Ok(false), Ok(false), Ok(true)], true);
        assert_eq!(retire(&mut ops, Duration::ZERO), Ok(()));
        assert_eq!(ops.signals, [true]);
    }
    #[test]
    fn actual_slot_keeps_same_owner_on_unknown_retirement() {
        let mut slot = Some(Box::new(41));
        let identity = slot.as_deref().unwrap() as *const i32;
        assert_eq!(
            retire_slot(&mut slot, |_| Err("wait unknown".into())),
            Err("wait unknown".into())
        );
        assert_eq!(slot.as_deref().unwrap() as *const i32, identity);
        assert_eq!(retire_slot(&mut slot, |_| Ok(())), Ok(()));
        assert!(slot.is_none());
    }
    #[test]
    fn absent_slot_does_not_invent_retirement_operation() {
        let mut slot: Option<i32> = None;
        assert_eq!(
            retire_slot(&mut slot, |_| panic!("no original child")),
            Ok(())
        );
    }
}
