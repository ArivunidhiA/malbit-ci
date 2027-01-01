//! A single absolute deadline for independently owned retirement lanes.
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};
use std::time::Instant;
pub(crate) type Task = Box<dyn FnOnce(Instant) -> Result<(), String> + Send>;

#[cfg(test)]
pub(crate) fn run(deadline: Instant, tasks: Vec<Task>) -> Result<(), String> {
    run_tracked(deadline, tasks, Arc::new(AtomicUsize::new(0)))
}

struct ActiveOwner(Arc<AtomicUsize>);
impl Drop for ActiveOwner {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

pub(crate) fn admit_before(
    deadline: Instant,
    active: Arc<AtomicUsize>,
    admit: impl FnOnce() -> Result<bool, String> + Send + 'static,
) -> Result<bool, String> {
    let (sender, receiver) = std::sync::mpsc::channel();
    active.fetch_add(1, Ordering::SeqCst);
    let owner = ActiveOwner(active);
    std::thread::Builder::new()
        .name("exit-save-admission".into())
        .spawn(move || {
            let _owner = owner;
            let result = if Instant::now() < deadline {
                admit()
            } else {
                Err("exit admission deadline; custody retained".into())
            };
            let _ = sender.send(result);
        })
        .map_err(|error| format!("exit admission unavailable: {error}"))?;
    receiver
        .recv_timeout(deadline.saturating_duration_since(Instant::now()))
        .map_err(|_| "exit admission deadline; custody retained".to_string())?
}

pub(crate) fn run_tracked(
    deadline: Instant,
    tasks: Vec<Task>,
    active: Arc<AtomicUsize>,
) -> Result<(), String> {
    let count = tasks.len();
    let (sender, receiver) = std::sync::mpsc::channel();
    for task in tasks {
        let sender = sender.clone();
        active.fetch_add(1, Ordering::SeqCst);
        let owner = ActiveOwner(active.clone());
        std::thread::Builder::new()
            .name("exit-owned-lane".into())
            .spawn(move || {
                let _owner = owner;
                let result = if Instant::now() < deadline {
                    task(deadline)
                } else {
                    Err("exit deadline; custody retained".into())
                };
                let _ = sender.send(result);
            })
            .map_err(|error| format!("exit worker unavailable; custody retained: {error}"))?;
    }
    drop(sender);
    for _ in 0..count {
        receiver
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .map_err(|_| "exit deadline or failed owner; custody retained".to_string())??;
    }
    if Instant::now() >= deadline {
        return Err("exit deadline; custody retained".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    };
    use std::time::Duration;

    #[test]
    fn exit_lifecycle_deadline_never_joins_late_owner_or_claims_completion() {
        for admission in [false, true] {
            let retained = Arc::new(AtomicBool::new(true));
            let worker_retained = retained.clone();
            let (release, blocked) = mpsc::channel();
            let (finished, done) = mpsc::channel();
            let started = Instant::now();
            let deadline = started + Duration::from_millis(100);
            let active = Arc::new(AtomicUsize::new(0));
            let blocking = move || -> Result<bool, String> {
                blocked.recv().unwrap();
                assert!(Instant::now() >= deadline);
                assert!(worker_retained.load(Ordering::SeqCst));
                finished.send(()).unwrap();
                Err("original owner still pending".into())
            };
            let result = if admission {
                admit_before(deadline, active.clone(), blocking)
            } else {
                run_tracked(
                    deadline,
                    vec![Box::new(move |_| blocking().map(|_| ()))],
                    active.clone(),
                )
                .map(|_| true)
            };
            let elapsed = started.elapsed();
            assert!(result.unwrap_err().contains("custody retained"));
            assert!(retained.load(Ordering::SeqCst));
            assert_eq!(
                active.load(Ordering::SeqCst),
                1,
                "late owner must fence a new request"
            );
            release.send(()).unwrap();
            done.recv_timeout(Duration::from_secs(1)).unwrap();
            assert!(elapsed < Duration::from_millis(200));
        }
    }
}
