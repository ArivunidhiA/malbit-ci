//! Capture-only borrowed stop. No signals, process adoption, force kill or wait.
pub(crate) use crate::platform::audio::CAPTURE_STOP_BUDGET as STOP_BUDGET;
#[cfg(test)]
use std::time::Duration;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StopIdentity {
    pub(crate) child_id: u32,
    pub(crate) session: Option<String>,
    pub(crate) epoch: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StopProgress {
    Pending,
    Complete,
    CancelledBeforeStart,
}

/// The caller holds the actual child slot throughout this operation. Identity
/// and deadline checks precede even a terminal poll; only a settled successful
/// control write and trusted helper exit0 permit clearing that slot.
pub(crate) fn admit_stop_poll(
    reserved: &StopIdentity,
    current: &StopIdentity,
    now_ticks: u128,
    deadline_ticks: u128,
    control: Option<Result<(), String>>,
    poll: impl FnOnce() -> Result<Option<i32>, String>,
) -> Result<StopProgress, String> {
    if reserved != current {
        return Err("capture stop identity changed; recovery required".into());
    }
    if now_ticks > deadline_ticks {
        return Err("capture stop timed out; retry required (custody retained)".into());
    }
    match control {
        None => return Ok(StopProgress::Pending),
        Some(Err(error)) => return Err(error),
        Some(Ok(())) => {}
    }
    match poll()? {
        None => Ok(StopProgress::Pending),
        Some(0) => Ok(StopProgress::Complete),
        // Source/capability-bound owned helper only: explicit cancellation
        // before authorization/producer start, with zero accepted samples.
        // This retires native capture; it is not a clean EOS/session seal.
        Some(24) => Ok(StopProgress::CancelledBeforeStart),
        Some(_) => {
            Err("capture helper exited uncleanly; recovery required (custody retained)".into())
        }
    }
}

pub(crate) fn apply_stop_result<C, A>(
    slot: &mut Option<C>,
    attempt: &mut Option<A>,
    result: Result<StopProgress, String>,
) -> Result<StopProgress, String> {
    let progress = result?;
    if matches!(
        progress,
        StopProgress::Complete | StopProgress::CancelledBeforeStart
    ) {
        *slot = None;
        *attempt = None;
    }
    Ok(progress)
}

/// A single retained writer, including on Windows where WriteFile may block.
/// The IPC caller never writes/flushes or joins a live thread. The pipe remains
/// in this owner even if thread creation or writing fails. No retry creates a
/// second writer for a partially delivered control frame.
pub(crate) struct StopWriter<W = std::process::ChildStdin> {
    _stdin: std::sync::Arc<std::sync::Mutex<W>>,
    receiver: std::sync::mpsc::Receiver<Result<(), String>>,
    worker: Option<std::thread::JoinHandle<()>>,
    result: Option<Result<(), String>>,
}

impl<W: std::io::Write + Send + 'static> StopWriter<W> {
    pub(crate) fn start(stdin: W) -> Self {
        let stdin = std::sync::Arc::new(std::sync::Mutex::new(stdin));
        let writer = stdin.clone();
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("capture-stop-control".into())
            .spawn(move || {
                let result = writer
                    .lock()
                    .map_err(|_| "capture stop pipe poisoned".to_string())
                    .and_then(|mut pipe| {
                        pipe.write_all(b"stop\n")
                            .map_err(|error| format!("capture stop control failed: {error}"))
                    });
                let _ = sender.send(result);
            });
        let (worker, result) = match worker {
            Ok(worker) => (Some(worker), None),
            Err(error) => (
                None,
                Some(Err(format!("capture stop writer unavailable: {error}"))),
            ),
        };
        Self {
            _stdin: stdin,
            receiver,
            worker,
            result,
        }
    }

    pub(crate) fn poll(&mut self) -> Option<Result<(), String>> {
        // Receiving a message alone is not sufficient: retain the handle until
        // the producer actually returned, then join only its completed thread.
        if self
            .worker
            .as_ref()
            .is_some_and(|worker| !worker.is_finished())
        {
            return None;
        }
        if let Some(worker) = self.worker.take() {
            self.result = Some(if worker.join().is_err() {
                Err("capture stop writer panicked; recovery required".into())
            } else {
                self.receiver
                    .try_recv()
                    .unwrap_or_else(|_| Err("capture stop writer lost outcome".into()))
            });
        }
        self.result.clone()
    }
}

pub(crate) struct OwnedStop {
    pub(crate) identity: StopIdentity,
    pub(crate) writer: Option<StopWriter>,
    pub(crate) error: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    fn key(epoch: u64) -> StopIdentity {
        StopIdentity {
            child_id: 7,
            session: Some("synthetic".into()),
            epoch,
        }
    }
    #[test]
    fn errors_and_running_never_release_original_slot() {
        assert!(
            admit_stop_poll(&key(1), &key(1), 1, 10, Some(Ok(())), || Err("poll".into())).is_err()
        );
        assert!(admit_stop_poll(
            &key(1),
            &key(1),
            1,
            10,
            Some(Err("write".into())),
            || panic!("write failure must not poll")
        )
        .is_err());
        assert_eq!(
            admit_stop_poll(&key(1), &key(1), 1, 10, Some(Ok(())), || Ok(None)),
            Ok(StopProgress::Pending)
        );
        for code in [-1, 1, 22, 23, 40] {
            assert!(
                admit_stop_poll(&key(1), &key(1), 1, 10, Some(Ok(())), || Ok(Some(code))).is_err()
            );
        }
    }
    #[test]
    fn no_terminal_success_without_settled_control() {
        assert_eq!(
            admit_stop_poll(&key(1), &key(1), 1, 10, None, || Ok(Some(0))),
            Ok(StopProgress::Pending)
        );
        assert_eq!(
            admit_stop_poll(&key(1), &key(1), 10, 10, Some(Ok(())), || Ok(Some(0))),
            Ok(StopProgress::Complete)
        );
        assert_eq!(
            admit_stop_poll(&key(1), &key(1), 10, 10, Some(Ok(())), || Ok(Some(24))),
            Ok(StopProgress::CancelledBeforeStart)
        );
        assert_eq!(
            admit_stop_poll(&key(1), &key(1), 1, 10, None, || Ok(Some(24))),
            Ok(StopProgress::Pending)
        );
    }
    #[test]
    fn expired_or_stale_attempt_never_polls_even_terminal_child() {
        assert!(
            admit_stop_poll(&key(1), &key(2), 1, 10, Some(Ok(())), || panic!(
                "stale poll"
            ))
            .is_err()
        );
        assert!(
            admit_stop_poll(&key(1), &key(1), 11, 10, Some(Ok(())), || panic!(
                "late terminal"
            ))
            .is_err()
        );
    }
    #[test]
    fn actual_release_boundary_retains_borrowed_slot_and_attempt_on_uncertainty() {
        let mut slot = Some("original child");
        let mut attempt = Some("original writer");
        for outcome in [
            Err("timeout".into()),
            Err("poll".into()),
            Ok(StopProgress::Pending),
        ] {
            let _ = apply_stop_result(&mut slot, &mut attempt, outcome);
            assert_eq!(slot, Some("original child"));
            assert_eq!(attempt, Some("original writer"));
        }
        assert_eq!(
            apply_stop_result(&mut slot, &mut attempt, Ok(StopProgress::Complete)),
            Ok(StopProgress::Complete)
        );
        assert_eq!(slot, None);
        assert_eq!(attempt, None);
    }

    #[test]
    fn blocked_inert_writer_keeps_single_owned_handle_and_reports_pending() {
        use std::sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc, Arc,
        };
        struct BlockedWriter {
            entered: mpsc::SyncSender<()>,
            release: mpsc::Receiver<()>,
            calls: Arc<AtomicUsize>,
        }
        impl std::io::Write for BlockedWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                assert_eq!(bytes, b"stop\n");
                self.calls.fetch_add(1, Ordering::SeqCst);
                self.entered.send(()).unwrap();
                self.release.recv().unwrap();
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                panic!("Stop must not flush")
            }
        }
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let (release_tx, release_rx) = mpsc::sync_channel(1);
        let calls = Arc::new(AtomicUsize::new(0));
        let mut writer = StopWriter::start(BlockedWriter {
            entered: entered_tx,
            release: release_rx,
            calls: calls.clone(),
        });
        entered_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        assert_eq!(writer.poll(), None);
        assert!(writer.worker.is_some());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(1);
        while !writer.worker.as_ref().unwrap().is_finished() {
            assert!(
                std::time::Instant::now() < deadline,
                "inert writer did not settle"
            );
            std::thread::yield_now();
        }
        assert_eq!(writer.poll(), Some(Ok(())));
        assert_eq!(writer.poll(), Some(Ok(())));
        assert!(writer.worker.is_none());
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
