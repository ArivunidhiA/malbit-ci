use crate::paths::{self, SidecarProvenance};
use crate::startup_context;
use serde::Deserialize;
use serde_json::json;
use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_TEXT_BYTES: usize = 16 * 1024;
const MAX_FRAME_BYTES: usize = 128 * 1024;

pub(super) struct CleanedText(String);

impl CleanedText {
    pub(super) fn as_str(&self) -> &str {
        &self.0
    }
}

fn command() -> Option<Command> {
    let strict = crate::policy::runtime_profile() == crate::policy::RuntimeProfile::Strict;
    let (sidecar, provenance) = paths::sidecar_source();
    let resources = paths::bundle_resources_dir();
    let glossary = paths::base_glossary_dir_for(&sidecar, provenance).ok()?;
    let support = paths::application_support_dir()?;
    let mut process = if strict {
        if provenance != SidecarProvenance::Bundled {
            return None;
        }
        // Strict cleanup uses the same fixed launcher and admitted main.py
        // as the resident sidecar. Only the forwarded script mode differs.
        let contents = resources.as_deref()?.parent()?;
        let mut process = Command::new(contents.join("MacOS/malbit-sidecar-launcher"));
        process.env_clear().env("MALBIT_PRODUCTION", "1");
        process
    } else {
        let python = resources
            .as_ref()
            .map(|root| root.join("runtime/python/bin/python3"))
            .filter(|path| path.is_file())
            .unwrap_or_else(|| sidecar.join(".venv312/bin/python"));
        let mut process = Command::new(python);
        // A checkout can be older than the native binary. A returning startup
        // dispatcher exits here without running the resident sidecar entry point.
        process.env_clear().args(["-B", "-I", "-c",
            "import sys; sys.path.insert(0, sys.argv.pop(1)); \
             from sidecar_startup import configure_sidecar_environment; \
             configure_sidecar_environment(direct_development='--use-prod-data' not in sys.argv[1:]); \
             sys.exit(2)",
        ]).arg(&sidecar);
        if let Some(config) = std::env::var_os("MALBIT_CONFIG_PATH") {
            process.env("MALBIT_CONFIG_PATH", config);
        }
        process
    };
    process
        .arg("--malbit-dictation-cleanup-v1")
        .current_dir(sidecar)
        .env("MALBIT_FORBID_REAL_MODELS", "1")
        .env(
            startup_context::ENVIRONMENT_NAME,
            json!({
                "resource_dir": resources.as_deref().map(startup_context::process_path),
                "base_glossary_dir": startup_context::process_path(&glossary),
                "transport": { "application_support_dir": startup_context::process_path(&support) },
            })
            .to_string(),
        );
    if !strict && paths::development_uses_prod_data() {
        process.arg("--use-prod-data");
    }
    Some(process)
}

fn valid_text(text: &str) -> bool {
    text.len() <= MAX_TEXT_BYTES && !text.trim().is_empty()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Reply {
    #[serde(rename = "type")]
    kind: String,
    request_id: String,
    text: String,
}

fn read_reply(output: impl Read, request_id: &str) -> Option<CleanedText> {
    let mut bytes = Vec::new();
    output
        .take((MAX_FRAME_BYTES + 1) as u64)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > MAX_FRAME_BYTES {
        return None;
    }
    let reply: Reply = serde_json::from_slice(&bytes).ok()?;
    (reply.kind == "dictation_cleanup_result_v1"
        && reply.request_id == request_id
        && valid_text(&reply.text))
    .then_some(CleanedText(reply.text))
}

pub(super) struct Worker {
    submit: Sender<(String, Instant)>,
    pending: Pending,
}

pub(super) struct Pending {
    output: Option<JoinHandle<Option<CleanedText>>>,
    cancelled: Arc<AtomicBool>,
}

impl Pending {
    pub(super) fn is_finished(&self) -> bool {
        self.output.as_ref().is_some_and(JoinHandle::is_finished)
    }

    pub(super) fn finish(mut self) -> Option<CleanedText> {
        self.output.take()?.join().ok().flatten()
    }
}

impl Drop for Pending {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Relaxed);
    }
}

impl Worker {
    pub(super) fn prelaunch(locale: &'static str) -> Self {
        let (submit, released) = mpsc::channel();
        let cancelled = Arc::new(AtomicBool::new(false));
        let worker_cancelled = cancelled.clone();
        let output = std::thread::spawn(move || {
            execute(command()?, locale, &worker_cancelled, || {
                released.recv_timeout(Duration::from_secs(70)).ok()
            })
        });
        Self {
            submit,
            pending: Pending {
                output: Some(output),
                cancelled,
            },
        }
    }

    pub(super) fn submit(self, text: String, deadline: Instant) -> Option<Pending> {
        self.submit.send((text, deadline)).ok()?;
        Some(self.pending)
    }
}

fn retire(child: &mut Child) -> Option<CleanedText> {
    let _ = crate::platform::signal_child_tree(child, true);
    let _ = child.wait();
    None
}

fn execute(
    mut command: Command,
    locale: &'static str,
    cancelled: &AtomicBool,
    released: impl FnOnce() -> Option<(String, Instant)>,
) -> Option<CleanedText> {
    command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    crate::platform::prepare_child(&mut command);
    let mut child = command.spawn().ok()?;
    if crate::platform::contain_child(&child).is_err() {
        // Containment failed, so do not signal an unverified process group.
        let _ = child.kill();
        let _ = child.wait();
        return None;
    }
    let Some((text, deadline)) = released() else {
        return retire(&mut child);
    };
    if !valid_text(&text) || Instant::now() >= deadline || cancelled.load(Ordering::Relaxed) {
        return retire(&mut child);
    }
    let (Some(mut input), Some(output)) = (child.stdin.take(), child.stdout.take()) else {
        return retire(&mut child);
    };
    let output = std::thread::spawn(move || {
        let request_id = uuid::Uuid::new_v4().to_string();
        serde_json::to_writer(
            &mut input,
            &json!({
                "request_id": request_id, "locale": locale, "text": text,
            }),
        )
        .ok()?;
        // The child accepts a single bounded frame at EOF.
        drop(input);
        read_reply(output, &request_id)
    });

    // Observe the terminal original only after its pipe has completed. On
    // timeout retain the original wait as the process-group identity anchor.
    while Instant::now() < deadline && !cancelled.load(Ordering::Relaxed) {
        if output.is_finished() {
            match crate::platform::try_wait_owned_tree(&mut child) {
                Ok(Some(status)) => {
                    return (status.success()
                        && Instant::now() < deadline
                        && !cancelled.load(Ordering::Relaxed))
                    .then(|| output.join().ok().flatten())
                    .flatten();
                }
                Ok(None) => (),
                Err(_) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    retire(&mut child)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_reply_requires_one_bounded_result_for_this_request() {
        let valid = r#"{"type":"dictation_cleanup_result_v1","request_id":"current","text":"정식이름"}"#;
        assert_eq!(
            read_reply(valid.as_bytes(), "current")
                .as_ref()
                .map(CleanedText::as_str),
            Some("정식이름")
        );
        assert!(read_reply(valid.as_bytes(), "older").is_none());
        assert!(read_reply(valid[..valid.len() - 1].as_bytes(), "current").is_none());
        assert!(read_reply(format!("{valid}\n{valid}").as_bytes(), "current").is_none());
        let oversized = format!(
            r#"{{"type":"dictation_cleanup_result_v1","request_id":"current","text":"{}"}}"#,
            "a".repeat(MAX_TEXT_BYTES + 1),
        );
        assert!(read_reply(oversized.as_bytes(), "current").is_none());
    }

    #[test]
    fn a_failed_or_stalled_child_cannot_supply_text_to_insert() {
        let cancelled = AtomicBool::new(false);
        let mut failed = Command::new("/bin/sh");
        failed.args(["-c", "exit 3"]);
        assert!(execute(failed, "en-US", &cancelled, || Some((
            "Synthetic".into(),
            Instant::now() + Duration::from_secs(1)
        )))
        .is_none());

        let mut stalled = Command::new("/bin/sh");
        stalled.args(["-c", "exec /bin/sleep 2"]);
        let started = Instant::now();
        assert!(execute(stalled, "en-US", &cancelled, || Some((
            "Synthetic".into(),
            started + Duration::from_millis(100)
        )))
        .is_none());
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn cancelling_before_or_after_release_reaps_the_original_child() {
        for released in [false, true] {
            let marker =
                std::env::temp_dir().join(format!("dictation-test-{}", uuid::Uuid::new_v4()));
            let mut command = Command::new("/bin/sh");
            command
                .args([
                    "-c",
                    r#"if [ "$2" = yes ]; then /bin/cat >/dev/null; fi; printf '%s' $$ > "$1"; exec /bin/sleep 5"#,
                    "probe",
                ])
                .arg(&marker)
                .arg(if released { "yes" } else { "no" });
            let (send, release) = mpsc::channel::<(String, Instant)>();
            let cancelled = Arc::new(AtomicBool::new(false));
            let worker_cancelled = Arc::clone(&cancelled);
            let worker = std::thread::spawn(move || {
                execute(command, "en-US", &worker_cancelled, || {
                    release.recv_timeout(Duration::from_secs(3)).ok()
                })
            });
            if released {
                send.send(("Synthetic".into(), Instant::now() + Duration::from_secs(3)))
                    .unwrap();
            }
            let deadline = Instant::now() + Duration::from_secs(1);
            let mut pid = None;
            while Instant::now() < deadline && pid.is_none() {
                pid = std::fs::read_to_string(&marker)
                    .ok()
                    .and_then(|value| value.parse::<i32>().ok());
                std::thread::sleep(Duration::from_millis(2));
            }
            cancelled.store(true, Ordering::Relaxed);
            drop(send);
            assert!(worker.join().unwrap().is_none());
            let _ = std::fs::remove_file(marker);
            let pid = pid.expect("the prelaunched process must have started");
            assert!(
                unsafe { libc::kill(pid, 0) } == -1
                    && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH),
                "the original child must be reaped at cancellation"
            );
        }
    }
}
