use super::cleanup;
use super::hold::{dictation_locale, insertion_upper_bound, HoldKey};
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};
use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::Manager;
use tauri_plugin_global_shortcut::{GlobalShortcutExt, ShortcutState};

struct Session {
    child: Child,
    target: super::ax::Target,
    output: std::thread::JoinHandle<Option<String>>,
    cleanup: Option<cleanup::Worker>,
    focus_cancelled: bool,
    deadline: Instant,
    released_at: Option<Instant>,
}
struct PendingCleanup {
    target: super::ax::Target,
    output: cleanup::Pending,
    deadline: Instant,
    released_at: Instant,
}
#[derive(Default)]
struct Owner {
    key: HoldKey,
    session: Option<Session>,
    cleanup: Option<PendingCleanup>,
    stopped: bool,
}
type SharedOwner = Arc<Mutex<Owner>>;

fn frontmost_pid() -> Option<i32> {
    // Snapshot on the native shortcut callback, before helper process launch.
    unsafe {
        let workspace: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
        let application: *mut AnyObject = msg_send![workspace, frontmostApplication];
        if application.is_null() {
            return None;
        }
        let pid: i32 = msg_send![application, processIdentifier];
        (pid > 0).then_some(pid)
    }
}

#[derive(serde::Deserialize)]
struct DictationResult {
    #[serde(rename = "type")]
    kind: String,
    text: String,
}

// The versioned mode is deliberate: an older helper must never interpret this
// invocation as the legacy helper-owned insertion mode.
fn read_result(output: impl Read) -> Option<String> {
    let mut bytes = Vec::new();
    output.take(1_048_577).read_to_end(&mut bytes).ok()?;
    if bytes.len() > 1_048_576 {
        return None;
    }
    // Serde structs also deserialize sequences. The helper emits an object.
    if bytes.iter().copied().find(|byte| !byte.is_ascii_whitespace()) != Some(b'{') {
        return None;
    }
    let result: DictationResult = serde_json::from_slice(&bytes).ok()?;
    (result.kind == "dictation_result" && !result.text.trim().is_empty()).then_some(result.text)
}

pub(crate) fn install(app: &tauri::AppHandle) -> Result<(), String> {
    if std::env::var("MALBIT_HOLD_TO_TALK").as_deref() != Ok("1") {
        return Ok(());
    }
    let configured_locale = std::env::var_os("MALBIT_DICTATION_LOCALE")
        .map(|value| {
            value
                .into_string()
                .map_err(|_| "invalid MALBIT_DICTATION_LOCALE")
        })
        .transpose()?;
    let locale = dictation_locale(configured_locale.as_deref())?;
    let owner = SharedOwner::default();
    let callback_owner = owner.clone();
    let helper = crate::paths::sidecar_helper_bin("speech-draft");
    app.global_shortcut()
        .on_shortcut("Control+Alt+Space", move |_, _, event| {
            let event_at = Instant::now();
            let Ok(mut owner) = callback_owner.lock() else {
                return;
            };
            if owner.stopped {
                return;
            }
            match event.state {
                ShortcutState::Pressed if owner.key.press() => {
                    if owner.session.is_some() || owner.cleanup.is_some() {
                        return;
                    }
                    let Some(expected_pid) = frontmost_pid() else {
                        eprintln!("[dictation] keydown application unavailable");
                        return;
                    };
                    let Some(target) = super::ax::Target::capture(expected_pid) else {
                        eprintln!("[dictation] keydown field unavailable");
                        return;
                    };
                    let mut command = Command::new(&helper);
                    command
                        .args([
                            "--dictation-result-v1",
                            "--locale",
                            locale,
                            "--expected-pid",
                        ])
                        .arg(expected_pid.to_string())
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::inherit());
                    crate::platform::prepare_child(&mut command);
                    match command.spawn() {
                        Ok(mut child) => {
                            if crate::platform::contain_child(&child).is_err() {
                                let _ = child.kill();
                                let _ = child.wait();
                                return;
                            }
                            let Some(output) = child.stdout.take() else {
                                let _ = child.kill();
                                let _ = child.wait();
                                return;
                            };
                            let output = std::thread::spawn(move || read_result(output));
                            owner.session = Some(Session {
                                child,
                                target,
                                output,
                                cleanup: Some(cleanup::Worker::prelaunch(locale)),
                                focus_cancelled: false,
                                deadline: Instant::now() + Duration::from_secs(60),
                                released_at: None,
                            });
                        }
                        Err(error) => eprintln!("[dictation] helper unavailable: {error}"),
                    }
                }
                ShortcutState::Released if owner.key.release() => {
                    if let Some(session) = owner.session.as_mut() {
                        if !session.target.unchanged() {
                            session.focus_cancelled = true;
                            session.released_at = None;
                            let _ = crate::platform::signal_child_tree(&session.child, true);
                            return;
                        }
                        if let Some(mut input) = session.child.stdin.take() {
                            match input.write_all(b"stop\n") {
                                Ok(()) => session.released_at = Some(event_at),
                                Err(error) => eprintln!("[dictation] release failed: {error}"),
                            }
                        }
                        session.deadline = event_at + Duration::from_secs(10);
                    }
                }
                _ => {}
            }
        })
        .map_err(|error| error.to_string())?;
    app.manage(owner.clone());
    std::thread::spawn(move || loop {
        {
            let Ok(mut owner) = owner.lock() else { return };
            if owner.stopped && owner.session.is_none() && owner.cleanup.is_none() {
                return;
            }
            let owner_stopped = owner.stopped;
            if let Some(session) = owner.session.as_mut() {
                if !session.target.unchanged() {
                    session.focus_cancelled = true;
                }
                if owner_stopped || session.focus_cancelled || Instant::now() >= session.deadline {
                    // Timeout cancels; never send the insertion-authorizing release token.
                    session.released_at = None;
                    session.cleanup = None;
                    let _ = crate::platform::signal_child_tree(&session.child, true);
                }
                if session.output.is_finished() || session.released_at.is_none() {
                    match session.child.try_wait() {
                        Ok(Some(status)) => {
                            let session =
                                owner.session.take().expect("completed dictation session");
                            if let Some((released_at, text)) = session
                                .released_at
                                .filter(|_| status.success() && !session.focus_cancelled)
                                .and_then(|release| {
                                    session
                                        .output
                                        .join()
                                        .ok()
                                        .flatten()
                                        .map(|text| (release, text))
                                })
                            {
                                let deadline = session
                                    .deadline
                                    .min(Instant::now() + Duration::from_millis(400));
                                if let Some(output) = session
                                    .cleanup
                                    .and_then(|worker| worker.submit(text, deadline))
                                {
                                    owner.cleanup = Some(PendingCleanup {
                                        target: session.target,
                                        output,
                                        deadline: session.deadline,
                                        released_at,
                                    });
                                } else {
                                    eprintln!("[dictation] cleanup unavailable");
                                }
                            } else {
                                eprintln!("[dictation] cancelled or failed: {status}");
                            }
                        }
                        Err(error) => eprintln!("[dictation] helper wait failed: {error}"),
                        Ok(_) => {}
                    }
                }
            }
            if let Some(cleanup) = owner.cleanup.as_ref() {
                if owner_stopped
                    || Instant::now() >= cleanup.deadline
                    || !cleanup.target.unchanged()
                {
                    owner.cleanup = None;
                } else if cleanup.output.is_finished() {
                    let cleanup = owner.cleanup.take().expect("completed dictation cleanup");
                    let result = cleanup.output.finish();
                    let inserted = result
                        .as_ref()
                        .is_some_and(|text| cleanup.target.insert(text.as_str(), cleanup.deadline));
                    if let Some(elapsed) =
                        insertion_upper_bound(Some(cleanup.released_at), inserted, Instant::now())
                    {
                        eprintln!(
                            "[dictation] timing release_to_insert_upper_bound_ms={:.3} endpoint=parent_ax_insertion",
                            elapsed.as_secs_f64() * 1000.0
                        );
                    } else {
                        eprintln!("[dictation] cleanup or insertion unavailable");
                    }
                }
            }
        }
        std::thread::sleep(Duration::from_millis(25));
    });
    Ok(())
}

pub(crate) fn shutdown(app: &tauri::AppHandle) {
    let Some(owner) = app.try_state::<SharedOwner>() else {
        return;
    };
    let Ok(mut owner) = owner.lock() else { return };
    owner.stopped = true;
    owner.cleanup = None;
    if let Some(session) = owner.session.as_mut() {
        // Parent shutdown must not wait on a helper's stdin/model finalization.
        session.released_at = None;
        session.cleanup = None;
        let _ = crate::platform::signal_child_tree(&session.child, true);
    }
}

#[cfg(test)]
mod tests {
    use super::read_result;
    #[test]
    fn only_a_single_valid_nonempty_dictation_result_reaches_parent_insertion() {
        assert_eq!(
            read_result(r#"{"type":"dictation_result","text":"안녕하세요 20 Nm"}"#.as_bytes()),
            Some("안녕하세요 20 Nm".to_owned())
        );
        assert_eq!(
            read_result(br#" {"type":"dictation_result","text":" hello ","extra":true}"#.as_slice()),
            Some(" hello ".to_owned())
        );
        for invalid in [
            "",
            "{}",
            r#"["dictation_result","hello"]"#,
            r#"{"type":"final","type":"dictation_result","text":"hello"}"#,
            "{\"type\":\"final\",\"text\":\"hello\"}",
            "{\"type\":\"dictation_result\",\"text\":\" \\n\"}",
            "{\"type\":\"dictation_result\",\"text\":1}",
            "{\"type\":\"dictation_result\",\"text\":\"hello\"}\n{}",
        ] {
            assert_eq!(read_result(invalid.as_bytes()), None, "{invalid:?}");
        }
        let mut frame = br#"{"type":"dictation_result","text":"hello"}"#.to_vec();
        frame.resize(1_048_576, b' ');
        assert_eq!(read_result(frame.as_slice()), Some("hello".to_owned()));
        frame.push(b' ');
        assert_eq!(read_result(frame.as_slice()), None);
    }
}
