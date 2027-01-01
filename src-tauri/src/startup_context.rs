//! Launcher-owned paths. User preferences live in MalbitConfig.

use serde::Serialize;
use std::path::Path;

pub(crate) const ENVIRONMENT_NAME: &str = "MALBIT_STARTUP_CONTEXT";

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum ProcessPath {
    Text(String),
    NativeUnits(Vec<u32>),
}

pub(crate) fn process_path(path: &Path) -> ProcessPath {
    if let Some(text) = path.to_str() {
        return ProcessPath::Text(text.to_owned());
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        ProcessPath::NativeUnits(
            path.as_os_str()
                .as_bytes()
                .iter()
                .map(|unit| u32::from(*unit))
                .collect(),
        )
    }
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        ProcessPath::NativeUnits(path.as_os_str().encode_wide().map(u32::from).collect())
    }
}

#[derive(Serialize)]
pub(crate) struct StartupTransport<'a> {
    pub ws_port: u16,
    pub ollama_port: u16,
    pub sidecar_token: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub recordings_dir: Option<ProcessPath>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub application_support_dir: Option<ProcessPath>,
}

#[derive(Serialize)]
pub(crate) enum StartupAsrBackend {
    #[serde(rename = "mlx-whisper")]
    MlxWhisper,
    #[serde(rename = "whisper.cpp")]
    WhisperCpp,
}

#[derive(Serialize)]
pub(crate) struct StartupModels<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asr_backend: Option<StartupAsrBackend>,
    pub asr_digest: &'a str,
    pub asr_model: Option<ProcessPath>,
    pub llm_digest: &'a str,
    pub llm_model: &'a str,
}

#[derive(Serialize)]
struct StartupContext<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    isolate_owner_data: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    defer_live_notes: Option<bool>,
    app_version: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    resource_dir: Option<ProcessPath>,
    #[serde(skip_serializing_if = "Option::is_none")]
    base_glossary_dir: Option<ProcessPath>,
    speech_draft_bin: Option<ProcessPath>,
    resource_monitor_bin: Option<ProcessPath>,
    ollama_restart_signal: Option<ProcessPath>,
    ollama_broker_socket: Option<ProcessPath>,
    #[serde(skip_serializing_if = "Option::is_none")]
    draft_policy: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    transport: Option<StartupTransport<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    models: Option<StartupModels<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    generator_build: Option<&'a str>,
}

#[derive(Default)]
pub(crate) struct StartupPaths<'a> {
    pub speech_draft_bin: Option<&'a Path>,
    pub resource_monitor_bin: Option<&'a Path>,
    pub ollama_restart_signal: Option<&'a Path>,
    pub ollama_broker_socket: Option<&'a Path>,
    pub resource_dir: Option<&'a Path>,
    pub base_glossary_dir: Option<&'a Path>,
}

/// Live source-language words (Apple's on-device speech recognizer shows the
/// provisional line, Whisper still writes the final caption) need the helper
/// binary; without it the sidecar keeps its finals-only default.
fn draft_policy(speech_draft_bin: Option<&Path>) -> Option<&'static str> {
    (cfg!(target_os = "macos") && speech_draft_bin.is_some_and(Path::is_file))
        .then_some("apple_final_whisper")
}

fn replay_options(
    development: bool,
    args: impl IntoIterator<Item = impl AsRef<std::ffi::OsStr>>,
) -> (Option<bool>, Option<bool>) {
    let mut isolated = false;
    let mut defer = false;
    for arg in args {
        isolated |= arg.as_ref() == "--isolate-owner-data";
        defer |= arg.as_ref() == "--defer-live-notes";
    }
    let enabled = development && isolated;
    (enabled.then_some(true), (enabled && defer).then_some(true))
}

pub(crate) fn environment(
    paths: StartupPaths<'_>,
    transport: Option<StartupTransport<'_>>,
    models: Option<StartupModels<'_>>,
    generator_build: Option<&str>,
) -> String {
    let (isolate_owner_data, defer_live_notes) = replay_options(
        cfg!(feature = "development-runtime") && !crate::strict_production(),
        std::env::args_os().skip(1),
    );
    let context = StartupContext {
        isolate_owner_data,
        defer_live_notes,
        app_version: env!("CARGO_PKG_VERSION"),
        resource_dir: paths.resource_dir.map(process_path),
        base_glossary_dir: paths.base_glossary_dir.map(process_path),
        speech_draft_bin: paths.speech_draft_bin.map(process_path),
        resource_monitor_bin: paths.resource_monitor_bin.map(process_path),
        ollama_restart_signal: paths.ollama_restart_signal.map(process_path),
        ollama_broker_socket: paths.ollama_broker_socket.map(process_path),
        draft_policy: draft_policy(paths.speech_draft_bin),
        transport,
        models,
        generator_build,
    };
    serde_json::to_string(&context).expect("serializable process paths")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferred_notes_only_in_isolated_development() {
        let flags = ["--isolate-owner-data", "--defer-live-notes"];
        assert_eq!(replay_options(false, flags), (None, None));
        assert_eq!(replay_options(true, ["--defer-live-notes"]), (None, None));
        assert_eq!(
            replay_options(true, ["--isolate-owner-data"]),
            (Some(true), None)
        );
        assert_eq!(replay_options(true, flags), (Some(true), Some(true)));
    }

    #[test]
    fn paths_and_optional_defaults_have_a_closed_wire_shape() {
        let raw = environment(
            StartupPaths {
                speech_draft_bin: Some(Path::new("/fixture/helper")),
                ..Default::default()
            },
            None,
            None,
            None,
        );
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        assert_eq!(value.as_object().unwrap().len(), 5);
        assert_eq!(value["app_version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(value["speech_draft_bin"], "/fixture/helper");
        assert!(value["ollama_broker_socket"].is_null());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_with_the_speech_helper_present_turns_on_live_words() {
        let helper =
            std::env::temp_dir().join(format!("malbit-speech-draft-{}", std::process::id()));
        std::fs::write(&helper, b"").unwrap();
        let present = environment(
            StartupPaths {
                speech_draft_bin: Some(&helper),
                ..Default::default()
            },
            None,
            None,
            None,
        );
        let missing = environment(
            StartupPaths {
                speech_draft_bin: Some(Path::new("/fixture/no-such-helper")),
                ..Default::default()
            },
            None,
            None,
            None,
        );
        std::fs::remove_file(&helper).unwrap();
        let present: serde_json::Value = serde_json::from_str(&present).unwrap();
        let missing: serde_json::Value = serde_json::from_str(&missing).unwrap();
        assert_eq!(present["draft_policy"], "apple_final_whisper");
        assert!(missing.get("draft_policy").is_none());
    }

    #[test]
    fn launcher_transport_is_accepted_by_the_real_python_consumer() {
        let sidecar = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("sidecar");
        let python = sidecar.join(".venv312/bin/python");
        let python = if python.is_file() {
            python
        } else {
            "python3".into()
        };
        let raw = environment(
            StartupPaths {
                resource_dir: Some(Path::new("/fixture/resources")),
                base_glossary_dir: Some(Path::new("/fixture/glossary")),
                ..Default::default()
            },
            Some(StartupTransport {
                ws_port: 45678,
                ollama_port: 11435,
                sidecar_token: "synthetic-context-token-0123456789abcdef",
                recordings_dir: Some(process_path(Path::new("/fixture/recordings"))),
                application_support_dir: Some(process_path(Path::new("/fixture/support"))),
            }),
            Some(StartupModels {
                asr_backend: Some(StartupAsrBackend::WhisperCpp),
                asr_digest: "asr-fixture-digest",
                asr_model: Some(process_path(Path::new("/fixture/asr-model"))),
                llm_digest: "llm-fixture-digest",
                llm_model: "verified-local-runtime:pin",
            }),
            Some("generator-fixture-build"),
        );
        let output = std::process::Command::new(python)
            .args(["-B", "-c", "from startup_context import get_startup_context; context = get_startup_context(); assert context.transport.ws_port == 45678; assert context.transport.ollama_port == 11435; assert context.transport.recordings_dir == '/fixture/recordings'; assert context.transport.application_support_dir == '/fixture/support'; assert context.transport.sidecar_token == 'synthetic-context-token-0123456789abcdef'; assert context.transport.sidecar_token not in repr(context); assert context.models.asr_backend == 'whisper.cpp'; assert context.models.asr_digest == 'asr-fixture-digest'; assert context.models.asr_model == '/fixture/asr-model'; assert context.models.llm_digest == 'llm-fixture-digest'; assert context.models.llm_model == 'verified-local-runtime:pin'; assert context.generator_build == 'generator-fixture-build'; assert context.resource_dir == '/fixture/resources'; assert context.base_glossary_dir == '/fixture/glossary'; print('transport accepted')"])
            .current_dir(sidecar)
            .env(ENVIRONMENT_NAME, raw)
            .output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "transport accepted"
        );
    }

    #[cfg(unix)]
    #[test]
    fn non_unicode_paths_keep_their_original_filesystem_bytes() {
        use std::os::unix::ffi::OsStrExt;
        let path = Path::new(std::ffi::OsStr::from_bytes(b"/fixture/helper-\xff"));
        let raw = environment(
            StartupPaths {
                resource_monitor_bin: Some(path),
                ..Default::default()
            },
            None,
            None,
            None,
        );
        let value: serde_json::Value = serde_json::from_str(&raw).unwrap();
        let expected: Vec<u32> = path
            .as_os_str()
            .as_bytes()
            .iter()
            .map(|unit| u32::from(*unit))
            .collect();
        assert_eq!(value["resource_monitor_bin"], serde_json::json!(expected));
    }
}
