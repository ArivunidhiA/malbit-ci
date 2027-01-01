//! Managed-policy loading plus the fail-closed profile/policy admission gate
//! that every expensive production runtime spawn (sidecar, Ollama, Windows
//! whisper.cpp) must pass through before it is allowed to start.

use std::path::PathBuf;

use crate::hardware_profile::device_profile_status;
use crate::held_handle_boundary::{registered_coverage, strict_windows_allowed, Coverage, Need};
use crate::paths::{sidecar_source, SidecarProvenance};
use crate::runtime_authority::load_verified_runtime_authority;
use crate::strict_production;

pub(crate) use crate::policy_data::ManagedPolicy;

pub(crate) fn managed_policy_path() -> PathBuf {
    if !strict_production() && std::env::var_os("MALBIT_CONFIG_PATH").is_some() {
        if let Some(config) = crate::paths::hud_config_path() {
            let path = config.with_file_name("policy.json");
            if crate::paths::allowed_development_path(&path)
                && !matches!(path.try_exists(), Ok(false))
            {
                return path;
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        return std::env::var_os("PROGRAMDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\ProgramData"))
            .join("Malbit")
            .join("policy.json");
    }
    #[cfg(target_os = "macos")]
    {
        PathBuf::from("/Library/Application Support/Malbit/policy.json")
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    PathBuf::from("/etc/malbit/policy.json")
}

pub(crate) fn managed_policy() -> Result<ManagedPolicy, String> {
    managed_policy_from_path()
}
fn managed_policy_from_path() -> Result<ManagedPolicy, String> {
    let path = managed_policy_path();
    let raw = match std::fs::read_to_string(&path) {
        Ok(value) => value,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(ManagedPolicy::default());
        }
        Err(error) => {
            return Err(format!(
                "managed policy {} is unreadable: {error}",
                path.display()
            ))
        }
    };
    let policy: ManagedPolicy = serde_json::from_str(&raw)
        .map_err(|error| format!("managed policy {} is invalid: {error}", path.display()))?;
    for (name, value) in [
        ("shared_model_root", policy.shared_model_root.as_ref()),
        (
            "managed_recordings_root",
            policy.managed_recordings_root.as_ref(),
        ),
    ] {
        if value.is_some_and(|path| !path.is_absolute()) {
            return Err(format!("managed policy {name} must be an absolute path"));
        }
    }
    Ok(policy)
}

// ---------------------------------------------------------------------------
// R-24 (QA audit 2026-08-08, F-02): runtime profile + immutable-runtime gate
// ---------------------------------------------------------------------------

/// How strictly this *running* process must behave, as opposed to how it was
/// compiled.
///
/// `strict_production()` (lib.rs) is a compile-time constant: it is false for
/// every build `scripts/install.sh` produces, because that build carries
/// `--features development-runtime` by design. So it cannot express "this
/// particular installation must refuse a mutable sidecar" — the one question
/// the audit needs answered, since the audited artifact and the developer
/// artifact come off the same build machine.
///
/// The runtime profile is strict for strict production builds or when managed
/// policy requires an immutable runtime. An unreadable policy also fails closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RuntimeProfile {
    Strict,
    Development,
}

impl RuntimeProfile {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Strict => "strict",
            Self::Development => "development",
        }
    }
}

pub(crate) fn runtime_profile() -> RuntimeProfile {
    if strict_production() {
        return RuntimeProfile::Strict;
    }
    // A malformed policy is not a licence to relax: managed_policy() failing
    // is already fatal for the sidecar spawn elsewhere, and treating an
    // unreadable policy as "not strict" would make corrupting the file a way
    // to unlock the dev path.
    match managed_policy() {
        Ok(policy) if !policy.require_immutable_runtime => RuntimeProfile::Development,
        _ => RuntimeProfile::Strict,
    }
}

/// The pure rule: may a runtime component with this provenance be executed
/// under this profile?
///
/// Split from every call site so the refusal can be tested exhaustively
/// without a bundle, a policy file, or a live sidecar.
pub(crate) fn immutable_runtime_violation(
    profile: RuntimeProfile,
    provenance: SidecarProvenance,
    component: &str,
) -> Option<String> {
    if profile != RuntimeProfile::Strict {
        return None;
    }
    match provenance {
        SidecarProvenance::Bundled => None,
        SidecarProvenance::DevCheckout => Some(format!(
            "the strict runtime profile refuses a development-pathed {component}: it resolves \
             to a mutable checkout outside the application bundle, so the running app is not \
             the artifact it reports itself to be"
        )),
        SidecarProvenance::Missing => Some(format!(
            "the strict runtime profile requires a bundled {component}, and none is present \
             in this application bundle"
        )),
    }
}

/// Whether the sidecar this app would launch is admissible right now.
pub(crate) fn ensure_immutable_runtime() -> Result<(), String> {
    let (_, provenance) = sidecar_source();
    match immutable_runtime_violation(runtime_profile(), provenance, "ML sidecar") {
        Some(reason) => Err(reason),
        None => Ok(()),
    }
}

pub(crate) fn ensure_recording_allowed() -> Result<(), String> {
    let policy = managed_policy()?;
    if !policy.recording_enabled {
        return Err("recording is disabled by your organization's Malbit policy".into());
    }
    if policy.require_content_encryption {
        return Err("recording is blocked because managed content encryption is required but unavailable in this build".into());
    }
    // R-24: a recording produced by a dev-pathed runtime is not attributable to
    // any build, so under a strict profile it must not be produced at all.
    // Checked here as well as at spawn time so the refusal reaches the user as
    // a clear message on the button they pressed, not only as a log line.
    ensure_immutable_runtime()?;
    Ok(())
}

/// A strict Windows build is supported only when a registered held-handle
/// boundary covers `need`; with none registered this is exactly `!strict ||
/// !windows`, the long-standing refusal. See `held_handle_boundary`.
fn production_runtime_platform_supported(
    strict: bool,
    windows: bool,
    coverage: Option<Coverage>,
    need: Need,
) -> bool {
    strict_windows_allowed(strict, windows, coverage, need)
}

/// Whisper launches need the runtime boundary; every other path ends in a
/// product that also runs Ollama translation, so it needs the full one.
fn need_for_spawn_path(path: RuntimeSpawnPath) -> Need {
    match path {
        RuntimeSpawnPath::InitialWindowsWhisper | RuntimeSpawnPath::WindowsWhisperRestart => {
            Need::Runtime
        }
        _ => Need::Ollama,
    }
}

pub(crate) fn ensure_production_runtime_platform_supported() -> Result<(), String> {
    if production_runtime_platform_supported(
        runtime_profile() == RuntimeProfile::Strict,
        cfg!(target_os = "windows"),
        registered_coverage(),
        Need::Ollama,
    ) {
        Ok(())
    } else {
        Err("strict Windows runtime is not release-supported until native held-handle boundaries cover Ollama, whisper.cpp, and model consumption".into())
    }
}

pub(crate) fn production_models_ready_for(asr_artifact: &str, translation_artifact: &str) -> bool {
    if runtime_profile() == RuntimeProfile::Development {
        let _ = (asr_artifact, translation_artifact);
        return true;
    }
    if ensure_production_runtime_platform_supported().is_err() {
        return false;
    }
    let status = device_profile_status();
    let Some(profile_id) = selected_profile_id(&status) else {
        return false;
    };
    let Ok(authority) = load_verified_runtime_authority(&profile_id) else {
        return false;
    };
    authority
        .artifact("asr-model")
        .is_some_and(|row| row.id == asr_artifact)
        && authority
            .artifact("translation-model")
            .is_some_and(|row| row.id == translation_artifact)
}

pub(crate) fn production_models_ready() -> bool {
    production_models_ready_for("whisper-large-v3-turbo", "qwen3-8b-ollama")
}

pub(crate) fn verify_active_model_startup(
    required_artifacts: &[&str],
) -> Result<serde_json::Value, String> {
    if runtime_profile() == RuntimeProfile::Development {
        return Ok(serde_json::json!({"status": "development_bypass"}));
    }
    ensure_production_runtime_platform_supported()?;
    let status = device_profile_status();
    let profile_id = selected_profile_id(&status)
        .ok_or_else(|| "no certified profile is selected for v2 runtime authority".to_string())?;
    let report = load_verified_runtime_authority(&profile_id)?;
    let observed: Vec<&str> = report.artifacts.iter().map(|row| row.id.as_str()).collect();
    if required_artifacts
        .iter()
        .any(|required| !observed.iter().any(|value| value == required))
    {
        return Err("v2 runtime authority does not contain every required artifact".into());
    }
    serde_json::to_value(report)
        .map_err(|error| format!("serialize v2 runtime authority report: {error}"))
}

pub(crate) fn selected_profile_id(status: &serde_json::Value) -> Option<String> {
    let selection = status.get("selection")?;
    if selection.get("valid").and_then(|value| value.as_bool()) != Some(true) {
        return None;
    }
    selection
        .get("selected")
        .and_then(|value| value.as_str())
        .map(str::to_string)
}

pub(crate) fn selected_profile_artifact(status: &serde_json::Value, role: &str) -> Option<String> {
    status
        .get("selection")?
        .get("models")?
        .get(role)?
        .get("artifact_id")?
        .as_str()
        .map(str::to_string)
}

fn selected_profile_runtime_artifact(status: &serde_json::Value) -> Option<String> {
    let selection = status.get("selection")?;
    if selection.get("valid").and_then(|value| value.as_bool()) != Some(true) {
        return None;
    }
    selection
        .get("runtime")?
        .get("runtime_artifact")?
        .as_str()
        .map(str::to_string)
}

fn candidate_profile_artifact(status: &serde_json::Value, role: &str) -> Option<String> {
    status
        .get("candidate_selection")?
        .get("models")?
        .get(role)?
        .get("artifact_id")?
        .as_str()
        .map(str::to_string)
}

/// Runtime selection is certified-only in strict production. Hardware-fit
/// candidates remain useful in explicitly development builds, but can never
/// become install/start/readiness authority in a production binary.
pub(crate) fn runtime_profile_artifact(status: &serde_json::Value, role: &str) -> Option<String> {
    runtime_profile_artifact_for_mode(status, role, runtime_profile() == RuntimeProfile::Strict)
}

fn runtime_profile_artifact_for_mode(
    status: &serde_json::Value,
    role: &str,
    strict: bool,
) -> Option<String> {
    selected_profile_artifact(status, role).or_else(|| {
        (!strict)
            .then(|| candidate_profile_artifact(status, role))
            .flatten()
    })
}

pub(crate) fn runtime_profile_artifact_or_dev_default(
    status: &serde_json::Value,
    role: &str,
    development_default: &str,
) -> String {
    runtime_profile_artifact(status, role).unwrap_or_else(|| {
        if runtime_profile() == RuntimeProfile::Strict {
            String::new()
        } else {
            development_default.to_string()
        }
    })
}

pub(crate) fn active_profile_runtime_value(
    status: &serde_json::Value,
    key: &str,
) -> Option<String> {
    let selections: &[&str] = if runtime_profile() == RuntimeProfile::Strict {
        &["selection"]
    } else {
        &["selection", "candidate_selection"]
    };
    for selection_name in selections {
        let Some(selection) = status.get(selection_name) else {
            continue;
        };
        if *selection_name == "selection"
            && selection.get("valid").and_then(|value| value.as_bool()) != Some(true)
        {
            continue;
        }
        if let Some(value) = selection
            .get("runtime")
            .and_then(|runtime| runtime.get(key))
            .and_then(|value| value.as_str())
        {
            return Some(value.to_string());
        }
    }
    None
}

pub(crate) fn active_profile_runtime_value_or_dev_default(
    status: &serde_json::Value,
    key: &str,
    development_default: &str,
) -> String {
    active_profile_runtime_value(status, key).unwrap_or_else(|| {
        if runtime_profile() == RuntimeProfile::Strict {
            String::new()
        } else {
            development_default.to_string()
        }
    })
}

pub(crate) fn production_profile_ready(status: &serde_json::Value) -> bool {
    runtime_profile() == RuntimeProfile::Development || selected_profile_id(status).is_some()
}

/// Pure admission contract shared by every production sidecar spawn.
///
/// `expected_*` values are the immutable runtime tuple selected when the app
/// initialized its owned model servers.  A newly valid but different profile
/// therefore requires a controlled app restart instead of being silently
/// adopted by the background supervisor.
fn validate_sidecar_spawn_admission(
    strict: bool,
    policy_ready: bool,
    status: &serde_json::Value,
    expected_profile_id: Option<&str>,
    expected_asr_artifact: &str,
    expected_translation_artifact: &str,
) -> Result<(), String> {
    if !strict {
        return Ok(());
    }
    if !policy_ready {
        return Err("managed policy is invalid".into());
    }
    let selected_id = selected_profile_id(status)
        .ok_or_else(|| "no compatible local hardware profile is selected".to_string())?;
    if expected_profile_id != Some(selected_id.as_str()) {
        return Err(format!(
            "selected profile changed (expected {expected_profile_id:?}, active {selected_id})"
        ));
    }
    let selected_asr = selected_profile_artifact(status, "asr")
        .ok_or_else(|| "selected profile has no ASR artifact".to_string())?;
    if selected_asr != expected_asr_artifact {
        return Err(format!(
            "selected ASR artifact changed (expected {expected_asr_artifact}, active {selected_asr})"
        ));
    }
    let selected_translation = selected_profile_artifact(status, "translation")
        .ok_or_else(|| "selected profile has no translation artifact".to_string())?;
    if selected_translation != expected_translation_artifact {
        return Err(format!(
            "selected translation artifact changed (expected {expected_translation_artifact}, active {selected_translation})"
        ));
    }
    Ok(())
}

#[allow(dead_code)] // Windows-only paths remain part of cross-platform contract tests.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum RuntimeSpawnPath {
    InitialSidecar,
    SupervisorSidecar,
    InitialOllama,
    OllamaRecycle,
    OllamaRecovery,
    InitialWindowsWhisper,
    WindowsWhisperRestart,
}

/// One fail-closed admission gate for every expensive production runtime.
///
/// The profile is re-evaluated at the instant of each spawn (not merely at app
/// startup), and both authoritative model artifacts are byte-verified even
/// when the child being started will use only one of them. This prevents a
/// supervisor from assembling a mixed/stale runtime tuple after an interrupted
/// model switch. Windows additionally binds whisper.cpp restarts to the exact
/// verified runtime artifact selected by the hardware profile.
fn validate_runtime_spawn_admission_with<F>(
    strict: bool,
    policy_ready: bool,
    status: &serde_json::Value,
    expected_profile_id: Option<&str>,
    expected_artifacts: (&str, &str, Option<&str>),
    path: RuntimeSpawnPath,
    verify_active_bytes: F,
) -> Result<(), String>
where
    F: FnOnce(&[&str]) -> Result<serde_json::Value, String>,
{
    let (expected_asr_artifact, expected_translation_artifact, expected_runtime_artifact) =
        expected_artifacts;
    if !production_runtime_platform_supported(
        strict,
        cfg!(target_os = "windows"),
        registered_coverage(),
        need_for_spawn_path(path),
    ) {
        return Err("strict Windows runtime is not release-supported without native held-handle spawn and model-consumption authority".into());
    }
    validate_sidecar_spawn_admission(
        strict,
        policy_ready,
        status,
        expected_profile_id,
        expected_asr_artifact,
        expected_translation_artifact,
    )?;
    if !strict {
        return Ok(());
    }
    if let Some(expected) = expected_runtime_artifact {
        let selected = selected_profile_runtime_artifact(status)
            .ok_or_else(|| "selected profile has no runtime artifact".to_string())?;
        if selected != expected {
            return Err(format!(
                "selected runtime artifact changed (expected {expected}, active {selected})"
            ));
        }
    }
    verify_active_bytes(&[expected_asr_artifact, expected_translation_artifact])?;
    Ok(())
}

pub(crate) fn admit_production_runtime_spawn(
    path: RuntimeSpawnPath,
    expected_profile_id: Option<&str>,
    expected_asr_artifact: &str,
    expected_translation_artifact: &str,
    expected_runtime_artifact: Option<&str>,
) -> Result<(), String> {
    if runtime_profile() == RuntimeProfile::Development {
        return Ok(());
    }
    let status = device_profile_status();
    validate_runtime_spawn_admission_with(
        true,
        managed_policy().is_ok(),
        &status,
        expected_profile_id,
        (
            expected_asr_artifact,
            expected_translation_artifact,
            expected_runtime_artifact,
        ),
        path,
        verify_active_model_startup,
    )
    .map_err(|error| format!("{path:?} admission refused: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_windows_is_not_a_supported_production_runtime_contract() {
        // No boundary registered: unchanged refusal.
        assert!(!production_runtime_platform_supported(
            true,
            true,
            None,
            Need::Runtime
        ));
        assert!(!production_runtime_platform_supported(
            true,
            true,
            None,
            Need::Ollama
        ));
        assert!(production_runtime_platform_supported(
            true,
            false,
            None,
            Need::Ollama
        ));
        assert!(production_runtime_platform_supported(
            false,
            true,
            None,
            Need::Ollama
        ));
    }

    #[test]
    fn strict_windows_is_allowed_only_by_a_covering_registered_boundary() {
        let runtime_only = Coverage {
            executables: true,
            model_trees: true,
            spawn: true,
            ollama_model_blobs: false,
        };
        let full = Coverage {
            ollama_model_blobs: true,
            ..runtime_only
        };
        assert!(production_runtime_platform_supported(
            true,
            true,
            Some(full),
            Need::Ollama
        ));
        assert!(production_runtime_platform_supported(
            true,
            true,
            Some(runtime_only),
            Need::Runtime
        ));
        assert!(!production_runtime_platform_supported(
            true,
            true,
            Some(runtime_only),
            Need::Ollama
        ));
        assert!(!production_runtime_platform_supported(
            true,
            true,
            Some(Coverage::default()),
            Need::Runtime
        ));
        // macOS decisions do not depend on the boundary at all.
        assert!(production_runtime_platform_supported(
            true,
            false,
            None,
            Need::Ollama
        ));
        assert!(production_runtime_platform_supported(
            true,
            false,
            Some(Coverage::default()),
            Need::Ollama
        ));
    }

    #[test]
    fn spawn_paths_map_to_the_boundary_they_need() {
        assert_eq!(
            need_for_spawn_path(RuntimeSpawnPath::InitialWindowsWhisper),
            Need::Runtime
        );
        assert_eq!(
            need_for_spawn_path(RuntimeSpawnPath::WindowsWhisperRestart),
            Need::Runtime
        );
        for path in [
            RuntimeSpawnPath::InitialSidecar,
            RuntimeSpawnPath::SupervisorSidecar,
            RuntimeSpawnPath::InitialOllama,
            RuntimeSpawnPath::OllamaRecycle,
            RuntimeSpawnPath::OllamaRecovery,
        ] {
            assert_eq!(need_for_spawn_path(path), Need::Ollama);
        }
    }

    fn admitted_profile_fixture() -> serde_json::Value {
        serde_json::json!({
            "selection": {
                "valid": true,
                "selected": "authority-8b",
                "runtime": {
                    "runtime_artifact": "whisper-server-windows-cuda-x64"
                },
                "models": {
                    "asr": {"artifact_id": "whisper-large-v3-turbo"},
                    "translation": {"artifact_id": "qwen3-8b-ollama"}
                }
            }
        })
    }

    #[test]
    fn the_strict_profile_refuses_every_non_bundled_runtime() {
        // R-24. Both non-bundled provenances must be refused: a dev checkout
        // because it is mutable, and a missing runtime because "fail closed"
        // is the whole point of a strict profile.
        for provenance in [SidecarProvenance::DevCheckout, SidecarProvenance::Missing] {
            let refusal =
                immutable_runtime_violation(RuntimeProfile::Strict, provenance, "ML sidecar")
                    .unwrap_or_else(|| panic!("strict profile admitted a {provenance:?} runtime"));
            assert!(
                refusal.contains("ML sidecar"),
                "the refusal must name the component: {refusal}"
            );
        }
        assert_eq!(
            immutable_runtime_violation(
                RuntimeProfile::Strict,
                SidecarProvenance::Bundled,
                "ML sidecar"
            ),
            None,
            "a bundled runtime is exactly what the strict profile exists to require"
        );
    }

    #[test]
    fn the_development_profile_changes_nothing_for_a_checkout_install() {
        // The rule that keeps this fix from breaking the daily workflow: with
        // the profile left at its default, every provenance is admitted and
        // `./scripts/install.sh` behaves exactly as it did before R-24.
        for provenance in [
            SidecarProvenance::Bundled,
            SidecarProvenance::DevCheckout,
            SidecarProvenance::Missing,
        ] {
            assert_eq!(
                immutable_runtime_violation(RuntimeProfile::Development, provenance, "ML sidecar"),
                None,
                "the development profile must not refuse {provenance:?}"
            );
        }
    }

    #[test]
    fn a_strict_build_is_always_a_strict_profile() {
        // The profile may only ever be *more* strict than the compiled build,
        // never less: no policy file and no env var can relax a release build.
        if strict_production() {
            assert_eq!(runtime_profile(), RuntimeProfile::Strict);
        }
        assert_eq!(RuntimeProfile::Strict.as_str(), "strict");
        assert_eq!(RuntimeProfile::Development.as_str(), "development");
    }

    #[test]
    fn managed_policy_accepts_the_immutable_runtime_flag_and_defaults_it_off() {
        // `deny_unknown_fields` means a new key is a parse error until it is
        // declared; and an existing deployment's policy.json (which has no such
        // key) must keep meaning "development", not silently become strict.
        let with_flag: ManagedPolicy =
            serde_json::from_str(r#"{"require_immutable_runtime": true}"#).unwrap();
        assert!(with_flag.require_immutable_runtime);
        let without: ManagedPolicy =
            serde_json::from_str(r#"{"recording_enabled": true}"#).unwrap();
        assert!(!without.require_immutable_runtime);
        assert!(!ManagedPolicy::default().require_immutable_runtime);
    }

    #[test]
    fn production_sidecar_admission_requires_policy_and_exact_profile_tuple() {
        let status = admitted_profile_fixture();
        assert!(validate_sidecar_spawn_admission(
            true,
            true,
            &status,
            Some("authority-8b"),
            "whisper-large-v3-turbo",
            "qwen3-8b-ollama",
        )
        .is_ok());

        assert!(validate_sidecar_spawn_admission(
            true,
            false,
            &status,
            Some("authority-8b"),
            "whisper-large-v3-turbo",
            "qwen3-8b-ollama",
        )
        .unwrap_err()
        .contains("managed policy"));
        assert!(validate_sidecar_spawn_admission(
            true,
            true,
            &status,
            Some("balanced-4b"),
            "whisper-large-v3-turbo",
            "qwen3-8b-ollama",
        )
        .unwrap_err()
        .contains("profile changed"));
        assert!(validate_sidecar_spawn_admission(
            true,
            true,
            &status,
            Some("authority-8b"),
            "whisper-small",
            "qwen3-8b-ollama",
        )
        .unwrap_err()
        .contains("ASR artifact changed"));
        assert!(validate_sidecar_spawn_admission(
            true,
            true,
            &status,
            Some("authority-8b"),
            "whisper-large-v3-turbo",
            "qwen3-4b-ollama",
        )
        .unwrap_err()
        .contains("translation artifact changed"));
    }

    #[test]
    fn production_sidecar_admission_rejects_invalid_selection_and_dev_is_explicit() {
        let invalid = serde_json::json!({
            "selection": {
                "valid": false,
                "selected": "authority-8b",
                "models": {
                    "asr": {"artifact_id": "whisper-large-v3-turbo"},
                    "translation": {"artifact_id": "qwen3-8b-ollama"}
                }
            },
            "candidate_selection": {
                "selected": "balanced-4b"
            }
        });
        assert!(validate_sidecar_spawn_admission(
            true,
            true,
            &invalid,
            None,
            "whisper-large-v3-turbo",
            "qwen3-4b-ollama",
        )
        .unwrap_err()
        .contains("no compatible local hardware profile is selected"));
        assert!(validate_sidecar_spawn_admission(
            false,
            false,
            &invalid,
            None,
            "candidate-asr",
            "candidate-mt",
        )
        .is_ok());
    }

    #[test]
    fn candidate_profile_is_development_only() {
        let status = serde_json::json!({
            "candidate_selection": {
                "models": {
                    "asr": {"artifact_id": "candidate-asr"},
                    "translation": {"artifact_id": "candidate-mt"}
                }
            }
        });
        assert_eq!(
            runtime_profile_artifact_for_mode(&status, "asr", false).as_deref(),
            Some("candidate-asr")
        );
        assert_eq!(
            runtime_profile_artifact_for_mode(&status, "asr", true),
            None
        );
    }

    #[test]
    fn every_expensive_runtime_spawn_path_uses_the_same_admission_and_byte_gate() {
        use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

        let status = admitted_profile_fixture();
        let verifications = AtomicUsize::new(0);
        let paths = [
            (RuntimeSpawnPath::InitialSidecar, None),
            (RuntimeSpawnPath::SupervisorSidecar, None),
            (RuntimeSpawnPath::InitialOllama, None),
            (RuntimeSpawnPath::OllamaRecycle, None),
            (RuntimeSpawnPath::OllamaRecovery, None),
            (
                RuntimeSpawnPath::InitialWindowsWhisper,
                Some("whisper-server-windows-cuda-x64"),
            ),
            (
                RuntimeSpawnPath::WindowsWhisperRestart,
                Some("whisper-server-windows-cuda-x64"),
            ),
        ];
        for (path, runtime) in paths {
            validate_runtime_spawn_admission_with(
                true,
                true,
                &status,
                Some("authority-8b"),
                ("whisper-large-v3-turbo", "qwen3-8b-ollama", runtime),
                path,
                |artifacts| {
                    assert_eq!(artifacts, &["whisper-large-v3-turbo", "qwen3-8b-ollama"]);
                    verifications.fetch_add(1, AtomicOrdering::SeqCst);
                    Ok(serde_json::json!({"valid": true}))
                },
            )
            .unwrap_or_else(|error| panic!("{path:?} bypassed admission: {error}"));
        }
        assert_eq!(verifications.load(AtomicOrdering::SeqCst), paths.len());
    }

    #[test]
    fn every_expensive_runtime_spawn_path_fails_closed_on_active_byte_failure() {
        let status = admitted_profile_fixture();
        for path in [
            RuntimeSpawnPath::InitialSidecar,
            RuntimeSpawnPath::SupervisorSidecar,
            RuntimeSpawnPath::InitialOllama,
            RuntimeSpawnPath::OllamaRecycle,
            RuntimeSpawnPath::OllamaRecovery,
            RuntimeSpawnPath::InitialWindowsWhisper,
            RuntimeSpawnPath::WindowsWhisperRestart,
        ] {
            let runtime = matches!(
                path,
                RuntimeSpawnPath::InitialWindowsWhisper | RuntimeSpawnPath::WindowsWhisperRestart
            )
            .then_some("whisper-server-windows-cuda-x64");
            let error = validate_runtime_spawn_admission_with(
                true,
                true,
                &status,
                Some("authority-8b"),
                ("whisper-large-v3-turbo", "qwen3-8b-ollama", runtime),
                path,
                |_| Err("active artifact bytes do not match signed manifest".into()),
            )
            .unwrap_err();
            assert!(
                error.contains("bytes do not match"),
                "{path:?} did not propagate the shared byte-verification failure"
            );
        }
    }

    #[test]
    fn windows_runtime_restart_requires_the_exact_selected_runtime_artifact() {
        let status = admitted_profile_fixture();
        let error = validate_runtime_spawn_admission_with(
            true,
            true,
            &status,
            Some("authority-8b"),
            (
                "whisper-large-v3-turbo",
                "qwen3-8b-ollama",
                Some("whisper-server-windows-cpu-x64"),
            ),
            RuntimeSpawnPath::WindowsWhisperRestart,
            |_| panic!("byte verification must not run after tuple rejection"),
        )
        .unwrap_err();
        assert!(error.contains("runtime artifact changed"));
    }
}
