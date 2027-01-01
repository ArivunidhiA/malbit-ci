//! Exact v2 paths and the process-lifetime, Python-verified runtime tuple.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::held_handle_boundary::{strict_windows_refused, Need};
use crate::build_identity::{release_candidate_id, release_sequence, release_tag, source_commit};
use crate::model_install::model_root;
use crate::paths::bundle_resources_dir;
use crate::policy::managed_policy;

pub(crate) const PROFILE_POLICY_RELATIVE: &str = "profiles/model-profiles.v2.json";
pub(crate) const PROFILE_SIGNATURE_RELATIVE: &str = "profiles/model-profiles.v2.sig";
pub(crate) const MODEL_PUBLIC_KEY_RELATIVE: &str = "models/public-key.txt";
#[cfg(target_os = "windows")]
pub(crate) const MODEL_MANIFEST_RELATIVE: &str = "models/model-manifest.windows-x86_64.v2.json";
#[cfg(target_os = "windows")]
pub(crate) const MODEL_SIGNATURE_RELATIVE: &str = "models/model-manifest.windows-x86_64.v2.sig";
#[cfg(not(target_os = "windows"))]
pub(crate) const MODEL_MANIFEST_RELATIVE: &str = "models/model-manifest.v2.json";
#[cfg(not(target_os = "windows"))]
pub(crate) const MODEL_SIGNATURE_RELATIVE: &str = "models/model-manifest.v2.sig";
pub(crate) fn resource_path(root: &Path, relative: &str) -> PathBuf {
    root.join(relative)
}
fn digest(v: &str) -> bool {
    v.len() == 64
        && v.bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}
fn stable(v: &str) -> bool {
    !v.is_empty()
        && v.len() <= 128
        && v.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct ReleaseIdentity {
    candidate_id: String,
    source_git_commit: String,
    app_version: String,
    release_tag: String,
    release_sequence: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VerifiedBootstrapAuthority {
    schema_version: u64,
    status: String,
    authority_provenance: String,
    release_identity: ReleaseIdentity,
    model_release: String,
    model_manifest_canonical_sha256: String,
    profile_policy_canonical_sha256: String,
    pub(crate) profile_id: String,
    selected_profile_sha256: String,
    pub(crate) artifact_ids: Vec<String>,
    pub(crate) asr_artifact_id: String,
    pub(crate) translation_artifact_id: String,
    pub(crate) runtime_artifact_id: Option<String>,
    capability_fingerprint: String,
}
impl VerifiedBootstrapAuthority {
    fn from_python_report(value: serde_json::Value) -> Result<Self, String> {
        let report: Self = serde_json::from_value(value)
            .map_err(|error| format!("v2 bootstrap report is invalid: {error}"))?;
        if report.schema_version != 1
            || report.status != "verified-bootstrap-only"
            || report.authority_provenance != "current-executable-bundle-v2"
            || report.release_identity.candidate_id != release_candidate_id()
            || report.release_identity.source_git_commit != source_commit()
            || report.release_identity.app_version != env!("CARGO_PKG_VERSION")
            || report.release_identity.release_tag != release_tag()
            || report.release_identity.release_sequence != release_sequence()
            || !stable(&report.model_release)
            || !stable(&report.profile_id)
            || !digest(&report.model_manifest_canonical_sha256)
            || !digest(&report.profile_policy_canonical_sha256)
            || !digest(&report.selected_profile_sha256)
            || !digest(&report.capability_fingerprint)
            || !(2..=3).contains(&report.artifact_ids.len())
            || report.artifact_ids.iter().any(|value| !stable(value))
            || !stable(&report.asr_artifact_id)
            || !stable(&report.translation_artifact_id)
            || report.asr_artifact_id == report.translation_artifact_id
            || !report.artifact_ids.contains(&report.asr_artifact_id)
            || !report
                .artifact_ids
                .contains(&report.translation_artifact_id)
        {
            return Err("v2 bootstrap authority envelope is invalid".into());
        }
        let mut unique = report.artifact_ids.clone();
        unique.sort();
        unique.dedup();
        if unique.len() != report.artifact_ids.len() {
            return Err("v2 bootstrap authority contains duplicate artifacts".into());
        }
        if cfg!(target_os = "windows") {
            if !report
                .runtime_artifact_id
                .as_ref()
                .is_some_and(|value| stable(value) && report.artifact_ids.contains(value))
            {
                return Err("v2 Windows bootstrap runtime artifact is invalid".into());
            }
        } else if report.runtime_artifact_id.is_some() {
            return Err("v2 non-Windows bootstrap must not select a runtime helper".into());
        }
        Ok(report)
    }
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VerifiedArtifact {
    pub(crate) id: String,
    pub(crate) kind: String,
    pub(crate) runtime_name: String,
    pub(crate) path: PathBuf,
    pub(crate) sha256: String,
    pub(crate) bytes: u64,
    pub(crate) format: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) extracted_bytes: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content_manifest_sha256: Option<String>,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VerifiedExecutable {
    pub(crate) path: PathBuf,
    pub(crate) sha256: String,
    pub(crate) bytes: u64,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct WindowsRuntimeHelper {
    pub(crate) id: String,
    pub(crate) kind: String,
    version: String,
    platform: String,
    url: String,
    pub(crate) bytes: u64,
    pub(crate) sha256: String,
    license: String,
    format: String,
    pub(crate) destination: String,
    pub(crate) runtime_name: String,
    minimum_app_version: String,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct SharedAcl {
    valid: bool,
    checked_paths: u64,
    owner_policy: String,
    writer_policy: String,
    reader_policy: String,
}
#[derive(Clone, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct VerifiedRuntimeAuthority {
    pub(crate) schema_version: u64,
    status: String,
    authority_provenance: String,
    release_identity: ReleaseIdentity,
    model_release: String,
    pub(crate) model_manifest_canonical_sha256: String,
    pub(crate) profile_policy_canonical_sha256: String,
    pub(crate) profile_id: String,
    pointer_release: String,
    pointer_generation: String,
    pub(crate) selected_profile_sha256: String,
    pub(crate) artifacts: Vec<VerifiedArtifact>,
    pub(crate) runtime_helpers: Vec<WindowsRuntimeHelper>,
    pub(crate) ollama_executable: VerifiedExecutable,
    shared_acl: Option<SharedAcl>,
}
impl VerifiedRuntimeAuthority {
    pub(crate) fn from_python_report(value: serde_json::Value) -> Result<Self, String> {
        // v2 active-runtime report: file and ZIP descriptors are closed,
        // including explicit-null rejection for ZIP-only fields on files.
        let artifacts = value
            .get("artifacts")
            .and_then(|v| v.as_array())
            .ok_or("v2 active-runtime artifacts are invalid")?;
        for artifact in artifacts {
            let row = artifact.as_object().ok_or("v2 artifact is not an object")?;
            let mut fields = vec![
                "id",
                "kind",
                "runtime_name",
                "path",
                "sha256",
                "bytes",
                "format",
            ];
            match row.get("format").and_then(|v| v.as_str()) {
                Some("file") => {}
                Some("zip") => fields.extend(["extracted_bytes", "content_manifest_sha256"]),
                _ => return Err("v2 artifact format is invalid".into()),
            }
            if row.len() != fields.len() || fields.iter().any(|field| !row.contains_key(*field)) {
                return Err("v2 artifact format fields are invalid".into());
            }
        }
        let r: Self = serde_json::from_value(value)
            .map_err(|e| format!("v2 active-runtime report is invalid: {e}"))?;
        if r.schema_version != 2
            || r.status != "verified"
            || r.authority_provenance != "current-executable-bundle-v2"
            || r.release_identity.candidate_id != release_candidate_id()
            || r.release_identity.source_git_commit != source_commit()
            || r.release_identity.app_version != env!("CARGO_PKG_VERSION")
            || r.release_identity.release_tag != release_tag()
            || r.release_identity.release_sequence != release_sequence()
            || !stable(&r.profile_id)
            || !stable(&r.pointer_release)
            || !stable(&r.model_release)
            || !digest(&r.pointer_generation)
            || !digest(&r.model_manifest_canonical_sha256)
            || !digest(&r.profile_policy_canonical_sha256)
            || !digest(&r.selected_profile_sha256)
        {
            return Err("v2 active-runtime authority envelope is invalid".into());
        }
        let (mut a, mut t) = (0, 0);
        for x in &r.artifacts {
            if !stable(&x.id)
                || !stable(&x.runtime_name)
                || !x.path.is_absolute()
                || !digest(&x.sha256)
                || x.bytes == 0
            {
                return Err("v2 active-runtime artifact tuple is invalid".into());
            }
            if x.format == "zip"
                && (x.extracted_bytes.is_none_or(|bytes| bytes == 0)
                    || !x.content_manifest_sha256.as_deref().is_some_and(digest))
            {
                return Err("v2 artifact signed tree identity is invalid".into());
            }
            match x.kind.as_str() {
                "asr-model" => a += 1,
                "translation-model" => t += 1,
                _ => return Err("v2 active-runtime artifact role is invalid".into()),
            }
        }
        if a != 1 || t != 1 {
            return Err(
                "v2 active-runtime report requires one ASR and translation artifact".into(),
            );
        }
        for h in &r.runtime_helpers {
            if h.kind != "runtime-helper"
                || !stable(&h.id)
                || !stable(&h.runtime_name)
                || !digest(&h.sha256)
                || h.bytes == 0
                || h.destination.is_empty()
                || Path::new(&h.destination).is_absolute()
                || Path::new(&h.destination)
                    .components()
                    .any(|part| !matches!(part, std::path::Component::Normal(_)))
            {
                return Err("v2 Windows runtime-helper tuple is invalid".into());
            }
        }
        if !r.ollama_executable.path.is_absolute()
            || !digest(&r.ollama_executable.sha256)
            || r.ollama_executable.bytes == 0
        {
            return Err("v2 Ollama executable tuple is invalid".into());
        }
        #[cfg(target_os = "windows")]
        if r.runtime_helpers.len() != 1 {
            return Err("v2 Windows runtime-helper tuple must contain exactly one helper".into());
        }
        Ok(r)
    }
    pub(crate) fn artifact(&self, kind: &str) -> Option<&VerifiedArtifact> {
        self.artifacts.iter().find(|x| x.kind == kind)
    }
}

pub(crate) fn load_verified_runtime_authority(
    profile_id: &str,
) -> Result<VerifiedRuntimeAuthority, String> {
    load_verified_runtime_authority_at(profile_id, None)
}

fn load_verified_runtime_authority_at(
    profile_id: &str,
    held_root: Option<&Path>,
) -> Result<VerifiedRuntimeAuthority, String> {
    if strict_windows_refused(crate::strict_production(), Need::Runtime) {
        return Err("strict Windows runtime authority is release-disabled until native held-handle boundaries are complete".into());
    }
    let value = run_strict_authority_command_at("verify-active", profile_id, held_root)?;
    let report = VerifiedRuntimeAuthority::from_python_report(value)?;
    let expected_ollama = bundle_resources_dir()
        .map(|root| {
            root.join("ollama").join(if cfg!(target_os = "windows") {
                "ollama.exe"
            } else {
                "ollama"
            })
        })
        .ok_or_else(|| "v2 Ollama executable requires bundled Resources".to_string())?;
    if report.ollama_executable.path != expected_ollama {
        return Err("v2 Ollama executable is outside the exact current bundle path".into());
    }
    if managed_policy()?.shared_model_root.is_some()
        && !report.shared_acl.as_ref().is_some_and(|acl| acl.valid)
    {
        return Err("shared model authority is missing its native ACL proof".into());
    }
    Ok(report)
}

/// Fresh bootstrap authority for selecting a signed installation target.
/// Runtime admission separately verifies the installed model artifacts.
pub(crate) fn load_verified_bootstrap_authority() -> Result<VerifiedBootstrapAuthority, String> {
    if strict_windows_refused(crate::strict_production(), Need::Runtime) {
        return Err("strict Windows bootstrap is release-disabled until native held-handle boundaries are complete".into());
    }
    let value = run_strict_authority_command("select-bootstrap", "bootstrap")?;
    VerifiedBootstrapAuthority::from_python_report(value)
}

fn regular_unlinked(path: &Path, label: &str) -> Result<(), String> {
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| format!("{label} is unavailable: {error}"))?;
    if !metadata.is_file() || metadata.file_type().is_symlink() || metadata.nlink() != 1 {
        return Err(format!("{label} is not an exact regular single-link file"));
    }
    Ok(())
}

fn preflight_authority_resources(resources: &Path, platform: &str) -> Result<(), String> {
    let resources = std::fs::canonicalize(resources)
        .map_err(|error| format!("bundle authority root cannot be resolved: {error}"))?;
    let (manifest, signature) = match platform {
        "macos-arm64" => (
            "models/model-manifest.v2.json",
            "models/model-manifest.v2.sig",
        ),
        "windows-x86_64" => (
            "models/model-manifest.windows-x86_64.v2.json",
            "models/model-manifest.windows-x86_64.v2.sig",
        ),
        _ => return Err("unsupported bundle authority platform".into()),
    };
    // Every authority command reads the base v2 layout. An optional registered
    // v3 pair is checked in addition by the Python authority verifier.
    for relative in [
        manifest,
        signature,
        MODEL_PUBLIC_KEY_RELATIVE,
        PROFILE_POLICY_RELATIVE,
        PROFILE_SIGNATURE_RELATIVE,
        "profiles/public-key.txt",
        "release-artifact-authority.v1.json",
        "release-artifact-contract.v2.json",
    ] {
        let path = resources.join(relative);
        regular_unlinked(&path, relative)?;
        if std::fs::canonicalize(&path)
            .map_err(|error| format!("{relative} cannot be resolved: {error}"))?
            != path
        {
            return Err(format!("{relative} has a linked bundle path"));
        }
    }
    Ok(())
}

#[cfg(unix)]
use std::os::unix::fs::MetadataExt as _;
#[cfg(not(unix))]
trait LinkCount {
    fn nlink(&self) -> u64 {
        1
    }
}
#[cfg(not(unix))]
impl LinkCount for std::fs::Metadata {}

/// Match the existing Windows release-only authority refusal at every model
/// action entrypoint, before path/owner/process work. Debug/development and
/// non-Windows behavior is unchanged. Native retained-root completion, not a
/// profile selection or signed Python report, is required to retire this gate.
pub(crate) fn require_native_model_authority_boundary() -> Result<(), String> {
    if strict_windows_refused(crate::strict_production(), Need::Runtime) {
        return Err("strict Windows model authority/control is release-disabled until native held-handle boundaries are complete".into());
    }
    Ok(())
}

pub(crate) fn run_strict_authority_command(
    subcommand: &str,
    profile_id: &str,
) -> Result<serde_json::Value, String> {
    run_strict_authority_command_at(subcommand, profile_id, None)
}

fn run_strict_authority_command_at(
    subcommand: &str,
    profile_id: &str,
    held_root: Option<&Path>,
) -> Result<serde_json::Value, String> {
    require_native_model_authority_boundary()?;
    if !matches!(
        subcommand,
        "select-bootstrap"
            | "verify-active"
            | "install"
            | "restore-previous"
    ) {
        return Err("unsupported strict authority command".into());
    }
    if !stable(profile_id)
        || release_candidate_id() == "development-unreleased"
        || release_sequence() == 0
    {
        return Err("embedded release identity is not production-authoritative".into());
    }
    let resources = bundle_resources_dir()
        .ok_or_else(|| "strict authority requires exact bundled Resources".to_string())?;
    let launcher = if cfg!(target_os = "macos") {
        resources
            .parent()
            .map(|contents| contents.join("MacOS/malbit-sidecar-launcher"))
            .ok_or_else(|| "strict authority cannot resolve bundled launcher".to_string())?
    } else {
        resources.join("helpers/malbit-sidecar-launcher.exe")
    };
    let root = match held_root {
        Some(root) => root.to_path_buf(),
        None => model_root()?,
    };
    let require_shared_acl = managed_policy()?.shared_model_root.is_some();
    let platform = if cfg!(target_os = "windows") {
        "windows-x86_64"
    } else {
        "macos-arm64"
    };
    execute_authority_process(
        &launcher,
        &root,
        &resources,
        platform,
        subcommand,
        profile_id,
        release_candidate_id(),
        source_commit(),
        env!("CARGO_PKG_VERSION"),
        release_sequence(),
        require_shared_acl,
    )
}

fn model_manager_command(launcher: &Path, offline: Option<&std::ffi::OsStr>) -> Command {
    let mut command = Command::new(launcher);
    command.env_clear().env("MALBIT_PRODUCTION", "1");
    if offline == Some(std::ffi::OsStr::new("1")) {
        command.env("MALBIT_OFFLINE", "1");
    }
    command
}

#[allow(clippy::too_many_arguments)]
fn execute_authority_process(
    launcher: &Path,
    root: &Path,
    resources: &Path,
    platform: &str,
    subcommand: &str,
    profile_id: &str,
    candidate_id: &str,
    commit: &str,
    app_version: &str,
    sequence: u64,
    require_shared_acl: bool,
) -> Result<serde_json::Value, String> {
    preflight_authority_resources(resources, platform)?;
    regular_unlinked(launcher, "bundled sidecar launcher")?;
    let expected_sequence = sequence.to_string();
    let offline = std::env::var_os("MALBIT_OFFLINE");
    let mut command = model_manager_command(launcher, offline.as_deref());
    command
        .arg("--malbit-model-manager")
        .arg("--root")
        .arg(root)
        .arg(subcommand)
        .arg("--authority-root")
        .arg(resources)
        .args(["--platform", platform]);
    if platform == "macos-arm64" {
        command.args([
            "--expected-macos-runtime-inputs-sha256",
            env!("MALBIT_BUILD_MACOS_RUNTIME_INPUTS_SHA256"),
        ]);
    }
    if subcommand != "select-bootstrap" {
        command.args(["--profile-id", profile_id]);
    }
    if subcommand == "verify-active" {
        command.args(["--report-schema-version", "2"]);
    }
    command
        .args(["--expected-candidate-id", candidate_id])
        .args(["--expected-source-commit", commit])
        .args(["--expected-app-version", app_version])
        .args(["--expected-release-sequence", &expected_sequence])
        .stdin(Stdio::null());
    if require_shared_acl && matches!(subcommand, "verify-active" | "restore-previous") {
        command.arg("--require-shared-acl");
    }
    #[cfg(target_os = "windows")]
    if let Some(system_root) = std::env::var_os("SystemRoot") {
        command.env("SystemRoot", system_root);
    }
    let output = crate::platform::no_console_window(&mut command)
        .output()
        .map_err(|error| format!("start bundled authority: {error}"))?;
    if !output.status.success() {
        return Err(format!(
            "bundled authority refused: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    serde_json::from_slice(&output.stdout)
        .map_err(|error| format!("bundled authority emitted invalid JSON: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn report() -> serde_json::Value {
        serde_json::json!({"schema_version":2,"status":"verified","authority_provenance":"current-executable-bundle-v2","release_identity":{"candidate_id":release_candidate_id(),"source_git_commit":source_commit(),"app_version":env!("CARGO_PKG_VERSION"),"release_tag":release_tag(),"release_sequence":release_sequence()},"model_release":"models-v2","model_manifest_canonical_sha256":"a".repeat(64),"profile_policy_canonical_sha256":"b".repeat(64),"profile_id":"authority-8b-v1","pointer_release":"models-v2--abc","pointer_generation":"f".repeat(64),"selected_profile_sha256":"c".repeat(64),"artifacts":[{"id":"whisper","kind":"asr-model","runtime_name":"whisper","path":"/verified/whisper.bin","format":"file","sha256":"d".repeat(64),"bytes":1},{"id":"qwen","kind":"translation-model","runtime_name":"qwen:8b","path":"/verified/qwen","format":"file","sha256":"e".repeat(64),"bytes":1}],"runtime_helpers":[],"ollama_executable":{"path":"/verified/ollama","sha256":"9".repeat(64),"bytes":1},"shared_acl":null})
    }
    fn bootstrap_report() -> serde_json::Value {
        serde_json::json!({
            "schema_version": 1,
            "status": "verified-bootstrap-only",
            "authority_provenance": "current-executable-bundle-v2",
            "release_identity": {
                "candidate_id": release_candidate_id(),
                "source_git_commit": source_commit(),
                "app_version": env!("CARGO_PKG_VERSION"),
                "release_tag": release_tag(),
                "release_sequence": release_sequence(),
            },
            "model_release": "models-v2",
            "model_manifest_canonical_sha256": "a".repeat(64),
            "profile_policy_canonical_sha256": "b".repeat(64),
            "profile_id": "authority-8b-v1",
            "selected_profile_sha256": "c".repeat(64),
            "artifact_ids": ["asr-v2", "mt-v2"],
            "asr_artifact_id": "asr-v2",
            "translation_artifact_id": "mt-v2",
            "runtime_artifact_id": null,
            "capability_fingerprint": "d".repeat(64),
        })
    }
    #[test]
    fn signed_tree_report_v2_format_fields_are_exact() {
        let mut zip = report();
        zip["artifacts"][0]["format"] = serde_json::json!("zip");
        zip["artifacts"][0]["extracted_bytes"] = serde_json::json!(17);
        zip["artifacts"][0]["content_manifest_sha256"] = serde_json::json!("8".repeat(64));
        let parsed = VerifiedRuntimeAuthority::from_python_report(zip.clone()).unwrap();
        let asr = parsed.artifact("asr-model").unwrap();
        assert_eq!(asr.sha256, "d".repeat(64));
        assert_eq!(asr.bytes, 1);
        assert_eq!(asr.extracted_bytes, Some(17));
        assert_eq!(asr.content_manifest_sha256, Some("8".repeat(64)));
        for field in ["format", "extracted_bytes", "content_manifest_sha256"] {
            let mut bad = zip.clone();
            bad["artifacts"][0].as_object_mut().unwrap().remove(field);
            assert!(VerifiedRuntimeAuthority::from_python_report(bad).is_err());
        }
        for value in [
            serde_json::json!(null),
            serde_json::json!(0),
            serde_json::json!(-1),
            serde_json::json!(true),
        ] {
            let mut bad = zip.clone();
            bad["artifacts"][0]["extracted_bytes"] = value;
            assert!(VerifiedRuntimeAuthority::from_python_report(bad).is_err());
        }
        for value in [
            serde_json::json!(null),
            serde_json::json!("A".repeat(64)),
            serde_json::json!("f".repeat(63)),
        ] {
            let mut bad = zip.clone();
            bad["artifacts"][0]["content_manifest_sha256"] = value;
            assert!(VerifiedRuntimeAuthority::from_python_report(bad).is_err());
        }
        for field in ["extracted_bytes", "content_manifest_sha256"] {
            for value in [serde_json::json!(null), serde_json::json!(17)] {
                let mut bad = report();
                bad["artifacts"][0][field] = value;
                assert!(VerifiedRuntimeAuthority::from_python_report(bad).is_err());
            }
        }
        let mut legacy = report();
        legacy["schema_version"] = serde_json::json!(1);
        assert!(VerifiedRuntimeAuthority::from_python_report(legacy).is_err());
        let mut unknown = report();
        unknown["artifacts"][0]["format"] = serde_json::json!("tar");
        assert!(VerifiedRuntimeAuthority::from_python_report(unknown).is_err());
    }

    #[test]
    fn exact_v2_paths() {
        for v in [
            PROFILE_POLICY_RELATIVE,
            PROFILE_SIGNATURE_RELATIVE,
            MODEL_MANIFEST_RELATIVE,
            MODEL_SIGNATURE_RELATIVE,
        ] {
            assert!(v.contains("v2"))
        }
    }

    #[cfg(unix)]
    #[test]
    fn authority_layout_rejects_linked_files_and_uses_platform_specific_manifests() {
        use std::os::unix::fs::symlink;

        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("malbit-authority-layout-{}", uuid::Uuid::new_v4()));
        let resources = base.join("Resources");
        let files = [
            "models/model-manifest.v2.json",
            "models/model-manifest.v2.sig",
            "models/public-key.txt",
            "profiles/model-profiles.v2.json",
            "profiles/model-profiles.v2.sig",
            "profiles/public-key.txt",
            "release-artifact-authority.v1.json",
            "release-artifact-contract.v2.json",
        ];
        for relative in files {
            let path = resources.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"inert layout fixture").unwrap();
        }
        assert!(preflight_authority_resources(&resources, "macos-arm64").is_ok());
        let alias = base.join("resource-root-alias");
        symlink(&resources, &alias).unwrap();
        assert!(preflight_authority_resources(&alias, "macos-arm64").is_ok());
        assert!(preflight_authority_resources(&resources, "windows-x86_64").is_err());
        assert!(preflight_authority_resources(&resources, "unknown").is_err());
        for (from, to) in [
            (
                "models/model-manifest.v2.json",
                "models/model-manifest.windows-x86_64.v2.json",
            ),
            (
                "models/model-manifest.v2.sig",
                "models/model-manifest.windows-x86_64.v2.sig",
            ),
        ] {
            std::fs::rename(resources.join(from), resources.join(to)).unwrap();
        }
        assert!(preflight_authority_resources(&resources, "windows-x86_64").is_ok());
        assert!(preflight_authority_resources(&resources, "macos-arm64").is_err());
        let key = resources.join("profiles/public-key.txt");
        let retained = base.join("retained-key");
        std::fs::rename(&key, &retained).unwrap();
        symlink(&retained, &key).unwrap();
        assert!(preflight_authority_resources(&resources, "windows-x86_64").is_err());
        std::fs::remove_file(&key).unwrap();
        std::fs::hard_link(&retained, &key).unwrap();
        assert!(preflight_authority_resources(&resources, "windows-x86_64").is_err());
        std::fs::remove_dir_all(base).unwrap();
    }
    #[test]
    fn exact_report_is_closed() {
        assert!(VerifiedRuntimeAuthority::from_python_report(report()).is_ok());
        let mut x = report();
        x["installed_manifest_hint"] = serde_json::json!(true);
        assert!(VerifiedRuntimeAuthority::from_python_report(x).is_err());
        let mut x = report();
        x.as_object_mut().unwrap().remove("selected_profile_sha256");
        assert!(VerifiedRuntimeAuthority::from_python_report(x).is_err());
        let mut x = report();
        x.as_object_mut().unwrap().remove("pointer_generation");
        assert!(VerifiedRuntimeAuthority::from_python_report(x).is_err());
        let mut x = report();
        x["release_identity"]["candidate_id"] = serde_json::json!("other-candidate");
        assert!(VerifiedRuntimeAuthority::from_python_report(x).is_err());
        let mut x = report();
        x["pointer_generation"] = serde_json::json!("A".repeat(64));
        assert!(VerifiedRuntimeAuthority::from_python_report(x).is_err());
        for malformed in [
            "f".repeat(63),
            "f".repeat(65),
            format!("{}g", "f".repeat(63)),
        ] {
            let mut x = report();
            x["pointer_generation"] = serde_json::json!(malformed);
            assert!(VerifiedRuntimeAuthority::from_python_report(x).is_err());
        }
    }

    #[test]
    fn bootstrap_report_is_exact_and_cannot_be_promoted_by_shape_confusion() {
        assert!(VerifiedBootstrapAuthority::from_python_report(bootstrap_report()).is_ok());
        assert!(VerifiedRuntimeAuthority::from_python_report(bootstrap_report()).is_err());
        let mut report = bootstrap_report();
        report["status"] = serde_json::json!("verified");
        assert!(VerifiedBootstrapAuthority::from_python_report(report).is_err());
        let mut report = bootstrap_report();
        report["asr_artifact_id"] = serde_json::json!("not-selected");
        assert!(VerifiedBootstrapAuthority::from_python_report(report).is_err());
    }

    #[cfg(unix)]
    #[test]
    fn authority_bridge_propagates_only_canonical_offline_policy() {
        use std::ffi::OsStr;
        for value in [
            None,
            Some("1"),
            Some("0"),
            Some(""),
            Some("true"),
            Some(" 1"),
            Some("1 "),
        ] {
            let output = model_manager_command(Path::new("/usr/bin/env"), value.map(OsStr::new))
                .output()
                .unwrap();
            assert!(output.status.success());
            let actual = String::from_utf8(output.stdout).unwrap();
            let expected = if value == Some("1") {
                "MALBIT_PRODUCTION=1\nMALBIT_OFFLINE=1\n"
            } else {
                "MALBIT_PRODUCTION=1\n"
            };
            let mut actual: Vec<_> = actual.lines().collect();
            let mut expected: Vec<_> = expected.lines().collect();
            actual.sort_unstable();
            expected.sort_unstable();
            assert_eq!(actual, expected);
        }
    }

    #[cfg(unix)]
    #[test]
    fn authority_bridge_executes_with_closed_environment_and_exact_arguments() {
        use std::os::unix::fs::PermissionsExt as _;

        let base = std::env::temp_dir()
            .canonicalize()
            .unwrap()
            .join(format!("malbit-authority-bridge-{}", uuid::Uuid::new_v4()));
        let resources = base.join("Resources");
        let root = base.join("models");
        std::fs::create_dir_all(&resources).unwrap();
        std::fs::create_dir_all(&root).unwrap();
        let manager = resources.join("model_manager.py");
        std::fs::write(&manager, b"# argument sentinel\n").unwrap();
        let args_file = base.join("args.txt");
        let python = base.join("python3");
        let output = serde_json::to_string(&report()).unwrap();
        let script = format!(
            "#!/bin/sh\n[ \"$MALBIT_PRODUCTION\" = 1 ] || exit 91\n[ -z \"$HOME\" ] || exit 92\nprintf '%s\\n' \"$@\" > '{}'\nprintf '%s' '{}'\n",
            args_file.display(), output
        );
        std::fs::write(&python, script).unwrap();
        std::fs::set_permissions(&python, std::fs::Permissions::from_mode(0o700)).unwrap();

        let authority_files = [
            "models/model-manifest.v2.json",
            "models/model-manifest.v2.sig",
            "models/public-key.txt",
            "profiles/model-profiles.v2.json",
            "profiles/model-profiles.v2.sig",
            "profiles/public-key.txt",
            "release-artifact-authority.v1.json",
            "release-artifact-contract.v2.json",
        ];
        for relative in authority_files {
            let path = resources.join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, b"inert authority fixture").unwrap();
        }
        for relative in authority_files {
            let path = resources.join(relative);
            std::fs::remove_file(&path).unwrap();
            let result = execute_authority_process(
                &python,
                &root,
                &resources,
                "macos-arm64",
                "verify-active",
                "authority-8b-v1",
                release_candidate_id(),
                source_commit(),
                env!("CARGO_PKG_VERSION"),
                release_sequence(),
                false,
            );
            assert!(
                result.is_err(),
                "missing authority file {relative} was accepted"
            );
            assert!(
                !args_file.exists(),
                "launcher executed before authority preflight"
            );
            std::fs::write(path, b"inert authority fixture").unwrap();
        }

        let value = execute_authority_process(
            &python,
            &root,
            &resources,
            "macos-arm64",
            "verify-active",
            "authority-8b-v1",
            release_candidate_id(),
            source_commit(),
            env!("CARGO_PKG_VERSION"),
            release_sequence(),
            false,
        )
        .unwrap();
        assert!(VerifiedRuntimeAuthority::from_python_report(value).is_ok());
        let args = std::fs::read_to_string(args_file).unwrap();
        assert!(args.contains("verify-active\n--authority-root\n"));
        assert!(args.contains("--report-schema-version\n2\n"));
        assert!(args.starts_with("--malbit-model-manager\n--root\n"));
        assert!(args.contains("--expected-candidate-id\n"));
        assert!(args.contains("--expected-source-commit\n"));
        assert!(args.contains("--expected-release-sequence\n"));
        assert!(!args.contains("runtime-authority-v2"));
        std::fs::remove_dir_all(base).unwrap();
    }
}
