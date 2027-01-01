//! Signed model-release layout (the `active`/`previous` release pointers
//! written by `sidecar/model_manager.py`) plus the glue that shells out to
//! that script to install/pause/resume/cancel/restore a model release.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::hardware_profile::device_profile_status;
#[cfg(any(debug_assertions, feature = "development-runtime"))]
use crate::paths::sidecar_dir;
use crate::paths::{application_support_dir, bundle_resources_dir};
use crate::policy::{
    managed_policy, runtime_profile, runtime_profile_artifact, selected_profile_id, RuntimeProfile,
};
use crate::runtime_authority::{
    load_verified_bootstrap_authority, require_native_model_authority_boundary, resource_path,
    run_strict_authority_command, MODEL_MANIFEST_RELATIVE, MODEL_PUBLIC_KEY_RELATIVE,
    MODEL_SIGNATURE_RELATIVE,
};

pub(crate) struct ModelInstallState {
    pub(crate) installing: Arc<AtomicBool>,
}

pub(crate) fn model_release_dir(root: &Path, name: &str) -> Option<PathBuf> {
    let pointer = root.join(format!("{name}.json"));
    if let Ok(raw) = std::fs::read_to_string(pointer) {
        let payload: serde_json::Value = serde_json::from_str(&raw).ok()?;
        if payload
            .get("schema_version")
            .and_then(|value| value.as_u64())
            != Some(1)
        {
            return None;
        }
        let release = payload.get("release")?.as_str()?;
        if release.is_empty()
            || release == "."
            || release == ".."
            || release.contains('/')
            || release.contains('\\')
        {
            return None;
        }
        let target = root.join("versions").join(release);
        return target.is_dir().then_some(target);
    }
    // Permanent reader compatibility for model-manager v1 on macOS.
    let legacy = std::fs::read_link(root.join(name)).ok()?;
    let target = if legacy.is_absolute() {
        legacy
    } else {
        root.join(legacy)
    };
    target.is_dir().then_some(target)
}

fn active_model_root() -> Option<PathBuf> {
    model_release_dir(&model_root().ok()?, "active")
}

pub(crate) fn active_model_artifact(id: &str) -> Option<serde_json::Value> {
    let path = active_model_root()?.join("installed-manifest.json");
    let manifest: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
    manifest
        .get("artifacts")?
        .as_array()?
        .iter()
        .find(|artifact| artifact.get("id").and_then(|value| value.as_str()) == Some(id))
        .cloned()
}

pub(crate) fn active_artifact_path(id: &str) -> Option<PathBuf> {
    let artifact = active_model_artifact(id)?;
    let destination = PathBuf::from(artifact.get("destination")?.as_str()?);
    if destination.is_absolute()
        || destination.components().any(|component| {
            matches!(
                component,
                std::path::Component::ParentDir | std::path::Component::RootDir
            )
        })
    {
        return None;
    }
    let path = active_model_root()?.join(destination);
    path.exists().then_some(path)
}

// ---------------------------------------------------------------------------
// Bundled runtime, signed model installation, and local diagnostics
// ---------------------------------------------------------------------------

pub(crate) fn model_root() -> Result<PathBuf, String> {
    if let Some(path) = managed_policy()?.shared_model_root {
        return Ok(path);
    }
    application_support_dir()
        .map(|path| path.join("models"))
        .ok_or_else(|| "cannot resolve Application Support".to_string())
}

pub(crate) fn model_manager_paths() -> Result<(PathBuf, PathBuf, PathBuf, PathBuf), String> {
    let resources = bundle_resources_dir();
    let bundled_python = resources.as_ref().map(|root| {
        if cfg!(target_os = "windows") {
            root.join("runtime/python/python.exe")
        } else {
            root.join("runtime/python/bin/python3")
        }
    });
    let bundled_manager = resources
        .as_ref()
        .map(|root| root.join("sidecar/model_manager.py"));
    let python = bundled_python
        .filter(|path| path.is_file())
        .unwrap_or_else(|| {
            #[cfg(any(debug_assertions, feature = "development-runtime"))]
            {
                sidecar_dir().join(".venv312/bin/python")
            }
            #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
            {
                PathBuf::from("__MALBIT_BUNDLED_PYTHON_MISSING__")
            }
        });
    let manager = bundled_manager
        .filter(|path| path.is_file())
        .unwrap_or_else(|| {
            #[cfg(any(debug_assertions, feature = "development-runtime"))]
            {
                sidecar_dir().join("model_manager.py")
            }
            #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
            {
                PathBuf::from("__MALBIT_BUNDLED_MODEL_MANAGER_MISSING__")
            }
        });
    let model_resources = resources
        .map(|root| root.join("models"))
        .unwrap_or_else(|| PathBuf::from("packaging"));
    if !python.is_file() || !manager.is_file() {
        return Err("the verified bundled Python runtime/model manager is unavailable".into());
    }
    Ok((python, manager, model_resources, model_root()?))
}

pub(crate) fn run_model_manager(arguments: &[&str]) -> Result<serde_json::Value, String> {
    require_native_model_authority_boundary()?;
    let (python, manager, _, root) = model_manager_paths()?;
    std::fs::create_dir_all(&root)
        .map_err(|error| format!("create {}: {error}", root.display()))?;
    let mut command = if runtime_profile() == RuntimeProfile::Strict {
        strict_control_command(arguments)?;
        let resources = bundle_resources_dir()
            .ok_or_else(|| "strict model control requires bundled Resources".to_string())?;
        let launcher = if cfg!(target_os = "macos") {
            resources
                .parent()
                .map(|contents| contents.join("MacOS/malbit-sidecar-launcher"))
                .ok_or_else(|| "strict model control cannot resolve launcher".to_string())?
        } else {
            resources.join("helpers/malbit-sidecar-launcher.exe")
        };
        let mut command = Command::new(launcher);
        command.env_clear().env("MALBIT_PRODUCTION", "1");
        #[cfg(target_os = "windows")]
        if let Some(system_root) = std::env::var_os("SystemRoot") {
            command.env("SystemRoot", system_root);
        }
        command.arg("--malbit-model-manager");
        command
    } else {
        let mut command = Command::new(python);
        command.arg("-B").arg("-I").arg(manager);
        command
    };
    command
        .arg("--root")
        .arg(root)
        .env(
            crate::startup_context::ENVIRONMENT_NAME,
            crate::startup_context::environment(
                crate::startup_context::StartupPaths::default(),
                None,
                None,
                None,
            ),
        )
        .args(arguments)
        .stdin(Stdio::null());
    let output = crate::platform::no_console_window(&mut command)
        .output()
        .map_err(|error| format!("start model manager: {error}"))?;
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    if !output.status.success() {
        return Err(if stderr.trim().is_empty() {
            stdout.trim().to_string()
        } else {
            stderr.trim().to_string()
        });
    }
    serde_json::from_str(stdout.trim())
        .map_err(|error| format!("model manager returned invalid JSON: {error}"))
}

fn strict_control_command(arguments: &[&str]) -> Result<(), String> {
    if arguments.len() == 1 && matches!(arguments[0], "pause" | "resume" | "cancel") {
        Ok(())
    } else {
        Err("strict model-manager control accepts only pause/resume/cancel".into())
    }
}

pub(crate) fn run_signed_model_install(
    installing: &AtomicBool,
    shutdown: Arc<AtomicBool>,
) -> Result<serde_json::Value, String> {
    crate::network_guard::require_offline_runtime()?;
    require_native_model_authority_boundary()?;
    if managed_policy()?.disable_model_downloads {
        return Err("model downloads are disabled by your organization's Malbit policy".into());
    }
    installing
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .map_err(|_| "a model installation is already active".to_string())?;
    let action = || {
        let profile = device_profile_status();
        if runtime_profile() == RuntimeProfile::Strict {
            // Resolve the hardware profile before installing signed models.
            // A fresh bundle signature/identity check can supply an install
            // target when local hardware selection is unavailable.
            let profile_id = selected_profile_id(&profile)
                .map(Ok)
                .unwrap_or_else(|| load_verified_bootstrap_authority().map(|r| r.profile_id))?;
            return run_strict_authority_command("install", &profile_id);
        }
        let asr_artifact = runtime_profile_artifact(&profile, "asr")
            .ok_or_else(|| "no compatible local model profile was detected".to_string())?;
        let translation_artifact = runtime_profile_artifact(&profile, "translation")
            .ok_or_else(|| "no compatible local model profile was detected".to_string())?;
        let (_, _, resources, _) = model_manager_paths()?;
        let manifest = resource_path(
            &resources,
            MODEL_MANIFEST_RELATIVE.trim_start_matches("models/"),
        );
        let signature = resource_path(
            &resources,
            MODEL_SIGNATURE_RELATIVE.trim_start_matches("models/"),
        );
        let public_key = resource_path(
            &resources,
            MODEL_PUBLIC_KEY_RELATIVE.trim_start_matches("models/"),
        );
        if !manifest.is_file() || !signature.is_file() || !public_key.is_file() {
            return Err("the signed model release manifest is missing from the app bundle".into());
        }
        let manifest_arg = manifest.to_string_lossy().to_string();
        let signature_arg = signature.to_string_lossy().to_string();
        let key_arg = public_key.to_string_lossy().to_string();
        run_model_manager(&[
            "install",
            "--manifest",
            &manifest_arg,
            "--signature",
            &signature_arg,
            "--public-key",
            &key_arg,
            "--artifact-id",
            &asr_artifact,
            "--artifact-id",
            &translation_artifact,
        ])
    };
    let result = if shutdown.load(Ordering::SeqCst) {
        Err("model installation cancelled during shutdown".into())
    } else {
        action()
    };
    installing.store(false, Ordering::SeqCst);
    result
}

#[cfg(test)]
mod tests {
    use super::strict_control_command;

    #[test]
    fn strict_model_controls_are_a_closed_single_command_surface() {
        for command in ["pause", "resume", "cancel"] {
            assert!(strict_control_command(&[command]).is_ok());
        }
        for arguments in [
            vec!["status"],
            vec!["install"],
            vec!["pause", "install"],
            vec![],
        ] {
            assert!(strict_control_command(&arguments).is_err());
        }
    }
}
