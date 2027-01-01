//! Bundle-owned sidecar launch and development model-cache selection.

use std::path::{Path, PathBuf};

pub(crate) fn launcher_contract_satisfiable(
    strict_profile: bool,
    bundled_python: Option<&Path>,
    bundled_sidecar_main: Option<&Path>,
) -> bool {
    // Development has no strict broker, even when Python and the sidecar are bundled.
    strict_profile && bundled_python.is_some() && bundled_sidecar_main.is_some()
}

/// Optional development cache; strict models keep their signed authority path.
fn bundled_development_ollama_models(
    strict_profile: bool,
    resources: Option<&Path>,
    executable: &Path,
    sidecar: &Path,
) -> Option<PathBuf> {
    if strict_profile {
        return None;
    }
    let resources = std::fs::canonicalize(resources?).ok()?;
    let bundled_executable =
        resources.join(format!("ollama/ollama{}", std::env::consts::EXE_SUFFIX));
    if std::fs::canonicalize(executable).ok()? != bundled_executable
        || !bundled_executable.is_file()
        || std::fs::canonicalize(sidecar).ok()? != resources.join("sidecar")
        || std::fs::canonicalize(sidecar.join("main.py")).ok()? != resources.join("sidecar/main.py")
        || !sidecar.join("main.py").is_file()
    {
        return None;
    }
    let models = resources.join("models/ollama");
    if std::fs::canonicalize(&models).ok()? != models {
        return None;
    }
    for directory in [models.join("blobs"), models.join("manifests")] {
        if std::fs::canonicalize(&directory).ok()? != directory || !contains_cache_file(&directory)
        {
            return None;
        }
    }
    Some(models)
}

/// Ollama writes metadata on startup, so a signed bundle must only be a copy source.
pub(crate) fn development_ollama_models(
    strict_profile: bool,
    resources: Option<&Path>,
    executable: &Path,
    sidecar: &Path,
    development_support: Option<&Path>,
) -> Result<Option<PathBuf>, String> {
    let Some(models) =
        bundled_development_ollama_models(strict_profile, resources, executable, sidecar)
    else {
        return Ok(None);
    };
    stage_development_ollama_models(&models, development_support)
        .map(Some)
        .map_err(|error| format!("bundled development Ollama model staging failed: {error}"))
}

fn stage_development_ollama_models(
    models: &Path,
    support: Option<&Path>,
) -> std::io::Result<PathBuf> {
    use std::hash::{Hash, Hasher};
    use std::io::Error;
    let support = support
        .ok_or_else(|| Error::other("development application-support directory unavailable"))?;
    let resources = models.parent().and_then(Path::parent).unwrap_or(models);
    let bundle = resources
        .ancestors()
        .find(|path| path.extension().is_some_and(|extension| extension == "app"))
        .unwrap_or(resources);
    let ancestor = support
        .ancestors()
        .find(|path| path.exists())
        .ok_or_else(|| Error::other("development model cache has no existing parent"))?;
    if std::fs::canonicalize(ancestor)?.starts_with(bundle) {
        return Err(Error::other(
            "development model cache must be outside the app bundle",
        ));
    }
    std::fs::create_dir_all(support)?;
    let support = std::fs::canonicalize(support)?;
    if support.starts_with(bundle) {
        return Err(Error::other(
            "development model cache must be outside the app bundle",
        ));
    }
    let mut generation = std::collections::hash_map::DefaultHasher::new();
    models.hash(&mut generation);
    // Blob names are content digests; metadata binds replacements at the same install path.
    fn fingerprint(path: &Path, hash: &mut impl Hasher) -> std::io::Result<()> {
        let metadata = std::fs::symlink_metadata(path)?;
        if metadata.file_type().is_symlink() || (!metadata.is_file() && !metadata.is_dir()) {
            return Err(Error::other(
                "bundled model cache contains a link or special file",
            ));
        }
        path.hash(hash);
        metadata.len().hash(hash);
        metadata.modified()?.hash(hash);
        if metadata.is_dir() {
            let mut entries = std::fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
            entries.sort_by_key(|entry| entry.file_name());
            for entry in entries {
                fingerprint(&entry.path(), hash)?;
            }
        }
        Ok(())
    }
    fingerprint(models, &mut generation)?;
    let root = support.join("bundled-ollama-models");
    std::fs::create_dir_all(&root)?;
    if std::fs::canonicalize(&root)? != root {
        return Err(Error::other(
            "development model cache must be a direct application-support directory",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700))?;
    }
    let destination = root.join(format!("{:016x}", generation.finish()));
    let complete = |path: &Path| {
        std::fs::canonicalize(path).is_ok_and(|canonical| canonical == path)
            && ["blobs", "manifests"].into_iter().all(|name| {
                let child = path.join(name);
                child.is_dir()
                    && std::fs::canonicalize(&child).is_ok_and(|canonical| canonical == child)
            })
    };
    if complete(&destination) {
        prune_other_generations(&root, &destination);
        return Ok(destination);
    }
    let staging = root.join(format!(".staging-{}", staging_identifier()));
    std::fs::create_dir(&staging)?;
    let result = (|| {
        let copied = staging.join("models");
        #[cfg(target_os = "macos")]
        let cloned = std::process::Command::new("/bin/cp")
            .arg("-cR")
            .arg(models)
            .arg(&copied)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|status| status.success());
        #[cfg(not(target_os = "macos"))]
        let cloned = false;
        if !cloned {
            if copied.exists() {
                make_model_tree_writable(&copied)?;
                std::fs::remove_dir_all(&copied)?;
            }
            copy_model_tree(models, &copied)?;
        }
        make_model_tree_writable(&copied)?;
        match std::fs::rename(&copied, &destination) {
            Ok(()) => Ok(destination.clone()),
            Err(_) if complete(&destination) => Ok(destination.clone()),
            Err(error) => Err(error),
        }
    })();
    let _ = std::fs::remove_dir_all(staging);
    if let Ok(selected) = &result {
        prune_other_generations(&root, selected);
    }
    result
}

/// The cache holds one generation: drop every other generation and stale staging
/// directory. Best-effort; a failure is logged and never fails the launch.
fn prune_other_generations(root: &Path, keep: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    // Another thread of this process may be mid-copy; its staging name starts with our pid.
    let own_staging = format!(".staging-{}-", std::process::id());
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let generation = name.len() == 16 && name.bytes().all(|b| b.is_ascii_hexdigit());
        let staging = name.starts_with(".staging-") && !name.starts_with(&own_staging);
        let is_dir = entry.file_type().is_ok_and(|kind| kind.is_dir());
        if path == keep || !is_dir || !(generation || staging) {
            continue;
        }
        let _ = make_model_tree_writable(&path);
        if let Err(error) = std::fs::remove_dir_all(&path) {
            eprintln!("[tauri] could not remove old model cache {name}: {error}");
        }
    }
}

fn staging_identifier() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    format!(
        "{}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

fn copy_model_tree(source: &Path, destination: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(source)?;
    if metadata.is_dir() {
        std::fs::create_dir(destination)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            copy_model_tree(&entry.path(), &destination.join(entry.file_name()))?;
        }
    } else if metadata.is_file() {
        std::fs::copy(source, destination)?;
    } else {
        return Err(std::io::Error::other(
            "bundled model cache contains a link or special file",
        ));
    }
    Ok(())
}

fn make_model_tree_writable(path: &Path) -> std::io::Result<()> {
    let metadata = std::fs::symlink_metadata(path)?;
    let mut permissions = metadata.permissions();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        permissions.set_mode(if metadata.is_dir() { 0o700 } else { 0o600 });
    }
    #[cfg(not(unix))]
    permissions.set_readonly(false);
    std::fs::set_permissions(path, permissions)?;
    if metadata.is_dir() {
        for entry in std::fs::read_dir(path)? {
            make_model_tree_writable(&entry?.path())?;
        }
    }
    Ok(())
}

/// Select only the standard offline MLX cache; this does not admit a signed model.
pub(crate) fn configure_development_hf_cache(
    command: &mut std::process::Command,
    strict_profile: bool,
    resources: Option<&Path>,
    sidecar: &Path,
) -> Option<()> {
    if strict_profile {
        return None;
    }
    let resources = std::fs::canonicalize(resources?).ok()?;
    if std::fs::canonicalize(sidecar).ok()? != resources.join("sidecar")
        || std::fs::canonicalize(sidecar.join("main.py")).ok()? != resources.join("sidecar/main.py")
        || !sidecar.join("main.py").is_file()
    {
        return None;
    }
    let hf = resources.join("hf");
    if std::fs::canonicalize(&hf).ok()? != hf {
        return None;
    }
    let repo = hf.join("hub/models--mlx-community--whisper-large-v3-turbo");
    let reference = repo.join("refs/main");
    if !std::fs::canonicalize(&reference).ok()?.starts_with(&hf)
        || std::fs::metadata(&reference).ok()?.len() > 256
    {
        return None;
    }
    let revision = std::fs::read_to_string(reference).ok()?;
    let revision = revision.trim();
    if revision.is_empty()
        || Path::new(revision).components().count() != 1
        || !matches!(
            Path::new(revision).components().next(),
            Some(std::path::Component::Normal(_))
        )
    {
        return None;
    }
    let snapshot = repo.join("snapshots").join(revision);
    if std::fs::canonicalize(&snapshot).ok()? != snapshot {
        return None;
    }
    let cached = |name: &str| {
        let path = snapshot.join(name);
        path.is_file() && std::fs::canonicalize(path).is_ok_and(|path| path.starts_with(&hf))
    };
    if !cached("config.json") || !(cached("weights.safetensors") || cached("weights.npz")) {
        return None;
    }
    command
        .env("HF_HOME", &hf)
        .env("HF_HUB_CACHE", hf.join("hub"))
        .env("HF_HUB_OFFLINE", "1");
    Some(())
}

// Cache shape only; model readiness remains the existing runtime health check.
fn contains_cache_file(directory: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return false;
    };
    entries.flatten().any(|entry| match entry.file_type() {
        Ok(kind) if kind.is_file() => true,
        Ok(kind) if kind.is_dir() => contains_cache_file(&entry.path()),
        _ => false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_complete_development_bundle_uses_its_interpreter_directly() {
        assert!(!launcher_contract_satisfiable(
            false,
            Some(Path::new("/Resources/runtime/python/bin/python3")),
            Some(Path::new("/Resources/sidecar/main.py")),
        ));
    }

    #[test]
    fn strict_requires_both_bundled_assets() {
        let python = Some(Path::new("/Resources/runtime/python/bin/python3"));
        let main = Some(Path::new("/Resources/sidecar/main.py"));
        assert!(launcher_contract_satisfiable(true, python, main));
        assert!(!launcher_contract_satisfiable(true, python, None));
        assert!(!launcher_contract_satisfiable(true, None, main));
        assert!(!launcher_contract_satisfiable(true, None, None));
        assert!(!launcher_contract_satisfiable(false, None, None));
    }

    struct Bundle(PathBuf);

    impl Bundle {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let root = std::env::temp_dir().join(format!(
                "malbit-model-path-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            for directory in [
                "ollama",
                "sidecar",
                "models/ollama/blobs",
                "models/ollama/manifests/registry.ollama.ai/library/qwen3",
            ] {
                std::fs::create_dir_all(root.join(directory)).unwrap();
            }
            for file in [
                "sidecar/main.py",
                "models/ollama/blobs/sha256-test",
                "models/ollama/manifests/registry.ollama.ai/library/qwen3/8b",
            ] {
                std::fs::write(root.join(file), b"synthetic fixture").unwrap();
            }
            std::fs::write(
                root.join(format!("ollama/ollama{}", std::env::consts::EXE_SUFFIX)),
                b"synthetic executable",
            )
            .unwrap();
            Self(root)
        }

        fn executable(&self) -> PathBuf {
            self.0
                .join(format!("ollama/ollama{}", std::env::consts::EXE_SUFFIX))
        }

        fn select(&self, strict: bool) -> Option<PathBuf> {
            development_ollama_models(
                strict,
                Some(&self.0),
                &self.executable(),
                &self.0.join("sidecar"),
                Some(&self.0.with_extension("support")),
            )
            .unwrap()
        }
    }

    impl Drop for Bundle {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
            let _ = std::fs::remove_dir_all(self.0.with_extension("support"));
        }
    }

    #[test]
    fn bundled_development_ollama_uses_the_same_generation_cache() {
        let bundle = Bundle::new();
        let selected = bundle.select(false).unwrap();
        assert_ne!(
            selected,
            std::fs::canonicalize(bundle.0.join("models/ollama")).unwrap()
        );
        std::fs::create_dir_all(selected.join("metadata")).unwrap();
        std::fs::write(selected.join("metadata/digest.json"), b"{}").unwrap();
        std::fs::write(selected.join("blobs/sha256-test"), b"mutable cache").unwrap();
        assert!(!bundle.0.join("models/ollama/metadata").exists());
        assert_eq!(
            std::fs::read(bundle.0.join("models/ollama/blobs/sha256-test")).unwrap(),
            b"synthetic fixture"
        );
        assert_eq!(bundle.select(false), Some(selected));
    }

    #[test]
    fn development_model_staging_is_concurrent_and_generation_bound() {
        let bundle = Bundle::new();
        let selected = std::thread::scope(|scope| {
            let first = scope.spawn(|| bundle.select(false).unwrap());
            let second = scope.spawn(|| bundle.select(false).unwrap());
            let selected = first.join().unwrap();
            assert_eq!(selected, second.join().unwrap());
            selected
        });
        std::fs::write(
            bundle.0.join("models/ollama/blobs/sha256-new"),
            b"new generation",
        )
        .unwrap();
        let next = bundle.select(false).unwrap();
        assert_ne!(selected, next);
        assert_eq!(
            std::fs::read(next.join("blobs/sha256-new")).unwrap(),
            b"new generation"
        );
    }

    #[test]
    fn staging_replaces_other_generations_and_stale_staging() {
        let bundle = Bundle::new();
        let selected = bundle.select(false).unwrap();
        let root = selected.parent().unwrap().to_path_buf();
        for stale in ["00000000000000aa", "00000000000000bb", ".staging-1-2-3"] {
            std::fs::create_dir_all(root.join(stale).join("models/blobs")).unwrap();
            std::fs::write(root.join(stale).join("models/blobs/old"), b"old").unwrap();
        }
        std::fs::write(root.join("unrelated.txt"), b"keep").unwrap();
        // A complete current generation prunes the leftovers too.
        assert_eq!(bundle.select(false), Some(selected.clone()));
        let mut left = std::fs::read_dir(&root)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().into_string().unwrap())
            .collect::<Vec<_>>();
        left.sort();
        let mut expected = vec![
            selected.file_name().unwrap().to_str().unwrap().to_string(),
            "unrelated.txt".to_string(),
        ];
        expected.sort();
        assert_eq!(left, expected);
        // A newly staged generation replaces the previous one.
        std::fs::create_dir_all(root.join("00000000000000cc")).unwrap();
        std::fs::write(bundle.0.join("models/ollama/blobs/sha256-new"), b"n").unwrap();
        let next = bundle.select(false).unwrap();
        assert_ne!(next, selected);
        assert!(!selected.exists());
        assert!(!root.join("00000000000000cc").exists());
        assert!(next.join("blobs/sha256-new").is_file());
    }

    #[test]
    fn identified_bundle_staging_failure_is_an_error() {
        let bundle = Bundle::new();
        let forbidden = bundle.0.join("nonexistent/cache");
        for support in [
            None,
            Some(bundle.executable()),
            Some(bundle.0.clone()),
            Some(forbidden.clone()),
        ] {
            let error = development_ollama_models(
                false,
                Some(&bundle.0),
                &bundle.executable(),
                &bundle.0.join("sidecar"),
                support.as_deref(),
            )
            .unwrap_err();
            assert!(error.contains("bundled development Ollama model staging failed"));
        }
        assert!(!bundle.0.join("models/ollama/metadata").exists());
        assert!(!forbidden.parent().unwrap().exists());
    }

    #[test]
    fn strict_and_external_runtime_paths_preserve_existing_model_selection() {
        let bundle = Bundle::new();
        let other = Bundle::new();
        assert_eq!(bundle.select(true), None);
        assert_eq!(
            bundled_development_ollama_models(
                false,
                None,
                &bundle.executable(),
                &bundle.0.join("sidecar")
            ),
            None
        );
        assert_eq!(
            bundled_development_ollama_models(
                false,
                Some(&bundle.0),
                &other.executable(),
                &bundle.0.join("sidecar")
            ),
            None
        );
        assert_eq!(
            bundled_development_ollama_models(
                false,
                Some(&bundle.0),
                &bundle.executable(),
                &other.0.join("sidecar")
            ),
            None
        );
        std::fs::remove_file(bundle.0.join("sidecar/main.py")).unwrap();
        assert_eq!(bundle.select(false), None);
    }

    #[test]
    fn absent_and_empty_caches_preserve_existing_model_selection() {
        let bundle = Bundle::new();
        std::fs::remove_dir_all(bundle.0.join("models")).unwrap();
        assert_eq!(bundle.select(false), None);
        for directory in ["models/ollama/blobs", "models/ollama/manifests"] {
            std::fs::create_dir_all(bundle.0.join(directory)).unwrap();
        }
        assert_eq!(bundle.select(false), None);
        std::fs::write(
            bundle.0.join("models/ollama/blobs/sha256-test"),
            b"synthetic blob",
        )
        .unwrap();
        assert_eq!(bundle.select(false), None);
    }

    #[cfg(unix)]
    #[test]
    fn redirected_bundle_members_do_not_select_a_cache() {
        use std::os::unix::fs::symlink;
        let bundle = Bundle::new();
        let other = Bundle::new();
        std::fs::remove_file(bundle.executable()).unwrap();
        symlink(other.executable(), bundle.executable()).unwrap();
        assert_eq!(bundle.select(false), None);
        std::fs::remove_file(bundle.executable()).unwrap();
        std::fs::write(bundle.executable(), b"synthetic executable").unwrap();
        std::fs::remove_dir_all(bundle.0.join("models/ollama")).unwrap();
        symlink(
            other.0.join("models/ollama"),
            bundle.0.join("models/ollama"),
        )
        .unwrap();
        assert_eq!(bundle.select(false), None);
    }

    impl Bundle {
        fn hf_snapshot(&self) -> PathBuf {
            let repo = self
                .0
                .join("hf/hub/models--mlx-community--whisper-large-v3-turbo");
            let snapshot = repo.join("snapshots/aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa");
            std::fs::create_dir_all(&snapshot).unwrap();
            std::fs::create_dir_all(repo.join("refs")).unwrap();
            std::fs::write(
                repo.join("refs/main"),
                b"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            )
            .unwrap();
            std::fs::write(snapshot.join("config.json"), b"{}").unwrap();
            std::fs::write(snapshot.join("weights.safetensors"), b"synthetic weights").unwrap();
            snapshot
        }
    }

    #[test]
    fn complete_bundled_development_asr_gets_offline_hf_environment() {
        let bundle = Bundle::new();
        bundle.hf_snapshot();
        let mut command = std::process::Command::new("unused-test-command");
        assert!(configure_development_hf_cache(
            &mut command,
            false,
            Some(&bundle.0),
            &bundle.0.join("sidecar")
        )
        .is_some());
        let env: std::collections::HashMap<_, _> = command.get_envs().collect();
        let hf = std::fs::canonicalize(bundle.0.join("hf")).unwrap();
        assert_eq!(
            env.get(std::ffi::OsStr::new("HF_HOME")),
            Some(&Some(hf.as_os_str()))
        );
        assert_eq!(
            env.get(std::ffi::OsStr::new("HF_HUB_CACHE")),
            Some(&Some(hf.join("hub").as_os_str()))
        );
        assert_eq!(
            env.get(std::ffi::OsStr::new("HF_HUB_OFFLINE")),
            Some(&Some(std::ffi::OsStr::new("1")))
        );
    }

    #[test]
    fn other_asr_configurations_keep_their_hf_environment() {
        let bundle = Bundle::new();
        let other = Bundle::new();
        let snapshot = bundle.hf_snapshot();
        for (strict, resources, sidecar) in [
            (true, Some(bundle.0.as_path()), bundle.0.join("sidecar")),
            (false, None, bundle.0.join("sidecar")),
            (false, Some(bundle.0.as_path()), other.0.join("sidecar")),
        ] {
            let mut command = std::process::Command::new("unused-test-command");
            assert_eq!(
                configure_development_hf_cache(&mut command, strict, resources, &sidecar),
                None
            );
            assert_eq!(command.get_envs().count(), 0);
        }
        std::fs::remove_file(snapshot.join("weights.safetensors")).unwrap();
        let mut command = std::process::Command::new("unused-test-command");
        assert_eq!(
            configure_development_hf_cache(
                &mut command,
                false,
                Some(&bundle.0),
                &bundle.0.join("sidecar")
            ),
            None
        );
        assert_eq!(command.get_envs().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn standard_hf_blob_links_work_but_external_weights_do_not() {
        use std::os::unix::fs::symlink;
        let bundle = Bundle::new();
        let snapshot = bundle.hf_snapshot();
        let repo = snapshot.parent().unwrap().parent().unwrap();
        std::fs::create_dir_all(repo.join("blobs")).unwrap();
        std::fs::write(repo.join("blobs/weights"), b"synthetic weights").unwrap();
        let weights = snapshot.join("weights.safetensors");
        std::fs::remove_file(&weights).unwrap();
        symlink("../../blobs/weights", &weights).unwrap();
        let mut command = std::process::Command::new("unused-test-command");
        assert!(configure_development_hf_cache(
            &mut command,
            false,
            Some(&bundle.0),
            &bundle.0.join("sidecar")
        )
        .is_some());
        std::fs::remove_file(&weights).unwrap();
        symlink(bundle.0.join("sidecar/main.py"), &weights).unwrap();
        let mut external = std::process::Command::new("unused-test-command");
        assert_eq!(
            configure_development_hf_cache(
                &mut external,
                false,
                Some(&bundle.0),
                &bundle.0.join("sidecar")
            ),
            None
        );
        assert_eq!(external.get_envs().count(), 0);
    }
}
