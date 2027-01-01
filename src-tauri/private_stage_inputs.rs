//! Build-time byte selection, not signature/model authority.
use std::path::{Path, PathBuf};

#[cfg(all(test, target_os = "macos"))]
std::thread_local! {
    static BEFORE_DEVELOPMENT_READ: std::cell::RefCell<Option<Box<dyn FnOnce()>>> =
        std::cell::RefCell::new(None);
}

pub struct Stage {
    pub helpers: PathBuf,
    pub resources: PathBuf,
    #[cfg(target_os = "macos")]
    held: Vec<(PathBuf, std::fs::File, Epoch)>,
    private: bool,
    development_private: bool,
    #[cfg(target_os = "macos")]
    development_inputs: Vec<(PathBuf, std::fs::File, Epoch, u64, bool, String)>,
}
impl Stage {
    pub fn private(&self) -> bool {
        self.private
    }
    pub fn production_private(&self) -> bool {
        self.private && !self.development_private
    }
    pub fn select_build(
        manifest: &Path,
        production: Option<PathBuf>,
        development: Option<PathBuf>,
        profile: &str,
        target: &str,
        development_runtime: bool,
    ) -> std::io::Result<Self> {
        if production.is_some() && (development.is_some() || development_runtime) {
            return Err(refused());
        }
        match development {
            Some(root) => {
                Self::select_development(manifest, root, profile, target, development_runtime)
            }
            None => Self::select(manifest, production, profile, target),
        }
    }
    pub fn select(
        manifest: &Path,
        root: Option<PathBuf>,
        profile: &str,
        target: &str,
    ) -> std::io::Result<Self> {
        let mut result = Self {
            helpers: manifest.join("bundle-helpers"),
            resources: manifest.join("resources"),
            private: false,
            #[cfg(target_os = "macos")]
            held: Vec::new(),
            development_private: false,
            #[cfg(target_os = "macos")]
            development_inputs: Vec::new(),
        };
        let Some(root) = root else {
            return Ok(result);
        };
        if !cfg!(target_os = "macos")
            || profile != "release"
            || !matches!(target, "aarch64-apple-darwin" | "x86_64-apple-darwin")
            || std::env::var_os("CARGO_FEATURE_DEVELOPMENT_RUNTIME").is_some()
        {
            return Err(refused());
        }
        #[cfg(target_os = "macos")]
        {
            if !root.is_absolute() || root.canonicalize()? != root {
                return Err(refused());
            }
            let repo = manifest.parent().ok_or_else(refused)?.canonicalize()?;
            if root.starts_with(&repo) || repo.starts_with(&root) {
                return Err(refused());
            }
            result.helpers = root.join("helpers");
            result.resources = root.join("resources");
            for path in [&root, &result.helpers, &result.resources] {
                use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
                // Darwin O_DIRECTORY | O_NOFOLLOW | O_NONBLOCK.
                let held = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(0x100000 | 0x100 | 0x4)
                    .open(path)?;
                let info = held.metadata()?;
                unsafe extern "C" {
                    fn geteuid() -> u32;
                }
                if !info.is_dir()
                    || info.mode() & 0o7777 != 0o700
                    || info.uid() != unsafe { geteuid() }
                {
                    return Err(refused());
                }
                result.held.push((path.clone(), held, epoch(&info)));
            }
            result.private = true;
            result.fence()?;
        }
        Ok(result)
    }
    pub fn select_development(
        manifest: &Path,
        root: PathBuf,
        profile: &str,
        target: &str,
        development_runtime: bool,
    ) -> std::io::Result<Self> {
        if !development_runtime
            || profile != "release"
            || !cfg!(target_os = "macos")
            || !matches!(target, "aarch64-apple-darwin" | "x86_64-apple-darwin")
        {
            return Err(refused());
        }
        // Keep the production selector's feature refusal. This distinct mode
        // admits helper bytes and one tracked resource, never runtime authority.
        let mut result = Self {
            helpers: root.join("helpers"),
            resources: root.join("resources"),
            #[cfg(target_os = "macos")]
            held: Vec::new(),
            private: true,
            development_private: true,
            #[cfg(target_os = "macos")]
            development_inputs: Vec::new(),
        };
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::MetadataExt;
            unsafe extern "C" {
                fn geteuid() -> u32;
            }
            let owner = unsafe { geteuid() };
            if !root.is_absolute() || root.canonicalize()? != root {
                return Err(refused());
            }
            let repo = manifest.parent().ok_or_else(refused)?.canonicalize()?;
            if root.starts_with(&repo) || repo.starts_with(&root) {
                return Err(refused());
            }
            for path in [&root, &result.helpers, &result.resources] {
                use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
                let held = std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(0x100000 | 0x100 | 0x4)
                    .open(path)?;
                let info = held.metadata()?;
                if !info.is_dir() || info.mode() & 0o7777 != 0o700 || info.uid() != owner {
                    return Err(refused());
                }
                result.held.push((path.clone(), held, epoch(&info)));
            }
            let names = |directory: &Path| -> std::io::Result<std::collections::BTreeSet<String>> {
                std::fs::read_dir(directory)?
                    .map(|entry| entry?.file_name().into_string().map_err(|_| refused()))
                    .collect()
            };
            if names(&result.resources)? != std::collections::BTreeSet::from(["README.txt".into()])
            {
                return Err(refused());
            }
            let readme = result.resources.join("README.txt");
            let expected = held_digest(&manifest.join("resources/README.txt"), 1024 * 1024, false)?;
            if held_digest(&readme, 1024 * 1024, false)? != expected {
                return Err(refused());
            }
            result.retain_development_input(readme, 1024 * 1024, false, expected, owner, None)?;
            let receipt = root.join("helper-receipt.json");
            let receipt_info = std::fs::symlink_metadata(&receipt)?;
            if receipt_info.mode() & 0o7777 != 0o600 || receipt_info.uid() != owner {
                return Err(refused());
            }
            let raw = held_bytes(&receipt, 1024 * 1024, false)?;
            let value: serde_json::Value = serde_json::from_slice(&raw).map_err(|_| refused())?;
            let rows = value
                .get("files")
                .and_then(|v| v.as_array())
                .ok_or_else(refused)?;
            let helpers = [
                "system-audio-capture",
                "mic-capture",
                "screen-names",
                "speech-draft",
                "resource-monitor",
                "meeting-activity",
                "malbit-sidecar-launcher",
            ];
            let expected_names = helpers
                .iter()
                .map(|name| format!("{name}-{target}"))
                .collect();
            if names(&result.helpers)? != expected_names
                || rows.len() != helpers.len()
                || value.as_object().is_none_or(|v| v.len() != 5)
                || value["schema"] != "malbit-helper-generation-v1"
                || value["file_count"].as_u64() != Some(7)
            {
                return Err(refused());
            }
            let mut bytes = 0u64;
            for (name, row) in helpers.iter().zip(rows) {
                let size = row["size"].as_u64().ok_or_else(refused)?;
                let digest = row["sha256"].as_str().ok_or_else(refused)?;
                if row.as_object().is_none_or(|v| v.len() != 3)
                    || row["name"] != *name
                    || size == 0
                    || size > 16 * 1024 * 1024
                    || digest.len() != 64
                    || !digest
                        .bytes()
                        .all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase())
                {
                    return Err(refused());
                }
                let path = result.helpers.join(format!("{name}-{target}"));
                let actual = held_bytes(&path, 16 * 1024 * 1024, true)?;
                use sha2::{Digest, Sha256};
                if actual.len() as u64 != size || format!("{:x}", Sha256::digest(&actual)) != digest
                {
                    return Err(refused());
                }
                bytes = bytes.checked_add(size).ok_or_else(refused)?;
                result.retain_development_input(
                    path,
                    16 * 1024 * 1024,
                    true,
                    digest.into(),
                    owner,
                    None,
                )?;
            }
            use sha2::{Digest, Sha256};
            let canonical = serde_json::to_vec(rows).map_err(|_| refused())?;
            if value["byte_count"].as_u64() != Some(bytes)
                || value["generation_sha256"] != format!("{:x}", Sha256::digest(canonical))
            {
                return Err(refused());
            }
            result.retain_development_input(
                receipt,
                1024 * 1024,
                false,
                format!("{:x}", Sha256::digest(raw)),
                owner,
                Some(0o600),
            )?;
            result.fence()?;
        }
        Ok(result)
    }
    #[cfg(target_os = "macos")]
    fn retain_development_input(
        &mut self,
        path: PathBuf,
        maximum: u64,
        executable: bool,
        expected: String,
        owner: u32,
        mode: Option<u32>,
    ) -> std::io::Result<()> {
        use sha2::{Digest, Sha256};
        use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
        let held = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(0x100 | 0x4)
            .open(&path)?;
        let before = held.metadata()?;
        if before.uid() != owner || mode.is_some_and(|value| before.mode() & 0o7777 != value) {
            return Err(refused());
        }
        let original = epoch(&before);
        let raw = read_held_bytes(&held, &path, maximum, executable)?;
        if epoch(&held.metadata()?) != original || format!("{:x}", Sha256::digest(raw)) != expected
        {
            return Err(refused());
        }
        self.development_inputs
            .push((path, held, original, maximum, executable, expected));
        Ok(())
    }
    pub fn fence(&self) -> std::io::Result<()> {
        #[cfg(target_os = "macos")]
        for (name, held, before) in &self.held {
            if epoch(&held.metadata()?) != *before
                || epoch(&std::fs::symlink_metadata(name)?) != *before
            {
                return Err(refused());
            }
        }
        #[cfg(target_os = "macos")]
        for (path, held, original, maximum, executable, expected) in &self.development_inputs {
            use sha2::{Digest, Sha256};
            if epoch(&held.metadata()?) != *original
                || epoch(&std::fs::symlink_metadata(path)?) != *original
            {
                return Err(refused());
            }
            #[cfg(test)]
            BEFORE_DEVELOPMENT_READ.with(|hook| {
                if let Some(action) = hook.borrow_mut().take() {
                    action();
                }
            });
            if format!(
                "{:x}",
                Sha256::digest(read_held_bytes(held, path, *maximum, *executable)?)
            ) != *expected
                || epoch(&held.metadata()?) != *original
                || epoch(&std::fs::symlink_metadata(path)?) != *original
            {
                return Err(refused());
            }
        }
        Ok(())
    }
}
fn refused() -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "private build input shape or generation",
    )
}
#[cfg(not(target_os = "macos"))]
pub fn held_digest(_: &Path, _: u64, _: bool) -> std::io::Result<String> {
    Err(refused())
}
#[cfg(target_os = "macos")]
type Epoch = (u64, u64, u64, u32, u32, u32, u64, i64, i64, i64, i64);
#[cfg(target_os = "macos")]
fn epoch(m: &std::fs::Metadata) -> Epoch {
    use std::os::unix::fs::MetadataExt;
    (
        m.dev(),
        m.ino(),
        m.len(),
        m.mode(),
        m.uid(),
        m.gid(),
        m.nlink(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    )
}
#[cfg(target_os = "macos")]
pub fn held_digest(path: &Path, maximum: u64, executable: bool) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    let held = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x100 | 0x4)
        .open(path)?;
    let before = held.metadata()?;
    if !before.is_file()
        || before.nlink() != 1
        || before.len() == 0
        || before.len() > maximum
        || before.mode() & 0o6022 != 0
        || (executable && before.mode() & 0o111 == 0)
    {
        return Err(refused());
    }
    let original = epoch(&before);
    let fence = || -> std::io::Result<()> {
        if epoch(&held.metadata()?) != original
            || epoch(&std::fs::symlink_metadata(path)?) != original
        {
            return Err(refused());
        }
        Ok(())
    };
    fence()?;
    let mut digest = Sha256::new();
    let mut offset = 0u64;
    let mut buffer = [0u8; 8192];
    loop {
        let capacity = (maximum - offset + 1).min(buffer.len() as u64) as usize;
        let count = held.read_at(&mut buffer[..capacity], offset)?;
        if count == 0 {
            break;
        }
        if count as u64 > maximum - offset {
            return Err(refused());
        }
        digest.update(&buffer[..count]);
        offset += count as u64;
    }
    if offset != before.len() {
        return Err(refused());
    }
    fence()?;
    Ok(format!("{:x}", digest.finalize()))
}
#[cfg(target_os = "macos")]
fn held_bytes(path: &Path, maximum: u64, executable: bool) -> std::io::Result<Vec<u8>> {
    use std::os::unix::fs::OpenOptionsExt;
    let held = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x100 | 0x4)
        .open(path)?;
    read_held_bytes(&held, path, maximum, executable)
}
#[cfg(target_os = "macos")]
fn read_held_bytes(
    held: &std::fs::File,
    path: &Path,
    maximum: u64,
    executable: bool,
) -> std::io::Result<Vec<u8>> {
    use std::os::unix::fs::{FileExt, MetadataExt};
    let before = held.metadata()?;
    if !before.is_file()
        || before.nlink() != 1
        || before.len() == 0
        || before.len() > maximum
        || before.mode() & 0o6022 != 0
        || (executable && before.mode() & 0o111 == 0)
    {
        return Err(refused());
    }
    let original = epoch(&before);
    let fence = || -> std::io::Result<()> {
        if epoch(&held.metadata()?) != original
            || epoch(&std::fs::symlink_metadata(path)?) != original
        {
            return Err(refused());
        }
        Ok(())
    };
    fence()?;
    let mut payload = Vec::new();
    let mut offset = 0u64;
    let mut buffer = [0u8; 8192];
    loop {
        let capacity = (maximum - offset + 1).min(buffer.len() as u64) as usize;
        let count = held.read_at(&mut buffer[..capacity], offset)?;
        if count == 0 {
            break;
        }
        if count as u64 > maximum - offset {
            return Err(refused());
        }
        payload.extend_from_slice(&buffer[..count]);
        offset += count as u64;
    }
    if offset != before.len() {
        return Err(refused());
    }
    fence()?;
    Ok(payload)
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;
    use std::os::unix::fs::{symlink, DirBuilderExt, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fn fixture() -> (PathBuf, PathBuf) {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!(
            "malbit-private-build-inputs-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .unwrap();
        let repo = root.join("repo");
        std::fs::create_dir(&repo).unwrap();
        let manifest = repo.join("src-tauri");
        std::fs::create_dir(&manifest).unwrap();
        let private = root.join("private");
        for path in [
            &private,
            &private.join("helpers"),
            &private.join("resources"),
        ] {
            std::fs::DirBuilder::new().mode(0o700).create(path).unwrap();
        }
        (manifest, private)
    }
    fn put(path: &Path, raw: &[u8]) {
        std::fs::write(path, raw).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    #[test]
    fn private_metadata_uses_actual_private_bytes_when_canonical_absent_or_different() {
        let (manifest, root) = fixture();
        let launcher = "malbit-sidecar-launcher-aarch64-apple-darwin";
        put(&root.join("helpers").join(launcher), b"private launcher");
        put(&root.join("resources/attestation"), b"private receipt");
        let selected = Stage::select(
            &manifest,
            Some(root.clone()),
            "release",
            "aarch64-apple-darwin",
        )
        .unwrap();
        assert!(!manifest.join("bundle-helpers").exists());
        let private_digest = held_digest(&selected.helpers.join(launcher), 1024, true).unwrap();
        let receipt_digest =
            held_digest(&selected.resources.join("attestation"), 1024, false).unwrap();
        std::fs::create_dir(manifest.join("bundle-helpers")).unwrap();
        std::fs::create_dir(manifest.join("resources")).unwrap();
        put(
            &manifest.join("bundle-helpers").join(launcher),
            b"stale canonical launcher",
        );
        put(
            &manifest.join("resources/attestation"),
            b"stale canonical receipt",
        );
        assert_ne!(
            private_digest,
            held_digest(&manifest.join("bundle-helpers").join(launcher), 1024, true).unwrap()
        );
        assert_ne!(
            receipt_digest,
            held_digest(&manifest.join("resources/attestation"), 1024, false).unwrap()
        );
        selected.fence().unwrap();
        let legacy = Stage::select(&manifest, None, "release", "aarch64-apple-darwin").unwrap();
        assert_eq!(legacy.helpers, manifest.join("bundle-helpers"));
    }
    #[test]
    fn private_selection_refuses_wrong_mode_symlink_target_and_changed_directory() {
        let (manifest, root) = fixture();
        assert!(Stage::select(
            &manifest,
            Some(root.clone()),
            "debug",
            "aarch64-apple-darwin"
        )
        .is_err());
        assert!(Stage::select(
            &manifest,
            Some(root.clone()),
            "release",
            "x86_64-pc-windows-msvc"
        )
        .is_err());
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(Stage::select(
            &manifest,
            Some(root.clone()),
            "release",
            "aarch64-apple-darwin"
        )
        .is_err());
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o700)).unwrap();
        let alias = root.parent().unwrap().join("alias");
        symlink(&root, &alias).unwrap();
        assert!(Stage::select(&manifest, Some(alias), "release", "aarch64-apple-darwin").is_err());
        let selected = Stage::select(
            &manifest,
            Some(root.clone()),
            "release",
            "aarch64-apple-darwin",
        )
        .unwrap();
        std::fs::rename(root.join("helpers"), root.join("held-helpers")).unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(root.join("helpers"))
            .unwrap();
        assert!(selected.fence().is_err());
    }
    fn development_fixture() -> (PathBuf, PathBuf) {
        use sha2::{Digest, Sha256};
        let (manifest, root) = fixture();
        std::fs::create_dir(manifest.join("resources")).unwrap();
        put(
            &manifest.join("resources/README.txt"),
            b"tracked development resource",
        );
        put(
            &root.join("resources/README.txt"),
            b"tracked development resource",
        );
        let mut rows = Vec::new();
        for name in [
            "system-audio-capture",
            "mic-capture",
            "screen-names",
            "speech-draft",
            "resource-monitor",
            "meeting-activity",
            "malbit-sidecar-launcher",
        ] {
            let payload = format!("finite helper {name}");
            put(
                &root
                    .join("helpers")
                    .join(format!("{name}-aarch64-apple-darwin")),
                payload.as_bytes(),
            );
            rows.push(serde_json::json!({"name":name,"size":payload.len(),
                "sha256":format!("{:x}",Sha256::digest(payload.as_bytes()))}));
        }
        let value = serde_json::json!({"schema":"malbit-helper-generation-v1","file_count":7,
            "byte_count":rows.iter().map(|row|row["size"].as_u64().unwrap()).sum::<u64>(),
            "generation_sha256":format!("{:x}",Sha256::digest(serde_json::to_vec(&rows).unwrap())),
            "files":rows});
        let receipt = root.join("helper-receipt.json");
        put(&receipt, &serde_json::to_vec(&value).unwrap());
        std::fs::set_permissions(receipt, std::fs::Permissions::from_mode(0o600)).unwrap();
        (manifest, root)
    }
    #[test]
    fn development_stage_uses_receipted_helpers_without_production_runtime_authority() {
        let (manifest, root) = development_fixture();
        let selected = Stage::select_development(
            &manifest,
            root.clone(),
            "release",
            "aarch64-apple-darwin",
            true,
        )
        .unwrap();
        assert!(selected.private());
        assert!(!selected.production_private());
        assert_eq!(selected.helpers, root.join("helpers"));
        assert!(!manifest.join("bundle-helpers").exists());
        assert!(!root.join("resources/runtime").exists());
        selected.fence().unwrap();
        let production =
            Stage::select(&manifest, Some(root), "release", "aarch64-apple-darwin").unwrap();
        assert!(production.production_private());
    }
    #[test]
    fn development_stage_refuses_missing_feature_wrong_profile_target_and_resources() {
        let (manifest, root) = development_fixture();
        for (profile, target, feature) in [
            ("release", "aarch64-apple-darwin", false),
            ("debug", "aarch64-apple-darwin", true),
            ("release", "x86_64-pc-windows-msvc", true),
        ] {
            assert!(
                Stage::select_development(&manifest, root.clone(), profile, target, feature)
                    .is_err()
            );
        }
        std::fs::create_dir(root.join("resources/runtime")).unwrap();
        assert!(Stage::select_development(
            &manifest,
            root,
            "release",
            "aarch64-apple-darwin",
            true
        )
        .is_err());
    }
    #[test]
    fn development_stage_refuses_wrong_receipt_helper_and_readme_drift() {
        for mutation in ["receipt", "helper", "readme"] {
            let (manifest, root) = development_fixture();
            let selected = Stage::select_development(
                &manifest,
                root.clone(),
                "release",
                "aarch64-apple-darwin",
                true,
            )
            .unwrap();
            let path = match mutation {
                "receipt" => root.join("helper-receipt.json"),
                "helper" => root.join("helpers/meeting-activity-aarch64-apple-darwin"),
                _ => root.join("resources/README.txt"),
            };
            std::fs::write(path, b"changed exact input").unwrap();
            assert!(selected.fence().is_err(), "{mutation}");
            assert!(
                Stage::select_development(&manifest, root, "release", "aarch64-apple-darwin", true)
                    .is_err(),
                "{mutation}"
            );
        }
    }
    #[test]
    fn development_stage_refuses_receipt_symlink_and_directory_substitution() {
        let (manifest, root) = development_fixture();
        let selected = Stage::select_development(
            &manifest,
            root.clone(),
            "release",
            "aarch64-apple-darwin",
            true,
        )
        .unwrap();
        std::fs::rename(root.join("helpers"), root.join("original-helpers")).unwrap();
        std::fs::DirBuilder::new()
            .mode(0o700)
            .create(root.join("helpers"))
            .unwrap();
        assert!(selected.fence().is_err());
        let (manifest, root) = development_fixture();
        std::fs::rename(
            root.join("helper-receipt.json"),
            root.join("original-receipt.json"),
        )
        .unwrap();
        symlink(
            root.join("original-receipt.json"),
            root.join("helper-receipt.json"),
        )
        .unwrap();
        assert!(Stage::select_development(
            &manifest,
            root,
            "release",
            "aarch64-apple-darwin",
            true
        )
        .is_err());
    }
    #[test]
    fn build_selection_keeps_production_and_development_authorities_disjoint() {
        let (manifest, root) = development_fixture();
        assert!(Stage::select_build(
            &manifest,
            Some(root.clone()),
            Some(root.clone()),
            "release",
            "aarch64-apple-darwin",
            true
        )
        .is_err());
        assert!(Stage::select_build(
            &manifest,
            Some(root.clone()),
            None,
            "release",
            "aarch64-apple-darwin",
            true
        )
        .is_err());
        assert!(Stage::select_build(
            &manifest,
            None,
            Some(root.clone()),
            "release",
            "aarch64-apple-darwin",
            false
        )
        .is_err());
        assert!(!Stage::select_build(
            &manifest,
            None,
            None,
            "release",
            "aarch64-apple-darwin",
            true
        )
        .unwrap()
        .private());
        assert!(!Stage::select_build(
            &manifest,
            None,
            Some(root),
            "release",
            "aarch64-apple-darwin",
            true
        )
        .unwrap()
        .production_private());
    }
    #[test]
    fn development_fence_refuses_receipt_permission_drift_with_identical_bytes() {
        let (manifest, root) = development_fixture();
        let selected = Stage::select_development(
            &manifest,
            root.clone(),
            "release",
            "aarch64-apple-darwin",
            true,
        )
        .unwrap();
        std::fs::set_permissions(
            root.join("helper-receipt.json"),
            std::fs::Permissions::from_mode(0o644),
        )
        .unwrap();
        assert!(selected.fence().is_err());
    }
    #[test]
    fn development_fence_refuses_helper_permission_drift_with_identical_bytes() {
        let (manifest, root) = development_fixture();
        let selected = Stage::select_development(
            &manifest,
            root.clone(),
            "release",
            "aarch64-apple-darwin",
            true,
        )
        .unwrap();
        std::fs::set_permissions(
            root.join("helpers/meeting-activity-aarch64-apple-darwin"),
            std::fs::Permissions::from_mode(0o500),
        )
        .unwrap();
        assert!(selected.fence().is_err());
    }
    #[test]
    fn development_fence_refuses_recorded_helper_owner_mismatch() {
        let (manifest, root) = development_fixture();
        let mut selected =
            Stage::select_development(&manifest, root, "release", "aarch64-apple-darwin", true)
                .unwrap();
        let input = selected
            .development_inputs
            .iter_mut()
            .find(|input| input.0.file_name().unwrap() == "meeting-activity-aarch64-apple-darwin")
            .unwrap();
        // Finite expected-owner corruption exercises the exact UID comparison;
        // this test does not claim a privileged chown of a real file occurred.
        input.2 .4 ^= 1;
        assert!(selected.fence().is_err());
    }
    #[test]
    fn development_fence_refuses_metadata_change_between_original_check_and_read() {
        let (manifest, root) = development_fixture();
        let selected = Stage::select_development(
            &manifest,
            root.clone(),
            "release",
            "aarch64-apple-darwin",
            true,
        )
        .unwrap();
        BEFORE_DEVELOPMENT_READ.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                std::fs::set_permissions(
                    root.join("resources/README.txt"),
                    std::fs::Permissions::from_mode(0o500),
                )
                .unwrap();
            }))
        });
        assert!(selected.fence().is_err());
    }
}
