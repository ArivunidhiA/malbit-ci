//! Native use-boundary hold for the already authenticated macOS payload.
//! This detects changed inputs before spawn; it is not an atomic execution lease.
use super::AdmittedOllamaExecutable;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, Metadata, OpenOptions};
use std::io::Read;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Component, Path, PathBuf};

type Identity = (u64, u64, u32, u32, u32, u64, u64, i64, i64, i64, i64);
fn identity(m: &Metadata) -> Identity {
    (
        m.dev(),
        m.ino(),
        m.mode(),
        m.uid(),
        m.gid(),
        m.nlink(),
        m.len(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    )
}
fn safe(m: &Metadata) -> bool {
    (m.uid() == 0 || m.uid() == unsafe { libc::geteuid() })
        && (m.file_type().is_symlink() || m.mode() & 0o022 == 0)
}
fn digest(raw: &[u8]) -> String {
    format!("{:x}", Sha256::digest(raw))
}
fn require(ok: bool, reason: &str) -> Result<(), String> {
    if ok {
        Ok(())
    } else {
        Err(reason.into())
    }
}
struct HeldDirectory {
    path: PathBuf,
    file: File,
    admitted: Identity,
}
impl HeldDirectory {
    fn open(path: &Path) -> Result<Self, String> {
        require(
            path.canonicalize().map_err(|e| e.to_string())? == path,
            "Ollama payload directory is not canonical",
        )?;
        let file = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_NOFOLLOW | libc::O_DIRECTORY | libc::O_CLOEXEC)
            .open(path)
            .map_err(|e| e.to_string())?;
        let m = file.metadata().map_err(|e| e.to_string())?;
        require(m.is_dir() && safe(&m), "unsafe Ollama payload directory")?;
        let held = Self {
            path: path.into(),
            file,
            admitted: identity(&m),
        };
        held.fence()?;
        Ok(held)
    }
    fn fence(&self) -> Result<(), String> {
        require(
            identity(&self.file.metadata().map_err(|e| e.to_string())?) == self.admitted
                && identity(&fs::symlink_metadata(&self.path).map_err(|e| e.to_string())?)
                    == self.admitted,
            "held Ollama payload directory changed",
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct NamedEntry {
    path: String,
    identity: Identity,
    target: Option<PathBuf>,
}

pub(super) struct AdmittedOllamaPayload {
    root: PathBuf,
    rows: Vec<BTreeMap<String, serde_json::Value>>,
    manifest: AdmittedOllamaExecutable,
    manifest_identity: Identity,
    directories: Vec<HeldDirectory>,
    files: Vec<AdmittedOllamaExecutable>,
    namespace: Vec<NamedEntry>,
}
impl AdmittedOllamaPayload {
    pub(super) fn open(resources: &Path, expected_manifest_sha256: &str) -> Result<Self, String> {
        let mut directories = vec![
            HeldDirectory::open(resources)?,
            HeldDirectory::open(&resources.join("runtime"))?,
        ];
        let manifest_path = resources.join("runtime/macos-runtime-inputs.json");
        let m = fs::symlink_metadata(&manifest_path).map_err(|e| e.to_string())?;
        require(
            m.is_file() && safe(&m) && m.nlink() == 1 && m.len() <= 1024 * 1024,
            "unsafe or oversized Ollama payload manifest",
        )?;
        let mut manifest =
            AdmittedOllamaExecutable::open(&manifest_path, expected_manifest_sha256, m.len())?;
        let mut raw = Vec::new();
        (&mut manifest.handle)
            .take(m.len() + 1)
            .read_to_end(&mut raw)
            .map_err(|e| e.to_string())?;
        require(
            raw.len() as u64 == m.len() && digest(&raw) == expected_manifest_sha256,
            "Ollama payload manifest changed during bounded read",
        )?;
        manifest.reverify_name()?;
        let value: serde_json::Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
        require(
            value["schema_version"] == 2,
            "Ollama payload manifest schema",
        )?;
        let components = value["components"]
            .as_array()
            .ok_or("Ollama payload components absent")?;
        let components = components
            .iter()
            .filter(|c| c["id"] == "ollama")
            .collect::<Vec<_>>();
        require(
            components.len() == 1,
            "unique Ollama payload component required",
        )?;
        let component = components[0];
        require(
            component["input_kind"] == "directory-v1"
                && component["bundled"] == true
                && component["destination"] == "ollama"
                && component["entrypoint"] == "ollama",
            "Ollama payload component differs",
        )?;
        let rows: Vec<BTreeMap<String, serde_json::Value>> =
            serde_json::from_value(component["files"].clone()).map_err(|e| e.to_string())?;
        require(
            !rows.is_empty() && rows.len() <= 4096,
            "Ollama payload entry bound",
        )?;
        let mut canonical = serde_json::to_vec(&rows).map_err(|e| e.to_string())?;
        canonical.push(b'\n');
        require(
            component["tree_sha256"] == digest(&canonical),
            "Ollama payload tree digest",
        )?;
        let mut names = BTreeSet::new();
        let mut bytes = 0_u64;
        for row in &rows {
            let name = row
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or("Ollama payload path")?;
            let path = Path::new(name);
            // The admitted payload uses ASCII names. Refuse Unicode rather
            // than disagree with Python's canonical JSON escape policy.
            require(
                !name.is_empty()
                    && name.is_ascii()
                    && !name.contains('\\')
                    && path.components().count() <= 33
                    && path.components().all(|c| matches!(c, Component::Normal(_)))
                    && !name
                        .split('/')
                        .any(|s| s.ends_with(' ') || s.ends_with('.'))
                    && names.insert(name.to_lowercase()),
                "Ollama payload namespace",
            )?;
            let size = row
                .get("bytes")
                .and_then(|v| v.as_u64())
                .ok_or("Ollama payload bytes")?;
            require(
                row.get("mode")
                    .and_then(|v| v.as_u64())
                    .is_some_and(|m| m <= 0o777),
                "Ollama payload mode",
            )?;
            let kind = row
                .get("kind")
                .and_then(|v| v.as_str())
                .ok_or("Ollama payload kind")?;
            let count = match kind {
                "dir" => {
                    require(size == 0, "Ollama directory bytes")?;
                    4
                }
                "file" | "symlink" => {
                    require(
                        row.get("sha256").and_then(|v| v.as_str()).is_some_and(|v| {
                            v.len() == 64
                                && v.bytes()
                                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                        }),
                        "Ollama payload file digest",
                    )?;
                    if kind == "file" {
                        bytes = bytes
                            .checked_add(size)
                            .ok_or("Ollama payload byte overflow")?;
                        require(
                            size <= 512 * 1024 * 1024 && bytes <= 1024 * 1024 * 1024,
                            "Ollama payload byte bound",
                        )?;
                        5
                    } else {
                        6
                    }
                }
                _ => return Err("Ollama payload entry kind".into()),
            };
            require(
                row.len() == count
                    && (kind != "symlink"
                        || row
                            .get("target")
                            .and_then(|v| v.as_str())
                            .is_some_and(|s| s.is_ascii())),
                "Ollama payload entry fields",
            )?;
        }
        let root = resources.join("ollama");
        directories.push(HeldDirectory::open(&root)?);
        let mut held = Self {
            root,
            rows,
            manifest,
            manifest_identity: identity(&m),
            directories,
            files: Vec::new(),
            namespace: Vec::new(),
        };
        held.namespace = held.snapshot()?;
        for row in &held.rows {
            let path = held.root.join(row["path"].as_str().unwrap());
            match row["kind"].as_str().unwrap() {
                "dir" => held.directories.push(HeldDirectory::open(&path)?),
                "file" => held.files.push(AdmittedOllamaExecutable::open(
                    &path,
                    row["sha256"].as_str().unwrap(),
                    row["bytes"].as_u64().unwrap(),
                )?),
                _ => {}
            }
        }
        require(
            held.rows.iter().any(|r| {
                r["path"] == "ollama"
                    && r["kind"] == "file"
                    && r["mode"].as_u64().is_some_and(|mode| mode & 0o111 != 0)
            }),
            "Ollama payload executable entry absent",
        )?;
        held.reverify()?;
        Ok(held)
    }

    fn snapshot(&self) -> Result<Vec<NamedEntry>, String> {
        fn walk(
            root: &Path,
            directory: &Path,
            depth: usize,
            entries: &mut BTreeMap<String, Metadata>,
        ) -> Result<(), String> {
            require(depth <= 32, "Ollama payload directory depth bound")?;
            for entry in fs::read_dir(directory).map_err(|e| e.to_string())? {
                let path = entry.map_err(|e| e.to_string())?.path();
                let name = path
                    .strip_prefix(root)
                    .map_err(|e| e.to_string())?
                    .to_str()
                    .ok_or("Ollama payload UTF-8 path")?
                    .to_string();
                let m = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
                require(
                    entries.len() < 4096 && safe(&m),
                    "Ollama payload namespace or ownership",
                )?;
                let is_dir = m.is_dir();
                entries.insert(name, m);
                if is_dir {
                    walk(root, &path, depth + 1, entries)?;
                }
            }
            Ok(())
        }
        let mut actual = BTreeMap::new();
        walk(&self.root, &self.root, 0, &mut actual)?;
        require(
            actual.len() == self.rows.len(),
            "Ollama payload namespace changed",
        )?;
        let mut snapshot = Vec::new();
        for row in &self.rows {
            let name = row["path"].as_str().unwrap();
            let m = actual.remove(name).ok_or("Ollama payload member absent")?;
            require(
                (m.mode() & 0o777) as u64 == row["mode"].as_u64().unwrap(),
                "Ollama payload mode changed",
            )?;
            let target = match row["kind"].as_str().unwrap() {
                "dir" => {
                    require(m.is_dir(), "Ollama payload directory replaced")?;
                    None
                }
                "file" => {
                    require(
                        m.is_file() && m.nlink() == 1 && m.len() == row["bytes"].as_u64().unwrap(),
                        "Ollama payload file replaced",
                    )?;
                    None
                }
                _ => {
                    let path = self.root.join(name);
                    let target = fs::read_link(&path).map_err(|e| e.to_string())?;
                    use std::os::unix::ffi::OsStrExt;
                    require(
                        m.file_type().is_symlink()
                            && !target.is_absolute()
                            && target.as_os_str().as_bytes().len() as u64
                                == row["bytes"].as_u64().unwrap()
                            && target.to_str() == row["target"].as_str()
                            && digest(target.as_os_str().as_bytes())
                                == row["sha256"].as_str().unwrap()
                            && path
                                .canonicalize()
                                .map_err(|e| e.to_string())?
                                .starts_with(&self.root),
                        "Ollama payload alias changed or escaped",
                    )?;
                    Some(target)
                }
            };
            snapshot.push(NamedEntry {
                path: name.into(),
                identity: identity(&m),
                target,
            });
        }
        Ok(snapshot)
    }

    pub(super) fn reverify(&mut self) -> Result<(), String> {
        for dir in &self.directories {
            dir.fence()?;
        }
        require(
            identity(&fs::symlink_metadata(&self.manifest.path).map_err(|e| e.to_string())?)
                == self.manifest_identity,
            "Ollama payload manifest metadata changed",
        )?;
        self.manifest.reverify_name()?;
        require(
            self.snapshot()? == self.namespace,
            "Ollama payload namespace identity changed",
        )?;
        for file in &mut self.files {
            file.reverify_name()?;
        }
        require(
            self.snapshot()? == self.namespace,
            "Ollama payload changed during final hash",
        )?;
        for dir in &self.directories {
            dir.fence()?;
        }
        Ok(())
    }
}
