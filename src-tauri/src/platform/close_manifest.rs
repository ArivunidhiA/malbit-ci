//! Windows side of the close-only `session.json` persistence barrier in
//! `commands.rs`. Same rule as the unix walk: hold the whole ancestry, refuse
//! reparse points, flush the file and both folders, and accept only if the held
//! handles and the names still agree at every step. Local NTFS only.
use std::fs::{File, OpenOptions};
use std::io::Read as _;
use std::os::windows::{ffi::OsStrExt as _, fs::OpenOptionsExt as _, io::AsRawHandle as _};
use std::path::{Component, Path, PathBuf, Prefix};
use windows::core::PCWSTR;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Storage::FileSystem::{
    FileBasicInfo, FileIdInfo, FileStandardInfo, GetDriveTypeW, GetFileInformationByHandleEx,
    GetVolumeInformationByHandleW, FILE_ATTRIBUTE_DIRECTORY, FILE_ATTRIBUTE_REPARSE_POINT,
    FILE_BASIC_INFO, FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_GENERIC_READ,
    FILE_GENERIC_WRITE, FILE_ID_INFO, FILE_INFO_BY_HANDLE_CLASS, FILE_LIST_DIRECTORY,
    FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, FILE_STANDARD_INFO,
};

/// What one handle says about the object behind it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct State {
    volume: u64,
    id: [u8; 16],
    attributes: u32,
    links: u32,
    size: i64,
    written: i64,
    changed: i64,
}

impl State {
    fn same_object(&self, other: &Self) -> bool {
        self.volume == other.volume && self.id == other.id
    }

    /// A directory or a single-link file, never a reparse point.
    pub(super) fn is_plain(&self, directory: bool) -> bool {
        self.attributes & FILE_ATTRIBUTE_REPARSE_POINT.0 == 0
            && (self.attributes & FILE_ATTRIBUTE_DIRECTORY.0 != 0) == directory
            && (directory || self.links == 1)
    }
}

fn info<T: Default>(file: &File, class: FILE_INFO_BY_HANDLE_CLASS) -> std::io::Result<T> {
    let mut value = T::default();
    // SAFETY: `value` is the documented struct for `class` and outlives the call.
    unsafe {
        GetFileInformationByHandleEx(
            HANDLE(file.as_raw_handle()),
            class,
            (&mut value as *mut T).cast(),
            std::mem::size_of::<T>() as u32,
        )?;
    }
    Ok(value)
}

pub(super) fn state(file: &File) -> std::io::Result<State> {
    let id: FILE_ID_INFO = info(file, FileIdInfo)?;
    let basic: FILE_BASIC_INFO = info(file, FileBasicInfo)?;
    let standard: FILE_STANDARD_INFO = info(file, FileStandardInfo)?;
    Ok(State {
        volume: id.VolumeSerialNumber,
        id: id.FileId.Identifier,
        attributes: basic.FileAttributes,
        links: standard.NumberOfLinks,
        size: standard.EndOfFile,
        written: basic.LastWriteTime,
        changed: basic.ChangeTime,
    })
}

/// Opens the named object itself, never what a reparse point leads to.
pub(crate) fn open(path: &Path, access: u32, share: u32) -> std::io::Result<File> {
    OpenOptions::new()
        .access_mode(access)
        .share_mode(share)
        .custom_flags((FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT).0)
        .open(path)
}

fn named(path: &Path) -> Result<State, String> {
    let share = (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE).0;
    open(path, FILE_READ_ATTRIBUTES.0, share)
        .and_then(|file| state(&file))
        .map_err(|error| format!("close path unavailable at {}: {error}", path.display()))
}

/// The drive root of `path`, refusing anything that is not a fixed local drive.
pub(super) fn fixed_drive_root(path: &Path) -> Result<PathBuf, String> {
    let letter = match path.components().next() {
        Some(Component::Prefix(prefix)) => match prefix.kind() {
            Prefix::Disk(letter) | Prefix::VerbatimDisk(letter) => letter,
            _ => return Err("close requires a local drive path".into()),
        },
        _ => return Err("close requires a local drive path".into()),
    };
    let root = PathBuf::from(format!("{}:\\", letter as char));
    let wide: Vec<u16> = root.as_os_str().encode_wide().chain([0]).collect();
    const DRIVE_FIXED: u32 = 3;
    // SAFETY: NUL-terminated local buffer.
    if unsafe { GetDriveTypeW(PCWSTR(wide.as_ptr())) } != DRIVE_FIXED {
        return Err("close requires a fixed local drive".into());
    }
    Ok(root)
}

pub(super) fn require_ntfs(file: &File) -> Result<(), String> {
    let mut name = [0u16; 32];
    // SAFETY: the only out parameter is the bounded local buffer.
    unsafe {
        GetVolumeInformationByHandleW(
            HANDLE(file.as_raw_handle()),
            None,
            None,
            None,
            None,
            Some(&mut name),
        )
    }
    .map_err(|error| format!("close volume query failed: {error}"))?;
    if !String::from_utf16_lossy(&name).starts_with("NTFS\0") {
        return Err("close requires an NTFS volume".into());
    }
    Ok(())
}

const COLLISION_ATTEMPTS: u32 = 10;

/// Runs `check` again, whole and just as strict, when it lost a race with the
/// sidecar rewriting `session.json` after Stop, so one Close press is enough.
/// Refused content is never retried.
pub(crate) fn retry_collisions<T>(
    mut check: impl FnMut() -> Result<T, String>,
) -> Result<T, String> {
    let mut attempt = 1;
    loop {
        let result = check();
        match &result {
            Err(error)
                if attempt < COLLISION_ATTEMPTS
                    && (error.ends_with("generation changed")
                        || error.contains("(os error 5)")
                        || error.contains("(os error 32)")) => {}
            _ => return result,
        }
        attempt += 1;
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
}

pub(crate) fn read_with_barrier<V>(
    root: &Path,
    path: &Path,
    max_bytes: u64,
    validate: V,
) -> Result<Vec<u8>, String>
where
    V: FnOnce(&[u8]) -> Result<(), String>,
{
    read_with_barrier_hooks(
        root,
        path,
        max_bytes,
        validate,
        |_| {},
        |file, stage| {
            // FlushFileBuffers; folder handles below carry the write access it needs.
            file.sync_all()
                .map_err(|error| format!("close {stage} durability failed: {error}"))
        },
    )
}

fn read_with_barrier_hooks<V, H, S>(
    root: &Path,
    path: &Path,
    max_bytes: u64,
    validate: V,
    mut hook: H,
    mut sync: S,
) -> Result<Vec<u8>, String>
where
    V: FnOnce(&[u8]) -> Result<(), String>,
    H: FnMut(&str),
    S: FnMut(&File, &str) -> Result<(), String>,
{
    let session_dir = path.parent().ok_or("close manifest parent missing")?;
    if !root.is_absolute()
        || session_dir.parent() != Some(root)
        || path.file_name() != Some(std::ffi::OsStr::new("session.json"))
    {
        return Err("invalid exact close manifest path".into());
    }
    let mut cursor = fixed_drive_root(session_dir)?;
    let mut names = vec![cursor.clone()];
    for component in session_dir.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => continue,
            Component::Normal(name) => cursor.push(name),
            _ => return Err("non-normal close ancestry".into()),
        }
        names.push(cursor.clone());
    }
    if names.len() < 3 {
        return Err("close root missing".into());
    }
    // No FILE_SHARE_DELETE: nothing in the ancestry can be renamed while held.
    let mut held = Vec::new();
    for (index, name) in names.iter().enumerate() {
        // Only the recordings root and the session folder are flushed.
        let flushed = index + 2 >= names.len();
        let mut access = FILE_LIST_DIRECTORY.0 | FILE_READ_ATTRIBUTES.0;
        if flushed {
            access |= FILE_GENERIC_WRITE.0;
        }
        let directory = open(name, access, (FILE_SHARE_READ | FILE_SHARE_WRITE).0)
            .map_err(|error| format!("close path unavailable at {}: {error}", name.display()))?;
        let admitted = state(&directory).map_err(|error| error.to_string())?;
        if !admitted.is_plain(true) {
            return Err(format!(
                "close ancestry is a reparse point or not a directory: {}",
                name.display()
            ));
        }
        held.push((name, directory, admitted, flushed));
    }
    let [.., recordings, session] = held.as_slice() else {
        return Err("close root missing".into());
    };
    require_ntfs(&session.1)?;
    // FILE_SHARE_DELETE on the file only, so holding it never breaks the
    // sidecar's atomic rewrite; a rewrite is caught by the checks instead.
    let mut file = open(
        path,
        FILE_GENERIC_READ.0 | FILE_GENERIC_WRITE.0,
        (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE).0,
    )
    .map_err(|error| format!("close manifest unavailable: {error}"))?;
    let opened = state(&file).map_err(|error| error.to_string())?;
    if !opened.is_plain(false) {
        return Err("close manifest is a reparse point, hard link or not a file".into());
    }
    if opened.size < 0 || opened.size as u64 > max_bytes {
        return Err("close manifest exceeds bound".into());
    }
    let check = |file: &File| -> Result<(), String> {
        for (name, directory, admitted, generation) in &held {
            let now = state(directory).map_err(|error| error.to_string())?;
            let by_name = named(name)?;
            if !now.is_plain(true)
                || !by_name.is_plain(true)
                || !admitted.same_object(&now)
                || !now.same_object(&by_name)
            {
                return Err("close directory identity changed".into());
            }
            if *generation && (admitted.written, admitted.changed) != (now.written, now.changed) {
                return Err("close directory generation changed".into());
            }
        }
        let now = state(file).map_err(|error| error.to_string())?;
        // The named object must still be the held one, byte-for-byte generation.
        if now != opened || named(path)? != opened {
            return Err("close manifest generation changed".into());
        }
        Ok(())
    };
    hook("opened");
    check(&file)?;
    let mut bytes = Vec::new();
    (&mut file)
        .take(max_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("close manifest read failed: {error}"))?;
    if bytes.len() as u64 > max_bytes {
        return Err("close manifest exceeds bound".into());
    }
    validate(&bytes)?;
    hook("validated");
    check(&file)?;
    for (handle, stage) in [
        (&file, "manifest"),
        (&session.1, "session-directory"),
        (&recordings.1, "recordings-root"),
    ] {
        sync(handle, stage)?;
        hook(stage);
        check(&file)?;
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rewrite_collision_is_retried_and_nothing_else_is() {
        for collision in [
            "close manifest generation changed",
            "close path unavailable at x: Access is denied. (os error 5)",
            "close manifest unavailable: in use (os error 32)",
        ] {
            let mut calls = 0;
            let passed = retry_collisions(|| {
                calls += 1;
                if calls < 3 {
                    Err(collision.to_string())
                } else {
                    Ok(calls)
                }
            });
            assert_eq!(passed, Ok(3), "{collision}");
        }
        for refusal in [
            "matching session is not durably sealed; wait for Stop/seal",
            "close session manifest malformed",
            "close path unavailable at x: not found (os error 2)",
            "close ancestry is a reparse point or not a directory",
        ] {
            let mut calls = 0;
            let result: Result<(), String> = retry_collisions(|| {
                calls += 1;
                Err(refusal.to_string())
            });
            assert_eq!((result, calls), (Err(refusal.to_string()), 1));
        }
        let mut calls = 0;
        let result: Result<(), String> = retry_collisions(|| {
            calls += 1;
            Err("close manifest generation changed".into())
        });
        assert!(result.is_err());
        assert_eq!(calls, COLLISION_ATTEMPTS);
    }

    #[test]
    fn a_rewrite_between_checks_passes_on_the_next_full_check() {
        let (root, path) = fixture("rewrite");
        let mut calls = 0;
        let bytes = retry_collisions(|| {
            calls += 1;
            let first = calls == 1;
            read_with_barrier_hooks(
                &root,
                &path,
                1024,
                |_| Ok(()),
                |stage| {
                    // The sidecar's replace lands once, in the middle of a check.
                    if first && stage == "validated" {
                        let next = path.with_extension("tmp");
                        std::fs::write(&next, MANIFEST).unwrap();
                        std::fs::rename(&next, &path).unwrap();
                    }
                },
                flush,
            )
        });
        assert_eq!(bytes.as_deref(), Ok(MANIFEST));
        assert_eq!(calls, 2);
    }

    const MANIFEST: &[u8] = b"{\"sealed\":true}\n";

    fn fixture(name: &str) -> (PathBuf, PathBuf) {
        let base =
            std::env::temp_dir().join(format!("malbit-close-{name}-{}", uuid::Uuid::new_v4()));
        let root = base.join("sessions");
        let session = root.join("123e4567-e89b-12d3-a456-426614174000");
        std::fs::create_dir_all(&session).unwrap();
        let path = session.join("session.json");
        std::fs::write(&path, MANIFEST).unwrap();
        (root, path)
    }

    fn flush(file: &File, _: &str) -> Result<(), String> {
        file.sync_all().map_err(|error| error.to_string())
    }

    fn junction(link: &Path, target: &Path) {
        let made = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .arg(link)
            .arg(target)
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
    }

    #[test]
    fn normal_close_flushes_file_then_both_folders() {
        let (root, path) = fixture("normal");
        for (root, path) in [
            (root.clone(), path.clone()),
            (root.canonicalize().unwrap(), path.canonicalize().unwrap()),
        ] {
            let mut stages = Vec::new();
            let bytes = read_with_barrier_hooks(
                &root,
                &path,
                1024,
                |_| Ok(()),
                |_| {},
                |file, stage| {
                    stages.push(stage.to_owned());
                    flush(file, stage)
                },
            )
            .unwrap();
            assert_eq!(bytes, MANIFEST);
            assert_eq!(stages, ["manifest", "session-directory", "recordings-root"]);
        }
        assert_eq!(
            read_with_barrier(&root, &path, 1024, |_| Ok(())).unwrap(),
            MANIFEST
        );
    }

    #[test]
    fn a_failed_flush_or_rejected_content_never_passes() {
        let (root, path) = fixture("flush");
        for failing in ["manifest", "session-directory", "recordings-root"] {
            let result = read_with_barrier_hooks(
                &root,
                &path,
                1024,
                |_| Ok(()),
                |_| {},
                |file, stage| {
                    if stage == failing {
                        return Err(format!("injected-{stage}"));
                    }
                    flush(file, stage)
                },
            );
            assert_eq!(result.unwrap_err(), format!("injected-{failing}"));
        }
        let rejected = read_with_barrier(&root, &path, 1024, |_| Err("unsealed".into()));
        assert_eq!(rejected.unwrap_err(), "unsealed");
        assert!(read_with_barrier(&root, &path, 4, |_| Ok(())).is_err());
    }

    #[test]
    fn changed_or_swapped_manifest_is_refused_at_every_barrier() {
        for stage in [
            "opened",
            "validated",
            "manifest",
            "session-directory",
            "recordings-root",
        ] {
            for rewrite in [false, true] {
                let (root, path) = fixture("mutation");
                let mut mutated = false;
                let result = read_with_barrier_hooks(
                    &root,
                    &path,
                    1024,
                    |_| Ok(()),
                    |boundary| {
                        if boundary != stage {
                            return;
                        }
                        mutated = if rewrite {
                            std::fs::write(&path, b"changed generation").is_ok()
                        } else {
                            // Same bytes, different file.
                            let other = path.with_extension("replacement");
                            std::fs::write(&other, MANIFEST).unwrap();
                            std::fs::rename(&other, &path).is_ok()
                        };
                    },
                    flush,
                );
                assert!(mutated, "could not mutate at {stage} rewrite={rewrite}");
                assert!(result.is_err(), "accepted {stage} rewrite={rewrite}");
            }
        }
    }

    #[test]
    fn held_folders_cannot_be_swapped_during_the_barrier() {
        let (root, path) = fixture("held");
        let session = path.parent().unwrap().to_owned();
        read_with_barrier_hooks(
            &root,
            &path,
            1024,
            |_| Ok(()),
            |_| {
                assert!(std::fs::rename(&session, root.join("moved")).is_err());
                assert!(std::fs::rename(&root, root.with_extension("moved")).is_err());
            },
            flush,
        )
        .unwrap();
    }

    #[test]
    fn junction_in_the_path_is_refused() {
        // session folder is a junction
        let (root, path) = fixture("junction-session");
        let session = path.parent().unwrap();
        let real = root.join("real");
        std::fs::rename(session, &real).unwrap();
        junction(session, &real);
        let error = read_with_barrier(&root, &path, 1024, |_| Ok(())).unwrap_err();
        assert!(error.contains("reparse"), "{error}");

        // recordings root is reached through a junction
        let (root, path) = fixture("junction-root");
        let alias = root.with_extension("alias");
        junction(&alias, &root);
        let aliased = alias.join(path.strip_prefix(&root).unwrap());
        let error = read_with_barrier(&alias, &aliased, 1024, |_| Ok(())).unwrap_err();
        assert!(error.contains("reparse"), "{error}");
    }

    #[test]
    fn missing_or_hard_linked_manifest_is_refused() {
        let (root, path) = fixture("missing");
        std::fs::hard_link(&path, path.with_extension("link")).unwrap();
        assert!(read_with_barrier(&root, &path, 1024, |_| Ok(())).is_err());
        std::fs::remove_file(&path).unwrap();
        let error = read_with_barrier(&root, &path, 1024, |_| Ok(())).unwrap_err();
        assert!(error.contains("unavailable"), "{error}");
    }

    #[test]
    fn network_and_relative_paths_are_refused() {
        for root in [r"\\server\share\sessions", "sessions"] {
            let root = Path::new(root);
            let path = root.join("id").join("session.json");
            assert!(read_with_barrier(root, &path, 1024, |_| Ok(())).is_err());
        }
    }
}
