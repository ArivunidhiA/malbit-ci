//! Development Whisper launch hold. This does not establish ACL or lifetime
//! authority and must not register as a strict runtime boundary.
use std::fs::File;
use std::path::Path;

pub(crate) struct HeldInput {
    pub(crate) file: File,
    _parents: Vec<File>,
}

#[cfg(windows)]
impl HeldInput {
    /// Observe a fixed sibling name while this input pins the parent chain.
    /// Unreadable, broken, and wrong-kind names count as present or refused.
    pub(crate) fn sibling_absent(&self, path: &Path) -> bool {
        use super::close_manifest::open;
        use windows::Win32::Foundation::ERROR_FILE_NOT_FOUND;
        use windows::Win32::Storage::FileSystem::{
            FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        };
        match open(
            path,
            FILE_READ_ATTRIBUTES.0,
            (FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE).0,
        ) {
            Err(err) => err.raw_os_error() == Some(ERROR_FILE_NOT_FOUND.0 as i32),
            Ok(_) => false,
        }
    }
}

#[cfg(windows)]
pub(crate) fn open_input(path: &Path) -> Option<HeldInput> {
    use super::close_manifest::{fixed_drive_root, open, require_ntfs, state};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Component;
    use windows::Win32::Storage::FileSystem::{
        FILE_GENERIC_READ, FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES, FILE_SHARE_READ,
    };

    if !path.is_absolute() || path.file_name().is_none() {
        return None;
    }
    fixed_drive_root(path).ok()?;
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => {}
            Component::Normal(name) if !name.encode_wide().any(|c| c == b':' as u16) => {}
            _ => return None,
        }
    }

    let ancestors: Vec<_> = path.parent()?.ancestors().collect();
    let mut parents = Vec::new();
    for directory in ancestors.into_iter().rev() {
        let access = FILE_LIST_DIRECTORY.0 | FILE_READ_ATTRIBUTES.0;
        let handle = open(directory, access, FILE_SHARE_READ.0).ok()?;
        if !state(&handle).ok()?.is_plain(true) {
            return None;
        }
        parents.push(handle);
    }
    let file = open(path, FILE_GENERIC_READ.0, FILE_SHARE_READ.0).ok()?;
    require_ntfs(&file).ok()?;
    if !state(&file).ok()?.is_plain(false) {
        return None;
    }
    Some(HeldInput {
        file,
        _parents: parents,
    })
}

// Exercise the supervisor's size, digest and single-link checks on Unix CI.
// Only native Windows tests can prove sharing and ancestor behavior.
#[cfg(all(test, unix))]
pub(crate) fn open_input(path: &Path) -> Option<HeldInput> {
    use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
    let file = File::options()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    (meta.is_file() && meta.nlink() == 1).then(|| HeldInput {
        file,
        _parents: vec![],
    })
}

#[cfg(all(test, windows))]
mod tests {
    use super::open_input;
    use std::fs;

    #[test]
    fn input_cannot_be_written_or_renamed_until_release() {
        let dir = std::env::temp_dir().join(format!("malbit-held-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let model = dir.join("model.bin");
        fs::write(&model, b"model").unwrap();
        let held = open_input(&model).unwrap();
        assert_eq!(fs::read(&model).unwrap(), b"model");
        assert!(fs::write(&model, b"other").is_err());
        assert!(fs::rename(&model, dir.join("new.bin")).is_err());
        assert!(fs::rename(&dir, dir.with_extension("moved")).is_err());
        drop(held);
        fs::write(&model, b"other").unwrap();
        fs::rename(&model, dir.join("new.bin")).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn input_refuses_a_writer_hard_link_and_junction() {
        let dir = std::env::temp_dir().join(format!("malbit-alias-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&dir).unwrap();
        let model = dir.join("model.bin");
        fs::write(&model, b"model").unwrap();
        let writer = fs::OpenOptions::new().write(true).open(&model).unwrap();
        assert!(open_input(&model).is_none());
        drop(writer);
        let alias = dir.join("alias.bin");
        fs::hard_link(&model, &alias).unwrap();
        assert!(open_input(&model).is_none());
        fs::remove_file(&alias).unwrap();
        assert!(open_input(&model).is_some());

        let junction = dir.with_extension("junction");
        let made = std::process::Command::new("cmd")
            .args(["/d", "/c", "mklink", "/J"])
            .arg(&junction)
            .arg(&dir)
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
        assert!(open_input(&junction.join("model.bin")).is_none());
        fs::remove_dir(junction).unwrap();
        fs::remove_dir_all(dir).unwrap();
    }
}
