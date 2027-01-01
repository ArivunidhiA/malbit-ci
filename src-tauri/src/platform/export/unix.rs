//! Descriptor-relative publication of local exports.

use std::ffi::{CString, OsStr};
use std::fs::File;
use std::io::{self, Read};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::{ffi::OsStrExt, fs::MetadataExt};
use std::path::{Component, Path, PathBuf};

pub(crate) struct ExportDirectory {
    ancestry: Vec<(PathBuf, File)>,
}

impl ExportDirectory {
    pub(crate) fn open(directory: &Path) -> io::Result<Self> {
        if !directory.is_absolute() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid export directory",
            ));
        }
        let mut ancestry = vec![(PathBuf::from("/"), File::open("/")?)];
        for component in directory.components() {
            let name = match component {
                Component::RootDir => continue,
                Component::Normal(name) => name,
                _ => {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "non-normal export directory",
                    ))
                }
            };
            let parent = &ancestry.last().unwrap().1;
            let name_c = CString::new(name.as_bytes())?;
            let fd = unsafe {
                libc::openat(
                    parent.as_raw_fd(),
                    name_c.as_ptr(),
                    libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            let path = ancestry.last().unwrap().0.join(name);
            ancestry.push((path, unsafe { File::from_raw_fd(fd) }));
        }
        Ok(Self { ancestry })
    }

    fn verify_names(&self) -> io::Result<()> {
        for (path, file) in &self.ancestry {
            let held = file.metadata()?;
            let named = std::fs::symlink_metadata(path)?;
            if !named.is_dir()
                || named.file_type().is_symlink()
                || held.dev() != named.dev()
                || held.ino() != named.ino()
            {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "export directory identity changed",
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn publish_exact(
        &self,
        leaf: &OsStr,
        content: &mut impl Read,
    ) -> io::Result<PathBuf> {
        self.publish([PathBuf::from(leaf)], content, false)
    }

    pub(crate) fn replace_exact(&self, leaf: &OsStr, content: &mut impl Read) -> io::Result<PathBuf> {
        self.publish([PathBuf::from(leaf)], content, true)
    }

    fn publish(
        &self,
        candidates: impl IntoIterator<Item = PathBuf>,
        content: &mut impl Read,
        replace: bool,
    ) -> io::Result<PathBuf> {
        self.verify_names()?;
        let (directory, parent) = self.ancestry.last().unwrap();
        let temporary = CString::new(format!(".malbit-export-{}", uuid::Uuid::new_v4())).unwrap();
        let fd = unsafe {
            libc::openat(
                parent.as_raw_fd(),
                temporary.as_ptr(),
                libc::O_WRONLY | libc::O_CREAT | libc::O_EXCL | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                0o600,
            )
        };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let result = (|| {
            let mut file = unsafe { File::from_raw_fd(fd) };
            io::copy(content, &mut file)?;
            file.sync_all()?;
            self.verify_names()?;
            for name in candidates {
                if !matches!(name.components().next(), Some(Component::Normal(leaf)) if leaf == name.as_os_str())
                {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid export filename",
                    ));
                }
                let name_c = CString::new(name.as_os_str().as_bytes())?;
                if replace {
                    if unsafe {
                        libc::renameat(
                            parent.as_raw_fd(),
                            temporary.as_ptr(),
                            parent.as_raw_fd(),
                            name_c.as_ptr(),
                        )
                    } != 0
                    {
                        return Err(io::Error::last_os_error());
                    }
                    self.verify_names()?;
                    return Ok(directory.join(name));
                }
                if unsafe {
                    libc::linkat(
                        parent.as_raw_fd(),
                        temporary.as_ptr(),
                        parent.as_raw_fd(),
                        name_c.as_ptr(),
                        0,
                    )
                } == 0
                {
                    return Ok(directory.join(name));
                }
                let error = std::io::Error::last_os_error();
                if error.kind() != std::io::ErrorKind::AlreadyExists {
                    return Err(error);
                }
            }
            Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "no free export filename",
            ))
        })();
        unsafe {
            libc::unlinkat(parent.as_raw_fd(), temporary.as_ptr(), 0);
        }
        result.and_then(|path| {
            parent.sync_all()?;
            Ok(path)
        })
    }
}

pub(crate) fn publish_unique(
    directory: &Path,
    stem: &str,
    extension: &str,
    mut content: &[u8],
    authorize: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<PathBuf, String> {
    if [stem, extension]
        .iter()
        .any(|part| part.is_empty() || part.contains(['/', '\\', '\0']))
    {
        return Err("invalid export path".into());
    }
    let held = ExportDirectory::open(directory).map_err(|error| error.to_string())?;
    authorize(directory)?;
    let candidates = (0..1000).map(|attempt| {
        if attempt == 0 {
            PathBuf::from(format!("{stem}.{extension}"))
        } else {
            PathBuf::from(format!("{stem} ({attempt}).{extension}"))
        }
    });
    held.publish(candidates, &mut content, false)
        .map_err(|error| error.to_string())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    #[test]
    fn diagnostics_exact_export_preserves_the_requested_name_and_existing_file() {
        let root = std::env::temp_dir().join(format!("malbit-zip-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let directory = ExportDirectory::open(&root).unwrap();
        let leaf = std::ffi::OsStr::new("diagnostics.zip");
        let destination = directory.publish_exact(leaf, &mut &b"ZIP"[..]).unwrap();
        assert_eq!(destination, root.join(leaf));
        assert_eq!(
            directory
                .publish_exact(leaf, &mut &b"different"[..])
                .unwrap_err()
                .kind(),
            std::io::ErrorKind::AlreadyExists
        );
        assert_eq!(std::fs::read(destination).unwrap(), b"ZIP");
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn policy_export_publication_is_private_atomic_and_never_overwrites() {
        use std::os::unix::fs::PermissionsExt;
        let root = std::env::temp_dir().join(format!("malbit-export-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&root).unwrap();
        let root = root.canonicalize().unwrap();
        let denied = publish_unique(
            &root,
            "meeting",
            "txt",
            b"private",
            |_| Err("denied".into()),
        );
        assert!(denied.is_err());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
        let first = publish_unique(&root, "meeting", "txt", b"first", |path| {
            assert_eq!(path, root);
            assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
            Ok(())
        })
        .unwrap();
        let second = publish_unique(&root, "meeting", "txt", b"second", |_| Ok(())).unwrap();
        assert_ne!(first, second);
        assert_eq!(std::fs::read(&first).unwrap(), b"first");
        assert_eq!(std::fs::read(&second).unwrap(), b"second");
        assert_eq!(
            std::fs::metadata(first).unwrap().permissions().mode() & 0o777,
            0o600
        );
        std::fs::remove_dir_all(root).unwrap();
    }
}
