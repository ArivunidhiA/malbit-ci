use std::ffi::CString;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::{ffi::OsStrExt, fs::OpenOptionsExt};
use std::path::{Component, Path};

pub(super) fn prepare_unix(base: &Path, relative: &Path) -> io::Result<()> {
    let mut directory = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(base)?;
    for component in relative.components() {
        let Component::Normal(name) = component else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid app data root",
            ));
        };
        let name = CString::new(name.as_bytes())?;
        let parent = directory.as_raw_fd();
        let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
        let mut child = unsafe { libc::openat(parent, name.as_ptr(), flags) };
        if child < 0 && io::Error::last_os_error().kind() == io::ErrorKind::NotFound {
            if unsafe { libc::mkdirat(parent, name.as_ptr(), 0o700) } < 0 {
                let error = io::Error::last_os_error();
                if error.kind() != io::ErrorKind::AlreadyExists {
                    return Err(error);
                }
            }
            child = unsafe { libc::openat(parent, name.as_ptr(), flags) };
        }
        if child < 0 {
            return Err(io::Error::last_os_error());
        }
        directory = unsafe { File::from_raw_fd(child) };
    }
    use std::os::unix::fs::MetadataExt;
    if directory.metadata()?.uid() != unsafe { libc::geteuid() } {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "app data root owner differs",
        ));
    }
    if unsafe { libc::fchmod(directory.as_raw_fd(), 0o700) } != 0 {
        return Err(io::Error::last_os_error());
    }
    #[cfg(target_os = "macos")]
    exclude_macos_private_data(&directory, &base.join(relative))?;
    Ok(())
}

#[cfg(target_os = "macos")]
fn exclude_macos_private_data(directory: &File, path: &Path) -> io::Result<()> {
    use std::process::{Command, Stdio};

    let mut filesystem = std::mem::MaybeUninit::<libc::statfs>::uninit();
    if unsafe { libc::fstatfs(directory.as_raw_fd(), filesystem.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    if unsafe { filesystem.assume_init() }.f_flags & libc::MNT_LOCAL as u32 == 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "app data root is not local",
        ));
    }
    let marker = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            c".metadata_never_index".as_ptr(),
            libc::O_RDONLY | libc::O_CREAT | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            0o600,
        )
    };
    if marker < 0 {
        return Err(io::Error::last_os_error());
    }
    let marker = unsafe { File::from_raw_fd(marker) };
    if !marker.metadata()?.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid Spotlight marker",
        ));
    }
    let status = Command::new("/usr/bin/tmutil")
        .arg("addexclusion")
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()?;
    if !status.success() {
        return Err(io::Error::other(
            "could not exclude app data root from Time Machine",
        ));
    }
    Ok(())
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn macos_private_data_is_excluded_from_indexing_and_backup() {
    let home = std::env::temp_dir().join(format!("malbit-hl15-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&home).unwrap();
    prepare_unix(&home, Path::new("data")).unwrap();
    let root = home.join("data");
    let marker_is_file = root.join(".metadata_never_index").is_file();
    let status = std::process::Command::new("/usr/bin/tmutil")
        .arg("isexcluded")
        .arg(&root)
        .output()
        .unwrap();
    std::fs::remove_dir_all(home).unwrap();
    assert!(marker_is_file);
    assert!(status.status.success());
    assert!(status.stdout.starts_with(b"[Excluded]"));
}
