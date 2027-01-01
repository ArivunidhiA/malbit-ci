//! Private native diagnostics staging and atomic no-clobber publication.
use std::path::Path;

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
pub(crate) fn create_private_diagnostics_dir(path: &Path) -> std::io::Result<()> {
    let _ = path;
    Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "diagnostics ZIP creation is unsupported on this platform",
    ))
}

#[cfg(target_os = "macos")]
pub(crate) fn create_private_diagnostics_dir(path: &Path) -> std::io::Result<()> {
    use std::ffi::{c_void, CString};
    use std::os::unix::ffi::OsStrExt as _;

    // macOS mode bits alone do not prevent an inherited ACL from granting
    // access. Set the mode and suppress ACL inheritance at directory creation.
    extern "C" {
        fn filesec_init() -> *mut c_void;
        fn filesec_free(security: *mut c_void);
        fn filesec_set_property(security: *mut c_void, property: i32, value: *const c_void) -> i32;
        fn acl_init(count: i32) -> *mut c_void;
        fn acl_free(acl: *mut c_void) -> i32;
        fn acl_get_flagset_np(acl: *mut c_void, flags: *mut *mut c_void) -> i32;
        fn acl_add_flag_np(flags: *mut c_void, flag: u32) -> i32;
        fn mkdirx_np(path: *const libc::c_char, security: *mut c_void) -> i32;
    }
    const ACL_FLAG_NO_INHERIT: u32 = 1 << 17;
    const FILESEC_MODE: i32 = 4;
    const FILESEC_ACL: i32 = 5;
    let path = CString::new(path.as_os_str().as_bytes())?;
    let mode: libc::mode_t = 0o700;
    unsafe {
        let security = filesec_init();
        if security.is_null() {
            return Err(std::io::Error::last_os_error());
        }
        let acl = acl_init(0);
        let mut flags = std::ptr::null_mut();
        let result = if acl.is_null()
            || acl_get_flagset_np(acl, &mut flags) != 0
            || acl_add_flag_np(flags, ACL_FLAG_NO_INHERIT) != 0
            || filesec_set_property(security, FILESEC_MODE, std::ptr::from_ref(&mode).cast()) != 0
            || filesec_set_property(security, FILESEC_ACL, std::ptr::from_ref(&acl).cast()) != 0
            || mkdirx_np(path.as_ptr(), security) != 0
        {
            Err(std::io::Error::last_os_error())
        } else {
            Ok(())
        };
        filesec_free(security);
        if !acl.is_null() {
            acl_free(acl);
        }
        result
    }
}

#[cfg(target_os = "windows")]
fn diagnostics_wide_path(path: &Path) -> std::io::Result<Vec<u16>> {
    use std::os::windows::ffi::OsStrExt as _;

    let mut wide: Vec<u16> = path.as_os_str().encode_wide().collect();
    if wide.contains(&0) {
        return Err(std::io::Error::from(std::io::ErrorKind::InvalidInput));
    }
    wide.push(0);
    Ok(wide)
}

#[cfg(target_os = "windows")]
pub(crate) fn create_private_diagnostics_dir(path: &Path) -> std::io::Result<()> {
    use windows::core::{w, PCWSTR};
    use windows::Win32::Foundation::{LocalFree, HLOCAL};
    use windows::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows::Win32::Security::{PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES};
    use windows::Win32::Storage::FileSystem::CreateDirectoryW;

    let wide = diagnostics_wide_path(path)?;
    let mut descriptor = PSECURITY_DESCRIPTOR::default();
    // Protect the staging tree from the destination directory's inherited ACL.
    // Only the file owner and SYSTEM can access it or its new children.
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            w!("D:P(A;OICI;FA;;;OW)(A;OICI;FA;;;SY)"),
            SDDL_REVISION_1,
            &mut descriptor,
            None,
        )?;
        let attributes = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor.0,
            bInheritHandle: false.into(),
        };
        let result = CreateDirectoryW(PCWSTR(wide.as_ptr()), Some(&attributes));
        let _ = LocalFree(Some(HLOCAL(descriptor.0)));
        result?;
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn publish_diagnostics_archive(source: &Path, destination: &Path) -> std::io::Result<()> {
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{ERROR_ALREADY_EXISTS, ERROR_FILE_EXISTS};
    use windows::Win32::Storage::FileSystem::{MoveFileExW, MOVEFILE_WRITE_THROUGH};

    let source = diagnostics_wide_path(source)?;
    let destination = diagnostics_wide_path(destination)?;
    let result = unsafe {
        MoveFileExW(
            PCWSTR(source.as_ptr()),
            PCWSTR(destination.as_ptr()),
            MOVEFILE_WRITE_THROUGH,
        )
    };
    result.map_err(|error| {
        if error.code() == ERROR_ALREADY_EXISTS.to_hresult()
            || error.code() == ERROR_FILE_EXISTS.to_hresult()
        {
            std::io::Error::from(std::io::ErrorKind::AlreadyExists)
        } else {
            error.into()
        }
    })
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
pub(crate) fn stage_diagnostics_archive(
    output: &Path,
    #[cfg(target_os = "macos")] destination: &crate::platform::export::ExportDirectory,
    archive: impl FnOnce(&Path) -> Result<(), String>,
) -> Result<String, String> {
    #[cfg(target_os = "macos")]
    let staging_parent = std::env::temp_dir();
    #[cfg(target_os = "windows")]
    let staging_parent =
        std::path::absolute(output.parent().ok_or("diagnostics path has no parent")?)
            .map_err(|error| format!("resolve diagnostics destination: {error}"))?;
    let staging = staging_parent.join(format!(".malbit-diagnostics-{}", uuid::Uuid::new_v4()));
    create_private_diagnostics_dir(&staging)
        .map_err(|error| format!("create diagnostics archive staging: {error}"))?;
    let temporary = staging.join("diagnostics.zip");
    let result = archive(&temporary).and_then(|()| {
        #[cfg(target_os = "macos")]
        let published = (|| {
            use std::os::unix::fs::OpenOptionsExt as _;
            let leaf = output.file_name().ok_or(std::io::ErrorKind::InvalidInput)?;
            let mut source = std::fs::OpenOptions::new()
                .read(true)
                .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
                .open(&temporary)?;
            if !source.metadata()?.is_file() {
                return Err(std::io::ErrorKind::InvalidData.into());
            }
            destination.publish_exact(leaf, &mut source).map(|_| ())
        })();
        #[cfg(target_os = "windows")]
        let published = publish_diagnostics_archive(&temporary, output);
        published.map_err(|error: std::io::Error| {
            if error.kind() == std::io::ErrorKind::AlreadyExists {
                "refusing to overwrite an existing diagnostics file".into()
            } else {
                format!("publish diagnostics ZIP: {error}")
            }
        })
    });
    if let Err(error) = std::fs::remove_dir_all(&staging) {
        // Publication already succeeded or failed atomically. Report a
        // cleanup failure separately without reversing that outcome.
        eprintln!(
            "diagnostics archive staging cleanup failed: {:?}",
            error.kind()
        );
    }
    result.map(|()| output.display().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use std::process::Command;

    #[cfg(target_os = "macos")]
    #[test]
    fn diagnostics_archive_publishes_only_successful_output_without_clobbering() {
        use std::os::unix::fs::PermissionsExt as _;

        let root =
            std::env::temp_dir().join(format!("malbit-diagnostics-test-{}", uuid::Uuid::new_v4()));
        create_private_diagnostics_dir(&root).unwrap();
        assert!(Command::new("/bin/chmod")
            .args([
                "+a",
                "everyone allow list,search,readattr,readsecurity,file_inherit,directory_inherit",
            ])
            .arg(&root)
            .status()
            .unwrap()
            .success());
        let fixture = root.join("fixture");
        std::fs::create_dir(&fixture).unwrap();
        // Fixed pseudorandom bytes keep the ZIP larger than the injected file limit.
        let mut seed = 1u32;
        let data: Vec<u8> = (0..128 * 1024)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                seed as u8
            })
            .collect();
        std::fs::write(fixture.join("synthetic"), data).unwrap();
        let output = root.join("export.zip");
        let destination =
            crate::platform::export::ExportDirectory::open(&root.canonicalize().unwrap()).unwrap();

        let failed = stage_diagnostics_archive(&output, &destination, |archive| {
            let parent = archive.parent().unwrap();
            assert_eq!(
                parent.metadata().unwrap().permissions().mode() & 0o777,
                0o700
            );
            let acl = Command::new("/bin/ls")
                .args(["-led"])
                .arg(parent)
                .output()
                .unwrap();
            assert!(acl.status.success());
            assert_eq!(acl.stdout.split(|byte| *byte == b'\n').count(), 2);
            let status = Command::new("/bin/sh")
                .args([
                    "-c",
                    "ulimit -f 8 && exec /usr/bin/ditto -c -k --norsrc . \"$1\"",
                    "sh",
                ])
                .arg(archive)
                .current_dir(&fixture)
                .status()
                .unwrap();
            assert!(!status.success());
            assert!(archive.metadata().unwrap().len() > 0);
            Err("injected native archiver failure".into())
        });
        assert_eq!(failed.unwrap_err(), "injected native archiver failure");
        assert!(!output.exists());
        assert_eq!(root.read_dir().unwrap().count(), 1);

        let make_zip = |archive: &Path| {
            let status = Command::new("/usr/bin/ditto")
                .args(["-c", "-k", "--norsrc", "."])
                .arg(archive)
                .current_dir(&fixture)
                .status()
                .unwrap();
            assert!(status.success());
            Ok(())
        };
        let collision = stage_diagnostics_archive(&output, &destination, |archive| {
            make_zip(archive)?;
            std::fs::write(&output, b"intervening destination").unwrap();
            Ok(())
        });
        assert_eq!(
            collision.unwrap_err(),
            "refusing to overwrite an existing diagnostics file"
        );
        assert_eq!(std::fs::read(&output).unwrap(), b"intervening destination");
        assert_eq!(root.read_dir().unwrap().count(), 2);

        std::fs::remove_file(&output).unwrap();
        assert_eq!(
            stage_diagnostics_archive(&output, &destination, make_zip).unwrap(),
            output.display().to_string()
        );
        assert!(std::fs::read(&output).unwrap().starts_with(b"PK\x03\x04"));
        assert_eq!(root.read_dir().unwrap().count(), 2);
        std::fs::remove_dir_all(root).unwrap();
    }
}
