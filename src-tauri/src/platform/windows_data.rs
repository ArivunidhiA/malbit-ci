use std::fs::{self, OpenOptions};
use std::io;
use std::os::windows::{
    ffi::OsStrExt,
    fs::{MetadataExt, OpenOptionsExt},
    io::AsRawHandle,
};
use std::path::Path;
use windows::core::{HSTRING, PCWSTR, PWSTR};
use windows::Win32::Foundation::{CloseHandle, LocalFree, HANDLE, HLOCAL};
use windows::Win32::Security::Authorization::{
    ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW, GetSecurityInfo,
    SetSecurityInfo, SDDL_REVISION_1, SE_FILE_OBJECT,
};
use windows::Win32::Security::{
    EqualSid, GetSecurityDescriptorDacl, GetTokenInformation, TokenUser, DACL_SECURITY_INFORMATION,
    OWNER_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR, PSID,
    SECURITY_ATTRIBUTES, TOKEN_QUERY, TOKEN_USER,
};
use windows::Win32::Storage::FileSystem::{
    CreateDirectoryW, GetDriveTypeW, FILE_ATTRIBUTE_REPARSE_POINT, FILE_FLAG_BACKUP_SEMANTICS,
    FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, FILE_SHARE_WRITE, READ_CONTROL, WRITE_DAC,
};
use windows::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

struct SecurityDescriptor(PSECURITY_DESCRIPTOR);

impl Drop for SecurityDescriptor {
    fn drop(&mut self) {
        if !self.0 .0.is_null() {
            unsafe { LocalFree(Some(HLOCAL(self.0 .0))) };
        }
    }
}

struct Token(HANDLE);

impl Drop for Token {
    fn drop(&mut self) {
        let _ = unsafe { CloseHandle(self.0) };
    }
}

fn wide(path: &Path) -> io::Result<Vec<u16>> {
    let mut value: Vec<_> = path.as_os_str().encode_wide().collect();
    if value.contains(&0) {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    value.push(0);
    Ok(value)
}

fn check_directory(metadata: &fs::Metadata) -> io::Result<()> {
    if !metadata.is_dir() || metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT.0 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "private data path contains a reparse point or non-directory",
        ));
    }
    Ok(())
}

pub(crate) fn prepare(path: &Path) -> io::Result<()> {
    let parent = path.parent().ok_or(io::ErrorKind::InvalidInput)?;
    let drive = path.ancestors().last().ok_or(io::ErrorKind::InvalidInput)?;
    let drive = wide(drive)?;
    const DRIVE_FIXED: u32 = 3;
    if unsafe { GetDriveTypeW(PCWSTR(drive.as_ptr())) } != DRIVE_FIXED {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "app data drive is not local",
        ));
    }
    for ancestor in parent.ancestors() {
        check_directory(&fs::symlink_metadata(ancestor)?)?;
    }
    let user = token_user()?;
    let user_sid = unsafe { (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    let mut owner_string = PWSTR::null();
    unsafe { ConvertSidToStringSidW(user_sid, &mut owner_string)? };
    let owner_text = unsafe { owner_string.to_string() };
    unsafe { LocalFree(Some(HLOCAL(owner_string.0.cast()))) };
    // Elevated tokens can default new objects to Administrators rather than the user.
    let descriptor = HSTRING::from(format!(
        "O:{}D:P(A;OICI;FA;;;OW)",
        owner_text.map_err(io::Error::other)?
    ));
    let path_wide = wide(path)?;
    let mut desired = SecurityDescriptor(PSECURITY_DESCRIPTOR::default());
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            &descriptor,
            SDDL_REVISION_1,
            &mut desired.0,
            None,
        )?;
    }
    if let Err(error) = fs::symlink_metadata(path) {
        if error.kind() != io::ErrorKind::NotFound {
            return Err(error);
        }
        let attributes = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: desired.0 .0,
            bInheritHandle: false.into(),
        };
        let result = unsafe { CreateDirectoryW(PCWSTR(path_wide.as_ptr()), Some(&attributes)) };
        if let Err(error) = result {
            let error: io::Error = error.into();
            if error.kind() != io::ErrorKind::AlreadyExists {
                return Err(error);
            }
        }
    }
    let directory = OpenOptions::new()
        .access_mode(READ_CONTROL.0 | WRITE_DAC.0)
        .share_mode((FILE_SHARE_READ | FILE_SHARE_WRITE).0)
        .custom_flags((FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT).0)
        .open(path)?;
    check_directory(&directory.metadata()?)?;
    let handle = HANDLE(directory.as_raw_handle());
    let mut current = SecurityDescriptor(PSECURITY_DESCRIPTOR::default());
    let mut owner = PSID::default();
    unsafe {
        GetSecurityInfo(
            handle,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION,
            Some(&mut owner),
            None,
            None,
            None,
            Some(&mut current.0),
        )
        .ok()?;
    }
    if unsafe { EqualSid(owner, user_sid) }.is_err() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "private data directory owner differs from the authenticated user",
        ));
    }
    let mut present = false.into();
    let mut defaulted = false.into();
    let mut acl = std::ptr::null_mut();
    unsafe {
        GetSecurityDescriptorDacl(desired.0, &mut present, &mut acl, &mut defaulted)?;
        if !present.as_bool() || acl.is_null() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing private directory ACL",
            ));
        }
        SetSecurityInfo(
            handle,
            SE_FILE_OBJECT,
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            None,
            None,
            Some(acl),
            None,
        )
        .ok()?;
    }
    Ok(())
}

fn token_user() -> io::Result<Vec<usize>> {
    let mut active = HANDLE::default();
    unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut active)? };
    let token = Token(active);
    let mut length = 0;
    let _ = unsafe { GetTokenInformation(token.0, TokenUser, None, 0, &mut length) };
    if length < std::mem::size_of::<TOKEN_USER>() as u32 || length > 4096 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "invalid token owner length",
        ));
    }
    let mut user = vec![0usize; (length as usize).div_ceil(std::mem::size_of::<usize>())];
    unsafe {
        GetTokenInformation(
            token.0,
            TokenUser,
            Some(user.as_mut_ptr().cast()),
            length,
            &mut length,
        )?;
    }
    Ok(user)
}

/// Read-only ACL verification on handles retained by the caller. Match the
/// ordinary Windows capture adapter's owner and effective allow-list policy.
pub(crate) fn verify_private(file: &fs::File) -> io::Result<()> {
    use windows::Win32::Security::{
        GetAce, IsValidAcl, IsWellKnownSid, WinBuiltinAdministratorsSid, WinCreatorOwnerRightsSid,
        WinLocalSystemSid, ACCESS_ALLOWED_ACE, ACE_HEADER, INHERIT_ONLY_ACE,
    };

    fn refused() -> io::Error {
        io::ErrorKind::PermissionDenied.into()
    }

    let user = token_user()?;
    let user_sid = unsafe { (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid };
    let mut descriptor = SecurityDescriptor(PSECURITY_DESCRIPTOR::default());
    let mut owner = PSID::default();
    let mut acl = std::ptr::null_mut();
    unsafe {
        GetSecurityInfo(
            HANDLE(file.as_raw_handle()),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            Some(&mut owner),
            None,
            Some(&mut acl),
            None,
            Some(&mut descriptor.0),
        )
        .ok()?;
        if owner.0.is_null()
            || acl.is_null()
            || !IsValidAcl(acl).as_bool()
            || !(EqualSid(owner, user_sid).is_ok()
                || IsWellKnownSid(owner, WinBuiltinAdministratorsSid).as_bool())
        {
            return Err(refused());
        }
        for index in 0..u32::from((*acl).AceCount) {
            let mut entry = std::ptr::null_mut();
            GetAce(acl, index, &mut entry)?;
            let header = &*entry.cast::<ACE_HEADER>();
            // ACCESS_DENIED_ACE_TYPE is 1. Inherit-only ACEs confer no access.
            if header.AceType == 1 || u32::from(header.AceFlags) & INHERIT_ONLY_ACE.0 != 0 {
                continue;
            }
            // Only a conventional ACCESS_ALLOWED_ACE (0) is understood here.
            if header.AceType != 0 || usize::from(header.AceSize) < size_of::<ACCESS_ALLOWED_ACE>()
            {
                return Err(refused());
            }
            let allowed = entry.cast::<ACCESS_ALLOWED_ACE>();
            let sid_bytes: *mut u8 = std::ptr::addr_of_mut!((*allowed).SidStart).cast();
            // The SID header stores the subauthority count in its second byte.
            // Refuse any ACE too short for a full SID before calling SID APIs.
            let sid_bytes_available = usize::from(header.AceSize) - 8;
            if sid_bytes_available < 8
                || sid_bytes_available < 8 + 4 * usize::from(*sid_bytes.add(1))
            {
                return Err(refused());
            }
            let sid = PSID(sid_bytes.cast());
            if EqualSid(sid, user_sid).is_err()
                && !IsWellKnownSid(sid, WinBuiltinAdministratorsSid).as_bool()
                && !IsWellKnownSid(sid, WinCreatorOwnerRightsSid).as_bool()
                && !IsWellKnownSid(sid, WinLocalSystemSid).as_bool()
            {
                return Err(refused());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_private_directory_can_be_readmitted_and_written() {
        let parent =
            std::env::temp_dir().join(format!("malbit-private-data-{}", uuid::Uuid::new_v4()));
        fs::create_dir(&parent).unwrap();
        let root = parent.join("Malbit");
        prepare(&root).expect(
            "new directory must belong to the authenticated user, including elevated tokens",
        );
        prepare(&root).expect("existing user-owned directory must remain admissible");
        fs::write(root.join("probe"), b"private").unwrap();
        let directory = OpenOptions::new()
            .access_mode(READ_CONTROL.0)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0)
            .open(&root)
            .unwrap();
        let mut descriptor = SecurityDescriptor(PSECURITY_DESCRIPTOR::default());
        let mut control = 0;
        let mut revision = 0;
        unsafe {
            GetSecurityInfo(
                HANDLE(directory.as_raw_handle()),
                SE_FILE_OBJECT,
                DACL_SECURITY_INFORMATION,
                None,
                None,
                None,
                None,
                Some(&mut descriptor.0),
            )
            .ok()
            .unwrap();
            windows::Win32::Security::GetSecurityDescriptorControl(
                descriptor.0,
                &mut control,
                &mut revision,
            )
            .unwrap();
        }
        assert_ne!(control & windows::Win32::Security::SE_DACL_PROTECTED.0, 0);
        drop(directory);
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn minutes_access_accepts_trusted_inheritance_beneath_a_broader_parent() {
        use crate::platform::{close_manifest::open, held_handles::open_input};
        use windows::Win32::Storage::FileSystem::{FILE_LIST_DIRECTORY, FILE_READ_ATTRIBUTES};

        let parent =
            std::env::temp_dir().join(format!("malbit-minutes-acl-{}", uuid::Uuid::new_v4()));
        prepare(&parent).unwrap();
        {
            let folder = OpenOptions::new()
                .access_mode(READ_CONTROL.0 | WRITE_DAC.0)
                .custom_flags(FILE_FLAG_BACKUP_SEMANTICS.0 | FILE_FLAG_OPEN_REPARSE_POINT.0)
                .open(&parent)
                .unwrap();
            let mut descriptor = SecurityDescriptor(PSECURITY_DESCRIPTOR::default());
            let mut acl = std::ptr::null_mut();
            let mut present = false.into();
            let mut defaulted = false.into();
            unsafe {
                ConvertStringSecurityDescriptorToSecurityDescriptorW(
                    &HSTRING::from("D:P(A;OICI;FA;;;OW)(A;OICI;FR;;;WD)"),
                    SDDL_REVISION_1,
                    &mut descriptor.0,
                    None,
                )
                .unwrap();
                GetSecurityDescriptorDacl(descriptor.0, &mut present, &mut acl, &mut defaulted)
                    .unwrap();
                assert!(present.as_bool() && !acl.is_null());
                SetSecurityInfo(
                    HANDLE(folder.as_raw_handle()),
                    SE_FILE_OBJECT,
                    DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                    None,
                    None,
                    Some(acl),
                    None,
                )
                .ok()
                .unwrap();
            }
        }

        let session = parent.join("session");
        prepare(&session).unwrap();
        let private = session.join("minutes.docx");
        let broad = parent.join("minutes.docx");
        // Windows publication opens its temp with raw "xb": the resulting
        // canonical file inherits the session DACL across the rename.
        fs::write(&private, b"public fixture, trusted inherited ACE").unwrap();
        fs::write(&broad, b"public fixture, excessive inherited ACE").unwrap();
        {
            let private = open_input(&private).expect("normal inherited input must open");
            let broad = open_input(&broad).expect("sharing alone must not imply privacy");
            verify_private(&private.file).expect("trusted inherited DACL must be admissible");
            assert_eq!(
                verify_private(&broad.file).unwrap_err().kind(),
                io::ErrorKind::PermissionDenied,
            );
            // Availability/route also opens the session directory with this
            // access while the file read handles are still held.
            let directory = open(
                &session,
                FILE_LIST_DIRECTORY.0 | FILE_READ_ATTRIBUTES.0 | READ_CONTROL.0,
                FILE_SHARE_READ.0,
            )
            .expect("session directory DACL read must coexist with ancestor holds");
            verify_private(&directory).unwrap();
        }
        fs::remove_dir_all(parent).unwrap();
    }

    #[test]
    fn existing_file_is_not_admitted_as_private_directory() {
        let path =
            std::env::temp_dir().join(format!("malbit-private-file-{}", uuid::Uuid::new_v4()));
        fs::write(&path, b"preserve").unwrap();
        assert!(prepare(&path).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"preserve");
        fs::remove_file(path).unwrap();
    }
}
