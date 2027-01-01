//! Unregistered Darwin lookup DATA; blocking calls belong only in owned reader.
//! ABI: installed MacOSX.sdk/usr/include/pwd.h, Darwin LP64 only.
use super::minutes_native_account_protocol::Query;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Refused { Unsupported, Name, Status(i32), ResultPointer, HomePointer, HomeBound, Utf8 }
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Observation { pub uid: u32, pub euid: u32, pub home: Option<String> }

fn bounded_home(buffer: &[u8], address: usize) -> Result<String, Refused> {
    let start = buffer.as_ptr() as usize;
    let offset = address.checked_sub(start).filter(|offset| *offset < buffer.len())
        .ok_or(Refused::HomePointer)?;
    let remaining = &buffer[offset..];
    let end = remaining.iter().take(8193).position(|byte| *byte == 0)
        .ok_or(Refused::HomeBound)?;
    std::str::from_utf8(&remaining[..end]).map(str::to_owned).map_err(|_| Refused::Utf8)
}

#[cfg(all(target_os = "macos", target_pointer_width = "64"))]
mod darwin {
    use super::*;
    use std::ffi::{c_char, c_int, c_long, CString};
    #[repr(C)]
    struct Passwd {
        name: *mut c_char, password: *mut c_char, uid: u32, gid: u32,
        change: c_long, classification: *mut c_char, gecos: *mut c_char,
        home: *mut c_char, shell: *mut c_char, expire: c_long,
    }
    extern "C" {
        fn getuid() -> u32;
        fn geteuid() -> u32;
        fn getpwuid_r(uid: u32, record: *mut Passwd, buffer: *mut c_char,
                      length: usize, result: *mut *mut Passwd) -> c_int;
        fn getpwnam_r(name: *const c_char, record: *mut Passwd, buffer: *mut c_char,
                      length: usize, result: *mut *mut Passwd) -> c_int;
    }
    const _: () = assert!(std::mem::size_of::<Passwd>() == 72);
    const _: () = assert!(std::mem::offset_of!(Passwd, home) == 48);
    pub(super) fn lookup(query: &Query) -> Result<Observation, Refused> {
        // Actual identities, never caller-provided UID or environment home.
        let (uid, euid) = unsafe { (getuid(), geteuid()) };
        let mut buffer = vec![0u8; 65536];
        let mut record: Passwd = unsafe { std::mem::zeroed() };
        let mut result = std::ptr::null_mut();
        let status = match query {
            Query::Current => unsafe { getpwuid_r(uid, &mut record,
                buffer.as_mut_ptr().cast(), buffer.len(), &mut result) },
            Query::Named(name) => {
                if name.is_empty() || name.len() > 255 || name.contains('/') {
                    return Err(Refused::Name);
                }
                let name = CString::new(name.as_bytes()).map_err(|_| Refused::Name)?;
                unsafe { getpwnam_r(name.as_ptr(), &mut record,
                    buffer.as_mut_ptr().cast(), buffer.len(), &mut result) }
            }
        };
        // Including ERANGE: bounded refusal, not missing-account success.
        if status != 0 { return Err(Refused::Status(status)); }
        let home = if result.is_null() { None } else {
            if result != &mut record as *mut Passwd { return Err(Refused::ResultPointer); }
            Some(bounded_home(&buffer, record.home as usize)?)
        };
        Ok(Observation { uid, euid, home })
    }
}
pub(super) fn lookup(query: &Query) -> Result<Observation, Refused> {
    #[cfg(all(target_os = "macos", target_pointer_width = "64"))]
    { darwin::lookup(query) }
    #[cfg(not(all(target_os = "macos", target_pointer_width = "64")))]
    { let _ = query; Err(Refused::Unsupported) }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn owned_home_boundary_and_strict_utf8() {
        let mut bytes = vec![b'a'; 8193];
        bytes[8192] = 0;
        assert_eq!(bounded_home(&bytes, bytes.as_ptr() as usize).unwrap().len(), 8192);
        bytes[8192] = b'a';
        assert_eq!(bounded_home(&bytes, bytes.as_ptr() as usize), Err(Refused::HomeBound));
        assert_eq!(bounded_home(&bytes, bytes.as_ptr() as usize + bytes.len()), Err(Refused::HomePointer));
        let invalid = [255, 0];
        assert_eq!(bounded_home(&invalid, invalid.as_ptr() as usize), Err(Refused::Utf8));
        let empty = [0];
        assert_eq!(bounded_home(&empty, empty.as_ptr() as usize), Ok(String::new()));
    }
}
