//! Unregistered Darwin private-channel FD transport, not a trust-root producer.
//! Parent supplies its actually retained launcher through owned socketpair.
#[cfg(target_os = "macos")]
mod darwin {
    use std::ffi::{c_int, c_void};
    use std::fs::File;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::net::UnixStream;
    #[repr(C)] struct Iovec { base: *mut c_void, len: usize }
    #[repr(C)] struct Message {
        name: *mut c_void, name_len: u32, iov: *mut Iovec, iov_len: c_int,
        control: *mut c_void, control_len: u32, flags: c_int,
    }
    extern "C" {
        fn recvmsg(fd: c_int, message: *mut Message, flags: c_int) -> isize;
        fn fcntl(fd: c_int, operation: c_int, ...) -> c_int;
        fn getsockopt(fd:c_int,level:c_int,option:c_int,value:*mut c_void,length:*mut u32)->c_int;
        fn getsockname(fd:c_int,address:*mut c_void,length:*mut u32)->c_int;
        fn getpeername(fd:c_int,address:*mut c_void,length:*mut u32)->c_int;
    }
    const _: () = assert!(std::mem::size_of::<Message>() == 48);
    const _: () = assert!(std::mem::size_of::<Iovec>() == 16);
    pub(super) fn endpoint(fd:i32)->std::io::Result<()> {
        let mut kind=0i32;let mut length=4u32;
        if unsafe{getsockopt(fd,0xffff,0x1008,(&mut kind as *mut i32).cast(),&mut length)}<0
            || length!=4 || kind!=1 {return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"endpoint refused"));}
        for peer in [false,true] {
            let mut address=[0u8;128];let mut size=128u32;
            let result=unsafe{if peer {getpeername(fd,address.as_mut_ptr().cast(),&mut size)}
                else{getsockname(fd,address.as_mut_ptr().cast(),&mut size)}};
            if result<0||size<2||size>128||address[1]!=1{return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"endpoint refused"));}
        }
        Ok(())
    }
    fn packet(stream: &UnixStream, data:&mut[u8]) -> std::io::Result<(usize,Vec<OwnedFd>)> {
        if data.is_empty()||data.len()>1024{return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput,"frame refused"));}
        let mut iov = Iovec { base: data.as_mut_ptr().cast(), len: data.len() };
        let mut control = [0usize; 8]; // aligned 64-byte finite ancillary capacity
        let mut message = Message { name: std::ptr::null_mut(), name_len: 0,
            iov: &mut iov, iov_len: 1, control: control.as_mut_ptr().cast(),
            control_len: 64, flags: 0 };
        let count = unsafe { recvmsg(stream.as_raw_fd(), &mut message, 0) };
        if count < 0 { return Err(std::io::Error::last_os_error()); }
        let bytes = unsafe { std::slice::from_raw_parts(control.as_ptr().cast::<u8>(), 64) };
        let length = (message.control_len as usize).min(bytes.len());
        let mut at = 0;
        let mut owned = Vec::<OwnedFd>::new();
        let mut invalid = count as usize > data.len() || message.flags & 0x30 != 0
            || message.control_len > 64;
        while at + 12 <= length {
            let u32_at = |offset| u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap());
            let declared = u32_at(at) as usize;
            let level = u32_at(at + 4);
            let kind = u32_at(at + 8);
            if declared < 12 { invalid = true; break; }
            let available = declared.min(length - at);
            if level == 0xffff && kind == 1 {
                // Adopt every complete delivered right BEFORE any rejection.
                for part in bytes[at + 12..at + available].chunks_exact(4) {
                    let fd = i32::from_ne_bytes(part.try_into().unwrap());
                    if fd < 0 { invalid = true; continue; }
                    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
                    let flags = unsafe { fcntl(fd.as_raw_fd(), 1) };
                    if flags < 0 || unsafe { fcntl(fd.as_raw_fd(), 2, flags | 1) } < 0 {
                        invalid = true;
                    }
                    owned.push(fd);
                }
                if (available - 12) % 4 != 0 { invalid = true; }
            } else { invalid = true; }
            if declared > length - at { invalid = true; break; }
            at += (declared + 3) & !3; // Darwin CMSG alignment32, not pointer width
        }
        if at < length && bytes[at..length].iter().any(|byte| *byte != 0) { invalid = true; }
        if invalid {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "custody refused"));
        }
        Ok((count as usize,owned))
    }
    pub(super) fn read_plain(stream:&UnixStream,data:&mut[u8])->std::io::Result<usize> {
        let(count,owned)=packet(stream,data)?;
        if !owned.is_empty(){return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"late custody refused"));}
        Ok(count)
    }
    pub(super) fn receive(stream: &UnixStream) -> std::io::Result<File> {
        endpoint(stream.as_raw_fd())?;
        let mut byte=[0u8;1];let(count,mut owned)=packet(stream,&mut byte)?;
        if count!=1||byte[0]!=b'L'||owned.len()!=1{return Err(std::io::Error::new(std::io::ErrorKind::InvalidData,"custody refused"));}
        let file = File::from(owned.pop().unwrap());
        let flags = unsafe { fcntl(file.as_raw_fd(), 3) };
        if flags < 0 || flags & 3 != 0 || !file.metadata()?.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "custody refused"));
        }
        Ok(file)
    }
}
#[cfg(target_os = "macos")]
pub(super) use darwin::{receive,read_plain,endpoint};
