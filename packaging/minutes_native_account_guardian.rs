//! Unregistered closed Guardian candidate. Parent authenticates bundle origin.
//! Wire: SCM 'L', nonce[8], request frame; then 'X'/EOF cancels/releases.
//! Reply: 'R', nonce[8], response frame; cleanup proof 'K', nonce[8].
//! K is terminal ACK: parent fences while LIVE before X, then requires K+EOF+reap.
//! K is only direct fixed Reader cleanup/source-fence proof, not arbitrary tree.
#[cfg(target_os = "macos")]
mod darwin {
    use std::fs::{File, Metadata, OpenOptions};
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::fs::{FileExt, MetadataExt, OpenOptionsExt};
    use std::os::unix::net::UnixStream;
    use std::process::{Child, Command, Stdio};
    use std::time::{Duration, Instant};
    use super::super::{minutes_native_account_custody, minutes_native_account_protocol};
    extern "C" { fn fcntl(fd: i32, operation: i32, ...) -> i32; }
    fn refused() -> std::io::Error { std::io::Error::new(std::io::ErrorKind::InvalidData, "guardian refused") }
    fn exact(channel:&UnixStream,mut data:&mut[u8],deadline:Instant)->std::io::Result<()> {
        while !data.is_empty(){
            let remaining=deadline.checked_duration_since(Instant::now()).filter(|d|!d.is_zero()).ok_or_else(refused)?;
            channel.set_read_timeout(Some(remaining))?;
            match minutes_native_account_custody::read_plain(channel,data){
                Ok(0)=>return Err(refused()),Ok(n)=>data=&mut data[n..],
                Err(e)if e.kind()==std::io::ErrorKind::Interrupted=>{},Err(e)=>return Err(e),
            }
        }Ok(())
    }
    fn emit(channel:&mut UnixStream,mut data:&[u8],deadline:Instant)->std::io::Result<()> {
        channel.set_nonblocking(true)?;
        while !data.is_empty(){
            if Instant::now()>=deadline{return Err(refused());}
            match channel.write(data){Ok(0)=>return Err(refused()),Ok(n)=>data=&data[n..],
                Err(e)if e.kind()==std::io::ErrorKind::WouldBlock=>std::thread::sleep(Duration::from_millis(2)),
                Err(e)if e.kind()==std::io::ErrorKind::Interrupted=>{},Err(e)=>return Err(e)}
        }Ok(())
    }
    fn cleaned(channel:&mut UnixStream,source:&Source,nonce:&[u8;8])->std::io::Result<()> {
        source.fence()?;
        let mut proof=[0u8;9];proof[0]=b'K';proof[1..].copy_from_slice(nonce);
        emit(channel,&proof,Instant::now()+Duration::from_secs(2))?;
        // X is final release, and parent must close its write direction. Reject
        // queued trailing bytes/ancillary; K alone never permits parent release.
        channel.set_nonblocking(false)?;
        channel.set_read_timeout(Some(Duration::from_secs(2)))?;
        let mut trailing=[0u8;1];
        if minutes_native_account_custody::read_plain(channel,&mut trailing)?!=0{return Err(refused());}
        source.fence()
    }
    fn generation(m: &Metadata) -> (u64,u64,u64,i64,i64,i64,i64,u32,u64) {
        (m.dev(),m.ino(),m.len(),m.mtime(),m.mtime_nsec(),m.ctime(),m.ctime_nsec(),m.mode(),m.nlink())
    }
    struct Source { held: File, named: File, path: std::path::PathBuf, epoch: Metadata }
    impl Source {
        fn acquire(held: File) -> std::io::Result<Self> {
            let path = std::env::current_exe()?;
            let named = OpenOptions::new().read(true).custom_flags(0x100 | 4).open(&path)?;
            let epoch = held.metadata()?;
            if !epoch.is_file() || epoch.nlink()!=1 || epoch.len()==0 || epoch.len()>16*1024*1024
                || epoch.mode() & 0o111 == 0 || epoch.mode() & 0o6000 != 0 { return Err(refused()); }
            let source = Self { held, named, path, epoch };
            source.fence()?;
            Ok(source)
        }
        fn fence(&self) -> std::io::Result<()> {
            if generation(&self.epoch)!=generation(&self.held.metadata()?)
                || generation(&self.epoch)!=generation(&self.named.metadata()?)
                || generation(&self.epoch)!=generation(&std::fs::symlink_metadata(&self.path)?) {
                return Err(refused());
            }
            let mut left=[0u8;8192]; let mut right=[0u8;8192]; let mut offset=0;
            while offset < self.epoch.len() {
                let size=(self.epoch.len()-offset).min(8192) as usize;
                self.held.read_exact_at(&mut left[..size],offset)?;
                self.named.read_exact_at(&mut right[..size],offset)?;
                if left[..size]!=right[..size] { return Err(refused()); }
                offset+=size as u64;
            }
            if generation(&self.epoch)!=generation(&self.held.metadata()?)
                || generation(&self.epoch)!=generation(&self.named.metadata()?)
                || generation(&self.epoch)!=generation(&std::fs::symlink_metadata(&self.path)?) { return Err(refused()); }
            Ok(())
        }
    }
    fn nonblocking(fd:i32)->std::io::Result<()> {
        let flags=unsafe{fcntl(fd,3)};
        if flags<0 || unsafe{fcntl(fd,4,flags|4)}<0 { return Err(std::io::Error::last_os_error()); }
        Ok(())
    }
    fn drain(input:&mut impl Read, out:&mut Vec<u8>, cap:usize)->std::io::Result<bool> {
        let mut bytes=[0u8;1024];
        loop { match input.read(&mut bytes) {
            Ok(0)=>return Ok(true),
            Ok(n)=>{if n>cap.saturating_sub(out.len()){return Err(refused());} out.extend(&bytes[..n]);},
            Err(e) if e.kind()==std::io::ErrorKind::WouldBlock=>return Ok(false),
            Err(e) if e.kind()==std::io::ErrorKind::Interrupted=>continue,
            Err(e)=>return Err(e),
        }}
    }
    // No numeric group/PID operations. Child::kill only BEFORE consuming reap.
    fn cancel(child:&mut Child, reaped:&mut bool, deadline:Instant)->std::io::Result<()> {
        if *reaped {return Ok(());}
        child.kill()?;
        loop {if child.try_wait()?.is_some(){*reaped=true;return Ok(());}
            if Instant::now()>=deadline{return Err(refused());}
            std::thread::sleep(Duration::from_millis(2));}
    }
    pub(super) fn run(fd:i32)->std::io::Result<()> {
        minutes_native_account_custody::endpoint(fd)?;
        let mut channel=unsafe{UnixStream::from_raw_fd(fd)};
        channel.local_addr()?; channel.peer_addr()?;
        let flags=unsafe{fcntl(fd,1)};
        if flags<0 || unsafe{fcntl(fd,2,flags|1)}<0 {return Err(refused());}
        channel.set_read_timeout(Some(Duration::from_secs(2)))?;
        channel.set_write_timeout(Some(Duration::from_secs(2)))?;
        super::super::minutes_native_account_process::guardian_signals()?;
        let request_deadline=Instant::now()+Duration::from_secs(2);
        let held=minutes_native_account_custody::receive(&channel)?;
        let source=Source::acquire(held)?;
        let mut nonce=[0u8;8]; exact(&channel,&mut nonce,request_deadline)?;
        let mut header=[0u8;4]; exact(&channel,&mut header,request_deadline)?;
        let length=u32::from_be_bytes(header)as usize;
        if length==0||length>1024{return Err(refused());}
        let mut request=header.to_vec(); request.resize(length+4,0);
        exact(&channel,&mut request[4..],request_deadline)?;
        minutes_native_account_protocol::parse_framed_request(&request).map_err(|_|refused())?;
        channel.set_nonblocking(true)?;
        let mut control=[0u8;1];
        match minutes_native_account_custody::read_plain(&channel,&mut control) {
            Ok(0)=>{source.fence()?;return Err(refused());}, // No peer remains for CLEANED.
            Ok(_)=>{if control[0]==b'X'{return cleaned(&mut channel,&source,&nonce);}return Err(refused());},
            Err(e)if e.kind()==std::io::ErrorKind::WouldBlock=>{},
            Err(e)=>return Err(e),
        }
        source.fence()?;
        let mut child=Command::new(&source.path).arg("--malbit-account-reader").env_clear()
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
        let mut reaped=false;
        let mut ownership_unknown=false;
        let mut cancelled=false;
        let mut peer_alive=true;
        let deadline=Instant::now()+Duration::from_secs(2);
        let result=(|| {
            source.fence()?;
            let mut input=child.stdin.take().ok_or_else(refused)?;
            nonblocking(input.as_raw_fd())?;
            // <=1028 bytes; a WouldBlock/short-write refuses, then owned cleanup.
            input.write_all(&request)?; drop(input);
            let mut stdout=child.stdout.take().ok_or_else(refused)?;
            let mut stderr=child.stderr.take().ok_or_else(refused)?;
            nonblocking(stdout.as_raw_fd())?;nonblocking(stderr.as_raw_fd())?;
            let mut response=Vec::new();let mut diagnostics=Vec::new();
            let(mut out_eof,mut err_eof)=(false,false);let mut status=None;
            loop {
                out_eof=out_eof||drain(&mut stdout,&mut response,8196)?;
                err_eof=err_eof||drain(&mut stderr,&mut diagnostics,4096)?;
                if !reaped {match child.try_wait(){Ok(Some(value))=>{reaped=true;status=Some(value);},Ok(None)=>{},Err(e)=>{ownership_unknown=true;return Err(e);}}}
                if reaped&&out_eof&&err_eof {break;}
                match minutes_native_account_custody::read_plain(&channel,&mut control){
                    Ok(0)=>{cancelled=true;peer_alive=false;return Err(refused());},
                    Ok(1)=>{cancelled=control[0]==b'X';return Err(refused());},
                    Err(e)if e.kind()==std::io::ErrorKind::WouldBlock=>{},Err(e)=>return Err(e),_=>return Err(refused())}
                if Instant::now()>=deadline{return Err(refused());}
                std::thread::sleep(Duration::from_millis(2));
            }
            if !status.ok_or_else(refused)?.success()||!diagnostics.is_empty()||response.len()<4{return Err(refused());}
            let size=u32::from_be_bytes(response[..4].try_into().unwrap())as usize;
            if size==0||size>8192||response.len()!=size+4{return Err(refused());}
            source.fence()?;
            let mut message=Vec::with_capacity(response.len()+9);message.push(b'R');message.extend(nonce);message.extend(response);
            emit(&mut channel,&message,Instant::now()+Duration::from_secs(2))?;
            channel.set_nonblocking(false)?;
            channel.set_read_timeout(Some(Duration::from_secs(2)))?;
            // Stay LIVE while parent validates response and its own source fence.
            match minutes_native_account_custody::read_plain(&channel,&mut control){Ok(0)=>{source.fence()?;return Err(refused());},Ok(1)if control[0]==b'X'=>{},_=>return Err(refused())}
            cleaned(&mut channel,&source,&nonce)
        })();
        if result.is_err()&&!reaped {
            // Separate finite cleanup reserve, no unanchored group signals.
            if ownership_unknown || cancel(&mut child,&mut reaped,Instant::now()+Duration::from_secs(2)).is_err() {
                // Do not fabricate CLEANED or voluntarily abandon a live reader.
                // Remain an owned LIVE quarantine until direct child can reap.
                loop {match child.try_wait(){Ok(Some(_))=>{reaped=true;break;},_=>std::thread::sleep(Duration::from_millis(20))}}
            }
        }
        if cancelled&&reaped&&peer_alive&&!ownership_unknown {
            return cleaned(&mut channel,&source,&nonce);
        }
        result
    }
}
#[cfg(target_os = "macos")]
pub(super) use darwin::run;
