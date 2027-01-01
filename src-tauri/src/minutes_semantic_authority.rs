//! Read-only candidate minutes user proof and shared native routing helpers.
//! No numeric descriptor, cached flag, producer role or caller JSON is authority.
use serde::de::{DeserializeSeed, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::{cell::Cell, fmt, path::Path};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Refused;
pub const REFUSAL_CODE: &str = "minutes_semantics_refused";
type Result<T> = std::result::Result<T, Refused>;
const MIB: u64 = 1024 * 1024;
const STAGE: &str = ".minutes-publication-v2";
const MEMBERS: [(&str, u64); 4] = [
    ("minutes.docx", 64 * MIB),
    ("minutes-bilingual.docx", 64 * MIB),
    ("minutes-extraction.v1.json", 8 * MIB),
    ("minutes.json", MIB),
];

pub fn is_minutes_member(member: &str) -> bool {
    ["minutes.docx", "minutes-bilingual.docx"].contains(&member)
}

/// Actual requested-page helper. Legacy retains file-existence availability;
/// candidate errors never fall back to existence or cached display metadata.
#[cfg(not(windows))]
pub fn minutes_available_at(base: &Path, session: &str) -> bool {
    match verify_at(base, session) {
        Ok(Dispatch::Legacy) => base.join(session).join("minutes.docx").is_file(),
        #[cfg(unix)]
        Ok(Dispatch::Candidate(proof)) => proof.fence().is_ok(),
        Err(Refused) => false,
    }
}

/// Shared production routing, with OS mechanics supplied solely by commands.
/// OS failures preserve their original error; only proof failures emit the fixed
/// content-free refusal. Genuine legacy calls the same original path opener.
#[cfg(unix)]
pub fn route_minutes_open_at<T>(
    base: &Path,
    session: &str,
    member: &str,
    opener: impl FnOnce(&Path) -> std::result::Result<T, String>,
) -> std::result::Result<T, String> {
    let path = base.join(session).join(member);
    let mut opener = Some(opener);
    match with_verified_member_at(base, session, member, |_| {
        Ok(opener.take().expect("single callback")(&path))
    }) {
        Ok(Some(outcome)) => outcome,
        Ok(None) => opener.take().expect("legacy callback")(&path),
        Err(Refused) => Err(REFUSAL_CODE.into()),
    }
}

#[cfg(not(any(unix, windows)))]
pub fn route_minutes_open_at<T>(
    _: &Path,
    _: &str,
    _: &str,
    _: impl FnOnce(&Path) -> std::result::Result<T, String>,
) -> std::result::Result<T, String> {
    Err(REFUSAL_CODE.into())
}

// A streaming visitor rejects duplicate fields before insertion. Containers and
// scalar values count against the bound; serde rejects nonfinite/overflow floats.
struct Seed<'a> {
    nodes: &'a Cell<usize>,
    maximum: usize,
    depth: usize,
}
impl<'de> DeserializeSeed<'de> for Seed<'_> {
    type Value = Value;
    fn deserialize<D: serde::Deserializer<'de>>(
        self,
        d: D,
    ) -> std::result::Result<Value, D::Error> {
        let n = self
            .nodes
            .get()
            .checked_add(1)
            .ok_or_else(|| serde::de::Error::custom("nodes"))?;
        if n > self.maximum || self.depth > 64 {
            return Err(serde::de::Error::custom("bound"));
        }
        self.nodes.set(n);
        d.deserialize_any(self)
    }
}
impl<'de> Visitor<'de> for Seed<'_> {
    type Value = Value;
    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("finite unique JSON")
    }
    fn visit_bool<E: serde::de::Error>(self, v: bool) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_i64<E: serde::de::Error>(self, v: i64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_u64<E: serde::de::Error>(self, v: u64) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_f64<E: serde::de::Error>(self, v: f64) -> std::result::Result<Value, E> {
        serde_json::Number::from_f64(v)
            .map(Value::Number)
            .ok_or_else(|| E::custom("nonfinite"))
    }
    fn visit_str<E: serde::de::Error>(self, v: &str) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_string<E: serde::de::Error>(self, v: String) -> std::result::Result<Value, E> {
        Ok(v.into())
    }
    fn visit_unit<E: serde::de::Error>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_none<E: serde::de::Error>(self) -> std::result::Result<Value, E> {
        Ok(Value::Null)
    }
    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Value, A::Error> {
        let mut out = Vec::new();
        while let Some(v) = a.next_element_seed(Seed {
            nodes: self.nodes,
            maximum: self.maximum,
            depth: self.depth + 1,
        })? {
            out.push(v);
        }
        Ok(Value::Array(out))
    }
    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Value, A::Error> {
        let mut out = Map::new();
        while let Some(k) = a.next_key::<String>()? {
            if out.contains_key(&k) {
                return Err(serde::de::Error::custom("duplicate"));
            }
            let v = a.next_value_seed(Seed {
                nodes: self.nodes,
                maximum: self.maximum,
                depth: self.depth + 1,
            })?;
            out.insert(k, v);
        }
        Ok(Value::Object(out))
    }
}
fn decode(raw: &[u8], maximum: usize) -> Result<Value> {
    let nodes = Cell::new(0);
    let mut d = serde_json::Deserializer::from_slice(raw);
    let value = Seed {
        nodes: &nodes,
        maximum,
        depth: 0,
    }
    .deserialize(&mut d)
    .map_err(|_| Refused)?;
    d.end().map_err(|_| Refused)?;
    Ok(value)
}
/// Fixed core JSON DATA entry point; grants no schema or IO authority.
pub(crate) fn decode_core_authority_json(raw: &[u8]) -> Result<Value> {
    decode(raw, 100_000)
}
fn object(v: &Value) -> Result<&Map<String, Value>> {
    v.as_object().ok_or(Refused)
}
fn exact(v: &Value, keys: &[&str]) -> Result<()> {
    let m = object(v)?;
    if m.len() != keys.len() || keys.iter().any(|k| !m.contains_key(*k)) {
        Err(Refused)
    } else {
        Ok(())
    }
}
fn string(v: &Value) -> Result<&str> {
    v.as_str().ok_or(Refused)
}
fn number(v: &Value) -> Result<u64> {
    v.as_u64().ok_or(Refused)
}
fn require(b: bool) -> Result<()> {
    if b {
        Ok(())
    } else {
        Err(Refused)
    }
}
fn digest(v: &Value) -> Result<&str> {
    let s = string(v)?;
    require(
        s.len() == 64
            && s.bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
    )?;
    Ok(s)
}
fn canonical_uuid(v: &Value) -> Result<&str> {
    let s = string(v)?;
    require(
        uuid::Uuid::parse_str(s)
            .map(|u| u.to_string() == s)
            .unwrap_or(false),
    )?;
    Ok(s)
}

#[cfg(unix)]
mod io {
    use super::*;
    use std::{
        ffi::CString,
        fs::{File, Metadata},
        io::Read,
        os::{
            fd::{AsRawFd, FromRawFd},
            unix::fs::MetadataExt,
        },
    };
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(super) struct Identity(pub [i128; 8]);
    pub(super) fn identity(m: &Metadata) -> Identity {
        Identity([
            m.dev() as i128,
            m.ino() as i128,
            m.mode() as i128,
            m.size() as i128,
            m.mtime() as i128 * 1_000_000_000 + m.mtime_nsec() as i128,
            m.ctime() as i128 * 1_000_000_000 + m.ctime_nsec() as i128,
            m.nlink() as i128,
            m.uid() as i128,
        ])
    }
    pub(super) fn as_json(i: &Identity) -> Value {
        Value::Array(
            i.0.iter()
                .map(|n| {
                    if *n >= 0 {
                        Value::from(*n as u64)
                    } else {
                        Value::from(*n as i64)
                    }
                })
                .collect(),
        )
    }
    fn cname(s: &str) -> Result<CString> {
        require(!s.is_empty() && s != "." && s != ".." && !s.contains('/') && s.len() <= 255)?;
        CString::new(s).map_err(|_| Refused)
    }
    fn directory(parent: Option<&File>, name: &str) -> Result<File> {
        let c = if parent.is_none() {
            CString::new("/").unwrap()
        } else {
            cname(name)?
        };
        let fd = unsafe {
            libc::openat(
                parent.map(|f| f.as_raw_fd()).unwrap_or(libc::AT_FDCWD),
                c.as_ptr(),
                libc::O_RDONLY
                    | libc::O_DIRECTORY
                    | libc::O_NOFOLLOW
                    | libc::O_NONBLOCK
                    | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            return Err(Refused);
        }
        Ok(unsafe { File::from_raw_fd(fd) })
    }
    fn named(parent: &File, name: &str) -> std::io::Result<Identity> {
        let c = CString::new(name).map_err(|_| std::io::Error::from_raw_os_error(libc::EINVAL))?;
        let mut s: libc::stat = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::fstatat(
                parent.as_raw_fd(),
                c.as_ptr(),
                &mut s,
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } != 0
        {
            return Err(std::io::Error::last_os_error());
        }
        #[cfg(target_os = "macos")]
        let (mt, ct) = (
            s.st_mtime as i128 * 1_000_000_000 + s.st_mtime_nsec as i128,
            s.st_ctime as i128 * 1_000_000_000 + s.st_ctime_nsec as i128,
        );
        #[cfg(not(target_os = "macos"))]
        let (mt, ct) = (
            s.st_mtime as i128 * 1_000_000_000 + s.st_mtime_nsec as i128,
            s.st_ctime as i128 * 1_000_000_000 + s.st_ctime_nsec as i128,
        );
        Ok(Identity([
            s.st_dev as i128,
            s.st_ino as i128,
            s.st_mode as i128,
            s.st_size as i128,
            mt,
            ct,
            s.st_nlink as i128,
            s.st_uid as i128,
        ]))
    }
    fn dir_match(a: &Identity, b: &Identity) -> bool {
        [0, 1, 2, 7].iter().all(|i| a.0[*i] == b.0[*i])
    }
    pub(super) struct Tree {
        pub dirs: Vec<File>,
        names: Vec<String>,
        parents: Vec<usize>,
        initial: Vec<Identity>,
    }
    impl Tree {
        pub fn open(base: &Path, session: &str) -> Result<Self> {
            let path = base.to_str().ok_or(Refused)?;
            require(path.starts_with('/') && path.len() <= 4096)?;
            let parts: Vec<_> = if path == "/" {
                vec![]
            } else {
                path[1..].split('/').collect()
            };
            require(parts.len() < 64)?;
            let mut tree = Self {
                dirs: vec![],
                names: vec![],
                parents: vec![],
                initial: vec![],
            };
            let root = directory(None, "/")?;
            tree.initial
                .push(identity(&root.metadata().map_err(|_| Refused)?));
            tree.dirs.push(root);
            for part in parts.into_iter().chain(std::iter::once(session)) {
                tree.push(part, false)?;
            }
            tree.fence()?;
            Ok(tree)
        }
        pub fn push(&mut self, name: &str, private: bool) -> Result<usize> {
            self.push_at(self.dirs.len() - 1, name, private)
        }
        pub fn push_at(&mut self, parent: usize, name: &str, private: bool) -> Result<usize> {
            require(self.dirs.len() < 98)?;
            let f = directory(Some(&self.dirs[parent]), name)?;
            let i = identity(&f.metadata().map_err(|_| Refused)?);
            require(named(&self.dirs[parent], name).map_err(|_| Refused)? == i)?;
            self.initial.push(i);
            self.names.push(name.to_owned());
            self.parents.push(parent);
            self.dirs.push(f);
            let index = self.dirs.len() - 1;
            if private {
                self.private(index)?;
            }
            Ok(index)
        }
        pub fn parent(&self, index: usize) -> Result<usize> {
            index.checked_sub(1).map(|i| self.parents[i]).ok_or(Refused)
        }
        pub fn private(&self, index: usize) -> Result<()> {
            let i = &self.initial[index];
            require(i.0[2] & 0o7777 == 0o700 && i.0[7] == unsafe { libc::geteuid() } as i128)
        }
        pub fn fence(&self) -> Result<()> {
            for (index, f) in self.dirs.iter().enumerate() {
                require(dir_match(
                    &self.initial[index],
                    &identity(&f.metadata().map_err(|_| Refused)?),
                ))?;
                if index > 0 {
                    require(dir_match(
                        &self.initial[index],
                        &named(&self.dirs[self.parents[index - 1]], &self.names[index - 1])
                            .map_err(|_| Refused)?,
                    ))?;
                }
            }
            Ok(())
        }
    }
    /// Streaming enumeration from a retained directory. The independent open
    /// description avoids changing the authority descriptor's offset.
    pub(super) fn entries(tree: &Tree, parent: usize, maximum: usize) -> Result<Vec<String>> {
        let fd = unsafe {
            libc::openat(
                tree.dirs[parent].as_raw_fd(),
                c".".as_ptr(),
                libc::O_RDONLY
                    | libc::O_DIRECTORY
                    | libc::O_NOFOLLOW
                    | libc::O_NONBLOCK
                    | libc::O_CLOEXEC,
            )
        };
        require(fd >= 0)?;
        let stream = unsafe { libc::fdopendir(fd) };
        if stream.is_null() {
            unsafe {
                libc::close(fd);
            }
            return Err(Refused);
        }
        struct Stream(*mut libc::DIR);
        impl Drop for Stream {
            fn drop(&mut self) {
                unsafe {
                    libc::closedir(self.0);
                }
            }
        }
        let stream = Stream(stream);
        let mut names = Vec::new();
        loop {
            #[cfg(target_os = "macos")]
            let errno = unsafe { libc::__error() };
            #[cfg(not(target_os = "macos"))]
            let errno = unsafe { libc::__errno_location() };
            unsafe {
                *errno = 0;
            }
            let entry = unsafe { libc::readdir(stream.0) };
            if entry.is_null() {
                require(unsafe { *errno } == 0)?;
                return Ok(names);
            }
            let name = unsafe { std::ffi::CStr::from_ptr((*entry).d_name.as_ptr()) }
                .to_str()
                .map_err(|_| Refused)?;
            if name == "." || name == ".." {
                continue;
            }
            require(names.len() < maximum)?;
            names.push(name.to_owned());
        }
    }
    pub(super) struct Member {
        pub file: File,
        pub before: Identity,
        pub hash: String,
        pub bytes: Vec<u8>,
        pub parent: usize,
        pub name: String,
    }
    pub(super) fn member(
        tree: &Tree,
        parent: usize,
        name: &str,
        limit: u64,
        content: bool,
        private: bool,
    ) -> Result<Option<Member>> {
        let c = cname(name)?;
        let fd = unsafe {
            libc::openat(
                tree.dirs[parent].as_raw_fd(),
                c.as_ptr(),
                libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_NONBLOCK | libc::O_CLOEXEC,
            )
        };
        if fd < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::ENOENT) {
                return Ok(None);
            }
            return Err(Refused);
        }
        let mut file = unsafe { File::from_raw_fd(fd) };
        let m = file.metadata().map_err(|_| Refused)?;
        require(m.is_file() && m.nlink() == 1 && m.size() <= limit)?;
        if private {
            require(m.mode() & 0o7777 == 0o600 && m.uid() == unsafe { libc::geteuid() })?;
        }
        let before = identity(&m);
        let mut hash = Sha256::new();
        let mut bytes = Vec::new();
        let mut remain = m.size();
        let mut block = [0u8; 65536];
        while remain > 0 {
            let take = remain.min(block.len() as u64) as usize;
            let n = file.read(&mut block[..take]).map_err(|_| Refused)?;
            require(n > 0)?;
            hash.update(&block[..n]);
            if content {
                bytes.extend_from_slice(&block[..n]);
            }
            remain -= n as u64;
        }
        let member = Member {
            file,
            before,
            hash: format!("{:x}", hash.finalize()),
            bytes,
            parent,
            name: name.into(),
        };
        member.fence(tree)?;
        Ok(Some(member))
    }
    impl Member {
        pub fn fence(&self, tree: &Tree) -> Result<()> {
            require(identity(&self.file.metadata().map_err(|_| Refused)?) == self.before)?;
            require(named(&tree.dirs[self.parent], &self.name).map_err(|_| Refused)? == self.before)
        }
    }
    pub(super) fn absent(tree: &Tree, parent: usize, name: &str) -> Result<()> {
        match named(&tree.dirs[parent], name) {
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => Ok(()),
            _ => Err(Refused),
        }
    }
    pub(super) fn observation(tree: &Tree, parent: usize, name: &str) -> Result<Option<Identity>> {
        match named(&tree.dirs[parent], name) {
            Ok(i) => Ok(Some(i)),
            Err(e) if e.raw_os_error() == Some(libc::ENOENT) => Ok(None),
            _ => Err(Refused),
        }
    }
}

#[cfg(unix)]
pub struct VerifiedMinutes {
    tree: io::Tree,
    root: usize,
    members: Vec<io::Member>,
    absent: Vec<(usize, String)>,
    terminals: Vec<(usize, io::Identity)>,
}
#[cfg(unix)]
impl VerifiedMinutes {
    /// Rechecks retained and named authority; never invokes an OS opener.
    pub fn fence(&self) -> Result<()> {
        self.tree.fence()?;
        for m in &self.members {
            m.fence(&self.tree)?;
        }
        for (p, n) in &self.absent {
            io::absent(&self.tree, *p, n)?;
        }
        for (p, i) in &self.terminals {
            require(io::identity(&self.tree.dirs[*p].metadata().map_err(|_| Refused)?) == *i)?;
        }
        Ok(())
    }
}
#[cfg(unix)]
pub enum Dispatch {
    Legacy,
    Candidate(VerifiedMinutes),
}

#[cfg(unix)]
struct Proof {
    tree: io::Tree,
    members: Vec<io::Member>,
    absent: Vec<(usize, String)>,
    terminals: Vec<(usize, io::Identity)>,
}
#[cfg(unix)]
impl Proof {
    fn read(
        &mut self,
        p: usize,
        n: &str,
        limit: u64,
        content: bool,
        private: bool,
    ) -> Result<Option<usize>> {
        match io::member(&self.tree, p, n, limit, content, private)? {
            Some(m) => {
                self.members.push(m);
                Ok(Some(self.members.len() - 1))
            }
            None => {
                self.absent.push((p, n.into()));
                Ok(None)
            }
        }
    }
    fn needed(&mut self, p: usize, n: &str, limit: u64, content: bool) -> Result<usize> {
        self.read(p, n, limit, content, true)?.ok_or(Refused)
    }
    fn json(&mut self, p: usize, n: &str) -> Result<Value> {
        let i = self.needed(p, n, MIB, true)?;
        decode_core_authority_json(&self.members[i].bytes)
    }
}

/// Own lexical base plus one session component. Absolute aliases/dot components
/// refuse; caller must not canonicalize an untrusted incoming path to bypass this.
#[cfg(unix)]
pub fn verify_at(base: &Path, session: &str) -> Result<Dispatch> {
    let tree = io::Tree::open(base, session)?;
    let root = tree.dirs.len() - 1;
    let mut p = Proof {
        tree,
        members: vec![],
        absent: vec![],
        terminals: vec![],
    };
    let signals = ["capture-sparse-v3.session", ".session-output-budget.lock"];
    let observed = signals
        .iter()
        .map(|n| io::observation(&p.tree, root, n))
        .collect::<Result<Vec<_>>>()?;
    let signal = observed.iter().any(Option::is_some);
    let state_index = p.read(root, "session.json", MIB, true, false)?;
    let state = match state_index {
        Some(i) => decode_core_authority_json(&p.members[i].bytes)?,
        None => {
            require(!signal)?;
            p.tree.fence()?;
            for (d, n) in &p.absent {
                io::absent(&p.tree, *d, n)?;
            }
            for (n, i) in signals.iter().zip(&observed) {
                require(io::observation(&p.tree, root, n)? == *i)?;
            }
            return Ok(Dispatch::Legacy);
        }
    };
    object(&state)?;
    if state["capture_authority_backend"] != "sparse_segmented_v3" {
        require(!signal)?;
        p.tree.fence()?;
        p.members[state_index.ok_or(Refused)?].fence(&p.tree)?;
        for (n, i) in signals.iter().zip(&observed) {
            require(io::observation(&p.tree, root, n)? == *i)?;
        }
        return Ok(Dispatch::Legacy);
    }
    // Python dispatch parity: extension alone is not a new backend signal.
    let si = state_index.ok_or(Refused)?;
    let sm = &p.members[si].before;
    p.tree.private(root)?;
    require(sm.0[2] & 0o7777 == 0o600 && sm.0[7] == unsafe { libc::geteuid() } as i128)?;
    require(canonical_uuid(&state["session_id"])? == session)?;
    canonical_uuid(&state["recorder_incarnation"])?;
    require(state["post_jobs"]["minutes"] == "complete")?;
    let ri = io::identity(&p.tree.dirs[root].metadata().map_err(|_| Refused)?);
    policy(&state)?;
    let ext = &state["capture_minutes_budget_extension"];
    exact(
        ext,
        &[
            "schema",
            "session_id",
            "recorder_incarnation",
            "request_role",
            "request_id",
            "generation_sha256",
            "root_identity",
            "canonical_max_bytes",
            "external_max_bytes",
            "external_plan_sha256",
        ],
    )?;
    require(
        ext["schema"] == "malbit.minutes-resource-extension.v1"
            && ext["session_id"] == state["session_id"]
            && ext["recorder_incarnation"] == state["recorder_incarnation"]
            && ext["request_role"] == "explicit_minutes_postjob",
    )?;
    let request = digest(&ext["request_id"])?;
    require(
        ext["generation_sha256"] == request
            && ext["root_identity"] == serde_json::json!([ri.0[0] as u64, ri.0[1] as u64])
            && number(&ext["canonical_max_bytes"])? == 128 * MIB
            && number(&ext["external_max_bytes"])? == 128 * MIB,
    )?;
    digest(&ext["external_plan_sha256"])?;
    let registry = p.json(root, ".output-stage-claims.json")?;
    exact(
        &registry,
        &["schema", "session_id", "recorder_incarnation", "stages"],
    )?;
    require(
        registry["schema"] == "malbit.session-output-stages.v1"
            && registry["session_id"] == state["session_id"]
            && registry["recorder_incarnation"] == state["recorder_incarnation"],
    )?;
    let stages = resolve_claims(&mut p, root, &registry["stages"])?;
    let (claim, stage_index) = stages.get(STAGE).ok_or(Refused)?;
    require(
        claim.get("semantic_invalidation").is_none() && claim["minutes_request_id"] == request,
    )?;
    exact(
        claim,
        &[
            "device",
            "inode",
            "maximum_bytes",
            "minutes_request_id",
            "publication_receipts",
        ],
    )?;
    let stage = (*stage_index).ok_or(Refused)?;
    let ti = io::identity(&p.tree.dirs[stage].metadata().map_err(|_| Refused)?);
    require(
        number(&claim["device"])? == ti.0[0] as u64 && number(&claim["inode"])? == ti.0[1] as u64,
    )?;
    let intent = p.json(stage, "intent.json")?;
    let a = &intent["authority"];
    require(
        number(&intent["schema"])? == 2
            && intent["phase"] == "computed"
            && intent["generation_sha256"] == request
            && a["session_id"] == state["session_id"]
            && a["session_directory_identity"]
                == serde_json::json!([ri.0[0] as u64, ri.0[1] as u64, ri.0[2] as u64]),
    )?;
    object(&a["state"])?;
    object(&a["sources"])?;
    require(a["state"]["created_at"] == state["created_at"])?;
    let mut selected = "transcript.txt";
    let mut transcript = None;
    if let Some(mi) = p.read(root, "archive_manifest.json", 32 * MIB, true, true)? {
        let manifest = decode(&p.members[mi].bytes, 1_000_000)?;
        if let Some(ai) = p.read(root, "transcript_archive.txt", 256 * MIB, false, true)? {
            if let (Some(count), Some(rows)) = (
                manifest["utterance_count"].as_u64(),
                manifest["utterances"].as_array(),
            ) {
                if manifest["schema_version"] == 1
                    && rows.len() as u64 == count
                    && rows.iter().all(Value::is_object)
                    && p.members[mi].before.0[4] >= p.members[ai].before.0[4]
                {
                    selected = "transcript_archive.txt";
                    transcript = Some(ai);
                }
            }
        }
    }
    let transcript = match transcript {
        Some(i) => i,
        None => p.needed(root, "transcript.txt", 256 * MIB, false)?,
    };
    let utterances = p.read(root, "utterances.jsonl", 256 * MIB, false, true)?;
    source(
        &a["sources"]["transcript"],
        selected,
        Some(&p.members[transcript]),
    )?;
    source(
        &a["sources"]["utterances"],
        "utterances.jsonl",
        utterances.map(|i| &p.members[i]),
    )?;
    let receipts = &claim["publication_receipts"];
    publication_receipts(receipts, request, claim)?;
    exact(&receipts["canonical"], &MEMBERS.map(|(n, _)| n))?;
    exact(
        &intent["outputs"],
        &["english", "bilingual", "artifact", "status"],
    )?;
    for (name, limit) in MEMBERS {
        let rows: Vec<_> = object(&intent["outputs"])?
            .values()
            .filter(|v| v["canonical"] == name)
            .collect();
        require(rows.len() == 1)?;
        let row = rows[0];
        let receipt = &receipts["canonical"][name];
        canonical(receipt, name, limit, request)?;
        require(
            receipt["phase"] == "published"
                && receipt["source_size"] == row["size"]
                && receipt["source_sha256"] == row["sha256"],
        )?;
        let staged = p.needed(stage, name, limit, false)?;
        let actual = p.needed(root, name, limit, false)?;
        for (index, prefix) in [(staged, "source"), (actual, "scratch")] {
            let m = &p.members[index];
            require(
                number(&receipt[&format!("{prefix}_device")])? == m.before.0[0] as u64
                    && number(&receipt[&format!("{prefix}_inode")])? == m.before.0[1] as u64
                    && number(&receipt[&format!("{prefix}_uid")])? == m.before.0[7] as u64
                    && number(&receipt["source_size"])? == m.before.0[3] as u64
                    && receipt["source_sha256"] == m.hash,
            )?;
        }
    }
    p.terminals.extend([(root, ri), (stage, ti)]);
    let proof = VerifiedMinutes {
        tree: p.tree,
        root,
        members: p.members,
        absent: p.absent,
        terminals: p.terminals,
    };
    proof.fence()?;
    Ok(Dispatch::Candidate(proof))
}

/// Pure dispatch boundary for a future production adapter. The callback receives
/// a proof-held readonly endpoint, not caller-supplied descriptor authority.
/// Legacy returns None without invoking it; the legacy adapter is kept separate.
/// This function neither invokes OS APIs nor reveals folders.
#[cfg(unix)]
pub fn with_verified_member_at<T>(
    base: &Path,
    session: &str,
    member: &str,
    callback: impl FnOnce(&std::fs::File) -> Result<T>,
) -> Result<Option<T>> {
    require(is_minutes_member(member))?;
    match verify_at(base, session)? {
        Dispatch::Legacy => Ok(None),
        Dispatch::Candidate(proof) => {
            #[cfg(test)]
            tests::guard_cut();
            proof.fence()?;
            let endpoint = proof
                .members
                .iter()
                .find(|m| m.parent == proof.root && m.name == member)
                .ok_or(Refused)?;
            callback(&endpoint.file).map(Some)
        }
    }
}

fn policy(state: &Value) -> Result<()> {
    let p = &state["capture_output_budget_policy"];
    exact(
        p,
        &[
            "schema",
            "session_id",
            "recorder_incarnation",
            "limits",
            "save_clips_requested",
        ],
    )?;
    require(
        p["schema"] == "malbit.session-output-budget.v1"
            && p["session_id"] == state["session_id"]
            && p["recorder_incarnation"] == state["recorder_incarnation"]
            && p["save_clips_requested"].is_boolean(),
    )?;
    exact(&p["limits"], &["journal", "clip", "temporary", "control"])?;
    for (k, l) in [
        ("journal", 64 * MIB),
        ("clip", 128 * MIB),
        ("temporary", 64 * MIB),
        ("control", MIB),
    ] {
        require(number(&p["limits"][k])? <= l)?;
    }
    Ok(())
}
fn stage_name(n: &str) -> bool {
    if [
        STAGE,
        ".diarization-publication-v1",
        ".diarization-publication-corrupt-v1",
        ".archive-publication-v1",
        ".archive-publication-corrupt-v1",
    ]
    .contains(&n)
    {
        return true;
    }
    [
        ".minutes-work-",
        ".minutes-publication-stale-",
        ".minutes-publication-corrupt-",
        ".diarization-work-",
        ".archive-work-",
    ]
    .iter()
    .any(|prefix| {
        n.strip_prefix(prefix)
            .map(|s| {
                s.len() == 32
                    && s.bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            })
            .unwrap_or(false)
    })
}
fn nonce(n: &str) -> bool {
    n.len() == 32
        && n.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[cfg(unix)]
fn bound_directory(p: &mut Proof, parent: usize, name: &str, row: &Value) -> Result<usize> {
    let index = p.tree.push_at(parent, name, true)?;
    let i = io::identity(&p.tree.dirs[index].metadata().map_err(|_| Refused)?);
    require(number(&row["device"])? == i.0[0] as u64 && number(&row["inode"])? == i.0[1] as u64)?;
    Ok(index)
}

/// Pure normalized observations only. No claim is saved, adopted or released.
#[cfg(unix)]
fn resolve_claims(
    p: &mut Proof,
    root: usize,
    raw: &Value,
) -> Result<std::collections::BTreeMap<String, (Value, Option<usize>)>> {
    let rows = object(raw)?;
    require(rows.len() <= 32)?;
    let mut resolved = std::collections::BTreeMap::new();
    let mut namespace = None;
    let ri = io::identity(&p.tree.dirs[root].metadata().map_err(|_| Refused)?);
    for (name, row) in rows {
        validate_claim(name, row)?;
        let mut normalized = object(row)?.clone();
        let mut active = name.as_str();
        let mut parent = root;
        let mut entry = name.as_str();
        let mut installed = true;
        if let Some(declaration) = row.get("prepared") {
            exact(
                declaration,
                &[
                    "root_device",
                    "root_inode",
                    "parent_device",
                    "parent_inode",
                    "nonce",
                ],
            )?;
            require(
                number(&declaration["root_device"])? == ri.0[0] as u64
                    && number(&declaration["root_inode"])? == ri.0[1] as u64,
            )?;
            let token = declaration["nonce"].as_str().ok_or(Refused)?;
            require(nonce(token))?;
            let ns = match namespace {
                Some(i) => i,
                None => {
                    let ancestor = p.tree.parent(root)?;
                    let i = p
                        .tree
                        .push_at(ancestor, ".malbit-output-prepares-v1", true)?;
                    let identity = io::identity(&p.tree.dirs[i].metadata().map_err(|_| Refused)?);
                    require(identity.0[0] == ri.0[0])?;
                    require(
                        io::entries(&p.tree, i, 33)?
                            .iter()
                            .all(|n| n == ".prepare.lock" || nonce(n)),
                    )?;
                    p.terminals.push((i, identity));
                    namespace = Some(i);
                    i
                }
            };
            let ni = io::identity(&p.tree.dirs[ns].metadata().map_err(|_| Refused)?);
            require(
                number(&declaration["parent_device"])? == ni.0[0] as u64
                    && number(&declaration["parent_inode"])? == ni.0[1] as u64,
            )?;
            let root_endpoint = io::observation(&p.tree, root, name)?;
            let nonce_endpoint = io::observation(&p.tree, ns, token)?;
            require(root_endpoint.is_some() != nonce_endpoint.is_some())?;
            if root_endpoint.is_some() {
                p.absent.push((ns, token.into()));
                normalized.remove("prepared");
            } else {
                p.absent.push((root, name.clone()));
                parent = ns;
                entry = token;
                installed = false;
            }
        } else if let Some(target) = row.get("rename_to") {
            let target = target.as_str().ok_or(Refused)?;
            require(
                stage_name(target)
                    && target != name
                    && target.starts_with(".minutes-") == name.starts_with(".minutes-"),
            )?;
            let old = io::observation(&p.tree, root, name)?;
            let new = io::observation(&p.tree, root, target)?;
            require(old.is_some() != new.is_some())?;
            if new.is_some() {
                active = target;
                entry = target;
                p.absent.push((root, name.clone()));
            } else {
                p.absent.push((root, target.into()));
            }
            normalized.remove("rename_to");
        } else if let Some(deleting) = row.get("deleting") {
            require(deleting == &Value::Bool(true))?;
            if io::observation(&p.tree, root, name)?.is_none() {
                p.absent.push((root, name.clone()));
                continue;
            }
        }
        let index = bound_directory(p, parent, entry, row)?;
        if !installed {
            let before = io::identity(&p.tree.dirs[index].metadata().map_err(|_| Refused)?);
            require(io::entries(&p.tree, index, 0)?.is_empty())?;
            require(io::identity(&p.tree.dirs[index].metadata().map_err(|_| Refused)?) == before)?;
            p.terminals.push((index, before));
        }
        require(
            resolved
                .insert(
                    active.to_owned(),
                    (Value::Object(normalized), installed.then_some(index)),
                )
                .is_none(),
        )?;
    }
    Ok(resolved)
}

fn validate_claim(n: &str, v: &Value) -> Result<()> {
    require(stage_name(n))?;
    let m = object(v)?;
    require(m.keys().all(|k| {
        [
            "device",
            "inode",
            "maximum_bytes",
            "minutes_request_id",
            "publication_receipts",
            "semantic_invalidation",
            "prepared",
            "rename_to",
            "deleting",
        ]
        .contains(&k.as_str())
    }))?;
    require(
        ["prepared", "rename_to", "deleting"]
            .iter()
            .filter(|k| m.contains_key(**k))
            .count()
            <= 1,
    )?;
    for k in ["device", "inode", "maximum_bytes"] {
        number(&v[k])?;
    }
    if n.starts_with(".minutes-") {
        let request = digest(&v["minutes_request_id"])?;
        if let Some(receipts) = m.get("publication_receipts") {
            publication_receipts(receipts, request, v)?;
            let rows = object(&receipts["canonical"])?;
            require(rows.len() <= 4)?;
            for (name, r) in rows {
                let limit = MEMBERS.iter().find(|(n, _)| *n == name).ok_or(Refused)?.1;
                canonical(r, name, limit, request)?;
            }
        }
        if let Some(negative) = m.get("semantic_invalidation") {
            exact(
                negative,
                &[
                    "schema",
                    "request_id",
                    "reason",
                    "computed_intent_sha256",
                    "source_authority_sha256",
                ],
            )?;
            require(
                negative["schema"] == "malbit.minutes-semantic-invalidation.v1"
                    && negative["request_id"] == request
                    && negative["reason"] == "source_revalidation_failed",
            )?;
            digest(&negative["computed_intent_sha256"])?;
            digest(&negative["source_authority_sha256"])?;
        }
    } else {
        require(
            !m.contains_key("minutes_request_id")
                && !m.contains_key("publication_receipts")
                && !m.contains_key("semantic_invalidation"),
        )?;
    }
    Ok(())
}
#[cfg(unix)]
fn source(v: &Value, name: &str, m: Option<&io::Member>) -> Result<()> {
    object(v)?;
    require(v["filename"] == name)?;
    match m {
        Some(m) => require(v["sha256"] == m.hash && v["identity"] == io::as_json(&m.before)),
        None => require(v["sha256"].is_null() && v["identity"].is_null()),
    }
}
fn canonical(v: &Value, name: &str, limit: u64, request: &str) -> Result<()> {
    exact(
        v,
        &[
            "request_id",
            "source_name",
            "source_device",
            "source_inode",
            "source_uid",
            "source_size",
            "source_sha256",
            "scratch_name",
            "scratch_device",
            "scratch_inode",
            "scratch_uid",
            "original_authority",
            "phase",
        ],
    )?;
    require(
        v["request_id"] == request
            && v["source_name"] == name
            && v["scratch_name"] == format!("{name}.tmp")
            && v["original_authority"].is_null()
            && ["copying", "published"].contains(&string(&v["phase"])?),
    )?;
    for k in [
        "source_device",
        "source_inode",
        "source_uid",
        "source_size",
        "scratch_device",
        "scratch_inode",
        "scratch_uid",
    ] {
        number(&v[k])?;
    }
    require(number(&v["source_size"])? <= limit)?;
    digest(&v["source_sha256"])?;
    Ok(())
}
fn external(v: &Value, request: &str) -> Result<()> {
    let rows = object(v)?;
    require(rows.len() <= 2)?;
    for (name, r) in rows {
        let role = match name.as_str() {
            "external-minutes.docx" => "english",
            "external-minutes-bilingual.docx" => "bilingual",
            _ => return Err(Refused),
        };
        exact(
            r,
            &[
                "request_id",
                "source_name",
                "source_device",
                "source_inode",
                "source_uid",
                "source_size",
                "source_sha256",
                "destination",
                "destination_parent_identity",
                "external_plan_sha256",
                "owned_row_sha256",
                "ownership_token",
                "phase",
            ],
        )?;
        require(
            r["request_id"] == request
                && r["source_name"] == *name
                && ["prepared", "linked", "published"].contains(&string(&r["phase"])?),
        )?;
        for k in ["source_device", "source_inode", "source_uid", "source_size"] {
            number(&r[k])?;
        }
        require(number(&r["source_size"])? <= 64 * MIB)?;
        let ids = r["destination_parent_identity"].as_array().ok_or(Refused)?;
        require(ids.len() == 2)?;
        for id in ids {
            number(id)?;
        }
        for k in [
            "source_sha256",
            "external_plan_sha256",
            "owned_row_sha256",
            "ownership_token",
        ] {
            digest(&r[k])?;
        }
        require(
            r["ownership_token"]
                == format!(
                    "{:x}",
                    Sha256::digest(format!("{request}:{role}").as_bytes())
                ),
        )?;
        let destination = string(&r["destination"])?;
        require(destination.starts_with('/') && !destination.contains('\0'))?;
        let parts: Vec<_> = destination[1..].split('/').collect();
        require(
            !parts.is_empty()
                && parts.len() <= 32
                && parts
                    .iter()
                    .all(|s| !s.is_empty() && *s != "." && *s != ".." && s.len() <= 255),
        )?;
    }
    Ok(())
}

fn publication_receipts(receipts: &Value, request: &str, claim: &Value) -> Result<()> {
    let Some(directory) = receipts.get("directory") else {
        exact(receipts, &["schema", "canonical", "external"])?;
        require(receipts["schema"] == "malbit.minutes-publication-receipts.v1")?;
        return external(&receipts["external"], request);
    };
    exact(receipts, &["schema", "canonical", "external", "directory"])?;
    require(receipts["schema"] == "malbit.minutes-publication-receipts.v1")?;
    let flat = directory["schema"] == "malbit.minutes-prepared-flat-root.v1";
    let mut fields = vec![
        "schema",
        "request",
        "prepared",
        "child",
        "prepare_parent",
        "export_parent",
        "stage",
        "directory",
    ];
    if flat {
        fields.push("descendants");
    }
    exact(directory, &fields)?;
    require(
        (flat || directory["schema"] == "malbit.minutes-prepared-directory.v1")
            && directory["request"] == request,
    )?;
    require(nonce(string(&directory["prepared"])?))?;
    let child = string(&directory["child"])?;
    require(
        valid_directory_component(child)
            && (flat || !child.starts_with('.') && !child.contains('\\')),
    )?;
    let mut components = vec![child];
    let mut raw_identities: Vec<_> = ["prepare_parent", "export_parent", "stage", "directory"]
        .into_iter()
        .map(|field| &directory[field])
        .collect();
    if flat {
        let descendants = directory["descendants"].as_array().ok_or(Refused)?;
        require(descendants.len() < 32)?;
        for descendant in descendants {
            let entry = descendant.as_array().ok_or(Refused)?;
            require(entry.len() == 2)?;
            let name = string(&entry[0])?;
            require(valid_directory_component(name))?;
            components.push(name);
            raw_identities.push(&entry[1]);
        }
    }
    let mut identities = Vec::new();
    for identity in raw_identities {
        let values = identity.as_array().ok_or(Refused)?;
        require(values.len() == 3)?;
        let (device, inode) = (number(&values[0])?, number(&values[1])?);
        let born = string(&values[2])?;
        require(
            born.len() == 16
                && born
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
        )?;
        let time = f64::from_bits(u64::from_str_radix(born, 16).map_err(|_| Refused)?);
        require(inode > 0 && time.is_finite() && time > 0.0)?;
        require(
            identities
                .iter()
                .all(|&(other_device, other_inode)| other_device == device && other_inode != inode),
        )?;
        identities.push((device, inode));
    }
    require(identities[2] == (number(&claim["device"])?, number(&claim["inode"])?))?;
    external(&receipts["external"], request)?;
    let (device, inode) = *identities.last().ok_or(Refused)?;
    for row in object(&receipts["external"])?.values() {
        let destination = string(&row["destination"])?;
        let parent = destination.rsplit_once('/').ok_or(Refused)?.0;
        require(
            parent
                .rsplit('/')
                .take(components.len())
                .eq(components.iter().rev().copied())
                && row["destination_parent_identity"] == serde_json::json!([device, inode]),
        )?;
    }
    Ok(())
}

fn valid_directory_component(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !matches!(name, "." | "..")
        && !name.contains('/')
        && !name.chars().any(char::is_control)
}

#[cfg(windows)]
#[path = "platform/windows/minutes_open.rs"]
mod windows_open;

#[cfg(windows)]
pub fn minutes_available_at(base: &Path, session: &str) -> bool {
    windows_open::with_verified(base, session, "minutes.docx", |_| ()).is_ok()
}

#[cfg(windows)]
pub fn route_minutes_open_at<T>(
    base: &Path,
    session: &str,
    member: &str,
    opener: impl FnOnce(&Path) -> std::result::Result<T, String>,
) -> std::result::Result<T, String> {
    windows_open::with_verified(base, session, member, opener)
        .map_err(|_| REFUSAL_CODE.to_string())?
}

#[cfg(not(any(unix, windows)))]
pub enum Dispatch {
    Legacy,
}
#[cfg(not(any(unix, windows)))]
pub fn verify_at(_: &Path, _: &str) -> Result<Dispatch> {
    Err(Refused)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepared_directory_receipt_matches_its_stage_and_request() {
        let request = "a".repeat(64);
        let mut claim = serde_json::json!({
            "device": 1,
            "inode": 5,
            "maximum_bytes": 4096,
            "minutes_request_id": request,
            "publication_receipts": {
                "schema": "malbit.minutes-publication-receipts.v1",
                "canonical": {},
                "external": {},
                "directory": {
                    "schema": "malbit.minutes-prepared-directory.v1",
                    "request": request,
                    "prepared": "a".repeat(32),
                    "child": "Synthetic meeting",
                    "prepare_parent": [1, 2, "41dabcde12340000"],
                    "export_parent": [1, 3, "41dabcde12350000"],
                    "stage": [1, 5, "41dabcde12360000"],
                    "directory": [1, 4, "41dabcde12370000"]
                }
            }
        });
        assert!(validate_claim(STAGE, &claim).is_ok());
        claim["inode"] = 6.into();
        assert_eq!(validate_claim(STAGE, &claim), Err(Refused));
        claim["inode"] = 5.into();
        claim["publication_receipts"]["directory"]["child"] = "../foreign".into();
        assert_eq!(validate_claim(STAGE, &claim), Err(Refused));
        let directory = &mut claim["publication_receipts"]["directory"];
        directory["child"] = ".deliverables".into();
        directory["schema"] = "malbit.minutes-prepared-flat-root.v1".into();
        directory["descendants"] = serde_json::json!([["2026", [1, 6, "41dabcde12390000"]]]);
        assert!(validate_claim(STAGE, &claim).is_ok());
        let directory = &mut claim["publication_receipts"]["directory"];
        directory["descendants"][0][1][1] = 4.into();
        assert_eq!(validate_claim(STAGE, &claim), Err(Refused));
        claim["publication_receipts"]
            .as_object_mut()
            .unwrap()
            .remove("directory");
        assert!(validate_claim(STAGE, &claim).is_ok());
    }

    thread_local! {static GUARD_CUT:std::cell::RefCell<Option<Box<dyn FnOnce()>>> = std::cell::RefCell::new(None);}
    pub(super) fn guard_cut() {
        GUARD_CUT.with(|slot| {
            if let Some(cut) = slot.borrow_mut().take() {
                cut();
            }
        });
    }
    #[cfg(unix)]
    fn mutate_owned_fixture(base: &Path, session: &str, cut: &str) {
        use std::{io::Write, os::unix::fs::PermissionsExt};
        assert!(base
            .to_str()
            .unwrap()
            .starts_with("/private/tmp/malbit-native-minutes-fixture."));
        let root = base.join(session);
        match cut {
            "source" => {
                let mut f = std::fs::OpenOptions::new()
                    .append(true)
                    .open(root.join("transcript.txt"))
                    .unwrap();
                f.write_all(b"\nchanged owned synthetic source\n").unwrap();
            }
            "parent" => {
                let path = root.join("session.json");
                let mut state: Value =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                state["post_jobs"]["minutes"] = "deferred".into();
                std::fs::write(path, serde_json::to_vec(&state).unwrap()).unwrap();
            }
            "stage" => {
                std::fs::rename(root.join(STAGE), root.join(".retained-stage-original")).unwrap()
            }
            "ancestor" => {
                let retained = base.with_file_name(format!(
                    "{}.retained",
                    base.file_name().unwrap().to_str().unwrap()
                ));
                std::fs::rename(base, retained).unwrap();
                std::fs::create_dir(base).unwrap();
                std::fs::set_permissions(base, std::fs::Permissions::from_mode(0o700)).unwrap();
            }
            "prepare_counterpart"
            | "rename_counterpart"
            | "prepare_bytes"
            | "prepare_namespace" => {
                let registry: Value = serde_json::from_slice(
                    &std::fs::read(root.join(".output-stage-claims.json")).unwrap(),
                )
                .unwrap();
                let name = format!(".archive-work-{}", "c".repeat(32));
                let row = &registry["stages"][&name];
                let namespace = base.join(".malbit-output-prepares-v1");
                if cut == "prepare_namespace" {
                    std::fs::rename(&namespace, base.join("retained-original-prepare-namespace"))
                        .unwrap();
                    std::fs::create_dir(&namespace).unwrap();
                    std::fs::set_permissions(&namespace, std::fs::Permissions::from_mode(0o700))
                        .unwrap();
                } else if cut == "prepare_bytes" {
                    let token = row["prepared"]["nonce"].as_str().unwrap();
                    std::fs::write(
                        namespace.join(token).join("retained-uncertain-bytes"),
                        b"owned synthetic bytes",
                    )
                    .unwrap();
                } else {
                    let target = if cut == "prepare_counterpart" {
                        name.as_str()
                    } else {
                        row["rename_to"].as_str().unwrap()
                    };
                    let path = root.join(target);
                    std::fs::create_dir(&path).unwrap();
                    std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o700)).unwrap();
                }
            }
            _ => panic!("unknown owned cut"),
        }
    }
    #[test]
    fn strict_json() {
        assert!(decode_core_authority_json(br#"{"a":1,"a":2}"#).is_err());
        assert!(decode_core_authority_json(b"1e999").is_err());
        assert!(decode(b"[1,2,3]", 3).is_err());
    }
    #[test]
    fn finite_receipt_numbers() {
        let r = serde_json::json!({"source_size":true});
        assert!(number(&r["source_size"]).is_err());
    }
    #[test]
    fn exact_minutes_members() {
        for name in ["minutes.docx", "minutes-bilingual.docx"] {
            assert!(is_minutes_member(name));
        }
        for name in [
            "minutes.json",
            "../minutes.docx",
            "summary.txt",
            "",
            "minutes.docx.tmp",
        ] {
            assert!(!is_minutes_member(name));
        }
    }
    #[cfg(unix)]
    #[test]
    #[ignore = "requires explicit owned synthetic fixture and bounded supervisor"]
    fn actual_synthetic_fixture() {
        // Explicit owned fixture path supplied only by the offline test harness;
        // no environment switch changes any production admission/dispatch logic.
        let base = std::env::var_os("MALBIT_NATIVE_MINUTES_FIXTURE_BASE").expect("explicit base");
        let session = std::env::var("MALBIT_NATIVE_MINUTES_FIXTURE_SESSION").expect("session");
        let expected = std::env::var("MALBIT_NATIVE_MINUTES_EXPECT").expect("explicit result");
        let available = minutes_available_at(Path::new(&base), &session);
        assert_eq!(
            available,
            match expected.as_str() {
                "refused" if std::env::var_os("MALBIT_NATIVE_MINUTES_CUT").is_some() => true,
                "candidate" => true,
                "legacy" => Path::new(&base)
                    .join(&session)
                    .join("minutes.docx")
                    .is_file(),
                "refused" => false,
                _ => panic!("expectation"),
            }
        );
        let result = verify_at(Path::new(&base), &session);
        if let Ok(cut) = std::env::var("MALBIT_NATIVE_MINUTES_CUT") {
            let proof = match result {
                Ok(Dispatch::Candidate(p)) => p,
                _ => panic!("positive required before cut"),
            };
            let phase = std::env::var("MALBIT_NATIVE_MINUTES_CUT_PHASE").expect("cut phase");
            if phase == "retained" {
                mutate_owned_fixture(Path::new(&base), &session, &cut);
                assert_eq!(proof.fence(), Err(Refused));
            } else {
                assert_eq!(phase, "guard");
                let owned_base = std::path::PathBuf::from(&base);
                let owned_session = session.clone();
                GUARD_CUT.with(|slot| {
                    *slot.borrow_mut() = Some(Box::new(move || {
                        mutate_owned_fixture(&owned_base, &owned_session, &cut)
                    }))
                });
            }
            let mut calls = 0;
            assert_eq!(
                route_minutes_open_at(Path::new(&base), &session, "minutes.docx", |_| {
                    calls += 1;
                    Ok(())
                }),
                Err(REFUSAL_CODE.into())
            );
            assert_eq!(calls, 0);
            return;
        }
        match (expected.as_str(), result) {
            ("candidate", Ok(Dispatch::Candidate(p))) => p.fence().unwrap(),
            ("legacy", Ok(Dispatch::Legacy)) => (),
            ("refused", Err(Refused)) => (),
            _ => panic!("unexpected proof result"),
        }
        let mut calls = 0;
        let member =
            std::env::var("MALBIT_NATIVE_MINUTES_MEMBER").unwrap_or_else(|_| "minutes.docx".into());
        let dispatch = with_verified_member_at(Path::new(&base), &session, &member, |file| {
            calls += 1;
            require(file.metadata().map_err(|_| Refused)?.is_file())?;
            Ok(())
        });
        match expected.as_str() {
            "candidate" => {
                assert_eq!(dispatch, Ok(Some(())));
                assert_eq!(calls, 1);
            }
            "legacy" => {
                assert_eq!(dispatch, Ok(None));
                assert_eq!(calls, 0);
            }
            "refused" => {
                assert_eq!(dispatch, Err(Refused));
                assert_eq!(calls, 0);
            }
            _ => panic!("expectation"),
        }
        let mut route_calls = 0;
        let routed = route_minutes_open_at(Path::new(&base), &session, &member, |path| {
            route_calls += 1;
            assert_eq!(path, Path::new(&base).join(&session).join(&member));
            Ok("recorded".to_string())
        });
        if expected == "refused" {
            assert_eq!(routed, Err(REFUSAL_CODE.into()));
            assert_eq!(route_calls, 0);
        } else {
            assert_eq!(routed, Ok("recorded".into()));
            assert_eq!(route_calls, 1);
        }
        if expected != "refused" {
            assert_eq!(
                route_minutes_open_at(Path::new(&base), &session, &member, |_| Err::<(), _>(
                    "synthetic OS failure".into()
                )),
                Err("synthetic OS failure".into())
            );
        }
    }
}
