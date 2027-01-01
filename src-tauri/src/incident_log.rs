//! Content-free, bounded capture-incident ledger shared with the Python sidecar.
//!
//! The file is operational metadata, never an application log: every string
//! is a short machine token and session identity is retained only when it is a
//! canonical UUID. Diagnostics exports parse and re-serialize this schema so a
//! locally modified line can never smuggle meeting content into a support ZIP.

use std::fs::{self, OpenOptions};
use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::thread;
use std::time::Duration;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::paths::application_support_dir;

const INCIDENT_FILE: &str = "capture-incidents.jsonl";
const INCIDENT_MAX_BYTES: u64 = 1024 * 1024;
const INCIDENT_BACKUPS: usize = 2;
const INCIDENT_LINE_MAX_BYTES: usize = 2048;
const INCIDENT_LOCK_WAIT: Duration = Duration::from_millis(250);
const INCIDENT_STALE_LOCK: Duration = Duration::from_secs(30);
static INCIDENT_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct CaptureIncident {
    pub(crate) schema_version: u8,
    pub(crate) ts_unix_ms: u64,
    pub(crate) event: String,
    pub(crate) outcome: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) session_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) stream_epoch: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) next_stream_epoch: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) restart_budget_before: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) restart_budget_after: Option<u32>,
}

impl CaptureIncident {
    pub(crate) fn new(event: &str, outcome: &str) -> Self {
        Self {
            schema_version: 1,
            ts_unix_ms: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_millis().min(u128::from(u64::MAX)) as u64)
                .unwrap_or(0),
            event: safe_token(event, "unknown"),
            outcome: safe_token(outcome, "unknown"),
            source: None,
            session_id: None,
            stream_epoch: None,
            next_stream_epoch: None,
            code: None,
            reason: None,
            restart_budget_before: None,
            restart_budget_after: None,
        }
    }

    pub(crate) fn source(mut self, source: &str) -> Self {
        self.source = Some(safe_token(source, "unknown"));
        self
    }

    pub(crate) fn session(mut self, session_id: Option<&str>) -> Self {
        self.session_id = session_id
            .and_then(|value| uuid::Uuid::parse_str(value).ok())
            .map(|value| value.to_string());
        self
    }

    pub(crate) fn epochs(mut self, current: u64, next: Option<u64>) -> Self {
        self.stream_epoch = Some(current);
        self.next_stream_epoch = next;
        self
    }

    pub(crate) fn error(mut self, code: i32, reason: &str) -> Self {
        self.code = Some(code);
        self.reason = Some(safe_token(reason, "redacted-noncanonical-reason"));
        self
    }

    pub(crate) fn restart_budget(mut self, before: u32, after: u32) -> Self {
        self.restart_budget_before = Some(before);
        self.restart_budget_after = Some(after);
        self
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub(crate) struct IncidentLedgerSummary {
    pub(crate) files: usize,
    pub(crate) rows: usize,
    pub(crate) malformed_rows: usize,
}

fn safe_token(value: &str, fallback: &str) -> String {
    let candidate = value.trim().to_ascii_lowercase();
    let valid = !candidate.is_empty()
        && candidate.len() <= 80
        && candidate.bytes().enumerate().all(|(index, byte)| {
            byte.is_ascii_lowercase()
                || byte.is_ascii_digit()
                || (index > 0 && matches!(byte, b'.' | b'_' | b'-'))
        });
    if valid {
        candidate
    } else {
        fallback.to_string()
    }
}

fn incident_path(root: &Path) -> PathBuf {
    root.join("logs").join(INCIDENT_FILE)
}

fn rotated_path(path: &Path, index: usize) -> PathBuf {
    path.with_file_name(format!("capture-incidents.{index}.jsonl"))
}

fn incident_paths(root: &Path) -> Vec<PathBuf> {
    let path = incident_path(root);
    let mut paths = (1..=INCIDENT_BACKUPS)
        .rev()
        .map(|index| rotated_path(&path, index))
        .collect::<Vec<_>>();
    paths.push(path);
    paths
}

fn secure_logs_dir(path: &Path) -> std::io::Result<()> {
    fs::create_dir_all(path)?;
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(std::io::Error::other(
            "incident log parent is not a real directory",
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

struct ProcessLock(PathBuf);

impl Drop for ProcessLock {
    fn drop(&mut self) {
        let _ = fs::remove_dir(&self.0);
    }
}

fn acquire_process_lock(directory: &Path) -> std::io::Result<ProcessLock> {
    let path = directory.join("capture-incidents.lock");
    let deadline = std::time::Instant::now() + INCIDENT_LOCK_WAIT;
    loop {
        match fs::create_dir(&path) {
            Ok(()) => return Ok(ProcessLock(path)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let stale = fs::metadata(&path)
                    .and_then(|metadata| metadata.modified())
                    .and_then(|modified| modified.elapsed().map_err(std::io::Error::other))
                    .is_ok_and(|age| age > INCIDENT_STALE_LOCK);
                if stale && fs::remove_dir(&path).is_ok() {
                    continue;
                }
                if std::time::Instant::now() >= deadline {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::WouldBlock,
                        "incident ledger is busy",
                    ));
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(error) => return Err(error),
        }
    }
}

fn rotate_if_needed(path: &Path, incoming: u64, max_bytes: u64) -> std::io::Result<()> {
    let current = match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err(std::io::Error::other(
                "incident ledger is not a regular file",
            ));
        }
        Ok(metadata) => metadata.len(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    if current.saturating_add(incoming) <= max_bytes {
        return Ok(());
    }
    for index in (1..=INCIDENT_BACKUPS).rev() {
        let source = if index == 1 {
            path.to_path_buf()
        } else {
            rotated_path(path, index - 1)
        };
        let destination = rotated_path(path, index);
        match replace_rotated_file(&source, &destination) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

#[cfg(target_os = "windows")]
fn replace_rotated_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt as _;
    use windows::core::PCWSTR;
    use windows::Win32::Storage::FileSystem::{
        MoveFileExW, MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH,
    };

    let source_wide = source
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    let destination_wide = destination
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect::<Vec<_>>();
    unsafe {
        MoveFileExW(
            PCWSTR(source_wide.as_ptr()),
            PCWSTR(destination_wide.as_ptr()),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    }
    .map_err(|error| std::io::Error::other(error.to_string()))
}

#[cfg(not(target_os = "windows"))]
fn replace_rotated_file(source: &Path, destination: &Path) -> std::io::Result<()> {
    fs::rename(source, destination)
}

fn normalize_incident(mut incident: CaptureIncident) -> Option<CaptureIncident> {
    if incident.schema_version != 1 {
        return None;
    }
    incident.event = safe_token(&incident.event, "unknown");
    incident.outcome = safe_token(&incident.outcome, "unknown");
    incident.source = incident.source.map(|value| safe_token(&value, "unknown"));
    incident.session_id = incident
        .session_id
        .and_then(|value| uuid::Uuid::parse_str(&value).ok())
        .map(|value| value.to_string());
    incident.reason = incident
        .reason
        .map(|value| safe_token(&value, "redacted-noncanonical-reason"));
    Some(incident)
}

fn append_at(root: &Path, incident: &CaptureIncident, max_bytes: u64) -> std::io::Result<()> {
    let lock = INCIDENT_LOCK.get_or_init(|| Mutex::new(()));
    let _guard = lock
        .lock()
        .map_err(|_| std::io::Error::other("incident lock poisoned"))?;
    let path = incident_path(root);
    let parent = path
        .parent()
        .ok_or_else(|| std::io::Error::other("incident path has no parent"))?;
    secure_logs_dir(parent)?;
    let _process_lock = acquire_process_lock(parent)?;
    let mut line = serde_json::to_vec(incident).map_err(std::io::Error::other)?;
    line.push(b'\n');
    if line.len() > INCIDENT_LINE_MAX_BYTES {
        return Err(std::io::Error::other("incident row exceeds schema bound"));
    }
    rotate_if_needed(&path, line.len() as u64, max_bytes)?;
    let mut options = OpenOptions::new();
    options.create(true).append(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = options.open(path)?;
    file.write_all(&line)?;
    file.sync_data()
}

/// Best-effort by design: an unwritable diagnostics ledger cannot stop audio.
pub(crate) fn record_capture_incident(incident: CaptureIncident) {
    let Some(root) = application_support_dir() else {
        return;
    };
    if let Err(error) = append_at(&root, &incident, INCIDENT_MAX_BYTES) {
        eprintln!("[tauri] could not append content-free capture incident: {error}");
    }
}

fn read_valid_incidents(root: &Path) -> (Vec<CaptureIncident>, IncidentLedgerSummary) {
    let mut incidents = Vec::new();
    let mut summary = IncidentLedgerSummary::default();
    let Some(logs_directory) = incident_path(root).parent().map(Path::to_path_buf) else {
        summary.malformed_rows += 1;
        return (incidents, summary);
    };
    if !logs_directory.exists() {
        return (incidents, summary);
    }
    let lock = INCIDENT_LOCK.get_or_init(|| Mutex::new(()));
    let Ok(_guard) = lock.lock() else {
        summary.malformed_rows += 1;
        return (incidents, summary);
    };
    if secure_logs_dir(&logs_directory).is_err() {
        summary.malformed_rows += 1;
        return (incidents, summary);
    }
    let Ok(_process_lock) = acquire_process_lock(&logs_directory) else {
        summary.malformed_rows += 1;
        return (incidents, summary);
    };
    for path in incident_paths(root) {
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata)
                if metadata.file_type().is_symlink()
                    || !metadata.is_file()
                    || metadata.len()
                        > INCIDENT_MAX_BYTES.saturating_add(INCIDENT_LINE_MAX_BYTES as u64) =>
            {
                summary.malformed_rows += 1;
                continue;
            }
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                summary.malformed_rows += 1;
                continue;
            }
        };
        debug_assert!(metadata.is_file());
        let mut options = OpenOptions::new();
        options.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
        }
        let file = match options.open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(_) => {
                summary.malformed_rows += 1;
                continue;
            }
        };
        summary.files += 1;
        for line in BufReader::new(file).lines().take(20_000) {
            let incident = line
                .ok()
                .filter(|line| line.len() <= INCIDENT_LINE_MAX_BYTES)
                .and_then(|line| serde_json::from_str::<CaptureIncident>(&line).ok())
                .and_then(normalize_incident);
            if let Some(incident) = incident {
                summary.rows += 1;
                incidents.push(incident);
            } else {
                summary.malformed_rows += 1;
            }
        }
    }
    (incidents, summary)
}

pub(crate) fn incident_ledger_summary() -> (Option<CaptureIncident>, IncidentLedgerSummary) {
    let Some(root) = application_support_dir() else {
        return (None, IncidentLedgerSummary::default());
    };
    let (incidents, summary) = read_valid_incidents(&root);
    let latest = incidents
        .into_iter()
        .max_by_key(|incident| incident.ts_unix_ms);
    (latest, summary)
}

/// Export only schema-valid, normalized rows. Invalid/tampered rows are counted
/// in diagnostics.json but never copied as raw text.
pub(crate) fn export_scrubbed_incidents(
    destination: &Path,
) -> Result<IncidentLedgerSummary, String> {
    let Some(root) = application_support_dir() else {
        return Ok(IncidentLedgerSummary::default());
    };
    let (incidents, summary) = read_valid_incidents(&root);
    if incidents.is_empty() {
        return Ok(summary);
    }
    let path = destination.join(INCIDENT_FILE);
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC);
    }
    let mut file = options
        .open(&path)
        .map_err(|error| format!("create scrubbed incident ledger: {error}"))?;
    for incident in incidents {
        serde_json::to_writer(&mut file, &incident).map_err(|error| error.to_string())?;
        file.write_all(b"\n").map_err(|error| error.to_string())?;
    }
    file.sync_all().map_err(|error| error.to_string())?;
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "malbit-incident-{name}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn normalizes_free_form_reason_and_non_uuid_identity() {
        let root = scratch("privacy");
        let incident = CaptureIncident::new("helper_exit", "failed")
            .source("mic")
            .session(Some("customer meeting"))
            .error(11, "안녕하세요 /Users/alice Internal Mic");
        append_at(&root, &incident, INCIDENT_MAX_BYTES).unwrap();
        let raw = fs::read_to_string(incident_path(&root)).unwrap();
        assert!(!raw.contains("안녕하세요"));
        assert!(!raw.contains("/Users/alice"));
        assert!(!raw.contains("Internal Mic"));
        assert!(raw.contains("redacted-noncanonical-reason"));
        assert!(!raw.contains("session_id"));
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn rotates_with_a_fixed_backup_bound() {
        let root = scratch("rotation");
        for index in 0..80 {
            let mut incident = CaptureIncident::new("helper_exit", "detected")
                .source("system")
                .error(index, "capture-output-stalled");
            incident.ts_unix_ms = index as u64;
            append_at(&root, &incident, 420).unwrap();
        }
        let path = incident_path(&root);
        assert!(path.is_file());
        assert!(rotated_path(&path, 1).is_file());
        assert!(rotated_path(&path, 2).is_file());
        assert!(!rotated_path(&path, 3).exists());
        assert!(!path
            .parent()
            .unwrap()
            .join("capture-incidents.lock")
            .exists());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn diagnostics_reparse_rows_instead_of_copying_injected_content() {
        let root = scratch("scrub");
        let output = root.join("output");
        fs::create_dir(&output).unwrap();
        append_at(
            &root,
            &CaptureIncident::new("session_seal", "sealed")
                .session(Some("123e4567-e89b-12d3-a456-426614174000")),
            INCIDENT_MAX_BYTES,
        )
        .unwrap();
        let mut file = OpenOptions::new()
            .append(true)
            .open(incident_path(&root))
            .unwrap();
        writeln!(
            file,
            r#"{{"schema_version":1,"event":"evil","outcome":"x","meeting":"private words"}}"#
        )
        .unwrap();

        let (rows, summary) = read_valid_incidents(&root);
        assert_eq!(rows.len(), 1);
        assert_eq!(summary.rows, 1);
        assert_eq!(summary.malformed_rows, 1);
        let exported = output.join(INCIDENT_FILE);
        let mut out = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&exported)
            .unwrap();
        for incident in rows {
            serde_json::to_writer(&mut out, &incident).unwrap();
            writeln!(out).unwrap();
        }
        assert!(!fs::read_to_string(exported)
            .unwrap()
            .contains("private words"));
        fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn append_refuses_a_symlinked_ledger() {
        use std::os::unix::fs::symlink;

        let root = scratch("symlink");
        let logs = root.join("logs");
        fs::create_dir_all(&logs).unwrap();
        let target = root.join("private.txt");
        fs::write(&target, b"do-not-touch").unwrap();
        symlink(&target, incident_path(&root)).unwrap();
        assert!(append_at(
            &root,
            &CaptureIncident::new("helper_exit", "failed"),
            INCIDENT_MAX_BYTES,
        )
        .is_err());
        assert_eq!(fs::read(target).unwrap(), b"do-not-touch");
        fs::remove_dir_all(root).unwrap();
    }
}
