//! Native desktop artifact handover after caller-side authority checks.
use std::path::Path;
use std::process::Command;

pub(crate) fn open_artifact_path(path: &Path) -> Result<String, String> {
    let status = Command::new("explorer.exe")
        .arg(path)
        .status()
        .map_err(|error| format!("Explorer: {error}"))?;
    if !status.success() {
        return Err(format!("Explorer exited with {status}"));
    }
    Ok(path.display().to_string())
}
