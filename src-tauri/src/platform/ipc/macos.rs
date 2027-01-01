//! Native process probes. Listener ownership decisions remain with callers.
use std::process::{Command, Stdio};

fn probe_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

pub(crate) fn listener_pid_on_port(port: u16) -> Option<i32> {
    let out = probe_stdout(
        "/usr/sbin/lsof",
        &["-nP", "-t", &format!("-iTCP:{port}"), "-sTCP:LISTEN"],
    )?;
    out.lines().next()?.trim().parse().ok()
}

pub(crate) fn process_field(pid: i32, field: &str) -> Option<String> {
    let value = probe_stdout(
        "/bin/ps",
        &["-o", &format!("{field}="), "-p", &pid.to_string()],
    )?;
    let value = value.trim().to_string();
    if value.is_empty() {
        None
    } else {
        Some(value)
    }
}

fn artifact_open_command(path: &std::path::Path) -> Command {
    let mut command = Command::new("open");
    command.arg(path);
    command
}

pub(crate) fn open_artifact_path(path: &std::path::Path) -> Result<String, String> {
    let status = artifact_open_command(path)
        .status()
        .map_err(|error| format!("open: {error}"))?;
    if !status.success() {
        return Err(format!("`open` exited with {status}"));
    }
    Ok(path.display().to_string())
}

#[cfg(test)]
mod artifact_launcher_tests {
    #[test]
    fn artifact_path_remains_one_literal_argument() {
        let path = std::path::Path::new("/synthetic/a folder/$(never-execute); file.txt");
        let command = super::artifact_open_command(path);
        assert_eq!(command.get_program(), "open");
        assert_eq!(
            command.get_args().collect::<Vec<_>>(),
            vec![path.as_os_str()]
        );
    }
}
