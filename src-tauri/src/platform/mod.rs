pub(crate) mod audio;
#[cfg(target_os = "windows")]
pub(crate) mod close_manifest;
#[cfg(any(windows, test))]
#[path = "windows/held_handles.rs"]
pub(crate) mod held_handles;
pub(crate) mod compute;
pub(crate) mod dictation;
pub(crate) mod ipc;
pub(crate) mod meeting;
pub(crate) mod power;
pub(crate) mod window;
#[cfg(target_os = "windows")]
mod windows;

use std::process::{Child, Command};

/// Configure an app-owned child before spawn.
///
/// On Unix every direct child is the leader of a distinct process group. Any
/// helper/model processes it creates inherit that group, which gives shutdown
/// a stable ownership boundary even after they are re-parented. Windows uses
/// the controller-wide kill-on-close Job Object initialized below.
pub fn prepare_child(command: &mut Command) {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt as _;
        command.process_group(0);
    }
    no_console_window(command);
}

/// Windows gives a console program started by this windowless app a new console
/// window unless told not to. The app then waits on it (30-77 s seen, past the
/// capture helper's 5 s hello) and the window is not capture protected.
pub(crate) fn no_console_window(command: &mut Command) -> &mut Command {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt as _;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    command
}

#[cfg(all(test, target_os = "windows"))]
mod tests {
    #[test]
    fn a_prepared_child_gets_no_console_window() {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetConsoleWindow() -> isize;
            fn GetConsoleProcessList(list: *mut u32, count: u32) -> u32;
        }
        const PARENT: &str = "MALBIT_CONSOLE_TEST_PARENT";
        if let Ok(parent) = std::env::var(PARENT) {
            let mut attached = [0_u32; 64];
            let count = unsafe { GetConsoleProcessList(attached.as_mut_ptr(), 64) } as usize;
            assert_eq!(unsafe { GetConsoleWindow() }, 0);
            assert!(!attached[..count.min(64)].contains(&parent.parse().unwrap()));
            println!("console checked");
            return;
        }
        let mut command = std::process::Command::new(std::env::current_exe().unwrap());
        command
            .args([
                "--exact",
                "platform::tests::a_prepared_child_gets_no_console_window",
            ])
            .arg("--nocapture")
            .env(PARENT, std::process::id().to_string());
        super::prepare_child(&mut command);
        let output = command.output().unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && text.contains("console checked"),
            "{output:?}"
        );
    }
}

pub fn initialize(instance_token: &str) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    return windows::initialize(instance_token);
    #[cfg(not(target_os = "windows"))]
    {
        let _ = instance_token;
        Ok(())
    }
}

pub fn contain_child(child: &Child) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    return windows::contain_child(child);
    #[cfg(unix)]
    {
        let pid = child.id() as libc::pid_t;
        let group = unsafe { libc::getpgid(pid) };
        if group == pid {
            Ok(())
        } else if group < 0 {
            Err(std::io::Error::last_os_error().to_string())
        } else {
            Err(format!(
                "owned child {pid} escaped its dedicated process group (pgid {group})"
            ))
        }
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        let _ = child;
        Ok(())
    }
}

/// Signal the complete owned tree rooted at `child`, not only the direct
/// process whose `Child` handle happens to be retained by the controller.
pub fn signal_child_tree(child: &Child, force: bool) -> Result<(), String> {
    #[cfg(unix)]
    {
        let signal = if force { libc::SIGKILL } else { libc::SIGTERM };
        // `prepare_child` made child.id() the process-group id. A negative pid
        // addresses every descendant which inherited that group.
        let result = unsafe { libc::kill(-(child.id() as libc::pid_t), signal) };
        if result == 0 {
            return Ok(());
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() == Some(libc::ESRCH) {
            return Ok(());
        }
        Err(error.to_string())
    }
    #[cfg(not(unix))]
    {
        let _ = (child, force);
        Ok(())
    }
}

/// Whether any member of the Unix child process group still exists.
///
/// Windows descendant lifetime is enforced by the controller-wide Job Object
/// (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) instead of per-child groups.
pub fn child_tree_alive(child: &Child) -> bool {
    #[cfg(unix)]
    {
        let result = unsafe { libc::kill(-(child.id() as libc::pid_t), 0) };
        if result == 0 {
            return true;
        }
        std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
    }
    #[cfg(not(unix))]
    {
        let _ = child;
        false
    }
}

/// Consume a prepared/contained original's terminal wait after closing its tree.
pub fn try_wait_owned_tree(child: &mut Child) -> Result<Option<std::process::ExitStatus>, String> {
    #[cfg(unix)]
    {
        // Keep the original waitable child as the process-group identity
        // anchor. Consuming try_wait first permits its PID/PGID to be reused.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        let result = unsafe {
            libc::waitid(
                libc::P_PID,
                child.id() as libc::id_t,
                &mut info,
                libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
            )
        };
        if result != 0 {
            let error = std::io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ECHILD) {
                return Err(format!("owned original observation failed: {error}"));
            }
            // A caller may already have cached the terminal wait. Without
            // the original anchor no further signal is safe; retain the
            // existing group-empty check instead of guessing ownership.
            return child.try_wait().map_err(|error| error.to_string());
        }
        if unsafe { info.si_pid() } == 0 {
            return Ok(None);
        }
        // macOS getpgid returns ESRCH for a zombie even before it is
        // reaped. The original wait anchor, not a live-PID lookup, holds
        // identity here; this API is only for prepare_child/contain_child owners.
        if let Err(error) = signal_child_tree(child, true) {
            // Darwin can refuse killpg when only the unreaped terminal
            // leader remains. Consume that exact wait, then require empty
            // group proof. A live/unknown group still retains custody.
            let terminal = child.try_wait().map_err(|error| error.to_string())?;
            if terminal.is_some() && !child_tree_alive(child) {
                return Ok(terminal);
            }
            return Err(error);
        }
    }
    child.try_wait().map_err(|error| error.to_string())
}

#[cfg(all(test, unix))]
mod retirement_tests {
    use super::*;
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    use std::time::{Duration, Instant};

    #[test]
    fn sidecar_retirement_pins_original_until_descendants_are_signalled() {
        for _ in 0..20 {
            let mut command = Command::new("/bin/sh");
            command
                .args(["-c", "sleep 300 & echo $!; exit 0"])
                .stdout(Stdio::piped())
                .stderr(Stdio::null());
            prepare_child(&mut command);
            let mut child = command.spawn().unwrap();
            let mut pid = String::new();
            BufReader::new(child.stdout.take().unwrap())
                .read_line(&mut pid)
                .unwrap();
            let descendant: libc::pid_t = pid.trim().parse().unwrap();
            let started = Instant::now();
            let result = loop {
                let status = try_wait_owned_tree(&mut child).unwrap();
                if status.is_some() || started.elapsed() > Duration::from_millis(500) {
                    break status;
                }
                std::thread::sleep(Duration::from_millis(5));
            };
            let deadline = Instant::now() + Duration::from_millis(500);
            while unsafe { libc::kill(descendant, 0) } == 0 && Instant::now() < deadline {
                std::thread::sleep(Duration::from_millis(5));
            }
            let survived = unsafe { libc::kill(descendant, 0) } == 0;
            // Always clean the synthetic [omitted], including the red run.
            unsafe {
                libc::kill(descendant, libc::SIGKILL);
            }
            let _ = child.wait();
            assert!(result.is_some(), "original wait did not complete");
            assert!(
                !survived,
                "original was reaped while an owned descendant survived"
            );
            assert!(started.elapsed() < Duration::from_millis(1500));
        }
    }
}

pub(crate) mod export;
