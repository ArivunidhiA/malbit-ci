#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    #[cfg(feature = "isolated-replay")]
    if !replay_launch_allowed() {
        eprintln!("Refusing to start the replay bundle outside its test launcher.");
        std::process::exit(78);
    }
    malbit_lib::run()
}

// LaunchServices can start another copy without the launcher's environment.
// Check before Tauri, single-instance forwarding, or any profile initialization.
#[cfg(feature = "isolated-replay")]
fn replay_launch_allowed() -> bool {
    use std::{env, fs, path::Path};
    let Some(root) = option_env!("MALBIT_REPLAY_ROOT").map(Path::new) else {
        return false;
    };
    let matches = |key, child| env::var_os(key).as_deref() == Some(root.join(child).as_os_str());
    cfg!(target_os = "macos")
        && root.is_absolute()
        && env::args_os().skip(1).any(|a| a == "--isolate-owner-data")
        && matches("HOME", "home")
        && matches("CFFIXED_USER_HOME", "home")
        && matches("TMPDIR", "tmp")
        && matches("MALBIT_APPLICATION_SUPPORT_DIR", "support")
        && matches("MALBIT_CONFIG_PATH", "support/config.json")
        // The launcher denies reads of this otherwise readable file (macOS EPERM).
        && fs::File::open(root.join("sandbox-probe")).is_err_and(|e| e.raw_os_error() == Some(1))
}
