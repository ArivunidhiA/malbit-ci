//! Opt-in desktop dictation. No shortcut or capture exists without explicit enablement.
#[cfg(target_os = "macos")]
mod ax;
#[cfg(target_os = "macos")]
mod cleanup;
#[cfg(any(test, target_os = "macos"))]
mod hold;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub(crate) use macos::{install, shutdown};
#[cfg(not(target_os = "macos"))]
pub(crate) fn install(_app: &tauri::AppHandle) -> Result<(), String> {
    Ok(())
}
#[cfg(not(target_os = "macos"))]
pub(crate) fn shutdown(_app: &tauri::AppHandle) {}
