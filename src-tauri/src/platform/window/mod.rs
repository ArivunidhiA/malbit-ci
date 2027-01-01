#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
pub(crate) use macos::{configure_hud, handle_application_event};

#[cfg(not(target_os = "macos"))]
pub(crate) fn configure_hud(_app: &tauri::App) {}

#[cfg(not(target_os = "macos"))]
pub(crate) fn handle_application_event(_app: &tauri::AppHandle, _event: &tauri::RunEvent) {}
