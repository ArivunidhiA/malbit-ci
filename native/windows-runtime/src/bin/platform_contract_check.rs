//! Compile-only check for the Tauri Windows process-containment module.
//!
//! The macOS host cannot link the full Windows Tauri dependency graph because
//! native C build scripts require the Windows SDK. Including the small module
//! here makes the normal Windows-runtime cross-check and Windows CI compile its
//! exact source instead of leaving it unchecked until packaging day.

#[cfg(target_os = "windows")]
#[allow(dead_code)]
mod tauri_platform_contract {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../src-tauri/src/platform/windows.rs"
    ));
}

fn main() {}

#[cfg(windows)]
#[allow(dead_code)]
#[path = "../../../../src-tauri/src/platform/close_manifest.rs"]
mod close_manifest;

#[cfg(windows)]
#[allow(dead_code)]
#[path = "../../../../src-tauri/src/platform/windows/held_handles.rs"]
mod held_handles;
