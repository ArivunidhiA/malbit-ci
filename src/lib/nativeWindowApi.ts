// Share import callsites while each caller retains its own timing and errors.
export const loadWindowApi = () => import("@tauri-apps/api/window");
export const loadDpiApi = () => import("@tauri-apps/api/dpi");
