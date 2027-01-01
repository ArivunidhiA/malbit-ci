//! Path/port/config resolution helpers shared by every other module: where
//! the sidecar, bundled resources, per-user config, and session recordings
//! live, plus the private-loopback port picker. Pure "where do things live on
//! disk" logic — no process spawning and no policy/admission decisions.

use std::path::{Path, PathBuf};
#[cfg(test)]
use std::process::Command;
use std::sync::OnceLock;

use crate::policy::managed_policy;
use crate::strict_production;

#[cfg(unix)]
#[path = "platform/private_data.rs"]
mod private_data;
#[cfg(windows)]
#[path = "platform/windows_data.rs"]
pub(crate) mod windows_data;
#[cfg(any(target_os = "linux", all(test, unix)))]
#[path = "platform/linux/resources.rs"]
mod linux_resources;

const SIDECAR_PORT: u16 = 8765;
pub(crate) const SIDECAR_TOKEN_ENV: &str = "MALBIT_SIDECAR_TOKEN";
static SIDECAR_PORT_VALUE: OnceLock<u16> = OnceLock::new();
#[cfg(target_os = "linux")]
static LINUX_BUNDLE_PRODUCT_NAME: OnceLock<String> = OnceLock::new();

#[cfg(target_os = "linux")]
pub(crate) fn set_linux_bundle_product_name(name: &str) {
    LINUX_BUNDLE_PRODUCT_NAME.get_or_init(|| name.to_owned());
}

/// One native-owned port is shared by the HUD, helpers and sidecar context.
/// Contributor builds use the fixed local default. Strict builds reserve a
/// private loopback port and never consult mutable user settings.
pub(crate) fn sidecar_port() -> u16 {
    *SIDECAR_PORT_VALUE.get_or_init(|| {
        #[cfg(feature = "isolated-replay")]
        if crate::acceptance_file_capture() {
            return choose_private_loopback_port();
        }
        if strict_production() {
            choose_private_loopback_port()
        } else {
            SIDECAR_PORT
        }
    })
}

pub(crate) fn port_in_use(port: u16) -> bool {
    std::net::TcpStream::connect(("127.0.0.1", port)).is_ok()
}

fn choose_private_loopback_port() -> u16 {
    choose_unique_private_loopback_port(&[])
}

pub(crate) fn choose_unique_private_loopback_port(excluded: &[u16]) -> u16 {
    // Prefer ports OUTSIDE the OS ephemeral range (49152-65535 on macOS and
    // Windows by default). This reservation is bind-then-close: the number is
    // handed to a child (e.g. `ollama serve`) that binds it later, sometimes
    // much later. The kernel assigns OUTBOUND source ports from the ephemeral
    // range, and this app makes many loopback connections — so an
    // ephemeral-range reservation can be silently stolen between "chosen" and
    // "bound", after which the child fails with EADDRINUSE on every retry. A
    // port below that range can only conflict with another listener, which
    // the bind test rules out at selection time.
    let mut seed = std::collections::hash_map::RandomState::new();
    for attempt in 0..32u32 {
        use std::hash::{BuildHasher as _, Hasher as _};
        let mut hasher = seed.build_hasher();
        hasher.write_u32(attempt);
        let candidate = 20000 + (hasher.finish() % 20000) as u16; // 20000-39999
        if excluded.contains(&candidate) {
            continue;
        }
        if std::net::TcpListener::bind(("127.0.0.1", candidate)).is_ok() {
            return candidate;
        }
        // Extremely unlikely to loop: re-seed so the next attempt is a fresh
        // random draw rather than a fixed sequence.
        seed = std::collections::hash_map::RandomState::new();
    }
    // Fallback: kernel-chosen ephemeral port (original behavior). Reachable
    // only if 32 random sub-ephemeral ports were all occupied.
    for _ in 0..32 {
        if let Ok(listener) = std::net::TcpListener::bind(("127.0.0.1", 0)) {
            if let Ok(address) = listener.local_addr() {
                let port = address.port();
                if !excluded.contains(&port) {
                    return port;
                }
            }
        }
    }
    panic!("Malbit could not reserve a private loopback endpoint");
}

// ---------------------------------------------------------------------------
// Paths + user config
// ---------------------------------------------------------------------------

pub(crate) fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}

#[cfg(unix)]
fn authenticated_user_home_dir() -> Option<PathBuf> {
    use std::ffi::CStr;
    let entry = unsafe { libc::getpwuid(libc::geteuid()) };
    if entry.is_null() {
        return None;
    }
    let raw = unsafe { CStr::from_ptr((*entry).pw_dir) };
    let value = raw.to_str().ok()?;
    (!value.is_empty()).then(|| PathBuf::from(value))
}

#[cfg(target_os = "windows")]
fn authenticated_local_app_data_dir() -> Option<PathBuf> {
    use windows::Win32::System::Com::CoTaskMemFree;
    use windows::Win32::UI::Shell::{FOLDERID_LocalAppData, SHGetKnownFolderPath, KF_FLAG_DEFAULT};
    let path =
        unsafe { SHGetKnownFolderPath(&FOLDERID_LocalAppData, KF_FLAG_DEFAULT, None) }.ok()?;
    let value = unsafe { path.to_string() }.ok().map(PathBuf::from);
    unsafe { CoTaskMemFree(Some(path.0.cast())) };
    value
}

pub(crate) fn bundle_resources_dir() -> Option<PathBuf> {
    let executable = std::env::current_exe().ok()?;
    #[cfg(target_os = "macos")]
    {
        macos_app_resources_dir_for_executable(&executable)
    }
    #[cfg(target_os = "windows")]
    {
        // Tauri's Windows resource directory is the directory containing the
        // main executable. `bundle.resources` maps our staging directory into
        // that root, so adding another `resources/` component would make every
        // bundled runtime appear missing on a clean company PC.
        executable.parent().map(std::path::Path::to_path_buf)
    }
    #[cfg(target_os = "linux")]
    {
        linux_resources::resource_dir(
            &executable,
            LINUX_BUNDLE_PRODUCT_NAME.get().map(String::as_str),
        )
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
    {
        executable
            .parent()
            .map(|directory| directory.join("resources"))
    }
}

/// Return the Resources directory only when `executable` really has the
/// canonical macOS app-bundle shape:
///
/// `<name>.app/Contents/MacOS/<executable>`.
///
/// The old implementation simply walked up two parents. That made an
/// unbundled `target/debug/malbit` look as if it had bundle resources at
/// `target/Resources`, and (more importantly) gave helper resolution no way to
/// distinguish a packaged app with a broken/missing helper from a contributor
/// binary that is intentionally allowed to use the checkout.
#[cfg(any(target_os = "macos", test))]
fn macos_app_resources_dir_for_executable(executable: &Path) -> Option<PathBuf> {
    let macos = executable.parent()?;
    if macos.file_name().and_then(|name| name.to_str()) != Some("MacOS") {
        return None;
    }
    let contents = macos.parent()?;
    if contents.file_name().and_then(|name| name.to_str()) != Some("Contents") {
        return None;
    }
    let app = contents.parent()?;
    if app.extension().and_then(|extension| extension.to_str()) != Some("app") {
        return None;
    }
    Some(contents.join("Resources"))
}

/// Resolve a native helper from an already-identified macOS app bundle. A
/// missing packaged helper is represented by an unmistakable non-path
/// sentinel; it is never allowed to fall through to an environment, config,
/// or checkout override.
#[cfg(any(target_os = "macos", test))]
fn macos_packaged_helper_path(resources: &Path, helper: &str, missing: &str) -> PathBuf {
    // `resources` is Contents/Resources. Tauri's `externalBin` contract stages
    // native child executables beside the app executable in Contents/MacOS,
    // rather than treating them as mutable-looking resource payloads.
    let candidate = resources
        .parent()
        .map(|contents| contents.join("MacOS").join(helper))
        .unwrap_or_else(|| PathBuf::from(missing));
    if candidate.is_file() {
        candidate
    } else {
        PathBuf::from(missing)
    }
}

fn application_support_override(
    value: Option<std::ffi::OsString>,
    strict: bool,
) -> Option<PathBuf> {
    (!strict).then(|| value.map(PathBuf::from)).flatten()
}

#[cfg(unix)]
fn strict_unix_application_support_dir(home: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        home.join("Library/Application Support/Malbit")
    }
    #[cfg(not(target_os = "macos"))]
    {
        home.join(".local/share/malbit")
    }
}

fn development_application_support_dir(root: &Path) -> PathBuf {
    root.join(if cfg!(any(target_os = "windows", target_os = "macos")) {
        "Malbit-dev"
    } else {
        "malbit-dev"
    })
}

fn production_application_support_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    return authenticated_local_app_data_dir().map(|root| root.join("Malbit"));
    #[cfg(unix)]
    return authenticated_user_home_dir()
        .as_deref()
        .map(strict_unix_application_support_dir);
}

#[cfg(unix)]
fn prepare_production_unix_root(home: &Path) -> std::io::Result<PathBuf> {
    let root = strict_unix_application_support_dir(home);
    let relative = root
        .strip_prefix(home)
        .expect("the app root is relative to home");
    private_data::prepare_unix(home, relative)?;
    Ok(root)
}

fn admitted_production_application_support_dir() -> Option<PathBuf> {
    static ADMITTED: OnceLock<Option<PathBuf>> = OnceLock::new();
    ADMITTED
        .get_or_init(|| {
            #[cfg(unix)]
            let prepared = prepare_production_unix_root(&authenticated_user_home_dir()?);
            #[cfg(windows)]
            let prepared = {
                let root = production_application_support_dir()?;
                windows_data::prepare(&root).map(|()| root)
            };
            match prepared {
                Ok(root) => Some(root),
                Err(error) => {
                    eprintln!("[tauri] cannot prepare the private application data root: {error}");
                    None
                }
            }
        })
        .clone()
}

fn test_mode() -> bool {
    cfg!(test)
        || std::env::args_os()
            .skip(1)
            .any(|arg| arg == "--isolate-owner-data")
}

pub(crate) fn development_uses_prod_data() -> bool {
    !strict_production()
        && !test_mode()
        && std::env::args_os()
            .skip(1)
            .any(|arg| arg == "--use-prod-data")
}

fn canonical_with_missing_tail(path: &Path) -> Option<PathBuf> {
    let absolute = std::path::absolute(path).ok()?;
    for ancestor in absolute.ancestors() {
        if let Ok(existing) = ancestor.canonicalize() {
            return Some(existing.join(absolute.strip_prefix(ancestor).ok()?));
        }
    }
    None
}

fn outside_owner_root(path: &Path, owner: &Path) -> bool {
    let Some(owner) = canonical_with_missing_tail(owner) else {
        return false;
    };
    let Ok(absolute) = std::path::absolute(path) else {
        return false;
    };
    absolute.ancestors().all(|ancestor| {
        canonical_with_missing_tail(ancestor).is_some_and(|path| !path.starts_with(&owner))
    })
}

pub(crate) fn allowed_development_path(path: &Path) -> bool {
    development_uses_prod_data()
        || production_application_support_dir()
            .is_some_and(|owner| outside_owner_root(path, &owner))
}

fn test_application_support_dir() -> Option<PathBuf> {
    static TEST_ROOT: OnceLock<PathBuf> = OnceLock::new();
    let root = TEST_ROOT.get_or_init(|| {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        std::env::temp_dir().join(format!("malbit-test-{}-{stamp}", std::process::id()))
    });
    allowed_development_path(root).then(|| root.clone())
}

pub(crate) fn application_support_dir() -> Option<PathBuf> {
    // The override is a contributor/test sandbox seam, never production path
    // authority.  A strict binary derives its per-user root only from the OS;
    // otherwise an inherited environment can redirect models, calibration,
    // logs and config to attacker-selected storage before policy is loaded.
    // Strict builds never consult HOME, USERPROFILE, LOCALAPPDATA or
    // XDG_DATA_HOME. The authenticated account is selected by the kernel/OS
    // API, not by caller-controlled process environment.
    if strict_production() && test_mode() {
        return test_application_support_dir();
    }
    if strict_production() || development_uses_prod_data() {
        // The headless release probe deliberately has no filesystem side effects.
        if crate::headless_release_smoke_requested() {
            return production_application_support_dir();
        }
        return admitted_production_application_support_dir();
    }
    let override_path =
        application_support_override(std::env::var_os("MALBIT_APPLICATION_SUPPORT_DIR"), false);
    if let Some(path) = override_path.filter(|path| allowed_development_path(path)) {
        return Some(path);
    }
    if test_mode() {
        return test_application_support_dir();
    }
    // Contributor/test builds retain their explicit sandbox and conventional
    // platform environment behavior.
    development_default_support_dir()
        .filter(|path| allowed_development_path(path))
        .or_else(test_application_support_dir)
}

pub(crate) fn development_default_support_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        return std::env::var_os("LOCALAPPDATA")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(PathBuf::from)
            .map(|root| development_application_support_dir(&root));
    }
    #[cfg(target_os = "macos")]
    {
        home_dir().map(|home| {
            development_application_support_dir(&home.join("Library/Application Support"))
        })
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| home_dir().map(|home| home.join(".local/share")))
            .map(|root| development_application_support_dir(&root))
    }
}

/// The shared typed user settings document.
pub(crate) fn hud_config_path() -> Option<PathBuf> {
    if !strict_production() || test_mode() {
        if let Some(path) = std::env::var_os("MALBIT_CONFIG_PATH").map(PathBuf::from) {
            return allowed_development_path(&path).then_some(path);
        }
    }
    application_support_dir()
        .map(|root| root.join("config.json"))
        .filter(|path| strict_production() && !test_mode() || allowed_development_path(path))
}

pub(crate) fn typed_config() -> crate::config::MalbitConfig {
    hud_config_path()
        .and_then(|path| std::fs::read_to_string(path).ok())
        .and_then(|raw| serde_json::from_str::<serde_json::Value>(&raw).ok())
        .and_then(|value| crate::config::from_value(&value).ok())
        .unwrap_or_else(|| {
            crate::config::from_value(&serde_json::json!({})).expect("valid default settings")
        })
}

pub(crate) fn update_channel_path(config_path: &Path) -> PathBuf {
    let mut sibling = config_path.as_os_str().to_os_string();
    sibling.push(".update-channel.json");
    PathBuf::from(sibling)
}

fn config_value_from_str(raw: &str, key: &str) -> Option<String> {
    let value: serde_json::Value = serde_json::from_str(raw).ok()?;
    match value.get(key)? {
        serde_json::Value::String(s) if !s.is_empty() => Some(s.clone()),
        _ => None,
    }
}

pub(crate) fn config_value(key: &str) -> Option<String> {
    let raw = std::fs::read_to_string(hud_config_path()?).ok()?;
    config_value_from_str(&raw, key)
}

/// The signed updater feed the user has selected. A missing, malformed, or
/// hand-edited value fails toward the slower-moving stable channel. The bool
/// distinguishes that fallback from an explicitly persisted stable choice so
/// the renderer can perform its one-time legacy-localStorage migration.
fn parse_update_channel(value: Option<&str>) -> (&'static str, bool) {
    match value {
        Some("pilot") => ("pilot", true),
        Some("stable") => ("stable", true),
        _ => ("stable", false),
    }
}

pub(crate) fn configured_update_channel() -> (&'static str, bool) {
    if let Some(path) = hud_config_path() {
        if let Ok(raw) = std::fs::read_to_string(update_channel_path(&path)) {
            if let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) {
                return parse_update_channel(
                    value.get("channel").and_then(serde_json::Value::as_str),
                );
            }
            return ("stable", false);
        }
    }
    let value = config_value("MALBIT_UPDATE_CHANNEL");
    parse_update_channel(value.as_deref())
}

pub(crate) fn executable_file_name(base: &str) -> String {
    if cfg!(target_os = "windows") {
        format!("{base}.exe")
    } else {
        base.to_string()
    }
}

fn audio_capture_helper_name() -> String {
    if cfg!(target_os = "windows") {
        executable_file_name("malbit-audio-capture")
    } else {
        executable_file_name("system-audio-capture")
    }
}

fn microphone_capture_helper_name() -> String {
    if cfg!(target_os = "windows") {
        executable_file_name("malbit-audio-capture")
    } else {
        executable_file_name("mic-capture")
    }
}

// Packaged macOS apps resolve only their bundled helper (and fail closed when
// it is missing). Unbundled contributor binaries retain env var -> config.json
// -> compile-time checkout resolution. The compile-time path bakes in wherever
// the binary was built, so it is intentionally never used by a packaged app.
pub(crate) fn audiocap_bin() -> PathBuf {
    let helper = audio_capture_helper_name();
    if let Some(resources) = bundle_resources_dir() {
        // A packaged .app and its native capture helpers are one protocol
        // generation. Even a contributor/development-runtime .app must not
        // fall back to a mutable checkout helper: doing so produced the
        // August 11 shell/helper spool-contract mismatch and a zero-byte
        // recording. Unbundled debug executables still reach the checkout
        // resolution below because `bundle_resources_dir()` returns None.
        #[cfg(target_os = "macos")]
        return macos_packaged_helper_path(
            &resources,
            &helper,
            "__MALBIT_BUNDLED_SYSTEM_AUDIO_CAPTURE_MISSING__",
        );
        #[cfg(not(target_os = "macos"))]
        {
            let path = resources.join("helpers").join(&helper);
            if path.is_file() {
                return path;
            }
        }
    }
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    {
        return PathBuf::from("__MALBIT_BUNDLED_SYSTEM_AUDIO_CAPTURE_MISSING__");
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        checkout_capture_helper(&helper)
    }
}

/// Metadata detection has no contributor checkout or mutable override path.
/// This bundle boundary alone does not establish cryptographic helper custody.
pub(crate) fn meeting_activity_bin() -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if let Ok(executable) = std::env::current_exe() {
            return meeting_activity_path_for_executable(&executable);
        }
        PathBuf::from("__MALBIT_BUNDLED_MEETING_ACTIVITY_MISSING__")
    }
    #[cfg(not(target_os = "macos"))]
    {
        PathBuf::from("__MALBIT_MEETING_ACTIVITY_UNSUPPORTED__")
    }
}

#[cfg(any(target_os = "macos", test))]
fn meeting_activity_path_for_executable(executable: &Path) -> PathBuf {
    let missing = "__MALBIT_BUNDLED_MEETING_ACTIVITY_MISSING__";
    let Some(resources) = macos_app_resources_dir_for_executable(executable) else {
        return PathBuf::from(missing);
    };
    let candidate = macos_packaged_helper_path(&resources, "meeting-activity", missing);
    // Reject a redirected helper or bundle ancestor. This is a path boundary,
    // not a signature/digest check or protection from replacement after return.
    if candidate.ancestors().take(4).any(|path| {
        std::fs::symlink_metadata(path)
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(true)
    }) {
        return PathBuf::from(missing);
    }
    candidate
}

// V30: same packaged-vs-unbundled boundary as audiocap_bin().
pub(crate) fn screen_names_bin() -> PathBuf {
    let helper = executable_file_name("screen-names");
    if let Some(resources) = bundle_resources_dir() {
        #[cfg(target_os = "macos")]
        return macos_packaged_helper_path(
            &resources,
            &helper,
            "__MALBIT_BUNDLED_SCREEN_NAMES_MISSING__",
        );
        #[cfg(not(target_os = "macos"))]
        {
            let path = resources.join("helpers").join(&helper);
            if path.is_file() {
                return path;
            }
        }
    }
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    {
        return PathBuf::from("__MALBIT_BUNDLED_SCREEN_NAMES_MISSING__");
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        checkout_capture_helper(&helper)
    }
}

pub(crate) fn screen_names_enabled() -> bool {
    false
}

// Same packaged-vs-unbundled boundary as audiocap_bin().
pub(crate) fn mic_capture_bin() -> PathBuf {
    let helper = microphone_capture_helper_name();
    if let Some(resources) = bundle_resources_dir() {
        #[cfg(target_os = "macos")]
        return macos_packaged_helper_path(
            &resources,
            &helper,
            "__MALBIT_BUNDLED_MIC_CAPTURE_MISSING__",
        );
        #[cfg(not(target_os = "macos"))]
        {
            let path = resources.join("helpers").join(&helper);
            if path.is_file() {
                return path;
            }
        }
    }
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    {
        return PathBuf::from("__MALBIT_BUNDLED_MIC_CAPTURE_MISSING__");
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        checkout_capture_helper(&helper)
    }
}

#[cfg(any(debug_assertions, feature = "development-runtime"))]
fn checkout_capture_helper(name: &str) -> PathBuf {
    if let Some(root) = config_value("MALBIT_NATIVE_HELPER_DIR") {
        return PathBuf::from(root).join(name);
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest
        .parent()
        .map(|root| root.join("audiocap").join(name))
        .unwrap_or_else(|| PathBuf::from("audiocap").join(name))
}

/// R-24 (QA audit 2026-08-08, F-02): where the sidecar the app is about to run
/// actually came from.
///
/// This distinction was previously invisible. `scripts/install.sh` points the
/// installed `/Applications/Malbit.app` at *this checkout's* `sidecar/` via
/// `MALBIT_SIDECAR_DIR` in the per-user config, so the shipped app executes
/// whatever Python happens to be in the working tree at launch time — editable
/// after install, invisible in the bundle, and impossible to pin to a commit.
/// That is a legitimate developer convenience and stays the default for a
/// checkout install, but it must announce itself and must be refusable, which
/// requires the app to be able to *name* the difference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum SidecarProvenance {
    /// Inside the application bundle's `Resources/`. Immutable for the
    /// lifetime of the installed copy: replacing it means replacing the app.
    Bundled,
    /// An absolute path outside the bundle, chosen by per-user config
    /// or the compile-time default. Mutable while the app runs.
    DevCheckout,
    /// No sidecar is reachable at all (a strict production build with no
    /// bundled runtime staged).
    #[allow(dead_code)] // only constructible in a strict production build.
    Missing,
}

impl SidecarProvenance {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Bundled => "bundled",
            Self::DevCheckout => "dev-checkout",
            Self::Missing => "missing",
        }
    }
}

/// Where the python sidecar lives, *and* whether that location is immutable.
///
/// Resolution order is unchanged from before this returned a provenance:
///   1. the bundled `Resources/sidecar` (the only immutable answer),
///   2. `MALBIT_SIDECAR_DIR` key in the per-user Malbit config,
///   3. compile-time default (<project>/sidecar, from CARGO_MANIFEST_DIR).
///
/// Steps 2-3 do not exist in a strict production build — they are compiled
/// out — so a public release cannot adopt a checkout/Homebrew sidecar even if
/// someone writes the config key.
pub(crate) fn sidecar_source() -> (PathBuf, SidecarProvenance) {
    if let Some(path) = bundle_resources_dir().map(|root| root.join("sidecar")) {
        if path.join("main.py").is_file() {
            return (path, SidecarProvenance::Bundled);
        }
    }
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    {
        // A production bundle must never adopt a checkout/Homebrew sidecar.
        (
            PathBuf::from("__MALBIT_BUNDLED_SIDECAR_MISSING__"),
            SidecarProvenance::Missing,
        )
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        let path = if let Some(dir) = config_value("MALBIT_SIDECAR_DIR") {
            PathBuf::from(dir)
        } else {
            // CARGO_MANIFEST_DIR is <project>/src-tauri; the sidecar lives at
            // <project>/sidecar.
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .parent()
                .map(|p| p.join("sidecar"))
                .unwrap_or_else(|| PathBuf::from("sidecar"))
        };
        (path, SidecarProvenance::DevCheckout)
    }
}

/// Where the python sidecar lives. See `sidecar_source` for the resolution
/// order and for how to ask whether that location is immutable.
pub(crate) fn sidecar_dir() -> PathBuf {
    sidecar_source().0
}

/// Resolve the signed base glossary from the exact same runtime generation as
/// the selected sidecar.
///
/// The sidecar and base glossary are siblings in every supported layout:
/// `Resources/sidecar` + `Resources/glossary` for bundled production,
/// `<checkout>/sidecar` + `<checkout>/glossary` for development, and the same
/// sibling topology in the packaged silent-E2E staging root.  There is
/// intentionally no bundle/checkout fallback here: crossing those generations
/// can make one shell run code and terminology that were never built together.
pub(crate) fn base_glossary_dir_for(
    sidecar: &Path,
    provenance: SidecarProvenance,
) -> Result<PathBuf, String> {
    let bundled_resources = bundle_resources_dir();
    base_glossary_dir_for_with_resources(sidecar, provenance, bundled_resources.as_deref())
}

fn metadata_is_link_or_reparse(metadata: &std::fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt as _;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;
        return metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT != 0;
    }
    #[cfg(not(windows))]
    false
}

fn require_real_directory(path: &Path, label: &str) -> Result<(), String> {
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| format!("{label} is unavailable at {}: {error}", path.display()))?;
    if metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
        return Err(format!(
            "{label} is not a real non-link directory: {}",
            path.display()
        ));
    }
    Ok(())
}

fn require_real_bundle_resource_chain(resources: &Path) -> Result<(), String> {
    require_real_directory(resources, "bundled Resources directory")?;
    // On macOS the two bundle-owned ancestors are part of the same trust
    // boundary. Do not turn a redirected Contents/.app tree into a canonical
    // trust root merely because every child redirects coherently with it.
    if resources.file_name() == Some(std::ffi::OsStr::new("Resources")) {
        let contents = resources
            .parent()
            .ok_or_else(|| "bundled Resources directory has no Contents parent".to_string())?;
        require_real_directory(contents, "bundle Contents directory")?;
        if contents.file_name() == Some(std::ffi::OsStr::new("Contents")) {
            let app = contents
                .parent()
                .ok_or_else(|| "bundle Contents directory has no app parent".to_string())?;
            require_real_directory(app, "application bundle directory")?;
        }
    }
    Ok(())
}

fn base_glossary_dir_for_with_resources(
    sidecar: &Path,
    provenance: SidecarProvenance,
    bundled_resources: Option<&Path>,
) -> Result<PathBuf, String> {
    if provenance == SidecarProvenance::Missing {
        return Err("cannot resolve a base glossary for a missing sidecar".into());
    }
    if !sidecar.is_absolute() {
        return Err(format!(
            "selected {} sidecar path must be absolute: {}",
            provenance.as_str(),
            sidecar.display()
        ));
    }
    let selected_metadata = std::fs::symlink_metadata(sidecar).map_err(|error| {
        format!(
            "selected {} sidecar directory is unavailable at {}: {error}",
            provenance.as_str(),
            sidecar.display()
        )
    })?;
    if metadata_is_link_or_reparse(&selected_metadata) || !selected_metadata.is_dir() {
        return Err(format!(
            "selected {} sidecar is not a real directory: {}",
            provenance.as_str(),
            sidecar.display()
        ));
    }
    // Canonicalizing the selected sidecar first makes every returned glossary
    // path absolute and resolves symlink/reparse-point ancestors before we
    // derive the sibling generation. The glossary root itself is still
    // required to be a real directory rather than a final symlink.
    let sidecar = std::fs::canonicalize(sidecar).map_err(|error| {
        format!(
            "selected {} sidecar directory is unavailable at {}: {error}",
            provenance.as_str(),
            sidecar.display()
        )
    })?;
    let canonical_resources = if provenance == SidecarProvenance::Bundled {
        let resources = bundled_resources.ok_or_else(|| {
            "bundled sidecar was selected without a resolvable Resources directory".to_string()
        })?;
        require_real_bundle_resource_chain(resources)?;
        let resources = std::fs::canonicalize(resources).map_err(|error| {
            format!(
                "bundled Resources directory cannot be normalized at {}: {error}",
                resources.display()
            )
        })?;
        let expected = resources.join("sidecar");
        if sidecar != expected {
            return Err(format!(
                "bundled sidecar resolves outside the signed Resources generation: {}",
                sidecar.display()
            ));
        }
        Some(resources)
    } else {
        None
    };
    let parent = sidecar
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or_else(|| {
            format!(
                "selected {} sidecar has no parent directory: {}",
                provenance.as_str(),
                sidecar.display()
            )
        })?;
    let glossary = parent.join("glossary");
    let metadata = std::fs::symlink_metadata(&glossary).map_err(|error| {
        format!(
            "selected {} sidecar's sibling base glossary is unavailable at {}: {error}",
            provenance.as_str(),
            glossary.display()
        )
    })?;
    if metadata_is_link_or_reparse(&metadata) || !metadata.is_dir() {
        return Err(format!(
            "selected {} sidecar's sibling base glossary is not a real directory: {}",
            provenance.as_str(),
            glossary.display()
        ));
    }
    let glossary = std::fs::canonicalize(&glossary).map_err(|error| {
        format!(
            "selected {} sidecar's sibling base glossary cannot be normalized at {}: {error}",
            provenance.as_str(),
            glossary.display()
        )
    })?;
    if let Some(resources) = canonical_resources {
        if glossary != resources.join("glossary") {
            return Err(format!(
                "bundled glossary resolves outside the signed Resources generation: {}",
                glossary.display()
            ));
        }
    }
    Ok(ordinary_drive_path(glossary))
}

/// `canonicalize` returns `\\?\C:\...` on Windows, and the sidecar's glossary
/// capture accepts only the ordinary drive form. UNC and device paths stay as
/// they are, so the glossary's own check still refuses them.
fn ordinary_drive_path(path: PathBuf) -> PathBuf {
    #[cfg(windows)]
    {
        use std::path::{Component, Prefix};
        if let Some(Component::Prefix(prefix)) = path.components().next() {
            if matches!(prefix.kind(), Prefix::VerbatimDisk(_)) {
                if let Some(plain) = path.to_str().and_then(|text| text.strip_prefix(r"\\?\")) {
                    return PathBuf::from(plain);
                }
            }
        }
    }
    path
}

/// Resolve a helper used by the Python sidecar. Every packaged macOS app
/// accepts only its bundled copy; unbundled debug/contributor executables may
/// use the explicitly feature-gated checkout paths.
pub(crate) fn sidecar_helper_bin(file_name: &str) -> PathBuf {
    let file_name = executable_file_name(file_name);
    if let Some(resources) = bundle_resources_dir() {
        #[cfg(target_os = "macos")]
        return macos_packaged_helper_path(
            &resources,
            &file_name,
            &format!("__MALBIT_BUNDLED_{file_name}_MISSING__"),
        );
        #[cfg(not(target_os = "macos"))]
        {
            let path = resources.join("helpers").join(&file_name);
            if path.is_file() {
                return path;
            }
        }
    }
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    {
        return PathBuf::from(format!("__MALBIT_BUNDLED_{}_MISSING__", file_name));
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .map(|root| root.join("audiocap").join(&file_name))
            .unwrap_or_else(|| PathBuf::from("audiocap").join(&file_name))
    }
}

/// Resolve the recordings root only after policy has been successfully read.
/// A broken policy must not silently select a different archive.
pub(crate) fn recordings_dir() -> Result<PathBuf, String> {
    if (strict_production() || development_uses_prod_data())
        && !test_mode()
        && application_support_dir().is_none()
    {
        return Err("private application data root unavailable".into());
    }
    let directory = recordings_dir_with_policy(managed_policy(), default_recordings_dir)?;
    if strict_production() && !test_mode() || allowed_development_path(&directory) {
        return Ok(directory);
    }
    Err("owner recordings are unavailable in test or development mode".into())
}

fn recordings_dir_with_policy(
    policy: Result<crate::policy::ManagedPolicy, String>,
    fallback: impl FnOnce() -> PathBuf,
) -> Result<PathBuf, String> {
    if let Some(path) = policy?.managed_recordings_root {
        return Ok(path);
    }
    Ok(fallback())
}

fn default_recordings_dir() -> PathBuf {
    #[cfg(all(not(debug_assertions), not(feature = "development-runtime")))]
    {
        return application_support_dir()
            .map(|p| p.join("sessions"))
            .unwrap_or_else(|| PathBuf::from("sessions"));
    }
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    {
        if let Some(path) = config_value("MALBIT_RECORDINGS_DIR").map(PathBuf::from) {
            if allowed_development_path(&path) {
                return path;
            }
        }
        application_support_dir()
            .map(|p| p.join("sessions"))
            .unwrap_or_else(|| PathBuf::from("sessions"))
    }
}

/// Total and available bytes on the filesystem holding `path`, or `None` when
/// the platform/filesystem cannot be queried.
///
/// F-22: the session browser reported a size that excluded `clips/` and said
/// nothing at all about whether the disk those recordings land on is about to
/// fill up. A meeting that dies mid-recording because the volume filled is a
/// data-loss event, and the app had no way to warn first.
///
/// `available` is the non-privileged figure (`f_bavail`), i.e. what this user
/// can actually write — not `f_bfree`, which includes root-reserved blocks.
pub(crate) fn filesystem_capacity(path: &std::path::Path) -> Option<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt as _;
        // statvfs wants a directory that exists; walk up until one does, so a
        // not-yet-created recordings dir still reports its future volume.
        let mut probe = path;
        loop {
            if probe.is_dir() {
                break;
            }
            probe = probe.parent()?;
        }
        let c_path = std::ffi::CString::new(probe.as_os_str().as_bytes()).ok()?;
        // SAFETY: `stats` is fully initialized by a successful statvfs, and
        // `c_path` is a valid NUL-terminated string that outlives the call.
        let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c_path.as_ptr(), &mut stats) } != 0 {
            return None;
        }
        // f_frsize is the fragment size the block counts are expressed in;
        // some platforms report 0, in which case f_bsize is the right unit.
        //
        // Widen the native field types before multiplication and saturate
        // at the byte count the storage-status contract can report.
        let unit = u128::from(if stats.f_frsize > 0 {
            stats.f_frsize
        } else {
            stats.f_bsize
        });
        Some((
            u64::try_from(u128::from(stats.f_blocks) * unit).unwrap_or(u64::MAX),
            u64::try_from(u128::from(stats.f_bavail) * unit).unwrap_or(u64::MAX),
        ))
    }
    #[cfg(not(unix))]
    {
        // Windows would need GetDiskFreeSpaceExW; deliberately left unwired
        // rather than shipped unverified. `storage_status` reports null and
        // the pressure level degrades to "unknown" instead of guessing.
        let _ = path;
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn production_data_root_has_private_permissions_before_use() {
        use std::os::unix::fs::PermissionsExt;
        let home = test_application_support_dir()
            .unwrap()
            .join("hl15-private-home");
        std::fs::create_dir_all(&home).unwrap();
        let root = prepare_production_unix_root(&home).unwrap();
        assert_eq!(root, strict_unix_application_support_dir(&home));
        assert_eq!(root.metadata().unwrap().permissions().mode() & 0o777, 0o700);
        std::fs::remove_dir_all(home).unwrap();
    }

    #[test]
    fn recordings_policy_errors_never_evaluate_the_fallback() {
        for policy in [
            Err("managed policy is unreadable".to_string()),
            serde_json::from_str::<crate::policy::ManagedPolicy>(r#"{"unknown":true}"#)
                .map_err(|error| error.to_string()),
            serde_json::from_str::<crate::policy::ManagedPolicy>(r#"{"recording_enabled":"yes"}"#)
                .map_err(|error| error.to_string()),
        ] {
            let expected = policy.as_ref().unwrap_err().clone();
            assert_eq!(
                recordings_dir_with_policy(policy, || panic!("policy error evaluated fallback")),
                Err(expected)
            );
        }
    }

    #[test]
    fn recordings_policy_root_precedes_fallback_and_valid_default_preserves_it() {
        let managed = std::env::temp_dir().join("malbit-managed-schema-only");
        let policy = crate::policy::ManagedPolicy {
            managed_recordings_root: Some(managed.clone()),
            ..Default::default()
        };
        assert_eq!(
            recordings_dir_with_policy(Ok(policy), || panic!("managed root evaluated fallback")),
            Ok(managed)
        );
        let mut calls = 0;
        let fallback = PathBuf::from("unchanged-default-data");
        assert_eq!(
            recordings_dir_with_policy(Ok(Default::default()), || {
                calls += 1;
                fallback.clone()
            }),
            Ok(fallback)
        );
        assert_eq!(calls, 1);
    }

    #[test]
    fn application_support_override_is_development_only() {
        let value = Some(std::ffi::OsString::from("/tmp/malbit-test-support"));
        assert_eq!(
            application_support_override(value.clone(), false),
            Some(PathBuf::from("/tmp/malbit-test-support"))
        );
        assert_eq!(application_support_override(value, true), None);
    }

    #[test]
    fn isolated_paths_reject_owner_descendants_that_do_not_exist() {
        let base = std::env::temp_dir();
        let owner = base.join("malbit-owner-path-test");
        assert!(!outside_owner_root(
            &owner.join("sessions/new.json"),
            &owner
        ));
        assert!(outside_owner_root(
            &base.join("malbit-owner-path-test-dev"),
            &owner
        ));
    }

    #[cfg(unix)]
    #[test]
    fn isolated_paths_reject_symlinks_into_owner_data() {
        let base = test_application_support_dir()
            .unwrap()
            .join("owner-path-links");
        let owner = base.join("owner");
        let alias = base.join("alias");
        std::fs::create_dir_all(&owner).unwrap();
        std::os::unix::fs::symlink(&owner, &alias).unwrap();
        let allowed = outside_owner_root(&alias.join("new.json"), &owner);
        std::fs::remove_dir_all(base).unwrap();
        assert!(!allowed);
    }

    #[cfg(unix)]
    #[test]
    fn development_default_support_root_is_separate_from_strict_user_root() {
        let home = Path::new("/users/example");
        let strict = strict_unix_application_support_dir(home);
        let development = if cfg!(target_os = "macos") {
            development_application_support_dir(&home.join("Library/Application Support"))
        } else {
            development_application_support_dir(&home.join(".local/share"))
        };
        assert_ne!(development, strict);
        let expected = if cfg!(any(target_os = "windows", target_os = "macos")) {
            "Malbit-dev"
        } else {
            "malbit-dev"
        };
        assert_eq!(development.file_name().unwrap(), expected);
    }

    #[cfg(windows)]
    #[test]
    fn development_support_root_uses_separate_windows_name() {
        assert_eq!(
            development_application_support_dir(Path::new(r"C:\Users\example\AppData\Local")),
            Path::new(r"C:\Users\example\AppData\Local\Malbit-dev")
        );
    }

    #[cfg(unix)]
    #[test]
    fn strict_unix_support_root_is_derived_only_from_authenticated_home() {
        let authenticated = Path::new("/authenticated/account");
        let expected = if cfg!(target_os = "macos") {
            PathBuf::from("/authenticated/account/Library/Application Support/Malbit")
        } else {
            PathBuf::from("/authenticated/account/.local/share/malbit")
        };
        assert_eq!(strict_unix_application_support_dir(authenticated), expected);
        // Caller-controlled HOME/XDG values are deliberately absent from the
        // resolver's input surface. The strict application_support_dir branch
        // feeds this helper exclusively from getpwuid(geteuid()).
    }

    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    #[test]
    fn development_port_uses_the_fixed_native_default() {
        if std::env::var_os("TEST_FIXED_NATIVE_PORT_CHILD").is_none() {
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "paths::tests::development_port_uses_the_fixed_native_default",
                    "--nocapture",
                ])
                .env("TEST_FIXED_NATIVE_PORT_CHILD", "1")
                .env("MALBIT_WS_PORT", "45678")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
        assert_eq!(sidecar_port(), SIDECAR_PORT);
    }

    #[test]
    fn private_loopback_ports_avoid_the_os_ephemeral_range() {
        // 2026-08-24: reservations are bind-then-close and may be bound by a
        // child much later. The kernel hands OUTBOUND source ports out of the
        // ephemeral range (49152+), so a reservation there can be silently
        // stolen between "chosen" and "bound" — after which the child fails
        // with EADDRINUSE on every respawn. The chooser must therefore prefer
        // ports below that range (the port-0 fallback is unreachable unless
        // 32 random sub-ephemeral candidates were all simultaneously bound).
        for _ in 0..8 {
            let port = choose_unique_private_loopback_port(&[]);
            assert!(
                (20000..40000).contains(&port),
                "expected a sub-ephemeral port, got {port}"
            );
        }
    }

    #[test]
    fn private_loopback_ports_respect_the_exclusion_list() {
        let first = choose_unique_private_loopback_port(&[]);
        let second = choose_unique_private_loopback_port(&[first]);
        assert_ne!(first, second);
    }

    #[test]
    fn macos_bundle_detection_requires_the_complete_app_shape() {
        let packaged = Path::new("/Applications/Malbit.app/Contents/MacOS/malbit");
        assert_eq!(
            macos_app_resources_dir_for_executable(packaged),
            Some(PathBuf::from("/Applications/Malbit.app/Contents/Resources"))
        );

        // Contributor binaries must remain eligible for checkout helpers.
        assert_eq!(
            macos_app_resources_dir_for_executable(Path::new(
                "/checkout/src-tauri/target/debug/malbit"
            )),
            None
        );
        assert_eq!(
            macos_app_resources_dir_for_executable(Path::new(
                "/tmp/Malbit.app/not-Contents/MacOS/malbit"
            )),
            None
        );
        let missing_app_extension = Path::new("/tmp/Malbit/Contents/MacOS/malbit");
        assert_eq!(
            macos_app_resources_dir_for_executable(missing_app_extension),
            None
        );
    }

    #[test]
    fn macos_packaged_helper_resolution_fails_closed_when_missing() {
        let root = std::env::temp_dir().join(format!(
            "malbit-packaged-helper-resolution-{}",
            uuid::Uuid::new_v4()
        ));
        let resources = root.join("Contents/Resources");
        std::fs::create_dir_all(&resources).unwrap();
        std::fs::create_dir_all(resources.parent().unwrap().join("MacOS")).unwrap();

        let missing = "__MALBIT_TEST_HELPER_MISSING__";
        assert_eq!(
            macos_packaged_helper_path(&resources, "capture-helper", missing),
            PathBuf::from(missing)
        );

        let bundled = resources.parent().unwrap().join("MacOS/capture-helper");
        std::fs::write(&bundled, b"matched generation").unwrap();
        assert_eq!(
            macos_packaged_helper_path(&resources, "capture-helper", missing),
            bundled
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    #[test]
    fn unbundled_capture_helpers_share_the_development_directory() {
        let child_marker = "TEST_CAPTURE_HELPER_DIR_CHILD";
        if std::env::var_os(child_marker).is_none() {
            let directory =
                std::env::temp_dir().join(format!("malbit-saved-helpers-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&directory).unwrap();
            let config = directory.join("config.json");
            let saved = directory.join("fixture-helpers");
            std::fs::write(
                &config,
                serde_json::json!({"MALBIT_NATIVE_HELPER_DIR": saved}).to_string(),
            )
            .unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "paths::tests::unbundled_capture_helpers_share_the_development_directory",
                ])
                .env(child_marker, &saved)
                .env("MALBIT_CONFIG_PATH", config)
                .env("MALBIT_NATIVE_HELPER_DIR", directory.join("ambient"))
                .output()
                .unwrap();
            std::fs::remove_dir_all(directory).unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }
        let root = PathBuf::from(std::env::var_os(child_marker).unwrap());
        let paths = [
            (audiocap_bin(), audio_capture_helper_name()),
            (mic_capture_bin(), microphone_capture_helper_name()),
            (screen_names_bin(), executable_file_name("screen-names")),
        ];
        for (actual, name) in paths {
            assert_eq!(actual, root.join(name));
        }
    }

    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    #[test]
    fn sidecar_helpers_ignore_retired_path_overrides() {
        if std::env::var_os("TEST_RETIRED_HELPER_CHILD").is_none() {
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "paths::tests::sidecar_helpers_ignore_retired_path_overrides",
                    "--nocapture",
                ])
                .env("TEST_RETIRED_HELPER_CHILD", "1")
                .env("MALBIT_SPEECH_DRAFT_BIN", "/retired/speech-draft")
                .env("MALBIT_RESOURCE_MONITOR_BIN", "/retired/resource-monitor")
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
            return;
        }
        for name in ["speech-draft", "resource-monitor"] {
            let resolved = sidecar_helper_bin(name);
            assert_ne!(resolved, PathBuf::from(format!("/retired/{name}")));
            assert_eq!(
                resolved.file_name(),
                Some(std::ffi::OsStr::new(&executable_file_name(name))),
            );
        }
    }

    #[test]
    #[cfg(any(debug_assertions, feature = "development-runtime"))]
    fn developer_sidecar_path_comes_from_the_saved_config() {
        if std::env::var_os("TEST_SAVED_SIDECAR_PATH_CHILD").is_none() {
            let directory =
                std::env::temp_dir().join(format!("malbit-saved-sidecar-{}", uuid::Uuid::new_v4()));
            std::fs::create_dir(&directory).unwrap();
            let config = directory.join("config.json");
            let saved = directory.join("saved-sidecar");
            std::fs::write(
                &config,
                serde_json::json!({"MALBIT_SIDECAR_DIR": saved}).to_string(),
            )
            .unwrap();
            let output = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "paths::tests::developer_sidecar_path_comes_from_the_saved_config",
                ])
                .env("TEST_SAVED_SIDECAR_PATH_CHILD", &saved)
                .env("MALBIT_CONFIG_PATH", config)
                .env("MALBIT_SIDECAR_DIR", directory.join("ambient"))
                .output()
                .unwrap();
            std::fs::remove_dir_all(directory).unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stdout)
            );
            return;
        }
        let saved = PathBuf::from(std::env::var_os("TEST_SAVED_SIDECAR_PATH_CHILD").unwrap());
        assert_eq!(sidecar_source(), (saved, SidecarProvenance::DevCheckout));
    }

    #[test]
    fn sidecar_source_reports_a_provenance_for_whatever_it_resolves() {
        // The contract R-24 depends on: every resolution is labelled. A path
        // with no provenance is exactly the state the audit found — an app
        // running code it cannot describe.
        let (path, provenance) = sidecar_source();
        assert_eq!(path, sidecar_dir(), "the two entry points must agree");
        match provenance {
            SidecarProvenance::Bundled => assert!(
                path.join("main.py").is_file(),
                "bundled provenance claimed for a path with no main.py: {path:?}"
            ),
            SidecarProvenance::Missing => assert!(
                path.to_string_lossy().contains("MISSING"),
                "missing provenance must resolve to the sentinel, got {path:?}"
            ),
            // A dev checkout may or may not exist on disk (a fresh worktree
            // has no venv); the point is only that it is *named* as mutable.
            SidecarProvenance::DevCheckout => {}
        }
        assert!(!provenance.as_str().is_empty());
    }

    #[cfg(windows)]
    #[test]
    fn only_a_verbatim_drive_path_loses_its_prefix() {
        for (given, expected) in [
            (r"\\?\C:\a\glossary", r"C:\a\glossary"),
            (
                r"\\?\UNC\server\share\glossary",
                r"\\?\UNC\server\share\glossary",
            ),
            (r"C:\a\glossary", r"C:\a\glossary"),
        ] {
            assert_eq!(ordinary_drive_path(given.into()), PathBuf::from(expected));
        }
    }

    #[test]
    fn base_glossary_resolution_is_bound_to_the_selected_sidecar_generation() {
        let root = std::env::temp_dir().join(format!(
            "malbit-generation-bound-glossary-{}",
            uuid::Uuid::new_v4()
        ));
        let bundled_sidecar = root.join("Malbit.app/Contents/Resources/sidecar");
        let bundled_glossary = root.join("Malbit.app/Contents/Resources/glossary");
        let dev_sidecar = root.join("checkout/sidecar");
        let dev_glossary = root.join("checkout/glossary");
        let staged_sidecar = root.join("isolated/staged-sidecar");
        let staged_glossary = root.join("isolated/glossary");
        for path in [
            &bundled_sidecar,
            &bundled_glossary,
            &dev_sidecar,
            &dev_glossary,
            &staged_sidecar,
            &staged_glossary,
        ] {
            std::fs::create_dir_all(path).unwrap();
        }

        assert_eq!(
            base_glossary_dir_for_with_resources(
                &bundled_sidecar,
                SidecarProvenance::Bundled,
                bundled_sidecar.parent(),
            )
            .unwrap(),
            ordinary_drive_path(bundled_glossary.canonicalize().unwrap())
        );
        assert_eq!(
            base_glossary_dir_for(&dev_sidecar, SidecarProvenance::DevCheckout).unwrap(),
            ordinary_drive_path(dev_glossary.canonicalize().unwrap())
        );
        assert_eq!(
            base_glossary_dir_for(&staged_sidecar, SidecarProvenance::DevCheckout).unwrap(),
            ordinary_drive_path(staged_glossary.canonicalize().unwrap())
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn base_glossary_resolution_never_falls_back_across_generations() {
        let root = std::env::temp_dir().join(format!(
            "malbit-no-cross-generation-glossary-{}",
            uuid::Uuid::new_v4()
        ));
        let dev_sidecar = root.join("checkout/sidecar");
        let unrelated_bundle_glossary = root.join("Malbit.app/Contents/Resources/glossary");
        std::fs::create_dir_all(&dev_sidecar).unwrap();
        std::fs::create_dir_all(&unrelated_bundle_glossary).unwrap();

        let missing_dev =
            base_glossary_dir_for(&dev_sidecar, SidecarProvenance::DevCheckout).unwrap_err();
        assert!(missing_dev.contains("sibling base glossary is unavailable"));
        let missing_sidecar =
            base_glossary_dir_for(&dev_sidecar, SidecarProvenance::Missing).unwrap_err();
        assert!(missing_sidecar.contains("missing sidecar"));

        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn base_glossary_resolution_rejects_relative_sidecar_paths() {
        let error = base_glossary_dir_for(
            Path::new("relative/sidecar"),
            SidecarProvenance::DevCheckout,
        )
        .unwrap_err();
        assert!(error.contains("must be absolute"));
    }

    #[cfg(unix)]
    #[test]
    fn base_glossary_resolution_rejects_a_symlink_root() {
        use std::os::unix::fs::symlink;

        let root =
            std::env::temp_dir().join(format!("malbit-symlink-glossary-{}", uuid::Uuid::new_v4()));
        let sidecar = root.join("checkout/sidecar");
        let target = root.join("other-generation/glossary");
        std::fs::create_dir_all(&sidecar).unwrap();
        std::fs::create_dir_all(&target).unwrap();
        symlink(&target, root.join("checkout/glossary")).unwrap();

        let error = base_glossary_dir_for(&sidecar, SidecarProvenance::DevCheckout).unwrap_err();
        assert!(error.contains("not a real directory"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn bundled_sidecar_cannot_escape_resources_through_a_symlink() {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!(
            "malbit-bundled-sidecar-containment-{}",
            uuid::Uuid::new_v4()
        ));
        let resources = root.join("Malbit.app/Contents/Resources");
        let external = root.join("external");
        std::fs::create_dir_all(external.join("sidecar")).unwrap();
        std::fs::create_dir_all(external.join("glossary")).unwrap();
        std::fs::create_dir_all(&resources).unwrap();
        symlink(external.join("sidecar"), resources.join("sidecar")).unwrap();
        symlink(external.join("glossary"), resources.join("glossary")).unwrap();

        let error = base_glossary_dir_for_with_resources(
            &resources.join("sidecar"),
            SidecarProvenance::Bundled,
            Some(&resources),
        )
        .unwrap_err();
        assert!(error.contains("not a real directory") || error.contains("outside"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn meeting_activity_requires_a_contained_bundled_helper() {
        use std::os::unix::fs::symlink;

        let root =
            std::env::temp_dir().join(format!("malbit-meeting-activity-{}", uuid::Uuid::new_v4()));
        let macos = root.join("Malbit.app/Contents/MacOS");
        let executable = macos.join("malbit");
        let helper = macos.join("meeting-activity");
        let missing = PathBuf::from("__MALBIT_BUNDLED_MEETING_ACTIVITY_MISSING__");
        std::fs::create_dir_all(&macos).unwrap();
        assert_eq!(meeting_activity_path_for_executable(&executable), missing);
        std::fs::write(&helper, b"inert fixture").unwrap();
        assert_eq!(meeting_activity_path_for_executable(&executable), helper);
        assert_eq!(
            meeting_activity_path_for_executable(&root.join("checkout/target/debug/malbit")),
            missing
        );

        let external_file = root.join("outside");
        std::fs::rename(&helper, &external_file).unwrap();
        symlink(&external_file, &helper).unwrap();
        assert_eq!(meeting_activity_path_for_executable(&executable), missing);
        std::fs::remove_file(&helper).unwrap();

        let external_dir = root.join("outside-macos");
        std::fs::rename(&macos, &external_dir).unwrap();
        std::fs::write(external_dir.join("meeting-activity"), b"inert fixture").unwrap();
        symlink(&external_dir, &macos).unwrap();
        assert_eq!(meeting_activity_path_for_executable(&executable), missing);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn bundled_resources_root_cannot_be_a_symlink_to_a_complete_external_tree() {
        use std::os::unix::fs::symlink;

        let root = std::env::temp_dir().join(format!(
            "malbit-bundled-resources-root-escape-{}",
            uuid::Uuid::new_v4()
        ));
        let contents = root.join("Malbit.app/Contents");
        let resources = contents.join("Resources");
        let external = root.join("external-complete-resources");
        std::fs::create_dir_all(external.join("sidecar")).unwrap();
        std::fs::create_dir_all(external.join("glossary")).unwrap();
        std::fs::create_dir_all(&contents).unwrap();
        symlink(&external, &resources).unwrap();

        let error = base_glossary_dir_for_with_resources(
            &resources.join("sidecar"),
            SidecarProvenance::Bundled,
            Some(&resources),
        )
        .unwrap_err();
        assert!(error.contains("Resources directory is not a real non-link directory"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn filesystem_capacity_reads_a_real_volume() {
        let temp = std::env::temp_dir();
        let Some((capacity, available)) = filesystem_capacity(&temp) else {
            // Non-unix: reporting nothing is the documented behavior.
            assert!(!cfg!(unix), "unix must be able to statvfs {temp:?}");
            return;
        };
        assert!(capacity > 0, "temp volume reported a zero capacity");
        assert!(
            available <= capacity,
            "available {available} exceeds capacity {capacity}"
        );
        // A path that does not exist yet must still resolve via its parent.
        let unborn = temp.join("malbit-nonexistent-dir-for-capacity-probe");
        assert!(filesystem_capacity(&unborn).is_some());
    }

    #[test]
    fn config_value_parsing() {
        let raw =
            r#"{"MALBIT_SIDECAR_DIR": "/tmp/sc", "MALBIT_DIARIZE": "0", "EMPTY": "", "NUM": 5}"#;
        assert_eq!(
            config_value_from_str(raw, "MALBIT_SIDECAR_DIR"),
            Some("/tmp/sc".into())
        );
        assert_eq!(
            config_value_from_str(raw, "MALBIT_DIARIZE"),
            Some("0".into())
        );
        assert_eq!(config_value_from_str(raw, "EMPTY"), None); // empty string → unset
        assert_eq!(config_value_from_str(raw, "NUM"), None); // non-string → unset
        assert_eq!(config_value_from_str(raw, "MISSING"), None);
        assert_eq!(config_value_from_str("not json", "KEY"), None);
    }

    #[test]
    fn update_channel_values_are_closed_and_stable_by_default() {
        for raw in [None, Some(""), Some("beta"), Some("PILOT")] {
            assert_eq!(parse_update_channel(raw), ("stable", false));
        }
        assert_eq!(parse_update_channel(Some("pilot")), ("pilot", true));
        assert_eq!(parse_update_channel(Some("stable")), ("stable", true));
    }
}
