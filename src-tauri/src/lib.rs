use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

#[cfg(not(feature = "isolated-replay"))]
use tauri::menu::{CheckMenuItemBuilder, MenuBuilder, MenuItemBuilder};
#[cfg(not(feature = "isolated-replay"))]
use tauri::tray::TrayIconBuilder;
use tauri::{Listener, Manager, RunEvent};
#[cfg(not(feature = "isolated-replay"))]
use tauri_plugin_autostart::{MacosLauncher, ManagerExt as _};

mod build_identity;
mod capture_owned_stop;
mod commands;
mod config;
mod exit_lifecycle;
mod hardware_profile;
mod held_handle_boundary;
mod incident_log;
mod meeting_detection;
mod meeting_detection_owner;
mod minutes_semantic_authority;
mod model_install;
mod network_guard;
mod paths;
mod platform;
mod policy;
mod policy_data;
#[cfg(all(test, target_os = "macos"))]
#[path = "../private_stage_inputs.rs"]
mod private_stage_inputs;
mod runtime_authority;
mod sidecar_retirement;
mod startup_context;
mod supervisor;
mod update_guard;

include!("generated_protocol.rs");

use build_identity::{build_identity, build_identity_value, log_build_identity_once};
use commands::*;
use hardware_profile::device_profile_status;
use meeting_detection_owner::{
    MeetingDetectionAction, MeetingDetectionOwner, MeetingDetectionStatus,
};
use model_install::ModelInstallState;
use paths::{choose_unique_private_loopback_port, port_in_use, sidecar_port};
use policy::{
    active_profile_runtime_value_or_dev_default, managed_policy, production_models_ready_for,
    production_profile_ready, runtime_profile, runtime_profile_artifact_or_dev_default,
    selected_profile_id, RuntimeProfile, RuntimeSpawnPath,
};
use supervisor::{
    accept_sidecar_spawn_outcome, models_ready_for_runtime, ollama_restart_signal_path,
    shutdown_sidecar_child, spawn_capture_supervisor, spawn_ollama_manager, spawn_sidecar,
    spawn_supervisor, spawn_whisper_server, spawn_whisper_supervisor, take_and_stop,
    CaptureSupervision, OllamaState, SidecarState, WhisperState,
};
use update_guard::{
    update_check_signed, update_discard_verified, update_download_verified, update_install_guard,
    update_install_reserved,
};
#[cfg(target_os = "macos")]
static MAC_EXIT_PENDING: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "macos")]
static MAC_EXIT_COMPLETE: AtomicBool = AtomicBool::new(false);
#[cfg(target_os = "macos")]
static MAC_EXIT_ACTIVITY: std::sync::OnceLock<Arc<std::sync::atomic::AtomicUsize>> =
    std::sync::OnceLock::new();

/// The event callback only dispatches. The explicit Save decision remains
/// authoritative; dispatch, admission and teardown share one absolute bound.
#[cfg(target_os = "macos")]
fn defer_macos_exit(app: &tauri::AppHandle, code: Option<i32>, deadline: std::time::Instant) {
    let activity = MAC_EXIT_ACTIVITY
        .get_or_init(|| Arc::new(std::sync::atomic::AtomicUsize::new(0)))
        .clone();
    if activity.load(Ordering::SeqCst) != 0 {
        return;
    }
    if MAC_EXIT_PENDING.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    let failed_app = app.clone();
    if let Err(error) = std::thread::Builder::new()
        .name("macos-exit-coordinator".into())
        .spawn(move || {
            let admission_app = app.clone();
            let admission = exit_lifecycle::admit_before(deadline, activity.clone(), move || {
                let state = admission_app
                    .try_state::<SidecarState>()
                    .ok_or("sidecar owner unavailable")?;
                supervisor::reserve_capture_close(&state)?;
                Ok(!commands::defer_exit_for_session(&admission_app))
            });
            match admission {
                Ok(true) => {
                    platform::dictation::shutdown(&app);
                }
                Ok(false) => {
                    MAC_EXIT_PENDING.store(false, Ordering::SeqCst);
                    return;
                }
                Err(error) => {
                    MAC_EXIT_PENDING.store(false, Ordering::SeqCst);
                    commands::hold_capture_stop_close(&app, error);
                    return;
                }
            }
            let capture_app = app.clone();
            let model_app = app.clone();
            let detector_app = app.clone();
            let tasks: Vec<exit_lifecycle::Task> = vec![
                Box::new(move |deadline| {
                    let state = capture_app
                        .try_state::<SidecarState>()
                        .ok_or("sidecar owner unavailable")?;
                    state.shutting_down.store(true, Ordering::SeqCst);
                    // Reserve the final 500ms for Python/tree retirement. A capture
                    // refusal keeps the original helper and never kills Python.
                    supervisor::stop_owned_captures_before(
                        &state,
                        deadline - Duration::from_millis(500),
                    )?;
                    let mut slot = state
                        .child
                        .try_lock()
                        .map_err(|_| "sidecar owner busy; custody retained")?;
                    sidecar_retirement::retire_slot(&mut *slot, |child| {
                        supervisor::shutdown_sidecar_child_before(
                            child,
                            &state.token,
                            state.port,
                            deadline,
                        )
                    })?;
                    drop(slot);
                    Ok(())
                }),
                Box::new(move |deadline| {
                    if let Some(state) = model_app.try_state::<SidecarState>() {
                        state.shutting_down.store(true, Ordering::SeqCst);
                    }
                    let state = model_app
                        .try_state::<OllamaState>()
                        .ok_or("model owner unavailable")?;
                    if let Some(broker) = &state.broker {
                        broker.shutdown()?;
                    }
                    let mut slot = state
                        .child
                        .try_lock()
                        .map_err(|_| "model owner busy; custody retained")?;
                    sidecar_retirement::retire_slot(&mut *slot, |child| {
                        supervisor::shutdown_child_before(child, deadline)
                    })
                }),
                Box::new(move |deadline| {
                    let owner = detector_app
                        .try_state::<MeetingDetectionOwner>()
                        .ok_or("detector owner unavailable")?;
                    loop {
                        if std::time::Instant::now() >= deadline {
                            return Err("detector deadline; custody retained".into());
                        }
                        if owner.shutdown() != meeting_detection_owner::Retirement::Pending {
                            return Ok(());
                        }
                        std::thread::sleep(
                            Duration::from_millis(5)
                                .min(deadline.saturating_duration_since(std::time::Instant::now())),
                        );
                    }
                }),
            ];
            match exit_lifecycle::run_tracked(deadline, tasks, activity) {
                Ok(()) => {
                    MAC_EXIT_COMPLETE.store(true, Ordering::SeqCst);
                    MAC_EXIT_PENDING.store(false, Ordering::SeqCst);
                    app.exit(code.unwrap_or(0));
                }
                Err(error) => {
                    MAC_EXIT_PENDING.store(false, Ordering::SeqCst);
                    commands::hold_capture_stop_close(&app, error);
                }
            }
        })
    {
        MAC_EXIT_PENDING.store(false, Ordering::SeqCst);
        commands::hold_capture_stop_close(
            &failed_app,
            format!("exit coordinator unavailable: {error}"),
        );
    }
}

fn meeting_detection_snapshot(
    app: &tauri::AppHandle,
) -> Result<meeting_detection_owner::Snapshot, ()> {
    let sidecar = app.try_state::<SidecarState>().ok_or(())?;
    let ollama = app.try_state::<OllamaState>().ok_or(())?;
    let whisper = app.try_state::<WhisperState>().ok_or(())?;
    let close = app.try_state::<CloseGuard>().ok_or(())?;
    let capture_pending = app
        .try_state::<update_guard::UpdateActivitySources>()
        .ok_or(())?
        .meeting_capture_pending()
        .map_err(|_| ())?;
    let mut excluded = Vec::new();
    let mut recording = sidecar.mic_sup.should_run.load(Ordering::SeqCst)
        || sidecar.system_sup.should_run.load(Ordering::SeqCst)
        || sidecar.mic_sup.respawn_pending.load(Ordering::SeqCst)
        || sidecar.system_sup.respawn_pending.load(Ordering::SeqCst)
        || sidecar.mic_sup.stop_requested.load(Ordering::SeqCst)
        || sidecar.system_sup.stop_requested.load(Ordering::SeqCst);
    for (slot, capture) in [
        (&sidecar.child, false),
        (&sidecar.audiocap, true),
        (&sidecar.mic_capture, true),
        (&sidecar.screen_names, false),
        (&ollama.child, false),
    ] {
        let mut slot = slot.lock().map_err(|_| ())?;
        if let Some(child) = slot.as_mut() {
            if child.try_wait().map_err(|_| ())?.is_none() {
                excluded.push(child.id());
                recording |= capture;
            }
        }
    }
    if let Some(whisper) = whisper.child.lock().map_err(|_| ())?.as_mut() {
        if whisper.process.try_wait().map_err(|_| ())?.is_none() {
            excluded.push(whisper.process.id());
        }
    }
    Ok(meeting_detection_owner::Snapshot {
        excluded,
        suppression: meeting_detection::Suppression {
            recording,
            pending: close.pending() || sidecar.capture_exit_pending.load(Ordering::SeqCst),
            finalizing: capture_pending,
        },
    })
}

#[tauri::command]
fn meeting_detection_status(owner: tauri::State<MeetingDetectionOwner>) -> MeetingDetectionStatus {
    owner.status()
}

#[tauri::command]
fn set_meeting_detection_enabled(
    app: tauri::AppHandle,
    owner: tauri::State<MeetingDetectionOwner>,
    enabled: bool,
) -> MeetingDetectionStatus {
    use tauri::Emitter;
    // Only an explicit opt-in resolves or examines the helper; neither an env
    // override nor a renderer-supplied path can reach this native command.
    let path = if enabled && cfg!(target_os = "macos") {
        let path = paths::meeting_activity_bin();
        (path.is_absolute() && path.is_file()).then_some(path)
    } else {
        None
    };
    let observer_app = app.clone();
    owner.set_enabled(
        enabled,
        path,
        Arc::new(move || meeting_detection_snapshot(&observer_app)),
        Arc::new(move |status| {
            let _ = app.emit("meeting-detection-state", status);
        }),
    )
}

#[tauri::command]
fn meeting_detection_action(
    owner: tauri::State<MeetingDetectionOwner>,
    action: MeetingDetectionAction,
    generation: u64,
) -> MeetingDetectionStatus {
    owner.action(action, generation)
}

pub(crate) fn strict_production() -> bool {
    cfg!(all(
        not(debug_assertions),
        not(feature = "development-runtime")
    ))
}

/// TEMPORARY (owner decision D, owner's laptop only): a `development-runtime`
/// build must be impossible to mistake for a release. Remove once the Windows
/// held-handle boundary lifts the strict refusal (see
/// docs/production-goal/WINDOWS_HELD_HANDLES_DESIGN.md).
const DEV_RUNTIME_WINDOW_TITLE: &str = "Malbit \u{2014} development build (not for distribution)";

fn main_window_title_for(dev_runtime: bool) -> Option<&'static str> {
    dev_runtime.then_some(DEV_RUNTIME_WINDOW_TITLE)
}

fn display_version_for(base: &str, dev_runtime: bool) -> String {
    if dev_runtime {
        format!("{base}-dev-runtime")
    } else {
        base.to_string()
    }
}

/// The version a person sees (diagnostics, status, startup line). Never used
/// for release-identity comparisons, which keep `CARGO_PKG_VERSION`.
pub(crate) fn display_app_version() -> String {
    display_version_for(
        env!("CARGO_PKG_VERSION"),
        cfg!(feature = "development-runtime"),
    )
}

/// A no-window, no-capture launch probe for the exact packaged executable.
///
/// Unit tests compile the strict branches, but they cannot prove the `.app`
/// binary launches on its declared OS floor or that the bundle resolves as a
/// bundle at runtime. The macOS-26 release runner invokes this explicit CLI
/// switch. It prints only build/readiness metadata and returns before process
/// containment, model loading, sidecar spawn, Tauri plugins, or audio helpers.
fn headless_release_smoke_requested() -> bool {
    std::env::args_os()
        .skip(1)
        .any(|arg| arg == "--malbit-headless-release-smoke")
}

fn headless_release_smoke_report() -> serde_json::Value {
    let runtime_status = commands::runtime_status_value(false, true);
    let device_profile = runtime_status
        .get("device_profile")
        .cloned()
        .unwrap_or_else(|| serde_json::json!({}));
    let immutable_runtime = policy::ensure_immutable_runtime();
    serde_json::json!({
        "schema_version": 1,
        "build_identity": build_identity_value(),
        "runtime_status": runtime_status,
        "fail_closed": {
            "immutable_runtime_admitted": immutable_runtime.is_ok(),
            "immutable_runtime_reason": immutable_runtime.err(),
            "production_profile_ready": production_profile_ready(&device_profile),
            "production_models_ready": policy::production_models_ready(),
        },
        "side_effects": {
            "audio_helpers_started": false,
            "model_processes_started": false,
            "tauri_runtime_started": false,
        },
    })
}

// ---------------------------------------------------------------------------
// Tray / menu-bar icon
// ---------------------------------------------------------------------------

#[cfg(not(feature = "isolated-replay"))]
fn setup_tray(app: &tauri::App) -> tauri::Result<()> {
    let autostart_enabled = app.autolaunch().is_enabled().unwrap_or(false);

    let show_hide = MenuItemBuilder::with_id("show_hide", "Show/Hide HUD").build(app)?;
    let restart = MenuItemBuilder::with_id("restart_sidecar", "Restart Sidecar").build(app)?;
    let autostart_item = CheckMenuItemBuilder::with_id("autostart", "Start at Login")
        .checked(autostart_enabled)
        .build(app)?;
    let quit = MenuItemBuilder::with_id("quit", "Quit Malbit").build(app)?;
    let menu = MenuBuilder::new(app)
        .item(&show_hide)
        .item(&restart)
        .separator()
        .item(&autostart_item)
        .separator()
        .item(&quit)
        .build()?;

    // Handle to sync the checkbox with the REAL autostart state after toggling
    // (the UI flips it optimistically; enable/disable can fail).
    let autostart_handle = autostart_item.clone();
    let mut tray = TrayIconBuilder::with_id("malbit-tray")
        .menu(&menu)
        .show_menu_on_left_click(true)
        .tooltip("Malbit")
        .on_menu_event(move |app, event| match event.id().as_ref() {
            "show_hide" => {
                if let Some(win) = app.get_webview_window("main") {
                    // Windows reports a minimised window as visible.
                    let minimised =
                        cfg!(target_os = "windows") && win.is_minimized().unwrap_or(false);
                    if win.is_visible().unwrap_or(true) && !minimised {
                        let _ = win.hide();
                    } else {
                        commands::reveal_window(&win);
                    }
                }
            }
            "restart_sidecar" => {
                let state = app.state::<SidecarState>();
                match commands::restart_sidecar_owned(&state) {
                    Ok(()) => println!("[tauri] sidecar restart requested from tray"),
                    Err(e) => eprintln!("[tauri] tray restart: {e}"),
                }
            }
            "autostart" => {
                let autolaunch = app.autolaunch();
                let result = if autolaunch.is_enabled().unwrap_or(false) {
                    autolaunch.disable()
                } else {
                    autolaunch.enable()
                };
                if let Err(e) = result {
                    eprintln!("[tauri] autostart toggle failed: {e}");
                }
                let _ = autostart_handle.set_checked(autolaunch.is_enabled().unwrap_or(false));
            }
            "quit" => app.exit(0),
            _ => {}
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

// The singleton socket and login agent live outside the replay root.
trait HostPlugins {
    fn with_host_plugins(self) -> Self;
}

impl HostPlugins for tauri::Builder<tauri::Wry> {
    fn with_host_plugins(self) -> Self {
        #[cfg(feature = "isolated-replay")]
        return self;

        #[cfg(not(feature = "isolated-replay"))]
        self
            // single-instance MUST be the first plugin: a second launch (e.g. the
            // user double-clicks the .app again) then just shows + focuses the
            // existing HUD instead of booting a duplicate stack.
            .plugin(tauri_plugin_single_instance::init(|app, _argv, _cwd| {
                if let Some(win) = app.get_webview_window("main") {
                    commands::reveal_window(&win);
                }
            }))
            .plugin(tauri_plugin_global_shortcut::Builder::new().build())
            .plugin(tauri_plugin_autostart::init(
                MacosLauncher::LaunchAgent,
                None,
            ))
    }
}

// ---------------------------------------------------------------------------
// App entry
// ---------------------------------------------------------------------------

pub fn run() {
    let boot_started = std::time::Instant::now();
    // R-24: the very first thing on stdout is what this binary is. A log
    // capture from a user's machine now identifies the exact commit, build
    // time, dependency-lockfile digest and sidecar provenance behind whatever
    // follows it — the identity gap F-02 is about, closed before any other
    // subsystem can fail and muddy the record.
    log_build_identity_once();

    #[cfg(target_os = "linux")]
    let context = {
        let context = tauri::generate_context!();
        paths::set_linux_bundle_product_name(&context.package_info().name);
        context
    };

    if headless_release_smoke_requested() {
        println!(
            "STRICT_RELEASE_SMOKE_JSON={}",
            serde_json::to_string(&headless_release_smoke_report())
                .expect("headless release smoke report is serializable")
        );
        return;
    }

    if paths::application_support_dir().is_none() {
        eprintln!("[tauri] private application data root unavailable");
        return;
    }

    #[cfg(unix)]
    platform::ipc::install_termination_handlers();

    let token = uuid::Uuid::new_v4().to_string();
    if let Err(error) = platform::initialize(&token) {
        if runtime_profile() == RuntimeProfile::Strict {
            panic!("Malbit cannot establish required process containment: {error}");
        }
        eprintln!("[tauri] process containment initialization failed: {error}");
    }
    let device_profile = device_profile_status();
    let profile_id = selected_profile_id(&device_profile);
    let asr_artifact =
        runtime_profile_artifact_or_dev_default(&device_profile, "asr", "whisper-large-v3-turbo");
    let translation_artifact =
        runtime_profile_artifact_or_dev_default(&device_profile, "translation", "qwen3-8b-ollama");
    let whisper_runtime_artifact = active_profile_runtime_value_or_dev_default(
        &device_profile,
        "runtime_artifact",
        "whisper-server-windows-cuda-x64",
    );
    let policy_ready = managed_policy().is_ok();
    let control_port = sidecar_port();
    let ollama_port = choose_unique_private_loopback_port(&[control_port]);
    let whisper_port = choose_unique_private_loopback_port(&[control_port, ollama_port]);
    let shutting_down = Arc::new(AtomicBool::new(false));
    let whisper_child = Arc::new(Mutex::new(None));
    let whisper_runtime_ready = Arc::new(AtomicBool::new(false));
    let whisper_started =
        if models_ready_for_runtime(profile_id.as_deref(), &asr_artifact, &translation_artifact) {
            spawn_whisper_server(supervisor::WhisperSpawnOptions {
                child_arc: &whisper_child,
                ready: &whisper_runtime_ready,
                shutting_down: &shutting_down,
                port: whisper_port,
                asr_artifact: &asr_artifact,
                runtime_artifact: &whisper_runtime_artifact,
                profile_id: profile_id.as_deref(),
                translation_artifact: &translation_artifact,
                spawn_path: RuntimeSpawnPath::InitialWindowsWhisper,
            })
        } else {
            None
        };
    let whisper_ready = !cfg!(target_os = "windows") || whisper_started.is_some();
    let ollama_child = Arc::new(Mutex::new(None::<Child>));
    let ollama_binary_missing = Arc::new(AtomicBool::new(false));
    let sidecar_permanent_failure = Arc::new(AtomicBool::new(false));
    let child_arc = Arc::new(Mutex::new(None::<Child>));
    #[cfg(target_os = "macos")]
    let ollama_broker = if runtime_profile() == RuntimeProfile::Strict {
        crate::paths::bundle_resources_dir().and_then(|resources| {
            match supervisor::OllamaBroker::start(
                Arc::clone(&child_arc),
                Arc::clone(&ollama_child),
                Arc::clone(&shutting_down),
                Arc::clone(&sidecar_permanent_failure),
                ollama_port,
                resources.join("ollama/ollama"),
                resources.join("ollama/lib/ollama/llama-server"),
            ) {
                Ok(broker) => Some(broker),
                Err(error) => {
                    eprintln!("[tauri] owned Ollama broker unavailable: {error}");
                    None
                }
            }
        })
    } else {
        None
    };
    #[cfg(target_os = "macos")]
    let ollama_broker_socket = ollama_broker
        .as_ref()
        .and_then(|broker| broker.socket_path().map(std::path::Path::to_path_buf));
    #[cfg(not(target_os = "macos"))]
    let ollama_broker_socket: Option<std::path::PathBuf> = None;

    // Don't double-spawn if a sidecar is already listening (manual dev runs).
    let child = if !policy_ready && runtime_profile() == RuntimeProfile::Strict {
        eprintln!("[tauri] managed policy is invalid; sidecar start refused");
        None
    } else if !production_models_ready_for(&asr_artifact, &translation_artifact) {
        println!("[tauri] verified models are not installed yet; sidecar start deferred");
        None
    } else if !whisper_ready {
        eprintln!("[tauri] Windows ASR runtime is not ready; sidecar start deferred");
        None
    } else if port_in_use(sidecar_port()) {
        eprintln!(
            "[tauri] private sidecar port collision; refusing to attach to an unowned process"
        );
        None
    } else {
        let child = accept_sidecar_spawn_outcome(
            spawn_sidecar(
                supervisor::SidecarSpawnOptions {
                    token: &token,
                    ollama_port,
                    ollama_broker_socket: ollama_broker_socket.as_deref(),
                    whisper_port,
                    profile_id: profile_id.as_deref(),
                    asr_artifact: &asr_artifact,
                    translation_artifact: &translation_artifact,
                    spawn_path: RuntimeSpawnPath::InitialSidecar,
                },
                #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
                ollama_broker.as_ref(),
            ),
            sidecar_permanent_failure.as_ref(),
        );
        child
    };

    *child_arc.lock().expect("unpublished sidecar slot") = child;
    let audiocap = Arc::new(Mutex::new(None::<Child>));
    let mic_capture = Arc::new(Mutex::new(None::<Child>));
    let screen_names = Arc::new(Mutex::new(None::<Child>));
    let meeting_owner = MeetingDetectionOwner::default();
    // Shared with the sidecar supervisor so a process death can be attributed
    // to the exact active capture session in the content-free incident ledger.
    let capture_exit_pending = Arc::new(AtomicBool::new(false));
    let mic_sup = CaptureSupervision::new().with_exit_pending(capture_exit_pending.clone());
    let system_sup = CaptureSupervision::new().with_exit_pending(capture_exit_pending.clone());

    spawn_supervisor(
        supervisor::SidecarSupervisorOptions {
            child_arc: Arc::clone(&child_arc),
            shutting_down: Arc::clone(&shutting_down),
            permanent_failure: Arc::clone(&sidecar_permanent_failure),
            token: token.clone(),
            ollama_port,
            ollama_broker_socket,
            whisper_port,
            #[cfg(target_os = "windows")]
            whisper_runtime_ready: Arc::clone(&whisper_runtime_ready),
            profile_id: profile_id.clone(),
            asr_artifact: asr_artifact.clone(),
            translation_artifact: translation_artifact.clone(),
            mic_sup: mic_sup.clone(),
            system_sup: system_sup.clone(),
        },
        #[cfg(all(target_os = "macos", feature = "owned-ollama-control-candidate"))]
        ollama_broker.clone(),
    );
    spawn_whisper_supervisor(supervisor::WhisperSupervisorOptions {
        child_arc: Arc::clone(&whisper_child),
        ready: Arc::clone(&whisper_runtime_ready),
        shutting_down: Arc::clone(&shutting_down),
        port: whisper_port,
        profile_id: profile_id.clone(),
        asr_artifact: asr_artifact.clone(),
        translation_artifact: translation_artifact.clone(),
        runtime_artifact: whisper_runtime_artifact,
    });

    let state = SidecarState {
        token,
        port: sidecar_port(),
        child: child_arc,
        shutting_down: Arc::clone(&shutting_down),
        audiocap,
        mic_capture,
        mic_sup,
        system_sup,
        screen_names,
        names_sup: CaptureSupervision::new().with_exit_pending(capture_exit_pending.clone()),
        capture_exit_pending,
        capture_close: Mutex::new(supervisor::CaptureCloseAdmission::default()),
        capture_session: Mutex::new(None),
    };
    let ollama_state = OllamaState {
        child: ollama_child,
        binary_missing: ollama_binary_missing,
        port: ollama_port,
        #[cfg(target_os = "macos")]
        broker: ollama_broker,
    };
    let whisper_state = WhisperState {
        child: whisper_child,
        ready: whisper_runtime_ready,
        shutting_down: Arc::clone(&shutting_down),
        port: whisper_port,
    };
    let model_install_state = ModelInstallState {
        installing: Arc::new(AtomicBool::new(false)),
    };
    // MX.004: the backend's own view of "is a meeting live right now" — the two
    // capture-helper handles plus the model-installer flag. Shared (not copied)
    // with SidecarState/ModelInstallState so the updater guard and the commands
    // that start and stop capture are looking at the same processes.
    let update_activity = update_guard::UpdateActivitySources::new(
        Arc::clone(&state.audiocap),
        Arc::clone(&state.mic_capture),
        Arc::clone(&model_install_state.installing),
    )
    .with_pending_capture_stops(vec![
        Arc::clone(&state.mic_sup.stop_requested),
        Arc::clone(&state.system_sup.stop_requested),
        Arc::clone(&state.names_sup.stop_requested),
    ])
    .with_capture_exit_pending(Arc::clone(&state.capture_exit_pending));

    tauri::Builder::default()
        .with_host_plugins()
        .plugin(tauri_plugin_dialog::init())
        // MX.004: the plugin is an internal signed-update engine only. Its raw
        // renderer IPC capabilities are denied; update_guard's native commands
        // own check target, verified bytes, and the Start/install reservation.
        // The comparator and live-session plugin removal remain defense in
        // depth around that authoritative wrapper.
        .plugin(update_guard::updater_plugin(update_activity.clone()))
        .manage(state)
        .manage(ollama_state)
        .manage(whisper_state)
        .manage(model_install_state)
        .manage(update_activity)
        .manage(meeting_owner)
        // F-20: the close handshake's backend state.
        .manage(CloseGuard::new())
        // F-20: until this existed there was no `CloseRequested` handler at all
        // in this crate — the HUD's X button closed the window outright and the
        // only cleanup was `RunEvent::Exit`, which kills the sidecar and both
        // capture helpers with no stop/EOS/seal. `handle_close_requested`
        // prevents the default close while a session is live and asks the HUD
        // to run its stop-and-seal flow first.
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                commands::handle_close_requested(window, api);
            }
        })
        .setup(move |app| {
            #[cfg(feature = "isolated-replay")]
            if acceptance_file_capture() {
                if let Some(window) = app.get_webview_window("main") {
                    let control = paths::application_support_dir()
                        .expect("isolated support directory")
                        .join("acceptance-control");
                    std::thread::spawn(move || loop {
                        if let Ok(action) = std::fs::read_to_string(&control) {
                            if std::fs::remove_file(&control).is_ok() {
                                let script = match action.trim() {
                                    "reveal" => {
                                        let result = window.unminimize()
                                            .and_then(|()| window.show())
                                            .and_then(|()| window.set_focus());
                                        println!("MALBIT_ACCEPTANCE_CONTROL={}", result.is_ok());
                                        None
                                    }
                                    "snapshot" => {
                                        #[cfg(target_os = "macos")]
                                        acceptance_snapshot(&window, control.with_file_name("acceptance.tiff"));
                                        None
                                    }
                                    "prepare" => Some(r#"(() => {
                                        if (!document.querySelector("[data-hud-panel]")) return false;
                                        const key = "malbit.hud.settings";
                                        const settings = JSON.parse(localStorage.getItem(key) || "{}");
                                        if (settings.artifacts?.minutes && settings.showWrapUp === false && settings.viewMode === "window") return true;
                                        localStorage.setItem("malbit.hud.view-mode-chosen.v1", "1");
                                        localStorage.setItem(key, JSON.stringify({
                                            ...settings, showWrapUp: false, viewMode: "window",
                                            artifacts: {summary:true, minutes:true, open_items:false, notes:true, documents:true},
                                        }));
                                        setTimeout(() => location.reload(), 0);
                                        return false;
                                    })()"#.to_owned()),
                                    "record" | "stop" => {
                                        let selector = if action.trim() == "record" {
                                            "button[aria-label=Record],button[aria-label=녹음]"
                                        } else {
                                            "button[aria-label=Stop],button[aria-label=중지]"
                                        };
                                        let selector = serde_json::to_string(selector).unwrap();
                                        Some(format!("(() => {{const b=document.querySelector({selector}); if (!b || b.disabled || !b.getClientRects().length) return false; b.click(); return true}})()"))
                                    }
                                    _ => None,
                                };
                                if let Some(script) = script {
                                    let _ = window.eval_with_callback(
                                        script,
                                        |result| println!("MALBIT_ACCEPTANCE_CONTROL={result}"),
                                    );
                                }
                            }
                        }
                        if window
                            .eval_with_callback(
                                include_str!("../../acceptance/read_captions.js"),
                                |result| {
                                    if let Ok(report) =
                                        serde_json::from_str::<serde_json::Value>(&result)
                                    {
                                        if !report["diagnostics"].is_null() {
                                            println!("MALBIT_CAPTION_WINDOW={}", report["diagnostics"]);
                                        }
                                        if let Some(rows) = report["rows"].as_array() {
                                            if !rows.is_empty() {
                                                println!("MALBIT_RENDERED_CAPTIONS={}", report["rows"]);
                                            }
                                        }
                                    }
                                },
                            )
                            .is_err()
                        {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(250));
                    });
                }
            }
            if let Some(title) = main_window_title_for(cfg!(feature = "development-runtime")) {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.set_title(title);
                }
            }
            // Native monotonic process origin. Shell setup is not window paint,
            // and neither observation implies audio/ASR/MT readiness.
            eprintln!(
                "MALBIT_BOOT_SPAN stage=shell_setup elapsed_ms={:.3}",
                boot_started.elapsed().as_secs_f64() * 1000.0
            );
            app.once("malbit:window-rendered", move |_| {
                // Renderer-reported post-commit frame opportunity, observed on
                // receipt; this is diagnostic evidence, never readiness authority.
                eprintln!(
                    "MALBIT_BOOT_SPAN stage=renderer_paint_observed elapsed_ms={:.3}",
                    boot_started.elapsed().as_secs_f64() * 1000.0
                );
            });
            #[cfg(unix)]
            {
                let app = app.handle().clone();
                platform::ipc::spawn_termination_watcher(move || app.exit(0));
            }
            #[cfg(not(feature = "isolated-replay"))]
            setup_tray(app)?;
            #[cfg(not(feature = "isolated-replay"))]
            if let Err(error) = platform::dictation::install(app.handle()) {
                eprintln!("[dictation] shortcut unavailable: {error}");
            }
            let power_app = app.handle().clone();
            let (power_tx, power_rx) = std::sync::mpsc::channel();
            std::thread::spawn(move || {
                for event in power_rx {
                    supervisor::capture_power_event(&power_app.state::<SidecarState>(), event);
                    power_app
                        .state::<MeetingDetectionOwner>()
                        .power_event(event);
                }
            });
            if let Err(error) = platform::power::subscribe(Arc::new(move |event| {
                let _ = power_tx.send(event);
            })) {
                eprintln!("[power] {error}");
            }
            platform::window::configure_hud(app);
            let sidecar = app.state::<SidecarState>();
            let ollama = app.state::<OllamaState>();
            spawn_ollama_manager(
                supervisor::OllamaManagerOptions {
                    app: app.handle().clone(),
                    child_arc: Arc::clone(&ollama.child),
                    binary_missing: Arc::clone(&ollama.binary_missing),
                    shutting_down: Arc::clone(&sidecar.shutting_down),
                    port: ollama.port,
                    profile_id: profile_id.clone(),
                    asr_artifact: asr_artifact.clone(),
                    translation_artifact: translation_artifact.clone(),
                    restart_signal: ollama_restart_signal_path(&sidecar.token)
                        .expect("generated sidecar token must produce a restart signal path"),
                },
                #[cfg(target_os = "macos")]
                ollama.broker.clone(),
            );
            spawn_capture_supervisor(supervisor::CaptureSupervisorOptions {
                app: app.handle().clone(),
                token: sidecar.token.clone(),
                port: sidecar.port,
                mic_child: Arc::clone(&sidecar.mic_capture),
                mic_sup: sidecar.mic_sup.clone(),
                system_child: Arc::clone(&sidecar.audiocap),
                system_sup: sidecar.system_sup.clone(),
                shutting_down: Arc::clone(&sidecar.shutting_down),
            });
            // MX.004: a crash mid-meeting leaves a session stuck in a blocking
            // lifecycle state on disk. Reconcile once at boot so the updater's
            // IPC surface is withdrawn before the HUD is even interactive,
            // rather than only after the first capture command.
            update_guard::reconcile_updater_plugin(app.handle());
            Ok(())
        })
        .invoke_handler(malbit_tauri_handler!())
        .build({
            #[cfg(target_os = "linux")]
            {
                context
            }
            #[cfg(not(target_os = "linux"))]
            {
                tauri::generate_context!()
            }
        })
        .expect("error while building tauri application")
        .run(|app_handle, event| match event {
            RunEvent::ExitRequested { api, code, .. } => {
                #[cfg(target_os = "macos")]
                {
                    if !MAC_EXIT_COMPLETE.load(Ordering::SeqCst) {
                        api.prevent_exit();
                        defer_macos_exit(
                            app_handle,
                            code,
                            std::time::Instant::now() + Duration::from_millis(1500),
                        );
                    }
                }
                #[cfg(not(target_os = "macos"))]
                {
                    if let Some(state) = app_handle.try_state::<SidecarState>() {
                        if let Err(error) = supervisor::reserve_capture_close(&state) {
                            api.prevent_exit();
                            commands::hold_capture_stop_close(app_handle, error);
                            return;
                        }
                    }
                    if commands::defer_exit_for_session(app_handle) {
                        api.prevent_exit();
                        return;
                    }
                    if let Some(state) = app_handle.try_state::<SidecarState>() {
                        if let Err(error) =
                            supervisor::stop_owned_captures(&state, true, true, None)
                        {
                            api.prevent_exit();
                            commands::hold_capture_stop_close(app_handle, error);
                            return;
                        }
                    }
                    if let Some(owner) = app_handle.try_state::<MeetingDetectionOwner>() {
                        if owner.shutdown() == meeting_detection_owner::Retirement::Pending {
                            api.prevent_exit();
                            platform::ipc::exit_waiters::defer_exit_for_meeting_detection(
                                app_handle, &owner, code,
                            );
                            return;
                        }
                    }
                    if let Some(state) = app_handle.try_state::<SidecarState>() {
                        if platform::ipc::exit_waiters::defer_exit_for_sidecar(
                            app_handle, &state, code,
                        ) {
                            api.prevent_exit();
                            return;
                        }
                    }
                    if let Some(state) = app_handle.try_state::<OllamaState>() {
                        if platform::ipc::exit_waiters::defer_exit_for_ollama(
                            app_handle, &state, code,
                        ) {
                            api.prevent_exit();
                            return;
                        }
                    }
                    if cfg!(target_os = "windows") {
                        if let Some(whisper) = app_handle.try_state::<WhisperState>() {
                            if platform::ipc::exit_waiters::defer_exit_for_whisper(
                                app_handle, &whisper, code,
                            ) {
                                api.prevent_exit();
                                return;
                            }
                        }
                    }
                }
            }
            RunEvent::Exit => {
                platform::dictation::shutdown(app_handle);
                #[cfg(target_os = "macos")]
                if MAC_EXIT_COMPLETE.load(Ordering::SeqCst) {
                    return;
                }
                if let Some(owner) = app_handle.try_state::<MeetingDetectionOwner>() {
                    owner.shutdown();
                }
                if let Some(state) = app_handle.try_state::<SidecarState>() {
                    // Tell the supervisors to stop respawning before we kill.
                    state.shutting_down.store(true, Ordering::SeqCst);
                    if let Ok(mut guard) = state.child.lock() {
                        if let Err(error) = sidecar_retirement::retire_slot(&mut *guard, |child| {
                            shutdown_sidecar_child(child, &state.token, state.port)
                        }) {
                            eprintln!("[tauri] final sidecar custody retained: {error}");
                        }
                    }
                    // Capture custody was released by ExitRequested. Never
                    // route these slots through generic take-and-kill cleanup.
                }
                // Terminate ONLY an Ollama we spawned; an external one is
                // never in this slot.
                if let Some(ollama) = app_handle.try_state::<OllamaState>() {
                    #[cfg(target_os = "macos")]
                    if let Some(broker) = ollama.broker.as_ref() {
                        if let Err(error) = broker.shutdown() {
                            eprintln!("[tauri] final Ollama broker custody retained: {error}");
                            return;
                        }
                    }
                    take_and_stop(&ollama.child);
                }
            }
            _ => platform::window::handle_application_event(app_handle, &event),
        });
}

#[cfg(feature = "isolated-replay")]
fn acceptance_file_capture() -> bool {
    std::env::args_os().any(|arg| arg == "--observe-caption-window")
}

#[cfg(all(feature = "isolated-replay", target_os = "macos"))]
fn acceptance_snapshot(window: &tauri::WebviewWindow, path: std::path::PathBuf) {
    let _ = window.with_webview(move |platform| {
        let snapshot = block2::RcBlock::new(
            move |image: *mut objc2_app_kit::NSImage, _error: *mut _| {
                let result = unsafe { image.as_ref() }
                    .and_then(|image| image.TIFFRepresentation())
                    .is_some_and(|data| std::fs::write(&path, data.to_vec()).is_ok());
                println!("MALBIT_ACCEPTANCE_CONTROL={result}");
            },
        );
        // Tauri supplies the live WKWebView on its owning UI thread.
        unsafe {
            let view: &objc2_web_kit::WKWebView = &*platform.inner().cast();
            view.takeSnapshotWithConfiguration_completionHandler(None, &snapshot);
        }
    });
}

// ---------------------------------------------------------------------------
// Tests (pure helpers only — process/tray/window paths are exercised e2e)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::platform::ipc::{retire_ollama_exit_slot, retry_owned_exit};

    #[test]
    fn dev_runtime_title_and_version_exist_only_for_that_feature() {
        assert_eq!(
            main_window_title_for(true),
            Some("Malbit \u{2014} development build (not for distribution)")
        );
        assert_eq!(main_window_title_for(false), None);
        assert_eq!(display_version_for("0.1.0", true), "0.1.0-dev-runtime");
        assert_eq!(display_version_for("0.1.0", false), "0.1.0");
        // The runtime function agrees with the pure one for this build.
        assert_eq!(
            display_app_version(),
            display_version_for(
                env!("CARGO_PKG_VERSION"),
                cfg!(feature = "development-runtime")
            )
        );
    }

    #[test]
    fn ollama_exit_failure_retains_owner_and_retry_gate() {
        let child = Mutex::new(Some(Box::new(41)));
        let complete = AtomicBool::new(false);
        let original = child.lock().unwrap().as_deref().unwrap() as *const i32;
        assert_eq!(
            retire_ollama_exit_slot(&child, &complete, |_| Err("wait unknown".into())),
            Err("wait unknown".into())
        );
        assert!(!complete.load(Ordering::SeqCst));
        assert_eq!(
            child.lock().unwrap().as_deref().unwrap() as *const i32,
            original
        );
        assert_eq!(
            retire_ollama_exit_slot(&child, &complete, |_| {
                assert!(!complete.load(Ordering::SeqCst));
                Ok(())
            }),
            Ok(())
        );
        assert!(child.lock().unwrap().is_none());
        assert!(complete.load(Ordering::SeqCst));
    }

    #[test]
    fn ollama_exit_recovers_poisoned_original_slot() {
        let child = Mutex::new(Some(41));
        let complete = AtomicBool::new(false);
        let _ = std::panic::catch_unwind(|| {
            let _guard = child.lock().unwrap();
            panic!("poison original owner lock");
        });
        assert_eq!(
            retire_ollama_exit_slot(&child, &complete, |original| {
                assert_eq!(*original, 41);
                Ok(())
            }),
            Ok(())
        );
        assert!(child.lock().unwrap_err().into_inner().is_none());
        assert!(complete.load(Ordering::SeqCst));
    }

    #[test]
    fn pending_exit_retries_the_same_owned_child_until_retired() {
        let child = Mutex::new(Some(Box::new(41)));
        let complete = AtomicBool::new(false);
        let original = child.lock().unwrap().as_deref().unwrap() as *const i32;
        let mut attempts = 0;
        retry_owned_exit("test runtime", || {
            retire_ollama_exit_slot(&child, &complete, |owned| {
                attempts += 1;
                assert!(!complete.load(Ordering::SeqCst));
                assert_eq!(&**owned as *const i32, original);
                if attempts == 1 {
                    Err("wait remains pending".into())
                } else {
                    Ok(())
                }
            })
        });
        assert_eq!(attempts, 2);
        assert!(complete.load(Ordering::SeqCst));
        assert!(child.lock().unwrap().is_none());
    }
}
