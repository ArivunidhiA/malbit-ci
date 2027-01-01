// Malbit signed sidecar launcher (SEC.007 verify-at-use).
//
// This binary is the last piece of Malbit's own code to run before the bundled
// CPython replaces the process image, so it is the only place that can say
// anything about the bytes that are about to run. It used to say almost
// nothing: two `is_file()` calls, then `exec` on the same two names. That is
// the textbook time-of-check/time-of-use shape -- the name is resolved twice,
// and only the second resolution decides what runs.
//
// What it does now, in order, is described in docs/VERIFY_AT_USE.md:
//
//   1. resolve the Resources tree and both bundled paths ONCE (`canonicalize`),
//      which also fails closed on a dangling link;
//   2. refuse anything whose resolved path leaves that tree -- the resolved
//      name is what `codesign`/notarization sealed, and a link pointing out of
//      it is the dylib-hijack shape;
//   3. open each resolved path with O_NOFOLLOW and hold the descriptor, so the
//      admitted inode stays reachable no matter what happens to the name;
//   4. immediately before `exec`, re-check BOTH the held descriptor (did the
//      admitted bytes get rewritten in place?) and the name the kernel is
//      about to walk (does it still name the admitted inode?).
//
// It deliberately does NOT claim to verify the bytes cryptographically: no
// expected digest is available inside the bundle at runtime, and macOS has no
// `fexecve`, so the very last path walk belongs to the kernel. Both limits and
// what would close them are written down in docs/VERIFY_AT_USE.md rather than
// papered over here.
//
// Exit codes (parsed by src-tauri/src/supervisor.rs from "MALBIT_ERR <code>"):
//   70  a bundled input is missing, unresolvable, escaping or not a file
//   71  exec itself failed
//   72  Windows: the child exited without reporting a code
//   73  a bundled input changed between verification and launch

use std::fs::{File, Metadata};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ScriptMode {
    Sidecar,
    DeviceCapabilities,
    ModelManager,
}

fn select_script_mode(
    mut arguments: Vec<std::ffi::OsString>,
) -> (ScriptMode, Vec<std::ffi::OsString>) {
    let mode = match arguments.first().and_then(|value| value.to_str()) {
        Some("--malbit-device-capabilities") => ScriptMode::DeviceCapabilities,
        Some("--malbit-model-manager") => ScriptMode::ModelManager,
        _ => ScriptMode::Sidecar,
    };
    if mode != ScriptMode::Sidecar {
        arguments.remove(0);
    }
    (mode, arguments)
}

/// Environment values accepted from the native parent for each closed launch
/// mode.  The launcher clears its own inherited environment before exec and
/// copies only these names, so a direct or future caller cannot smuggle PATH,
/// PYTHONPATH, HOME, native-loader controls, proxy settings, or an unreviewed
/// MALBIT_* switch into bundled Python.
fn controlled_environment_names(mode: ScriptMode) -> &'static [&'static str] {
    match mode {
        ScriptMode::Sidecar => &[
            "SystemRoot",
            "MALBIT_STARTUP_CONTEXT",
            "MALBIT_OLLAMA_BROKER_CONTROL_FD",
            "MALBIT_WHISPER_CPP_ENDPOINT",
            "MALBIT_PRODUCTION",
            "MALBIT_FORBID_REAL_MODELS",
            "NO_PROXY",
            "no_proxy",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "OLLAMA_NO_CLOUD",
        ],
        ScriptMode::DeviceCapabilities => &[
            "SystemRoot",
            "MALBIT_PRODUCTION",
            "NO_PROXY",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
        ],
        ScriptMode::ModelManager => &["SystemRoot", "MALBIT_PRODUCTION", "MALBIT_STARTUP_CONTEXT", "MALBIT_OFFLINE"],
    }
}

fn controlled_environment_value_allowed(name: &str, value: &std::ffi::OsStr) -> bool {
    // These guards can only add a refusal; never propagate a disabling value.
    !matches!(name, "MALBIT_FORBID_REAL_MODELS" | "MALBIT_OFFLINE")
        || value == std::ffi::OsStr::new("1")
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "freebsd",
    target_os = "netbsd",
    target_os = "openbsd",
    target_os = "dragonfly"
))]
const O_NOFOLLOW: i32 = 0x0000_0100;
#[cfg(any(target_os = "linux", target_os = "android"))]
const O_NOFOLLOW: i32 = 0o0_400_000;

fn resources_dir(executable: &Path) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        // <resources>/helpers/malbit-sidecar-launcher.exe
        executable.parent()?.parent().map(PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        // <App>.app/Contents/MacOS/malbit-sidecar-launcher
        executable
            .parent()?
            .parent()
            .map(|contents| contents.join("Resources"))
    }
}

fn metadata_is_link_or_reparse(metadata: &Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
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

fn require_real_resource_chain(resources: &Path) -> Result<(), String> {
    require_real_directory(resources, "app Resources directory")?;
    if resources.file_name() == Some(std::ffi::OsStr::new("Resources")) {
        let contents = resources
            .parent()
            .ok_or_else(|| "app Resources directory has no Contents parent".to_string())?;
        require_real_directory(contents, "app Contents directory")?;
        if contents.file_name() == Some(std::ffi::OsStr::new("Contents")) {
            let app = contents
                .parent()
                .ok_or_else(|| "app Contents directory has no bundle parent".to_string())?;
            require_real_directory(app, "application bundle directory")?;
        }
    }
    Ok(())
}

/// Names both the file and the generation of its contents.
///
/// `(device, inode)` answers "is this the same file?"; `(length, modified,
/// changed)` answers "are these the same contents?". A `rename()`-style swap
/// moves the inode; an in-place rewrite keeps the inode but moves ctime, mtime
/// and usually length. Comparing the whole tuple therefore catches both shapes
/// without hashing. This is an IDENTITY check, not an integrity check -- it
/// proves the bytes are the ones this process admitted, never that those bytes
/// were the right ones to admit.
#[derive(PartialEq, Eq)]
struct Identity {
    device: u64,
    inode: u64,
    length: u64,
    modified: (i64, i64),
    changed: (i64, i64),
}

#[cfg(unix)]
fn identity_of(metadata: &Metadata) -> Identity {
    use std::os::unix::fs::MetadataExt;
    Identity {
        device: metadata.dev(),
        inode: metadata.ino(),
        length: metadata.size(),
        modified: (metadata.mtime(), metadata.mtime_nsec()),
        changed: (metadata.ctime(), metadata.ctime_nsec()),
    }
}

// Windows std exposes no stable inode: `MetadataExt::file_index` is still
// behind the unstable `windows_by_handle` feature, and this file is built by a
// bare `rustc` invocation on the stable toolchain. The identity there is
// therefore the content generation only; see docs/VERIFY_AT_USE.md.
#[cfg(windows)]
fn identity_of(metadata: &Metadata) -> Identity {
    use std::os::windows::fs::MetadataExt;
    Identity {
        device: 0,
        inode: 0,
        length: metadata.file_size(),
        modified: (metadata.last_write_time() as i64, 0),
        changed: (metadata.creation_time() as i64, 0),
    }
}

#[cfg(unix)]
fn open_for_admission(path: &Path) -> std::io::Result<File> {
    use std::fs::OpenOptions;
    use std::os::unix::fs::OpenOptionsExt;
    // The path is already canonical, so its final component was not a symlink
    // a moment ago. O_NOFOLLOW is what makes "a moment ago" not matter: if the
    // name was re-pointed between `canonicalize` and here, the open fails
    // instead of quietly handing back the attacker's file.
    //
    // macOS 11+ also offers O_NOFOLLOW_ANY (0x20000000), which extends that to
    // every component. It is not used unconditionally because an unsupported
    // kernel answers EINVAL, and the natural "retry without it" fallback would
    // silently downgrade the check in exactly the case an attacker can force.
    OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
}

#[cfg(windows)]
fn open_for_admission(path: &Path) -> std::io::Result<File> {
    File::open(path)
}

/// A bundled input this process has admitted, held open until `exec`.
struct Admitted {
    label: &'static str,
    path: PathBuf,
    // Kept alive on purpose: the descriptor is the only handle on the admitted
    // inode that a later rename or symlink cannot take away, and it is what
    // `reverify` fstats. Rust opens files O_CLOEXEC, so it does not leak into
    // the sidecar.
    handle: File,
    identity: Identity,
}

fn admit(root: &Path, relative: &str, label: &'static str) -> Result<Admitted, String> {
    // Resolve the symlinks a bundle legitimately contains -- CPython ships
    // `bin/python3 -> python3.12` -- exactly once, and use the resolved name
    // from here on so nothing downstream walks a link again.
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|error| format!("{label} cannot be resolved: {error}"))?;
    if !path.starts_with(root) {
        return Err(format!(
            "{label} resolves outside the signed Resources tree ({})",
            path.display()
        ));
    }
    let handle = open_for_admission(&path)
        .map_err(|error| format!("{label} cannot be opened for verification: {error}"))?;
    let metadata = handle
        .metadata()
        .map_err(|error| format!("{label} cannot be inspected: {error}"))?;
    if !metadata.is_file() {
        return Err(format!("{label} is not a regular file"));
    }
    let identity = identity_of(&metadata);
    Ok(Admitted {
        label: label,
        path: path,
        handle: handle,
        identity: identity,
    })
}

/// The final gate. Nothing between this and `exec` touches the file system.
fn reverify(admitted: &Admitted) -> Result<(), String> {
    let held = admitted
        .handle
        .metadata()
        .map_err(|error| format!("{} cannot be re-inspected: {error}", admitted.label))?;
    if identity_of(&held) != admitted.identity {
        return Err(format!(
            "{} was rewritten after verification",
            admitted.label
        ));
    }
    // The descriptor above cannot see a rename or a freshly planted symlink --
    // it still points at the admitted inode while the NAME points elsewhere,
    // and the name is what the kernel walks at exec. So ask about the name too,
    // without following anything.
    let named = std::fs::symlink_metadata(&admitted.path)
        .map_err(|error| format!("{} disappeared after verification: {error}", admitted.label))?;
    if named.file_type().is_symlink() {
        return Err(format!(
            "{} became a symlink after verification",
            admitted.label
        ));
    }
    if identity_of(&named) != admitted.identity {
        return Err(format!(
            "{} was replaced after verification",
            admitted.label
        ));
    }
    Ok(())
}

fn main() {
    let arguments:Vec<_>=std::env::args_os().skip(1).collect();
    let (script_mode, forwarded) = select_script_mode(arguments);
    let executable = std::env::current_exe().expect("resolve launcher path");
    let resources = resources_dir(&executable).expect("resolve app Resources directory");
    if let Err(error) = require_real_resource_chain(&resources) {
        eprintln!("MALBIT_ERR 70 app Resources trust root is unsafe: {error}");
        std::process::exit(70);
    }
    let root = match resources.canonicalize() {
        Ok(root) => root,
        Err(error) => {
            eprintln!("MALBIT_ERR 70 app Resources directory is unreadable: {error}");
            std::process::exit(70);
        }
    };
    #[cfg(target_os = "windows")]
    let runtime = "runtime/python/python.exe";
    #[cfg(not(target_os = "windows"))]
    let runtime = "runtime/python/bin/python3";
    let python = match admit(&root, runtime, "bundled runtime") {
        Ok(admitted) => admitted,
        Err(reason) => {
            eprintln!("MALBIT_ERR 70 {reason}");
            std::process::exit(70);
        }
    };
    let (sidecar_relative, sidecar_label) = match script_mode {
        ScriptMode::DeviceCapabilities => (
            "sidecar/device_capabilities.py",
            "bundled device profile evaluator",
        ),
        ScriptMode::ModelManager => ("sidecar/model_manager.py", "bundled model manager"),
        ScriptMode::Sidecar => ("sidecar/main.py", "bundled sidecar"),
    };
    let sidecar = match admit(&root, sidecar_relative, sidecar_label) {
        Ok(admitted) => admitted,
        Err(reason) => {
            eprintln!("MALBIT_ERR 70 {reason}");
            std::process::exit(70);
        }
    };
    // These imports make the security decision for strict authority,
    // bootstrap selection.  `-I` fixes where Python searches;
    // holding and reverifying each exact file fixes which generation it sees
    // at the exec boundary.
    let dependency_names: &[(&str, &'static str)] = match script_mode {
        ScriptMode::DeviceCapabilities => &[
            ("sidecar/platform_paths.py", "bundled platform path module"),
            ("sidecar/startup_context.py", "bundled startup context"),
            (
                "sidecar/release_artifact_authority.py",
                "bundled release authority module",
            ),
        ],
        ScriptMode::ModelManager => &[
            ("sidecar/profile_bundle_registration.py", "bundled registered profile binding"),
            (
                "sidecar/device_capabilities.py",
                "bundled device capability module",
            ),
            ("sidecar/platform_paths.py", "bundled platform path module"),
            ("sidecar/startup_context.py", "bundled startup context"),
            (
                "sidecar/release_artifact_authority.py",
                "bundled release authority module",
            ),
        ],
        ScriptMode::Sidecar => &[
            ("sidecar/startup_context.py", "bundled startup context"),
            ("sidecar/sidecar_startup.py", "bundled startup configuration"),
            ("sidecar/malbit_config.py", "bundled typed configuration"),
            ("sidecar/malbit-config.schema.json", "bundled configuration schema"),
            // Retain shipped lazy/feature dependencies without enabling their paths.
            ("sidecar/bounded_authority_json.py", "bundled conservative source dependency"),
            ("sidecar/bounded_binary_output.py", "bundled conservative source dependency"),
            ("sidecar/candidate_output_platform.py", "bundled conservative source dependency"),
            ("sidecar/effective_glossary_windows.py", "bundled conservative source dependency"),
            ("sidecar/minutes_resources.py", "bundled conservative source dependency"),
            ("sidecar/output_budget_errors.py", "bundled conservative source dependency"),
            ("sidecar/summary_recovery.py", "bundled conservative source dependency"),
            ("sidecar/asr/__init__.py", "bundled ASR package"),
            ("sidecar/asr/backend.py", "bundled ASR contract"),
            ("sidecar/asr/mlx_backend.py", "bundled conservative ASR dependency"),
            ("sidecar/asr/local_mlx_process.py", "bundled local speech worker supervisor"),
            ("sidecar/asr/transcribe_cpp_qwen_backend.py", "bundled conservative ASR dependency"),
            ("sidecar/asr/whisper_cpp_backend.py", "bundled conservative ASR dependency"),
            ("sidecar/tracker_workbook.py", "bundled open-items export styling"),
            ("sidecar/agc.py", "bundled sidecar dependency"),
            ("sidecar/archive_regen.py", "bundled sidecar dependency"),
            ("sidecar/asr_diagnostics.py", "bundled sidecar dependency"),
            ("sidecar/asr_glossary_bias.py", "bundled sidecar dependency"),
            ("sidecar/asr_hotword_bias.py", "bundled sidecar dependency"),
            ("sidecar/asr_lineage.py", "bundled sidecar dependency"),
            ("sidecar/audio_protocol.py", "bundled sidecar dependency"),
            (
                "sidecar/authoritative_result.py",
                "bundled sidecar dependency",
            ),
            (
                "sidecar/capture_durability.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/capture_hwm.py", "bundled sidecar dependency"),
            (
                "sidecar/capture_live_batch.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/capture_preview.py", "bundled sidecar dependency"),
            (
                "sidecar/capture_visibility.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/change_review.py", "bundled sidecar dependency"),
            ("sidecar/citations.py", "bundled sidecar dependency"),
            ("sidecar/cited_chat.py", "bundled sidecar dependency"),
            ("sidecar/cluster_refine.py", "bundled sidecar dependency"),
            ("sidecar/config.py", "bundled sidecar dependency"),
            (
                "sidecar/correction_learning.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/corrections.py", "bundled sidecar dependency"),
            ("sidecar/ct2_translate.py", "bundled sidecar dependency"),
            ("sidecar/cues.py", "bundled sidecar dependency"),
            ("sidecar/decision_ledger.py", "bundled sidecar dependency"),
            ("sidecar/departments.py", "bundled sidecar dependency"),
            ("sidecar/dereverb.py", "bundled sidecar dependency"),
            ("sidecar/diarize.py", "bundled sidecar dependency"),
            ("sidecar/doc_language.py", "bundled sidecar dependency"),
            ("sidecar/draft_asr.py", "bundled sidecar dependency"),
            ("sidecar/dual_signal.py", "bundled sidecar dependency"),
            ("sidecar/echo.py", "bundled sidecar dependency"),
            (
                "sidecar/effective_glossary.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/enhance.py", "bundled sidecar dependency"),
            ("sidecar/enterprise_policy.py", "bundled sidecar dependency"),
            ("sidecar/error_registry.py", "bundled sidecar dependency"),
            ("sidecar/export_policy.py", "bundled sidecar dependency"),
            (
                "sidecar/external_artifacts.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/ffmpeg_util.py", "bundled sidecar dependency"),
            (
                "sidecar/generated_protocol.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/glossary_manifest.py", "bundled sidecar dependency"),
            ("sidecar/helper_spool.py", "bundled sidecar dependency"),
            ("sidecar/incident_log.py", "bundled sidecar dependency"),
            ("sidecar/integrity.py", "bundled sidecar dependency"),
            ("sidecar/job_journal.py", "bundled sidecar dependency"),
            ("sidecar/job_scheduler.py", "bundled sidecar dependency"),
            ("sidecar/knowledge_base.py", "bundled sidecar dependency"),
            ("sidecar/layer_a.py", "bundled sidecar dependency"),
            ("sidecar/managed_glossary.py", "bundled sidecar dependency"),
            ("sidecar/meeting_export.py", "bundled sidecar dependency"),
            ("sidecar/meeting_folder.py", "bundled sidecar dependency"),
            ("sidecar/meeting_memory.py", "bundled sidecar dependency"),
            ("sidecar/metrics.py", "bundled sidecar dependency"),
            ("sidecar/minutes.py", "bundled sidecar dependency"),
            (
                "sidecar/model_access_policy.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/notes.py", "bundled sidecar dependency"),
            ("sidecar/notes_export.py", "bundled sidecar dependency"),
            ("sidecar/ollama_client.py", "bundled sidecar dependency"),
            ("sidecar/ollama_broker_transport.py", "bundled sidecar dependency"),
            ("sidecar/open_items.py", "bundled sidecar dependency"),
            (
                "sidecar/open_items_transaction.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/pcm.py", "bundled sidecar dependency"),
            ("sidecar/pcm_chunks.py", "bundled sidecar dependency"),
            ("sidecar/platform_paths.py", "bundled sidecar dependency"),
            ("sidecar/post_job_runner.py", "bundled sidecar dependency"),
            ("sidecar/protocol_handlers.py", "bundled sidecar dependency"),
            ("sidecar/qe.py", "bundled sidecar dependency"),
            ("sidecar/qe_gate.py", "bundled sidecar dependency"),
            ("sidecar/registry.py", "bundled sidecar dependency"),
            ("sidecar/resource_arbiter.py", "bundled sidecar dependency"),
            ("sidecar/resource_monitor.py", "bundled sidecar dependency"),
            ("sidecar/revision.py", "bundled sidecar dependency"),
            ("sidecar/screen_names.py", "bundled sidecar dependency"),
            ("sidecar/search_index.py", "bundled sidecar dependency"),
            ("sidecar/session_context.py", "bundled sidecar dependency"),
            ("sidecar/session_lifecycle.py", "bundled sidecar dependency"),
            ("sidecar/session_purge.py", "bundled sidecar dependency"),
            ("sidecar/session_recovery.py", "bundled sidecar dependency"),
            ("sidecar/session_stop.py", "bundled sidecar dependency"),
            ("sidecar/session_store_v3.py", "bundled sidecar dependency"),
            ("sidecar/session_v3_bridge.py", "bundled sidecar dependency"),
            ("sidecar/speaker.py", "bundled sidecar dependency"),
            ("sidecar/speaker_refine.py", "bundled sidecar dependency"),
            ("sidecar/spectral_count.py", "bundled sidecar dependency"),
            ("sidecar/storage_codec.py", "bundled sidecar dependency"),
            (
                "sidecar/storage_compaction.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/storage_faults.py", "bundled sidecar dependency"),
            ("sidecar/storage_sentinel.py", "bundled sidecar dependency"),
            ("sidecar/storage_v3.py", "bundled sidecar dependency"),
            ("sidecar/streaming_mt.py", "bundled sidecar dependency"),
            ("sidecar/stt.py", "bundled sidecar dependency"),
            ("sidecar/summarize.py", "bundled sidecar dependency"),
            ("sidecar/term_variants.py", "bundled sidecar dependency"),
            ("sidecar/terminal_delivery.py", "bundled sidecar dependency"),
            ("sidecar/terminology.py", "bundled sidecar dependency"),
            ("sidecar/time_map.py", "bundled sidecar dependency"),
            ("sidecar/translate.py", "bundled sidecar dependency"),
            (
                "sidecar/translate_validators.py",
                "bundled sidecar dependency",
            ),
            (
                "sidecar/translation_memory.py",
                "bundled sidecar dependency",
            ),
            ("sidecar/vad.py", "bundled sidecar dependency"),
            ("sidecar/vad_recovery.py", "bundled sidecar dependency"),
            ("sidecar/vad_silero.py", "bundled sidecar dependency"),
            ("sidecar/verify_sampler.py", "bundled sidecar dependency"),
            ("sidecar/windows_capture_storage.py", "bundled sidecar dependency"),
            ("sidecar/windows_lifecycle_lock.py", "bundled sidecar dependency"),
            ("sidecar/windows_session_output.py", "bundled sidecar dependency"),
        ],
    };
    let mut dependencies = Vec::new();
    // Keep the macOS directory-v1 verifier's generation through Python exec.
    #[cfg(target_os = "macos")]
    if !matches!(script_mode, ScriptMode::DeviceCapabilities) {
        match admit(&root, "sidecar/ollama_payload.py", "bundled Ollama payload verifier") {
            Ok(admitted) => dependencies.push(admitted),
            Err(reason) => {
                eprintln!("MALBIT_ERR 70 {reason}");
                std::process::exit(70);
            }
        }
    }
    for (relative, label) in dependency_names {
        match admit(&root, relative, label) {
            Ok(admitted) => dependencies.push(admitted),
            Err(reason) => {
                eprintln!("MALBIT_ERR 70 {reason}");
                std::process::exit(70);
            }
        }
    }
    let verified = reverify(&python)
        .and_then(|_| reverify(&sidecar))
        .and_then(|_| dependencies.iter().try_for_each(reverify));
    if let Err(reason) = verified {
        eprintln!("MALBIT_ERR 73 {reason}");
        std::process::exit(73);
    }
    let controlled_environment = controlled_environment_names(script_mode)
        .iter()
        .filter_map(|name| std::env::var_os(name).map(|value| ((*name).to_string(), value)))
        .filter(|(name, value)| controlled_environment_value_allowed(name, value))
        .collect::<Vec<_>>();
    let has_broker_control = controlled_environment.iter()
        .any(|(name, _)| name == "MALBIT_OLLAMA_BROKER_CONTROL_FD");
    let mut command = Command::new(&python.path);
    command.env_clear();
    for (name, value) in controlled_environment {
        command.env(name, value);
    }
    // Bundled macOS SDK entrypoints cannot disable this boundary by omitting
    // the parent's flag. A missing socket then refuses before network bytes.
    #[cfg(target_os = "macos")]
    if matches!(script_mode, ScriptMode::Sidecar) && !has_broker_control {
        command.env("MALBIT_OLLAMA_BROKER_CONTROL_FD", "pathname");
    }
    let bootstrap = "import runpy,sys; d=sys.argv.pop(1); p=sys.argv.pop(1); sys.argv[0]=p; sys.path.insert(0,d); runpy.run_path(p,run_name='__main__')";
    let bootstrap = if has_broker_control {
        format!("import sys; sys.path.insert(0,sys.argv[1]); from ollama_broker_transport import install_control_from_env; install_control_from_env(); sys.path.pop(0); {bootstrap}")
    } else {
        bootstrap.to_string()
    };
    command
        .arg("-B")
        .arg("-I")
        .arg("-c")
        .arg(bootstrap)
        .arg(root.join("sidecar"))
        .arg(&sidecar.path)
        .current_dir(root.join("sidecar"))
        .env("PYTHONUNBUFFERED", "1");
    command.args(forwarded);
    #[cfg(not(target_os = "windows"))]
    {
        use std::os::unix::process::CommandExt;
        let error = command.exec();
        eprintln!("MALBIT_ERR 71 sidecar exec failed: {error}");
        std::process::exit(71);
    }
    #[cfg(target_os = "windows")]
    {
        match command.status() {
            Ok(status) => std::process::exit(status.code().unwrap_or(72)),
            Err(error) => {
                eprintln!("MALBIT_ERR 71 sidecar launch failed: {error}");
                std::process::exit(71);
            }
        }
    }
}

// Unit tests for the identity/reverify logic itself (sidecar/tests/test_verify_at_use.py
// documents why this lives here rather than as an integration test): a real
// timing race between `reverify`'s two stats and `exec` cannot be injected into
// a compiled binary from outside it, so the only way to check that identity
// comparison actually distinguishes "same file" from "rewritten" and "swapped"
// is to call `identity_of` directly and compare `Identity` values, which
// requires being in this module (its fields are private on purpose -- nothing
// outside this file should be tempted to build one from partial information).
//
// This file has no Cargo.toml, so these run via
// `rustc --test packaging/malbit-sidecar-launcher.rs -o <tmp>/launcher_tests`
// followed by executing that binary directly -- no cargo, no external crates.
// `#[cfg(test)]` keeps every byte of this module out of the real `rustc -O`
// production build (the one packaging actually ships), so it cannot change
// what runs at launch time.
#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    /// A fresh, uniquely-named scratch directory under the OS temp dir. Rust's
    /// test harness runs `#[test]` functions on multiple threads by default,
    /// so a shared fixture path would make tests stomp on each other; a
    /// nanosecond-resolution suffix per call is enough to avoid collisions
    /// without pulling in a crate for it.
    fn scratch_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "malbit-launcher-identity-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create scratch dir");
        dir
    }

    fn identity_at(path: &Path) -> Identity {
        identity_of(&std::fs::metadata(path).expect("stat fixture file"))
    }

    #[test]
    fn resources_root_symlink_to_complete_external_tree_is_never_a_trust_root() {
        use std::os::unix::fs::symlink;

        let dir = scratch_dir("resources-root-link");
        let contents = dir.join("Malbit.app/Contents");
        let resources = contents.join("Resources");
        let external = dir.join("external-complete-resources");
        std::fs::create_dir_all(external.join("runtime/python/bin")).unwrap();
        std::fs::create_dir_all(external.join("sidecar")).unwrap();
        std::fs::write(external.join("runtime/python/bin/python3"), b"runtime").unwrap();
        std::fs::write(external.join("sidecar/main.py"), b"main").unwrap();
        std::fs::create_dir_all(&contents).unwrap();
        symlink(&external, &resources).unwrap();

        let error = require_real_resource_chain(&resources).unwrap_err();
        assert!(error.contains("Resources directory is not a real non-link directory"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn admitted_sidecar_dependency_mutation_is_refused() {
        let dir = scratch_dir("sidecar-dependency-mutation");
        let dependency = dir.join("sidecar/config.py");
        std::fs::create_dir_all(dependency.parent().unwrap()).unwrap();
        std::fs::write(&dependency, b"trusted-generation").unwrap();
        let root = dir.canonicalize().unwrap();
        let admitted = admit(&root, "sidecar/config.py", "bundled sidecar dependency").unwrap();
        std::fs::write(&dependency, b"hostile-generation").unwrap();

        let error = reverify(&admitted).unwrap_err();
        assert!(error.contains("rewritten") || error.contains("replaced"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn same_file_same_generation_compares_equal() {
        // Baseline: two stats of a file nobody touched must agree. If this
        // didn't hold, every legitimate launch would spuriously trip
        // `reverify`, so this is as much a false-positive check as it is a
        // sanity check on `identity_of`/`PartialEq`.
        let dir = scratch_dir("same");
        let path = dir.join("python3");
        std::fs::write(&path, b"first bytes").unwrap();

        let before = identity_at(&path);
        let after = identity_at(&path);
        assert!(
            before == after,
            "two stats of an untouched file must be identical"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn in_place_rewrite_advances_mtime_or_ctime_and_is_not_equal() {
        // The shape `reverify` exists to catch on its FIRST check (the held
        // descriptor's own fstat): the name still points at the same inode,
        // but the bytes behind it were replaced after admission -- e.g. a
        // write() that lands between verification and exec.
        let dir = scratch_dir("rewrite");
        let path = dir.join("python3");
        std::fs::write(&path, b"first bytes").unwrap();
        let before = identity_at(&path);

        // APFS and most local filesystems timestamp with sub-second
        // resolution, but this is a real wall-clock dependency, not a fake
        // one -- reverify's actual guarantee rests on mtime/ctime actually
        // advancing, so if this needs a sleep to observe reliably on a given
        // filesystem, that IS the fact under test, not test flakiness to hide.
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::write(&path, b"REWRITTEN, same name, same inode").unwrap();
        let after = identity_at(&path);

        assert_eq!(before.device, after.device, "still the same filesystem");
        assert_eq!(
            before.inode, after.inode,
            "an in-place rewrite (write/truncate) must NOT change the inode -- \
             if it did, this test would be exercising a rename, not a rewrite"
        );
        assert!(
            before != after,
            "identity must change when the admitted bytes are rewritten in place \
             (length/mtime/ctime all moved) -- if this fails, reverify's first \
             check (the held-descriptor fstat) cannot see an in-place swap"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rename_swap_changes_inode_and_is_not_equal() {
        // The shape `reverify`'s SECOND check exists to catch: the held
        // descriptor still describes the admitted inode (its fstat would look
        // unchanged), but the NAME the kernel walks at exec time has been
        // rename()'d onto a different inode -- classic TOCTOU swap. Identity
        // must disagree on `inode` specifically, not just "some field or
        // other", because inode is the one field a rename changes while
        // leaving the attacker free to fake length/mtime/ctime on the planted
        // file.
        let dir = scratch_dir("swap");
        let admitted_path = dir.join("python3");
        std::fs::write(&admitted_path, b"admitted bytes").unwrap();
        let before = identity_at(&admitted_path);

        let planted_path = dir.join("python3.attacker");
        std::fs::write(&planted_path, b"attacker bytes, different length").unwrap();
        // Atomic rename onto the admitted name -- the same primitive a
        // TOCTOU attacker uses to repoint a name without ever unlinking it.
        std::fs::rename(&planted_path, &admitted_path).unwrap();
        let after = identity_at(&admitted_path);

        assert_eq!(before.device, after.device, "still the same filesystem");
        assert!(
            before.inode != after.inode,
            "a rename-swap must change the inode behind the admitted name -- if \
             it did not, the swap wasn't exercised at all"
        );
        assert!(
            before != after,
            "identity must disagree after a rename-swap -- if this fails, \
             reverify's second check (symlink_metadata on the NAME) cannot see \
             a swap, and that is the specific attack this function exists to \
             catch"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn model_manager_mode_is_closed_and_does_not_forward_control_marker() {
        let (mode, forwarded) = select_script_mode(vec![
            "--malbit-model-manager".into(),
            "--root".into(),
            "models".into(),
        ]);
        assert_eq!(mode, ScriptMode::ModelManager);
        assert_eq!(forwarded, vec!["--root", "models"]);
    }

    #[test]
    fn device_evaluator_mode_is_isolated_and_does_not_forward_control_marker() {
        let (mode, forwarded) = select_script_mode(vec![
            "--malbit-device-capabilities".into(),
            "--profiles".into(),
            "profiles.json".into(),
        ]);
        assert_eq!(mode, ScriptMode::DeviceCapabilities);
        assert_eq!(forwarded, vec!["--profiles", "profiles.json"]);
    }

    #[test]
    fn legacy_model_environment_is_scoped_to_sidecar() {
        assert!(!controlled_environment_names(ScriptMode::Sidecar).contains(&"MALBIT_STT_MODEL"));
        for mode in [ScriptMode::Sidecar, ScriptMode::ModelManager] {
            assert!(controlled_environment_names(mode).contains(&"MALBIT_STARTUP_CONTEXT"));
        }
        assert!(!controlled_environment_names(ScriptMode::DeviceCapabilities).contains(&"MALBIT_STARTUP_CONTEXT"));
        for mode in [ScriptMode::Sidecar, ScriptMode::DeviceCapabilities, ScriptMode::ModelManager] {
            assert!(!controlled_environment_names(mode).contains(&"MALBIT_REQUIRE_MODEL_INTEGRITY"));
        }
    }

    #[test]
    fn real_model_forbid_environment_is_denial_only() {
        use std::ffi::OsStr;
        let name = "MALBIT_FORBID_REAL_MODELS";
        assert!(controlled_environment_value_allowed(name, OsStr::new("1")));
        for value in ["0", "", "true", " 1", "1 "] {
            assert!(!controlled_environment_value_allowed(name, OsStr::new(value)));
        }
        assert!(!controlled_environment_names(ScriptMode::Sidecar).contains(&"PYTHONPATH"));
    }

    #[test]
    fn offline_install_environment_is_model_manager_only_and_denial_only() {
        use std::ffi::OsStr;
        assert!(controlled_environment_names(ScriptMode::ModelManager).contains(&"MALBIT_OFFLINE"));
        for mode in [ScriptMode::Sidecar, ScriptMode::DeviceCapabilities] {
            assert!(!controlled_environment_names(mode).contains(&"MALBIT_OFFLINE"));
        }
        assert!(controlled_environment_value_allowed("MALBIT_OFFLINE", OsStr::new("1")));
        for value in ["0", "", "true", " 1", "1 "] {
            assert!(!controlled_environment_value_allowed("MALBIT_OFFLINE", OsStr::new(value)));
        }
    }
}
