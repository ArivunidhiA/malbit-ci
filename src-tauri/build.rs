//! R-24 (QA audit 2026-08-08, F-02): make the compiled binary say what it is.
//!
//! Before this file did anything but call `tauri_build::build()`, an installed
//! `Malbit.app` carried no evidence of which source tree produced it: version
//! `0.1.0` (unchanged since the first commit), an ad-hoc signature whose
//! identity changes on every rebuild, and no commit, timestamp, or dependency
//! fingerprint anywhere in the bundle. QA could not answer "is the app on this
//! laptop the app I just audited?" and neither could the app itself.
//!
//! Everything captured here is *build-host-local* and derived from files
//! already in the checkout — no network, no telemetry, nothing that leaves the
//! machine (project invariants 1 and 2). It is emitted through
//! `cargo:rustc-env` so the values are baked into the binary at compile time
//! and readable at runtime with `env!()`, with no runtime filesystem lookup
//! that a moved/renamed checkout could invalidate.
//!
//! Apple Developer signing (a real `TeamIdentifier`) is deliberately NOT part
//! of this: there is no developer account. Everything below is independent of
//! signing and closes the identity gap that does not need one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

use sha2::{Digest, Sha256};

#[path = "private_stage_inputs.rs"]
mod private_stage_inputs;

fn main() {
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rerun-if-changed=native/ollama_startup_observer.c");
        cc::Build::new()
            .file("native/ollama_startup_observer.c")
            .flag("-std=c11")
            .flag("-Wall")
            .flag("-Wextra")
            .flag("-Werror")
            .compile("malbit_owned_ollama_observer");
        println!("cargo:rustc-link-lib=proc");
    }
    println!("cargo:rustc-check-cfg=cfg(malbit_v5_observer)");
    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"));
    println!("cargo:rerun-if-env-changed=MALBIT_PRIVATE_STAGE_ROOT");
    println!("cargo:rerun-if-env-changed=MALBIT_PRIVATE_DEV_STAGE_ROOT");
    let production_root = std::env::var_os("MALBIT_PRIVATE_STAGE_ROOT").map(PathBuf::from);
    let development_root = std::env::var_os("MALBIT_PRIVATE_DEV_STAGE_ROOT").map(PathBuf::from);
    let profile = std::env::var("PROFILE").unwrap_or_default();
    let target = std::env::var("TARGET").unwrap_or_default();
    let stage = private_stage_inputs::Stage::select_build(
        &manifest,
        production_root,
        development_root,
        &profile,
        &target,
        cfg!(feature = "development-runtime"),
    )
    .expect("private build stage admission");
    stage.fence().expect("original private stage");
    emit_build_manifest(&stage);
    ensure_external_bins(&stage);
    stage.fence().expect("private stage changed");
    tauri_build::build()
}

/// `tauri-build` validates every configured external binary even for
/// `cargo test --lib`, where no app bundle is produced. Release and installer
/// entry points stage the real, target-suffixed helpers before compiling. A
/// plain debug/test compile intentionally has no such release staging, so put
/// fail-closed, non-capture shims in the ignored staging directory solely to
/// let Rust unit tests compile. Release profiles never synthesize them and
/// reject any stale shim: a missing/non-Mach-O real helper is a hard error.
#[cfg(unix)]
fn ensure_external_bins(inputs: &private_stage_inputs::Stage) {
    use std::os::unix::fs::PermissionsExt;

    let profile = std::env::var("PROFILE").unwrap_or_default();
    let target = std::env::var("TARGET").unwrap_or_default();
    if !target.ends_with("-apple-darwin") {
        return;
    }
    let stage = inputs.helpers.clone();
    if !inputs.private() {
        std::fs::create_dir_all(&stage).expect("create debug external-bin staging directory");
    }
    for helper in [
        "malbit-sidecar-launcher",
        "system-audio-capture",
        "mic-capture",
        "resource-monitor",
        "meeting-activity",
        "screen-names",
        "speech-draft",
    ] {
        let path = stage.join(format!("{helper}-{target}"));
        if profile != "debug" {
            let prefix = std::fs::read(&path).unwrap_or_else(|error| {
                panic!(
                    "real external binary {} is missing: {error}",
                    path.display()
                )
            });
            let macho_magics: [[u8; 4]; 8] = [
                [0xfe, 0xed, 0xfa, 0xce],
                [0xce, 0xfa, 0xed, 0xfe],
                [0xfe, 0xed, 0xfa, 0xcf],
                [0xcf, 0xfa, 0xed, 0xfe],
                [0xca, 0xfe, 0xba, 0xbe],
                [0xbe, 0xba, 0xfe, 0xca],
                [0xca, 0xfe, 0xba, 0xbf],
                [0xbf, 0xba, 0xfe, 0xca],
            ];
            assert!(
                prefix
                    .get(..4)
                    .is_some_and(|magic| macho_magics.iter().any(|known| magic == known)),
                "release external binary {} is not Mach-O",
                path.display()
            );
            continue;
        }
        if path.exists() {
            continue;
        }
        std::fs::write(
            &path,
            b"#!/bin/sh\necho 'Malbit debug helper was not staged' >&2\nexit 78\n",
        )
        .expect("write debug external-bin shim");
        let mut permissions = std::fs::metadata(&path)
            .expect("stat debug external-bin shim")
            .permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&path, permissions)
            .expect("make debug external-bin shim executable");
    }
}

#[cfg(not(unix))]
fn ensure_external_bins(_: &private_stage_inputs::Stage) {}

/// `cargo:rustc-env` values must be single-line. Anything captured from git or
/// rustc is normalized through this so a stray newline cannot corrupt the
/// remaining directives cargo reads from our stdout.
fn one_line(value: &str) -> String {
    value.trim().replace(['\n', '\r'], " ").trim().to_string()
}

fn emit(key: &str, value: &str) {
    println!("cargo:rustc-env={key}={}", one_line(value));
}

fn git(repo_root: &Path, args: &[&str]) -> Option<String> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(args)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout).trim().to_string();
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn sha256_file(path: &Path) -> Option<String> {
    let bytes = std::fs::read(path).ok()?;
    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    Some(format!("{:x}", hasher.finalize()))
}

// BUILD-byte identity only: no signer or controlled-ancestor authority.
#[cfg(all(test, target_os = "macos"))]
fn launcher_generation(m: &std::fs::Metadata) -> (u64, u64, u64, u32, u64, i64, i64, i64, i64) {
    use std::os::unix::fs::MetadataExt;
    (
        m.dev(),
        m.ino(),
        m.len(),
        m.mode(),
        m.nlink(),
        m.mtime(),
        m.mtime_nsec(),
        m.ctime(),
        m.ctime_nsec(),
    )
}

#[cfg(all(test, target_os = "macos"))]
fn launcher_digest_from_held(
    path: &Path,
    held: &std::fs::File,
    before: &std::fs::Metadata,
) -> std::io::Result<String> {
    use std::os::unix::fs::{FileExt, MetadataExt};
    const LIMIT: u64 = 16 * 1024 * 1024;
    let refused = || {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "staged launcher shape or generation changed",
        )
    };
    let epoch = launcher_generation(before);
    let valid = |m: &std::fs::Metadata| {
        m.is_file()
            && m.nlink() == 1
            && m.len() > 0
            && m.len() <= LIMIT
            && m.mode() & 0o111 != 0
            && launcher_generation(m) == epoch
    };
    if !valid(before) || !valid(&held.metadata()?) || !valid(&std::fs::symlink_metadata(path)?) {
        return Err(refused());
    }
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 8192];
    let mut offset = 0u64;
    loop {
        let capacity = (LIMIT - offset + 1).min(buffer.len() as u64) as usize;
        let count = held.read_at(&mut buffer[..capacity], offset)?;
        if count == 0 {
            break;
        }
        if count as u64 > LIMIT - offset {
            return Err(refused());
        }
        hasher.update(&buffer[..count]);
        offset += count as u64;
    }
    if offset != before.len()
        || !valid(&held.metadata()?)
        || !valid(&std::fs::symlink_metadata(path)?)
    {
        return Err(refused());
    }
    Ok(format!("{:x}", hasher.finalize()))
}

#[cfg(all(test, target_os = "macos"))]
fn staged_launcher_sha256(manifest_dir: &Path, target: &str) -> std::io::Result<String> {
    use std::os::unix::fs::OpenOptionsExt;
    if !matches!(target, "aarch64-apple-darwin" | "x86_64-apple-darwin") {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "unsupported launcher target",
        ));
    }
    let path = manifest_dir
        .join("bundle-helpers")
        .join(format!("malbit-sidecar-launcher-{target}"));
    // Darwin SDK sys/fcntl.h: O_NOFOLLOW=0x100, O_NONBLOCK=0x4.
    // Kept macOS-only; build.rs has no libc build-dependency.
    let held = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x100 | 0x4)
        .open(&path)?;
    launcher_digest_from_held(&path, &held, &held.metadata()?)
}

#[derive(Debug)]
struct SourceFingerprint {
    sha256: String,
    file_count: u64,
    byte_count: u64,
}

/// Run the repository-owned canonical inventory implementation. Keeping the
/// selection policy in one process avoids a subtle provenance failure where
/// the installer and the compiled binary claim the same algorithm but exclude
/// different files. Python is already a required Malbit build tool on every
/// supported platform; the override makes non-standard build hosts explicit.
fn source_fingerprint(repo_root: &Path) -> SourceFingerprint {
    let script = repo_root.join("scripts/source_fingerprint.py");
    println!("cargo:rerun-if-changed={}", script.display());
    println!("cargo:rerun-if-env-changed=MALBIT_BUILD_PYTHON");
    println!("cargo:rerun-if-env-changed=MALBIT_EXPECTED_SOURCE_FINGERPRINT_SHA256");
    println!("cargo:rerun-if-env-changed=MALBIT_EXPECTED_SOURCE_FINGERPRINT_FILE_COUNT");
    println!("cargo:rerun-if-env-changed=MALBIT_EXPECTED_SOURCE_FINGERPRINT_BYTE_COUNT");

    let configured = std::env::var("MALBIT_BUILD_PYTHON").ok();
    let mut candidates: Vec<String> = configured.into_iter().collect();
    candidates.extend(["python3".into(), "python".into()]);
    let mut last_error = String::from("no Python interpreter was available");
    let output = candidates
        .into_iter()
        .find_map(|python| {
            match Command::new(&python)
                .arg("-I")
                .arg("-S")
                .arg("-B")
                .arg(&script)
                .arg("--repo")
                .arg(repo_root)
                .output()
            {
                Ok(output) if output.status.success() => Some(output),
                Ok(output) => {
                    last_error = String::from_utf8_lossy(&output.stderr).trim().to_string();
                    None
                }
                Err(error) => {
                    last_error = error.to_string();
                    None
                }
            }
        })
        .unwrap_or_else(|| panic!("cannot fingerprint Malbit source inputs: {last_error}"));
    let value: serde_json::Value = serde_json::from_slice(&output.stdout)
        .unwrap_or_else(|error| panic!("source fingerprint emitted invalid JSON: {error}"));
    assert_eq!(
        value["schema"].as_str(),
        Some("malbit-source-fingerprint-v1"),
        "source fingerprint schema is missing or unsupported"
    );
    let sha256 = value["sha256"]
        .as_str()
        .filter(|digest| digest.len() == 64 && digest.bytes().all(|byte| byte.is_ascii_hexdigit()))
        .unwrap_or_else(|| panic!("source fingerprint digest is not lowercase SHA-256"))
        .to_ascii_lowercase();
    let file_count = value["file_count"]
        .as_u64()
        .filter(|count| *count > 0 && *count <= 100_000)
        .unwrap_or_else(|| panic!("source fingerprint file count is invalid"));
    let byte_count = value["byte_count"]
        .as_u64()
        .filter(|count| *count <= 512 * 1024 * 1024)
        .unwrap_or_else(|| panic!("source fingerprint byte count is invalid"));

    let expected_values = [
        ("MALBIT_EXPECTED_SOURCE_FINGERPRINT_SHA256", sha256.clone()),
        (
            "MALBIT_EXPECTED_SOURCE_FINGERPRINT_FILE_COUNT",
            file_count.to_string(),
        ),
        (
            "MALBIT_EXPECTED_SOURCE_FINGERPRINT_BYTE_COUNT",
            byte_count.to_string(),
        ),
    ];
    for (name, actual) in expected_values {
        if let Ok(expected) = std::env::var(name) {
            assert_eq!(
                expected, actual,
                "source inputs changed after the installer captured their identity ({name})"
            );
        }
    }
    SourceFingerprint {
        sha256,
        file_count,
        byte_count,
    }
}

/// Seconds since the unix epoch → `YYYY-MM-DDTHH:MM:SSZ`, without pulling a
/// date crate into the build graph. Civil-from-days is Howard Hinnant's
/// public-domain algorithm (`chrono`, `time` and the C++ standard all use the
/// same one); it is exact for every date this program can encounter.
fn iso8601_utc(epoch_seconds: u64) -> String {
    let days = (epoch_seconds / 86_400) as i64;
    let seconds_of_day = epoch_seconds % 86_400;
    let (hour, minute, second) = (
        seconds_of_day / 3_600,
        (seconds_of_day % 3_600) / 60,
        seconds_of_day % 60,
    );

    // Shift the epoch to 0000-03-01 so leap days land at the end of the cycle.
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let day_of_era = z - era * 146_097; // [0, 146096]
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let year = year_of_era + era * 400;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153; // [0, 11], March = 0
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 {
        shifted_month + 3
    } else {
        shifted_month - 9
    };
    let year = if month <= 2 { year + 1 } else { year };

    format!("{year:04}-{month:02}-{day:02}T{hour:02}:{minute:02}:{second:02}Z")
}

/// `SOURCE_DATE_EPOCH` (the reproducible-builds convention) wins when set, so a
/// release build can be made byte-reproducible; otherwise the wall clock.
fn build_timestamp() -> u64 {
    if let Ok(value) = std::env::var("SOURCE_DATE_EPOCH") {
        if let Ok(seconds) = value.trim().parse::<u64>() {
            return seconds;
        }
    }
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|delta| delta.as_secs())
        .unwrap_or(0)
}

/// The dependency lockfiles this build can see, in a stable order.
///
/// `Cargo.lock` is always reachable (it sits beside this script). The frontend
/// and sidecar lockfiles are only reachable from a real checkout — a source
/// tarball or a vendored build may not carry them — so a missing file is
/// recorded as absent rather than treated as a build failure. Absence is
/// itself identity information: it says the artifact was not built from a full
/// checkout.
fn lockfile_digests(manifest_dir: &Path, repo_root: &Path) -> BTreeMap<String, String> {
    let mut candidates: Vec<PathBuf> = vec![
        manifest_dir.join("Cargo.lock"),
        repo_root.join("pnpm-lock.yaml"),
    ];
    // `sidecar/requirements*.lock` — one per supported platform today, but the
    // set is discovered rather than hardcoded so a new platform lock is picked
    // up without editing this script.
    if let Ok(entries) = std::fs::read_dir(repo_root.join("sidecar")) {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
                name.starts_with("requirements") && name.ends_with(".lock")
            })
            .collect();
        found.sort();
        candidates.extend(found);
    }

    let mut digests = BTreeMap::new();
    for path in candidates {
        println!("cargo:rerun-if-changed={}", path.display());
        let key = path
            .strip_prefix(repo_root)
            .unwrap_or(&path)
            .to_string_lossy()
            .replace('\\', "/");
        match sha256_file(&path) {
            Some(hash) => {
                digests.insert(key, hash);
            }
            None => {
                digests.insert(key, "absent".to_string());
            }
        }
    }
    digests
}

fn emit_build_manifest(inputs: &private_stage_inputs::Stage) {
    let manifest_dir = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("cargo always sets CARGO_MANIFEST_DIR"),
    );
    let repo_root = manifest_dir
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_else(|| manifest_dir.clone());

    // Rebuild the manifest when HEAD moves. `.git/HEAD` covers checkouts and
    // branch switches; the packed/loose ref files cover a commit on the branch
    // we are already on. A worktree's `.git` is a file, not a directory — the
    // watch is best-effort either way, and `SOURCE_DATE_EPOCH`/CI clean builds
    // do not depend on it.
    for watched in [".git/HEAD", ".git/refs", ".git/packed-refs"] {
        let path = repo_root.join(watched);
        if path.exists() {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    println!("cargo:rerun-if-env-changed=SOURCE_DATE_EPOCH");

    let commit = git(&repo_root, &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".into());
    let commit_short = commit.chars().take(12).collect::<String>();
    let branch =
        git(&repo_root, &["rev-parse", "--abbrev-ref", "HEAD"]).unwrap_or_else(|| "unknown".into());
    // "dirty" here means the *tracked* tree differs from HEAD. Untracked files
    // are excluded on purpose: a checkout always has gitignored build output
    // (`.venv312`, compiled helpers), and calling every build dirty would make
    // the flag useless.
    let dirty = match git(
        &repo_root,
        &["status", "--porcelain", "--untracked-files=no"],
    ) {
        Some(changes) => {
            if changes.is_empty() {
                "0"
            } else {
                "1"
            }
        }
        None => "unknown",
    };

    let timestamp = build_timestamp();
    let source = source_fingerprint(&repo_root);
    let lockfiles = lockfile_digests(&manifest_dir, &repo_root);
    let macos_runtime_inputs = repo_root.join("packaging/macos/runtime-inputs.template.json");
    let runtime_attestation = inputs
        .resources
        .join("runtime/python-runtime-attestation.json");
    println!("cargo:rerun-if-changed={}", macos_runtime_inputs.display());
    println!("cargo:rerun-if-changed={}", runtime_attestation.display());
    let macos_runtime_inputs_sha256 =
        sha256_file(&macos_runtime_inputs).unwrap_or_else(|| "absent".into());
    let runtime_attestation_sha256 = if inputs.production_private() {
        private_stage_inputs::held_digest(&runtime_attestation, 1024 * 1024, false)
            .expect("private runtime attestation identity")
    } else {
        sha256_file(&runtime_attestation).unwrap_or_else(|| "absent".into())
    };
    // Windows builder verifies the complete post-Authenticode inventory,
    // signature receipt and PE policy/audit in its private sealed candidate
    // before this compile. Bind those EXISTING exact documents to this native
    // executable; absence remains refusal, not a caller-supplied trust root.
    // No reader resource is staged or enabled by emitting these constants.
    for (name, relative) in [
        (
            "MALBIT_BUILD_WINDOWS_BUNDLE_INVENTORY_SHA256",
            "WINDOWS_BUNDLE_INVENTORY.json",
        ),
        (
            "MALBIT_BUILD_WINDOWS_PE_AUDIT_SHA256",
            "WINDOWS_PE_DEPENDENCY_AUDIT.json",
        ),
        (
            "MALBIT_BUILD_WINDOWS_PE_POLICY_SHA256",
            "policy/pe-system-allowlist.v1.json",
        ),
        (
            "MALBIT_BUILD_WINDOWS_NATIVE_SIGNATURES_SHA256",
            "WINDOWS_FINAL_NATIVE_SIGNATURES.json",
        ),
    ] {
        let path = manifest_dir.join("resources").join(relative);
        println!("cargo:rerun-if-changed={}", path.display());
        let hash = if std::env::var("TARGET").is_ok_and(|target| target.ends_with("-windows-msvc"))
        {
            sha256_file(&path).unwrap_or_else(|| "absent".into())
        } else {
            "absent".into()
        };
        emit(name, &hash);
    }
    // One `path=sha256` pair per entry, `;`-separated. Neither component can
    // contain `;` or `=`, so the runtime split is unambiguous.
    let lockfile_manifest = lockfiles
        .iter()
        .map(|(path, hash)| format!("{path}={hash}"))
        .collect::<Vec<_>>()
        .join(";");
    // A single number QA can read off a running app and compare against a
    // checkout without eyeballing four hashes.
    let mut aggregate = Sha256::new();
    aggregate.update(lockfile_manifest.as_bytes());
    let lockfile_digest = format!("{:x}", aggregate.finalize());

    emit("MALBIT_BUILD_COMMIT", &commit);
    emit("MALBIT_BUILD_COMMIT_SHORT", &commit_short);
    emit("MALBIT_BUILD_BRANCH", &branch);
    emit("MALBIT_BUILD_DIRTY", dirty);
    for name in [
        "MALBIT_RELEASE_CANDIDATE_ID",
        "MALBIT_RELEASE_SEQUENCE",
        "MALBIT_RELEASE_TAG",
        "MALBIT_RELEASE_SOURCE_COMMIT",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let release_candidate = std::env::var("MALBIT_RELEASE_CANDIDATE_ID")
        .unwrap_or_else(|_| "development-unreleased".into());
    let release_sequence = std::env::var("MALBIT_RELEASE_SEQUENCE").unwrap_or_else(|_| "0".into());
    let release_tag = std::env::var("MALBIT_RELEASE_TAG")
        .unwrap_or_else(|_| format!("v{}", env!("CARGO_PKG_VERSION")));
    let strict_release = std::env::var("PROFILE").as_deref() == Ok("release")
        && std::env::var("CARGO_FEATURE_DEVELOPMENT_RUNTIME").is_err();
    let launcher_digest = {
        #[cfg(target_os = "macos")]
        {
            let target = std::env::var("TARGET").unwrap_or_default();
            let path = inputs
                .helpers
                .join(format!("malbit-sidecar-launcher-{target}"));
            println!("cargo:rerun-if-changed={}", path.display());
            if strict_release && target.ends_with("-apple-darwin") {
                private_stage_inputs::held_digest(&path, 16 * 1024 * 1024, true).unwrap_or_else(
                    |error| panic!("strict release launcher identity unavailable: {error}"),
                )
            } else {
                "absent".into()
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert!(
                !(strict_release
                    && std::env::var("TARGET")
                        .is_ok_and(|target| target.ends_with("-apple-darwin"))),
                "strict macOS launcher identity requires macOS build host"
            );
            String::from("absent")
        }
    };
    emit(
        "MALBIT_BUILD_MACOS_SIDECAR_LAUNCHER_SHA256",
        &launcher_digest,
    );
    if strict_release {
        assert!(
            release_candidate != "development-unreleased" && !release_candidate.is_empty(),
            "strict release requires MALBIT_RELEASE_CANDIDATE_ID"
        );
        assert!(
            release_sequence.parse::<u64>().is_ok_and(|value| value > 0),
            "strict release requires positive MALBIT_RELEASE_SEQUENCE"
        );
        assert_eq!(
            release_tag,
            format!("v{}", env!("CARGO_PKG_VERSION")),
            "strict release tag must exactly equal v<Cargo package version>"
        );
        assert_eq!(
            std::env::var("MALBIT_RELEASE_SOURCE_COMMIT").unwrap_or_else(|_| commit.clone()),
            commit,
            "strict release source commit must equal the compiled checkout HEAD"
        );
    }
    emit("MALBIT_BUILD_CANDIDATE_ID", &release_candidate);
    emit("MALBIT_BUILD_RELEASE_SEQUENCE", &release_sequence);
    emit("MALBIT_BUILD_RELEASE_TAG", &release_tag);
    emit(
        "MALBIT_BUILD_SOURCE_FINGERPRINT_SCHEMA",
        "malbit-source-fingerprint-v1",
    );
    emit("MALBIT_BUILD_SOURCE_FINGERPRINT_SHA256", &source.sha256);
    emit(
        "MALBIT_BUILD_SOURCE_FINGERPRINT_FILE_COUNT",
        &source.file_count.to_string(),
    );
    emit(
        "MALBIT_BUILD_SOURCE_FINGERPRINT_BYTE_COUNT",
        &source.byte_count.to_string(),
    );
    emit("MALBIT_BUILD_TIMESTAMP", &iso8601_utc(timestamp));
    emit("MALBIT_BUILD_TIMESTAMP_UNIX", &timestamp.to_string());
    emit("MALBIT_BUILD_LOCKFILES", &lockfile_manifest);
    emit("MALBIT_BUILD_LOCKFILE_DIGEST", &lockfile_digest);
    emit(
        "MALBIT_BUILD_MACOS_RUNTIME_INPUTS_SHA256",
        &macos_runtime_inputs_sha256,
    );
    emit(
        "MALBIT_BUILD_RUNTIME_ATTESTATION_SHA256",
        &runtime_attestation_sha256,
    );
    emit(
        "MALBIT_BUILD_PROFILE",
        &std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into()),
    );
    emit(
        "MALBIT_BUILD_TARGET",
        &std::env::var("TARGET").unwrap_or_else(|_| "unknown".into()),
    );
    emit(
        "MALBIT_BUILD_RUSTC",
        &Command::new(std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into()))
            .arg("--version")
            .output()
            .ok()
            .filter(|output| output.status.success())
            .map(|output| String::from_utf8_lossy(&output.stdout).trim().to_string())
            .unwrap_or_else(|| "unknown".into()),
    );
    // What the linker was actually told, not what a config file claims. F-07:
    // the advertised minimum and the Mach-O's `LC_BUILD_VERSION` disagreed and
    // nothing in the app could report either.
    emit(
        "MALBIT_BUILD_MIN_OS",
        &std::env::var("MACOSX_DEPLOYMENT_TARGET").unwrap_or_else(|_| "unset".into()),
    );
    emit(
        "MALBIT_BUILD_DEVELOPMENT_RUNTIME",
        if std::env::var("CARGO_FEATURE_DEVELOPMENT_RUNTIME").is_ok() {
            "1"
        } else {
            "0"
        },
    );
}

// Source-staged proving cases: not compiled or executed release evidence.
#[cfg(all(test, target_os = "macos"))]
mod staged_launcher_identity_tests {
    use super::*;
    use std::os::unix::fs::{symlink, PermissionsExt};
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    struct Fixture(PathBuf);
    impl Fixture {
        fn new() -> Self {
            let root = std::env::temp_dir().join(format!(
                "malbit-build-launcher-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&root).unwrap();
            std::fs::create_dir(root.join("bundle-helpers")).unwrap();
            Self(root)
        }
        fn launcher(&self) -> PathBuf {
            self.0
                .join("bundle-helpers/malbit-sidecar-launcher-aarch64-apple-darwin")
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            std::fs::remove_dir_all(&self.0).unwrap();
        }
    }

    #[test]
    fn digest_comes_from_fixed_target_bytes_not_an_environment_digest() {
        let f = Fixture::new();
        std::fs::write(f.launcher(), b"actual staged bytes").unwrap();
        std::fs::set_permissions(f.launcher(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let expected = format!("{:x}", Sha256::digest(b"actual staged bytes"));
        assert_eq!(
            staged_launcher_sha256(&f.0, "aarch64-apple-darwin").unwrap(),
            expected
        );
        assert!(staged_launcher_sha256(&f.0, "../outside").is_err());
    }

    #[test]
    fn missing_final_symlink_and_oversized_source_refuse() {
        let f = Fixture::new();
        assert!(staged_launcher_sha256(&f.0, "aarch64-apple-darwin").is_err());
        let target = f.0.join("other");
        std::fs::write(&target, b"not the fixed file").unwrap();
        symlink(&target, f.launcher()).unwrap();
        assert!(staged_launcher_sha256(&f.0, "aarch64-apple-darwin").is_err());
        std::fs::remove_file(f.launcher()).unwrap();
        let file = std::fs::File::create(f.launcher()).unwrap();
        file.set_permissions(std::fs::Permissions::from_mode(0o700))
            .unwrap();
        file.set_len(16 * 1024 * 1024 + 1).unwrap();
        assert!(staged_launcher_sha256(&f.0, "aarch64-apple-darwin").is_err());
    }

    #[test]
    fn changed_held_generation_and_replaced_name_refuse() {
        let f = Fixture::new();
        std::fs::write(f.launcher(), b"before").unwrap();
        std::fs::set_permissions(f.launcher(), std::fs::Permissions::from_mode(0o700)).unwrap();
        let held = std::fs::File::open(f.launcher()).unwrap();
        let before = held.metadata().unwrap();
        std::fs::write(f.launcher(), b"changed bytes").unwrap();
        assert!(launcher_digest_from_held(&f.launcher(), &held, &before).is_err());
        let held = std::fs::File::open(f.launcher()).unwrap();
        let before = held.metadata().unwrap();
        std::fs::rename(f.launcher(), f.0.join("old")).unwrap();
        std::fs::write(f.launcher(), b"changed bytes").unwrap();
        assert!(launcher_digest_from_held(&f.launcher(), &held, &before).is_err());
    }
}
