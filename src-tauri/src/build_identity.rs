//! R-24 (QA audit 2026-08-08, F-02): the runtime half of the embedded build
//! manifest that `build.rs` bakes in at compile time.
//!
//! The audit's finding was that the installed app is not an identifiable
//! artifact: `v0.1.0`, ad-hoc signed with no `TeamIdentifier`, no commit
//! identity anywhere, and a main binary whose hash does not match anything
//! reproducible from the checkout. That makes every QA statement about "the
//! app" unfalsifiable — a verdict can be rendered against a build nobody can
//! prove was the one installed.
//!
//! This module turns the compile-time constants into one structured value,
//! exposed three ways so the same facts reach every consumer:
//!
//!   * `build_identity` — a Tauri command the HUD (and a QA operator poking at
//!     the IPC surface) can read.
//!   * `log_build_identity_once()` — a single line on stdout at startup, so a
//!     log capture from a user's machine identifies the build without needing
//!     the app to still be running.
//!   * `identity_line()` — the compact one-liner both of the above embed.
//!
//! It also reports what `build.rs` cannot know: whether the *sidecar* the app
//! will actually execute came from inside the bundle or from a mutable
//! developer checkout (see `paths::sidecar_source`). An identity that names a
//! commit while silently running whatever Python is in someone's working tree
//! would be worse than no identity at all.
//!
//! Nothing here is transmitted anywhere. It is read locally, printed locally,
//! and rendered locally (project invariants 1 and 2).

use crate::paths::{configured_update_channel, sidecar_source, SidecarProvenance};
use crate::policy::runtime_profile;

/// One dependency lockfile and the SHA-256 of its contents at build time.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct LockfileDigest {
    /// Repo-relative path, e.g. `sidecar/requirements-runtime.macos-arm64.lock`.
    pub(crate) path: String,
    /// Lowercase hex SHA-256, or the literal `absent` when the file was not
    /// reachable from the build (a source tarball rather than a checkout).
    pub(crate) sha256: String,
}

/// Parse the `;`-separated `path=sha256` manifest `build.rs` emitted.
///
/// Pure and split out from the `env!()` read so it can be tested against
/// synthetic input rather than only against whatever this build produced.
pub(crate) fn parse_lockfile_manifest(raw: &str) -> Vec<LockfileDigest> {
    raw.split(';')
        .filter(|entry| !entry.trim().is_empty())
        .filter_map(|entry| {
            let (path, sha256) = entry.split_once('=')?;
            Some(LockfileDigest {
                path: path.to_string(),
                sha256: sha256.to_string(),
            })
        })
        .collect()
}

/// Whether the tracked source tree differed from HEAD when this was built.
/// `None` means git could not be consulted (no git, or not a checkout), which
/// is distinct from "clean" and must not be reported as clean.
pub(crate) fn source_dirty() -> Option<bool> {
    match env!("MALBIT_BUILD_DIRTY") {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

pub(crate) fn release_candidate_id() -> &'static str {
    env!("MALBIT_BUILD_CANDIDATE_ID")
}
pub(crate) fn release_sequence() -> u64 {
    env!("MALBIT_BUILD_RELEASE_SEQUENCE").parse().unwrap_or(0)
}
pub(crate) fn release_tag() -> &'static str {
    env!("MALBIT_BUILD_RELEASE_TAG")
}
pub(crate) fn source_commit() -> &'static str {
    env!("MALBIT_BUILD_COMMIT")
}

/// The fields safe to include in a shareable support report.
#[derive(serde::Serialize)]
pub(crate) struct SupportBuildIdentity<'a> {
    pub(crate) commit: Option<&'a str>,
    pub(crate) source_fingerprint_sha256: Option<&'a str>,
    pub(crate) source_dirty: Option<bool>,
    pub(crate) update_channel: &'static str,
    pub(crate) update_channel_configured: bool,
}

impl<'a> SupportBuildIdentity<'a> {
    pub(crate) fn new(
        commit: &'a str,
        fingerprint: &'a str,
        source_dirty: Option<bool>,
        (update_channel, update_channel_configured): (&'static str, bool),
    ) -> Self {
        Self {
            commit: support_hex_digest(commit, 40),
            source_fingerprint_sha256: support_hex_digest(fingerprint, 64),
            source_dirty,
            update_channel,
            update_channel_configured,
        }
    }
}

fn support_hex_digest(value: &str, length: usize) -> Option<&str> {
    (value.len() == length
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte)))
    .then_some(value)
}

pub(crate) fn support_build_identity() -> SupportBuildIdentity<'static> {
    SupportBuildIdentity::new(
        source_commit(),
        env!("MALBIT_BUILD_SOURCE_FINGERPRINT_SHA256"),
        source_dirty(),
        configured_update_channel(),
    )
}

/// The compact human-readable identity: everything a QA operator needs to say
/// "this is the artifact I tested" in one grep-able line.
pub(crate) fn identity_line() -> String {
    let dirty = match source_dirty() {
        Some(true) => "+dirty",
        Some(false) => "",
        None => "+unknown-vcs",
    };
    let (sidecar_path, provenance) = sidecar_source();
    let (update_channel, _) = configured_update_channel();
    format!(
        "Malbit {version} commit={commit}{dirty} branch={branch} built={built} \
         target={target} profile={profile} min_os={min_os} \
         dev_runtime={dev_runtime} runtime_profile={runtime_profile} \
         update_channel={update_channel} \
         sidecar={provenance}:{sidecar_path} source={source} locks={locks} runtime={runtime}",
        version = crate::display_app_version(),
        commit = env!("MALBIT_BUILD_COMMIT_SHORT"),
        branch = env!("MALBIT_BUILD_BRANCH"),
        built = env!("MALBIT_BUILD_TIMESTAMP"),
        target = env!("MALBIT_BUILD_TARGET"),
        profile = env!("MALBIT_BUILD_PROFILE"),
        min_os = env!("MALBIT_BUILD_MIN_OS"),
        dev_runtime = env!("MALBIT_BUILD_DEVELOPMENT_RUNTIME"),
        runtime_profile = runtime_profile().as_str(),
        update_channel = update_channel,
        provenance = provenance.as_str(),
        sidecar_path = sidecar_path.display(),
        source = &env!("MALBIT_BUILD_SOURCE_FINGERPRINT_SHA256")
            [..12.min(env!("MALBIT_BUILD_SOURCE_FINGERPRINT_SHA256").len())],
        locks = &env!("MALBIT_BUILD_LOCKFILE_DIGEST")
            [..12.min(env!("MALBIT_BUILD_LOCKFILE_DIGEST").len())],
        runtime = &env!("MALBIT_BUILD_RUNTIME_ATTESTATION_SHA256")
            [..12.min(env!("MALBIT_BUILD_RUNTIME_ATTESTATION_SHA256").len())],
    )
}

/// The full structured manifest.
pub(crate) fn build_identity_value() -> serde_json::Value {
    let (sidecar_path, provenance) = sidecar_source();
    let (update_channel, update_channel_configured) = configured_update_channel();
    serde_json::json!({
        "app_version": env!("CARGO_PKG_VERSION"),
        "commit": env!("MALBIT_BUILD_COMMIT"),
        "candidate_id": release_candidate_id(),
        "release_sequence": release_sequence(),
        "release_tag": release_tag(),
        "commit_short": env!("MALBIT_BUILD_COMMIT_SHORT"),
        "branch": env!("MALBIT_BUILD_BRANCH"),
        // `null` (not `false`) when git could not be consulted.
        "source_dirty": source_dirty(),
        "source_fingerprint": {
            "schema": env!("MALBIT_BUILD_SOURCE_FINGERPRINT_SCHEMA"),
            "sha256": env!("MALBIT_BUILD_SOURCE_FINGERPRINT_SHA256"),
            "file_count": env!("MALBIT_BUILD_SOURCE_FINGERPRINT_FILE_COUNT").parse::<u64>().unwrap_or(0),
            "byte_count": env!("MALBIT_BUILD_SOURCE_FINGERPRINT_BYTE_COUNT").parse::<u64>().unwrap_or(0),
        },
        "built_at": env!("MALBIT_BUILD_TIMESTAMP"),
        "built_at_unix": env!("MALBIT_BUILD_TIMESTAMP_UNIX").parse::<u64>().unwrap_or(0),
        "rustc": env!("MALBIT_BUILD_RUSTC"),
        "profile": env!("MALBIT_BUILD_PROFILE"),
        "target": env!("MALBIT_BUILD_TARGET"),
        // What the linker was told, i.e. what LC_BUILD_VERSION will say — not
        // what a config file or a README claims (F-07).
        "minimum_system_version": env!("MALBIT_BUILD_MIN_OS"),
        "development_runtime": env!("MALBIT_BUILD_DEVELOPMENT_RUNTIME") == "1",
        "strict_production": crate::strict_production(),
        "runtime_profile": runtime_profile().as_str(),
        "update_channel": update_channel,
        "update_channel_configured": update_channel_configured,
        "lockfiles": parse_lockfile_manifest(env!("MALBIT_BUILD_LOCKFILES")),
        "lockfile_digest": env!("MALBIT_BUILD_LOCKFILE_DIGEST"),
        "macos_runtime_inputs_sha256": env!("MALBIT_BUILD_MACOS_RUNTIME_INPUTS_SHA256"),
        "runtime_attestation_sha256": env!("MALBIT_BUILD_RUNTIME_ATTESTATION_SHA256"),
        "sidecar": {
            "path": sidecar_path.display().to_string(),
            "provenance": provenance.as_str(),
            "immutable": provenance == SidecarProvenance::Bundled,
        },
        "identity_line": identity_line(),
    })
}

/// What is running, in one line, exactly once per process.
pub(crate) fn log_build_identity_once() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        println!("[build] {}", identity_line());
        let (_, provenance) = sidecar_source();
        if provenance == SidecarProvenance::DevCheckout {
            // Loud, because this is the difference between "the installed app"
            // and "the installed app plus whatever is in someone's editor".
            println!(
                "[build] DEV MODE: the ML sidecar is resolved from a mutable checkout, \
                 not from inside the application bundle. This installation is NOT a \
                 reproducible artifact and must not be used as release evidence."
            );
        }
    });
}

#[tauri::command]
pub(crate) fn build_identity() -> serde_json::Value {
    build_identity_value()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lockfile_manifest_round_trips_and_tolerates_junk() {
        let parsed = parse_lockfile_manifest(
            "src-tauri/Cargo.lock=aa11;pnpm-lock.yaml=bb22;sidecar/requirements-runtime.macos-arm64.lock=absent",
        );
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0].path, "src-tauri/Cargo.lock");
        assert_eq!(parsed[0].sha256, "aa11");
        assert_eq!(parsed[2].sha256, "absent");

        // Empty input is an empty list, not a panic or a bogus single entry.
        assert!(parse_lockfile_manifest("").is_empty());
        assert!(parse_lockfile_manifest(";;").is_empty());
        // An entry with no `=` is dropped rather than producing a path with an
        // empty hash that would read as a real (all-zero) digest.
        assert!(parse_lockfile_manifest("no-separator").is_empty());
    }

    #[test]
    fn the_manifest_this_binary_was_built_with_is_populated() {
        // The point of R-24: these are not optional. A build that cannot say
        // what it is should fail loudly here rather than ship anonymous.
        let identity = build_identity_value();
        for key in [
            "app_version",
            "commit",
            "built_at",
            "target",
            "profile",
            "lockfile_digest",
            "macos_runtime_inputs_sha256",
            "runtime_attestation_sha256",
        ] {
            let value = identity[key].as_str().unwrap_or("");
            assert!(!value.is_empty(), "{key} is empty in the embedded manifest");
        }
        let source = identity["source_fingerprint"]
            .as_object()
            .expect("source fingerprint");
        assert_eq!(source["schema"], "malbit-source-fingerprint-v1");
        assert_eq!(source["sha256"].as_str().unwrap_or("").len(), 64);
        assert!(source["file_count"].as_u64().unwrap_or(0) > 0);
        assert!(source["byte_count"].as_u64().unwrap_or(0) > 0);
        // Cargo.lock always sits beside build.rs, so it is always hashable —
        // if this is `absent`, the lockfile hashing itself is broken.
        let cargo_lock = identity["lockfiles"]
            .as_array()
            .expect("lockfiles must be an array")
            .iter()
            .find(|entry| entry["path"].as_str().unwrap_or("").ends_with("Cargo.lock"))
            .expect("Cargo.lock must always be in the manifest");
        let hash = cargo_lock["sha256"].as_str().unwrap_or("");
        assert_eq!(
            hash.len(),
            64,
            "Cargo.lock digest is not a sha256: {hash:?}"
        );
    }

    #[test]
    fn the_timestamp_is_iso8601_utc() {
        let built = env!("MALBIT_BUILD_TIMESTAMP");
        assert_eq!(built.len(), 20, "unexpected timestamp shape: {built:?}");
        assert!(built.ends_with('Z'), "{built:?}");
        assert_eq!(&built[4..5], "-");
        assert_eq!(&built[10..11], "T");
        // Sanity: this project did not exist before 2020 and this assertion
        // catches an epoch-arithmetic regression in build.rs's civil-from-days.
        let year: i32 = built[..4].parse().expect("year must parse");
        assert!(
            (2020..2200).contains(&year),
            "implausible build year {year}"
        );
    }

    #[test]
    fn the_identity_line_names_the_sidecar_provenance() {
        // The line is what ends up in a user's log. If it can be read without
        // learning whether the ML code came from the bundle or from a mutable
        // checkout, it is not an identity — it is a version string.
        let line = identity_line();
        assert!(line.contains("sidecar="), "{line}");
        assert!(line.contains("commit="), "{line}");
        assert!(line.contains("runtime_profile="), "{line}");
        assert!(line.contains("update_channel="), "{line}");
        assert!(line.contains("runtime="), "{line}");
        assert!(line.contains("source="), "{line}");
        for provenance in ["bundled", "dev-checkout", "missing"] {
            if line.contains(&format!("sidecar={provenance}:")) {
                return;
            }
        }
        panic!("identity line carries no recognized sidecar provenance: {line}");
    }
}
