//! Platform-neutral seam for the native Windows held-handle boundary.
//!
//! A strict (release) Windows build refuses Ollama, whisper.cpp and recording
//! because Windows has no native boundary that keeps executables, models and
//! their ancestor directories open and ACL/reparse-checked from verification
//! through `CreateProcess` and model load. That refusal is a safety control.
//! This module only defines what the boundary must look like and a place for
//! the Windows implementation (`platform/windows/held_handles.rs`, under
//! `cfg(windows)`) to register itself. With nothing registered every refusal
//! site keeps refusing. macOS and Linux never consult it.
//!
//! Design and required Windows tests:
//! `docs/production-goal/WINDOWS_HELD_HANDLES_DESIGN.md`.

// The Windows module registers; on other platforms nothing calls the seam.
#![cfg_attr(not(windows), allow(dead_code))]

use std::any::Any;
use std::ffi::OsString;
use std::path::Path;
use std::process::Child;
use std::sync::OnceLock;

use crate::runtime_authority::{VerifiedArtifact, VerifiedExecutable};

/// What a registered boundary claims to hold. A refusal site is lifted only
/// when every field its [`Need`] names is true.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Coverage {
    /// Executables are opened, hashed and ACL/reparse-checked on one handle.
    pub(crate) executables: bool,
    /// Model files and every ancestor directory stay held while in use.
    pub(crate) model_trees: bool,
    /// Processes start from the held executable handle, not from a path.
    pub(crate) spawn: bool,
    /// Ollama's own reads of its model blobs are covered (see design doc).
    pub(crate) ollama_model_blobs: bool,
}

/// Which refusal site is asking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Need {
    /// whisper.cpp, runtime authority, bootstrap, model control.
    Runtime,
    /// The whole product: everything in `Runtime` plus Ollama translation.
    Ollama,
}

impl Coverage {
    pub(crate) fn satisfies(self, need: Need) -> bool {
        let runtime = self.executables && self.model_trees && self.spawn;
        match need {
            Need::Runtime => runtime,
            Need::Ollama => runtime && self.ollama_model_blobs,
        }
    }
}

/// An executable that stays open (and therefore unswappable) while this value
/// lives. `guard` owns the platform handle; dropping it releases the file.
pub(crate) struct HeldExecutable {
    pub(crate) verified: VerifiedExecutable,
    pub(crate) guard: Box<dyn Any + Send + Sync>,
}

/// A model file or directory, and every ancestor, held while this value lives.
pub(crate) struct HeldModelTree {
    pub(crate) verified: VerifiedArtifact,
    pub(crate) guard: Box<dyn Any + Send + Sync>,
}

/// Operations the refusal sites need. Derived from what they check today:
/// the Python authority report names an executable and model artifacts by
/// path, sha256 and size; the Rust side then spawns by path.
pub(crate) trait HeldHandleBoundary: Send + Sync {
    fn coverage(&self) -> Coverage;

    /// Open without following reparse points, check owner/ACL, hash, and keep
    /// the handle. Fails on any mismatch with `expected`.
    fn open_and_verify_executable(
        &self,
        expected: &VerifiedExecutable,
    ) -> Result<HeldExecutable, String>;

    /// As above for a model file or directory, holding the ancestor chain.
    fn open_and_verify_model_tree(
        &self,
        expected: &VerifiedArtifact,
    ) -> Result<HeldModelTree, String>;

    /// Start `exe` from its held handle with `models` still held. `cwd` is
    /// checked the same way as the executable's ancestors.
    fn spawn_held(
        &self,
        exe: &HeldExecutable,
        models: &[&HeldModelTree],
        args: &[OsString],
        env: &[(OsString, OsString)],
        cwd: &Path,
    ) -> Result<Child, String>;
}

/// One-shot holder, separate from the process-wide static so tests can build
/// their own.
#[derive(Default)]
pub(crate) struct Registry(OnceLock<Box<dyn HeldHandleBoundary>>);

impl Registry {
    pub(crate) const fn new() -> Self {
        Self(OnceLock::new())
    }

    /// First registration wins; a second one is an error, not a replacement.
    pub(crate) fn register(&self, boundary: Box<dyn HeldHandleBoundary>) -> Result<(), String> {
        self.0
            .set(boundary)
            .map_err(|_| "a held-handle boundary is already registered".to_string())
    }

    pub(crate) fn boundary(&self) -> Option<&dyn HeldHandleBoundary> {
        self.0.get().map(|b| b.as_ref())
    }

    pub(crate) fn coverage(&self) -> Option<Coverage> {
        self.boundary().map(|b| b.coverage())
    }
}

static REGISTRY: Registry = Registry::new();

/// The hook `platform/windows/held_handles.rs` calls (under `cfg(windows)`)
/// once its tests pass.
pub(crate) fn register_boundary(boundary: Box<dyn HeldHandleBoundary>) -> Result<(), String> {
    REGISTRY.register(boundary)
}

pub(crate) fn registered_boundary() -> Option<&'static dyn HeldHandleBoundary> {
    REGISTRY.boundary()
}

pub(crate) fn registered_coverage() -> Option<Coverage> {
    REGISTRY.coverage()
}

/// The pure rule every refusal site shares: a strict Windows build is allowed
/// only when a registered boundary covers `need`. Everything else is allowed
/// exactly as before (development profile, macOS, Linux).
pub(crate) fn strict_windows_allowed(
    strict: bool,
    windows: bool,
    coverage: Option<Coverage>,
    need: Need,
) -> bool {
    !strict || !windows || coverage.is_some_and(|c| c.satisfies(need))
}

/// Process-level form for sites that have no `strict`/`windows` parameters.
pub(crate) fn strict_windows_refused(strict: bool, need: Need) -> bool {
    !strict_windows_allowed(
        strict,
        cfg!(target_os = "windows"),
        registered_coverage(),
        need,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL: Coverage = Coverage {
        executables: true,
        model_trees: true,
        spawn: true,
        ollama_model_blobs: true,
    };
    const NO_OLLAMA: Coverage = Coverage {
        ollama_model_blobs: false,
        ..FULL
    };

    struct Fake(Coverage);
    impl HeldHandleBoundary for Fake {
        fn coverage(&self) -> Coverage {
            self.0
        }
        fn open_and_verify_executable(
            &self,
            _: &VerifiedExecutable,
        ) -> Result<HeldExecutable, String> {
            Err("fake".into())
        }
        fn open_and_verify_model_tree(
            &self,
            _: &VerifiedArtifact,
        ) -> Result<HeldModelTree, String> {
            Err("fake".into())
        }
        fn spawn_held(
            &self,
            _: &HeldExecutable,
            _: &[&HeldModelTree],
            _: &[OsString],
            _: &[(OsString, OsString)],
            _: &Path,
        ) -> Result<Child, String> {
            Err("fake".into())
        }
    }

    #[test]
    fn nothing_registered_keeps_strict_windows_refused() {
        let reg = Registry::new();
        assert!(reg.coverage().is_none());
        for need in [Need::Runtime, Need::Ollama] {
            assert!(!strict_windows_allowed(true, true, reg.coverage(), need));
        }
    }

    #[test]
    fn non_strict_or_non_windows_never_consults_the_boundary() {
        for need in [Need::Runtime, Need::Ollama] {
            assert!(strict_windows_allowed(false, true, None, need));
            assert!(strict_windows_allowed(true, false, None, need));
            assert!(strict_windows_allowed(false, false, None, need));
        }
    }

    #[test]
    fn full_fake_boundary_allows_and_partial_coverage_does_not() {
        let reg = Registry::new();
        reg.register(Box::new(Fake(FULL))).unwrap();
        for need in [Need::Runtime, Need::Ollama] {
            assert!(strict_windows_allowed(true, true, reg.coverage(), need));
        }

        let partial = Registry::new();
        partial.register(Box::new(Fake(NO_OLLAMA))).unwrap();
        assert!(strict_windows_allowed(
            true,
            true,
            partial.coverage(),
            Need::Runtime
        ));
        assert!(!strict_windows_allowed(
            true,
            true,
            partial.coverage(),
            Need::Ollama
        ));

        for missing in [
            Coverage {
                executables: false,
                ..FULL
            },
            Coverage {
                model_trees: false,
                ..FULL
            },
            Coverage {
                spawn: false,
                ..FULL
            },
        ] {
            assert!(!missing.satisfies(Need::Runtime));
            assert!(!missing.satisfies(Need::Ollama));
        }
        assert!(!Coverage::default().satisfies(Need::Runtime));
    }

    #[test]
    fn second_registration_is_rejected() {
        let reg = Registry::new();
        reg.register(Box::new(Fake(NO_OLLAMA))).unwrap();
        assert!(reg.register(Box::new(Fake(FULL))).is_err());
        assert_eq!(reg.coverage(), Some(NO_OLLAMA));
    }

    #[test]
    fn this_process_has_no_registered_boundary_by_default() {
        assert!(registered_boundary().is_none());
        assert!(!strict_windows_refused(false, Need::Ollama));
        // Nothing registered: a strict build is refused on Windows only.
        assert_eq!(
            strict_windows_refused(true, Need::Runtime),
            cfg!(target_os = "windows")
        );
        assert_eq!(
            strict_windows_refused(true, Need::Ollama),
            cfg!(target_os = "windows")
        );
    }
}
