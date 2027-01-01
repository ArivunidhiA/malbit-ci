//! MX.004 (in-session deferral): the *backend* half of "never install a signed
//! app update while a meeting is live".
//!
//! Why this exists at all. Until this module, the whole invariant lived in the
//! renderer — `src/lib/updateManager.ts::updateInstallBlockReason()` decided
//! whether `Update.install()` was allowed to run. That is a suggestion, not a
//! guard: the vendor `plugin:updater|install` IPC is destructive and, when its
//! capability is granted, can be called by any renderer code without passing a
//! Malbit precondition. This module therefore denies every raw updater IPC
//! capability and exposes only reviewed native check/download/install commands.
//!
//! What that actually costs on macOS is not cosmetic. `Update::install_inner`
//! (tauri-plugin-updater 2.10.x, `updater.rs`) `remove_dir_all`s the *running*
//! `Malbit.app` bundle and moves the new one into its place, deleting and
//! replacing the running supervisor binary itself. In a fully-resourced
//! production build every runtime asset the live meeting depends on — the
//! Python sidecar, the Swift mic/system capture helpers, the model manager —
//! lives inside that bundle too, and the capture supervisor respawns those
//! helpers from it on the fly. **Truth-maintenance (2026-08-05,
//! AUDIT_FINDINGS.md 3.5):** today's actual `scripts/install.sh` output is
//! not that build -- it is a `development-runtime` bundle whose sidecar is
//! pointed at this absolute checkout via `~/Library/Application Support/Malbit/
//! config.json` (`MALBIT_SIDECAR_DIR`, see `install.sh`). Native capture helpers
//! are now copied into each installed app so they cannot drift away from the
//! supervisor generation; the mutable Python sidecar remains a separate
//! fragility. That is its
//! own separate fragility (renaming/moving the checkout bricks the installed
//! app with misleading symptoms -- no terminal needed to break it, one *is*
//! needed to diagnose it; see `USER_GUIDE.md` "Install"), but it does not
//! weaken the guard below: deleting and replacing the running supervisor
//! binary out from under an in-progress recording is dangerous regardless of
//! where its child processes happen to live, so doing this mid-meeting still
//! does not "restart later" -- it still orphans a recording whose audio has
//! not been sealed yet.
//!
//! How the backend knows a session is live. It has three independent sources,
//! all of them state the app already maintains — no new IPC, no sidecar change:
//!
//!   1. The capture helper children (`SidecarState::audiocap` /
//!      `SidecarState::mic_capture`). If either process is alive, audio is
//!      being captured *right now*. This is the one leg the Rust side owns
//!      outright and that no renderer can misreport.
//!   2. The on-disk session ledger: `recordings_dir()/<session>/session.json`'s
//!      `lifecycle_state`. This is the same file, read the same way (with the
//!      same legacy `state` fallback), that `commands.rs::session_state_summary()`
//!      already reads for diagnostics. A framed journal instead makes
//!      legacy lifecycle state unavailable to the guard. This covers the window *after*
//!      capture stops but *before* finalization completes — `quiescing`,
//!      `sealed`, `finalizing` — which is exactly when an install would
//!      destroy a recording that still has unwritten post-jobs.
//!   3. `ModelInstallState::installing`, a Rust-owned `AtomicBool`.
//!
//! The one thing the backend genuinely cannot observe is the user's explicit
//! restart consent — that is a native dialog the renderer drives. So consent
//! stays an explicit parameter and, per the frontend rule, defaults to
//! "not consented": absence of proof is a refusal, never a pass.
//!
//! Where it is enforced. Three layers, deliberately:
//!
//!   * `capabilities/default.json` explicitly denies raw plugin check,
//!     download, install, and download-and-install. Native commands alone
//!     derive the persisted channel, create the plugin `Update`, retain its
//!     signature-verified bytes, and consume that exact identity once.
//!   * `UpdateCaptureCoordination` atomically serializes both native capture
//!     Starts against `update_install_reserved`. Its RAII reservation covers
//!     the complete destructive `Update::install`; poison fails closed.
//!   * `reconcile_updater_plugin()` additionally unregisters the internal
//!     updater implementation whenever a session is live, and
//!     `install_deferral()` is its native version-comparator backstop. These
//!     remain defense in depth, not the install concurrency authority.
//!
//! The blocking rule itself is *mirrored*, not reinvented: the state list and
//! the refusal order below are asserted against `updateManager.ts` by
//! `rule_matches_the_frontend_gate_verbatim()` so the two halves cannot drift
//! into two subtly different guards.

use std::path::Path;
use std::process::Child;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use tauri::{Manager, Resource, ResourceId, State, Webview};
use tauri_plugin_updater::UpdaterExt;

use crate::paths::recordings_dir;

/// The unreplaced placeholder `tauri.conf.json` ships with in every checkout
/// (see `packaging/KEY_MANAGEMENT.md`). Not a secret -- it is Tauri's own
/// public verification key, meant to be committed -- so embedding it in the
/// binary and comparing against it is safe.
const UNREPLACED_UPDATER_PUBKEY_PLACEHOLDER: &str =
    "REPLACE_WITH_TAURI_UPDATER_PUBLIC_KEY_AT_RELEASE_TIME";

/// Pure predicate over a `tauri.conf.json`'s raw text, split out from
/// `updater_pubkey_is_placeholder` so the real file and a synthetic fixture
/// (tests) can share one implementation.
fn conf_has_placeholder_pubkey(raw: &str) -> bool {
    raw.contains(UNREPLACED_UPDATER_PUBKEY_PLACEHOLDER)
}

/// Whether the updater's Ed25519 trust anchor is still the unreplaced
/// placeholder baked into a fresh checkout. A placeholder key can never
/// verify a real signature (see `packaging/KEY_MANAGEMENT.md`), so
/// `commands::runtime_status` surfaces the inverse of this as
/// `updater_configured` and `updateManager.ts` refuses to attempt a doomed
/// network round-trip -- AUDIT_FINDINGS.md 3.5's "dead-on-arrival ... yet
/// documented as live egress" finding, closed without needing the real key
/// the rest of that finding is gated on.
pub(crate) fn updater_pubkey_is_placeholder() -> bool {
    conf_has_placeholder_pubkey(include_str!("../tauri.conf.json"))
}

/// Session lifecycle states during which an app update must be deferred.
/// Kept verbatim in lockstep with `updateInstallBlockReason()` in
/// `src/lib/updateManager.ts`; `complete`, `complete_degraded`, `failed` and
/// `idle` are terminal/absent and therefore safe.
pub(crate) const BLOCKING_SESSION_STATES: [&str; 5] =
    ["starting", "recording", "quiescing", "sealed", "finalizing"];
// Finalizers own detached recorders. Meeting prompts can resume once the
// native audio owners release, while bundle replacement still waits.
const MEETING_CAPTURE_STATES: &[&str] = &["starting", "recording", "quiescing", "sealed"];
const SESSION_AUTHORITY_UNAVAILABLE: &str = "session_authority_unavailable";

/// A structured, serializable refusal. `code` is the stable, machine-testable
/// discriminator; `reason` is the human string the frontend already shows, so
/// a backend refusal and a frontend refusal read identically to the user.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub(crate) struct UpdateInstallRefusal {
    pub(crate) code: &'static str,
    pub(crate) reason: &'static str,
}

impl UpdateInstallRefusal {
    const SESSION_ACTIVE: Self = Self {
        code: "session_active",
        reason: "A recording or sealed session is still being finalized.",
    };
    const MODEL_INSTALLING: Self = Self {
        code: "model_installing",
        reason: "A model installation is active.",
    };
    const RESTART_CONSENT_REQUIRED: Self = Self {
        code: "restart_consent_required",
        reason: "Restart consent is required.",
    };
    const UPDATE_INSTALLING: Self = Self {
        code: "update_installing",
        reason: "An app update is being installed; recording cannot start.",
    };
    const COORDINATION_UNAVAILABLE: Self = Self {
        code: "update_coordination_unavailable",
        reason: "Update and recording coordination is unavailable; try restarting Malbit.",
    };
    const VERIFIED_UPDATE_REQUIRED: Self = Self {
        code: "verified_update_required",
        reason: "The verified update download is no longer available; download it again.",
    };
    const UPDATE_IDENTITY_MISMATCH: Self = Self {
        code: "update_identity_mismatch",
        reason: "The downloaded update does not match the checked update; download it again.",
    };
    const INSTALL_FAILED: Self = Self {
        code: "update_install_failed",
        reason: "The signed update could not be installed.",
    };
    const POLICY_DISABLED: Self = Self {
        code: "update_disabled",
        reason: "Updates are disabled by your organization.",
    };
    const POLICY_UNAVAILABLE: Self = Self {
        code: "update_policy_unavailable",
        reason: "Update policy could not be verified; no update was installed.",
    };
    /// R-24 (F-02). Deliberately NOT part of `update_install_block_reason`:
    /// that function is the verbatim mirror of the frontend's rule (see
    /// `rule_matches_the_frontend_gate_verbatim`), and this leg has no
    /// frontend counterpart because the renderer cannot observe where the
    /// sidecar was resolved from. It is checked *after* the mirrored rule so
    /// the three shared reasons keep their exact user-visible ordering.
    const DEV_RUNTIME: Self = Self {
        code: "dev_runtime",
        reason:
            "This installation runs a development-pathed runtime and cannot be updated in place.",
    };
}

/// Re-read managed policy at each native update phase. In particular, install
/// calls this *after* acquiring the Start exclusion and *before* looking up or
/// consuming verified bytes, closing the policy-flip window between check,
/// download, and destructive installation.
fn with_admitted_update_policy<T>(
    policy: Result<crate::policy::ManagedPolicy, String>,
    action: impl FnOnce() -> T,
) -> Result<T, UpdateInstallRefusal> {
    match policy {
        Ok(policy) if policy.disable_updater => Err(UpdateInstallRefusal::POLICY_DISABLED),
        Ok(_) => Ok(action()),
        Err(_) => Err(UpdateInstallRefusal::POLICY_UNAVAILABLE),
    }
}

/// The one synchronization authority for the destructive updater transition
/// native capture starts and model-manager work. The mutex protects the complete state
/// transition -- there is no check-then-set atomic window. A capture Start
/// keeps its logical reservation until its helper is either installed in the
/// child slot or the spawn fails; an update keeps its reservation through the
/// synchronous bundle replacement call.
#[derive(Debug, Default)]
struct UpdateCaptureCoordination {
    state: Mutex<UpdateCaptureCoordinationState>,
}

#[derive(Debug, Default)]
struct UpdateCaptureCoordinationState {
    capture_starts: usize,
    update_installing: bool,
    model_work: usize,
}

#[derive(Debug)]
struct CaptureStartReservation<'a> {
    authority: &'a UpdateCaptureCoordination,
}

#[derive(Debug)]
struct UpdateInstallReservation<'a> {
    authority: &'a UpdateCaptureCoordination,
}

#[derive(Debug)]
struct ModelWorkReservation {
    authority: Arc<UpdateCaptureCoordination>,
}

impl UpdateCaptureCoordination {
    fn lock(&self) -> Result<MutexGuard<'_, UpdateCaptureCoordinationState>, UpdateInstallRefusal> {
        self.state
            .lock()
            .map_err(|_| UpdateInstallRefusal::COORDINATION_UNAVAILABLE)
    }

    fn reserve_capture_start(&self) -> Result<CaptureStartReservation<'_>, UpdateInstallRefusal> {
        let mut state = self.lock()?;
        if state.update_installing {
            return Err(UpdateInstallRefusal::UPDATE_INSTALLING);
        }
        state.capture_starts = state
            .capture_starts
            .checked_add(1)
            .ok_or(UpdateInstallRefusal::COORDINATION_UNAVAILABLE)?;
        Ok(CaptureStartReservation { authority: self })
    }

    fn reserve_model_work(self: &Arc<Self>) -> Result<ModelWorkReservation, UpdateInstallRefusal> {
        let mut state = self.lock()?;
        if state.update_installing {
            return Err(UpdateInstallRefusal::UPDATE_INSTALLING);
        }
        state.model_work = state
            .model_work
            .checked_add(1)
            .ok_or(UpdateInstallRefusal::COORDINATION_UNAVAILABLE)?;
        Ok(ModelWorkReservation {
            authority: Arc::clone(self),
        })
    }

    fn reserve_update_install(&self) -> Result<UpdateInstallReservation<'_>, UpdateInstallRefusal> {
        let mut state = self.lock()?;
        if state.update_installing {
            return Err(UpdateInstallRefusal::UPDATE_INSTALLING);
        }
        // A Start that won the mutex has not necessarily populated its child
        // slot yet. It is nevertheless a live session admission, so report the
        // same stable refusal as an already-running/finalizing session.
        if state.capture_starts != 0 {
            return Err(UpdateInstallRefusal::SESSION_ACTIVE);
        }
        if state.model_work != 0 {
            return Err(UpdateInstallRefusal::MODEL_INSTALLING);
        }
        state.update_installing = true;
        Ok(UpdateInstallReservation { authority: self })
    }

    #[cfg(test)]
    fn snapshot(&self) -> Result<(usize, bool), UpdateInstallRefusal> {
        let state = self.lock()?;
        Ok((state.capture_starts, state.update_installing))
    }
}

impl Drop for CaptureStartReservation<'_> {
    fn drop(&mut self) {
        match self.authority.state.lock() {
            Ok(mut state) => {
                state.capture_starts = state.capture_starts.saturating_sub(1);
            }
            Err(_) => {
                // Poison is intentionally left intact. Every future admission
                // fails closed rather than guessing that no transition is live.
            }
        }
    }
}

impl Drop for ModelWorkReservation {
    fn drop(&mut self) {
        if let Ok(mut state) = self.authority.state.lock() {
            state.model_work = state.model_work.saturating_sub(1);
        }
        // Poison remains fail-closed, as for capture and update leases.
    }
}

impl Drop for UpdateInstallReservation<'_> {
    fn drop(&mut self) {
        match self.authority.state.lock() {
            Ok(mut state) => state.update_installing = false,
            Err(_) => {
                // See CaptureStartReservation::drop: poison is fail-closed.
            }
        }
    }
}

/// R-24: the backend-only leg. Installing an update replaces the application
/// bundle — but on a checkout-backed install the sidecar and models are *not in
/// the bundle*, so an "update" would swap the supervisor and its pinned capture
/// helpers while leaving the ML runtime pointed at an unrelated working tree.
/// Under a strict runtime profile that mismatch is refused outright rather than
/// half-applied.
///
/// Under the default development profile this returns `None`, so a developer's
/// day-to-day install is unaffected.
pub(crate) fn dev_runtime_refusal() -> Option<UpdateInstallRefusal> {
    crate::policy::ensure_immutable_runtime()
        .err()
        .map(|_| UpdateInstallRefusal::DEV_RUNTIME)
}

/// A snapshot of everything the rule looks at. Split out from the observation
/// so the decision is a pure function that can be tested without a Tauri app,
/// a webview, a sidecar, or a real recording on disk.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct UpdateActivity {
    /// The most blocking session lifecycle state observed, if any.
    pub(crate) session_state: Option<String>,
    pub(crate) model_installing: bool,
    pub(crate) explicit_restart_consent: bool,
}

/// Refuse unavailable native authority before applying the same lifecycle,
/// model installation and restart consent rules as `updateInstallBlockReason()`.
pub(crate) fn update_install_block_reason(
    activity: &UpdateActivity,
) -> Option<UpdateInstallRefusal> {
    if activity.session_state.as_deref() == Some(SESSION_AUTHORITY_UNAVAILABLE) {
        return Some(UpdateInstallRefusal::POLICY_UNAVAILABLE);
    }
    if activity
        .session_state
        .as_deref()
        .is_some_and(|state| BLOCKING_SESSION_STATES.contains(&state))
    {
        return Some(UpdateInstallRefusal::SESSION_ACTIVE);
    }
    if activity.model_installing {
        return Some(UpdateInstallRefusal::MODEL_INSTALLING);
    }
    if !activity.explicit_restart_consent {
        return Some(UpdateInstallRefusal::RESTART_CONSENT_REQUIRED);
    }
    None
}

/// The Rust-owned handles the deferral decision is read from. Managed as Tauri
/// state and cloned into the updater plugin's version comparator, so both
/// enforcement points read one set of facts rather than two.
#[derive(Clone)]
pub(crate) struct UpdateActivitySources {
    pub(crate) audiocap: Arc<Mutex<Option<Child>>>,
    pub(crate) mic_capture: Arc<Mutex<Option<Child>>>,
    pub(crate) model_installing: Arc<AtomicBool>,
    pending_capture_stops: Vec<Arc<AtomicBool>>,
    capture_exit_pending: Option<Arc<AtomicBool>>,
    coordination: Arc<UpdateCaptureCoordination>,
    /// Whether the `updater` plugin is currently registered. Tauri exposes no
    /// "is this plugin present" query and `PluginStore::register` does not
    /// dedupe by name, so we account for it ourselves: without this, a repeated
    /// reconcile would push duplicate `updater` plugins into the store.
    pub(crate) updater_registered: Arc<AtomicBool>,
}

impl UpdateActivitySources {
    pub(crate) fn new(
        audiocap: Arc<Mutex<Option<Child>>>,
        mic_capture: Arc<Mutex<Option<Child>>>,
        model_installing: Arc<AtomicBool>,
    ) -> Self {
        Self {
            audiocap,
            mic_capture,
            model_installing,
            pending_capture_stops: Vec::new(),
            capture_exit_pending: None,
            coordination: Arc::new(UpdateCaptureCoordination::default()),
            // The plugin is registered at build time in `lib.rs`.
            updater_registered: Arc::new(AtomicBool::new(true)),
        }
    }

    pub(crate) fn with_pending_capture_stops(mut self, pending: Vec<Arc<AtomicBool>>) -> Self {
        self.pending_capture_stops = pending;
        self
    }

    pub(crate) fn with_capture_exit_pending(mut self, pending: Arc<AtomicBool>) -> Self {
        self.capture_exit_pending = Some(pending);
        self
    }

    fn capture_busy(&self) -> bool {
        self.pending_capture_stops
            .iter()
            .any(|pending| pending.load(Ordering::SeqCst))
            || capture_child_alive(&self.audiocap)
            || capture_child_alive(&self.mic_capture)
    }

    pub(crate) fn observe(&self, explicit_restart_consent: bool) -> Result<UpdateActivity, String> {
        self.observe_activity(self.capture_busy_for_update(), explicit_restart_consent)
    }

    // Quit intent must block replacing the bundle, but is not itself proof of
    // recording. Otherwise setting the close latch would make every idle Quit
    // recursively ask the HUD to Stop a nonexistent session.
    pub(crate) fn observe_for_close(
        &self,
        explicit_restart_consent: bool,
    ) -> Result<UpdateActivity, String> {
        let activity = self.observe_activity(self.capture_busy(), explicit_restart_consent)?;
        if activity.session_state.as_deref() == Some(SESSION_AUTHORITY_UNAVAILABLE) {
            return Err("framed session state is unavailable for close".into());
        }
        Ok(activity)
    }

    fn capture_busy_for_update(&self) -> bool {
        self.capture_exit_pending
            .as_ref()
            .is_some_and(|pending| pending.load(Ordering::SeqCst))
            || self.capture_busy()
    }

    fn observe_activity(
        &self,
        capture_live: bool,
        explicit_restart_consent: bool,
    ) -> Result<UpdateActivity, String> {
        let root = recordings_dir()?;
        Ok(UpdateActivity {
            session_state: observed_session_state(capture_live, &root),
            model_installing: self.model_installing.load(Ordering::SeqCst),
            explicit_restart_consent,
        })
    }

    pub(crate) fn meeting_capture_pending(&self) -> Result<bool, String> {
        let root = recordings_dir()?;
        Ok(blocking_session_state_in(&root, MEETING_CAPTURE_STATES)
            .is_some_and(|state| MEETING_CAPTURE_STATES.contains(&state.as_str())))
    }

    /// Reserve one native helper Start before *any* spawn intent, identity, or
    /// `should_run` state is changed. The reservation's Drop is the only normal
    /// release path, so early returns and spawn failures cannot leak it.
    pub(crate) fn reserve_capture_start(&self) -> Result<impl Drop + '_, UpdateInstallRefusal> {
        self.coordination.reserve_capture_start()
    }

    /// Own model-manager work across a blocking task before it can use bundle
    /// resources. This shares the update transition mutex, unlike the status flag.
    pub(crate) fn reserve_model_work(
        &self,
    ) -> Result<impl Drop + Send + 'static, UpdateInstallRefusal> {
        self.coordination.reserve_model_work()
    }

    /// Atomically move Idle -> UpdateInstalling, then validate the independent
    /// session/model/consent rules while Start remains excluded. If validation
    /// fails the local RAII value drops before returning.
    fn reserve_update_install(
        &self,
        explicit_restart_consent: bool,
    ) -> Result<impl Drop + '_, UpdateInstallRefusal> {
        let reservation = self.coordination.reserve_update_install()?;
        let activity = self
            .observe(explicit_restart_consent)
            .map_err(policy_observation_refusal)?;
        match update_install_block_reason(&activity).or_else(dev_runtime_refusal) {
            Some(refusal) => Err(refusal),
            None => Ok(reservation),
        }
    }
}

/// Is a capture helper process alive? Mirrors the `matches!(child.try_wait(),
/// Ok(None))` liveness idiom already used by `start_system_audio` and
/// `runtime_status`; `try_wait` caches the exit status in the `Child`, so
/// polling it here cannot steal the reap from the capture supervisor.
///
/// A busy or poisoned mutex is treated as *live*, not as idle. Observation
/// must not block a bounded Stop result behind startup/readiness holding a
/// child slot. A panic while holding a
/// capture handle is precisely the situation where we know least about what the
/// audio stack is doing, and the safe answer to "may I delete the running app
/// bundle?" under uncertainty is no.
fn capture_child_alive(slot: &Mutex<Option<Child>>) -> bool {
    match slot.try_lock() {
        Ok(mut guard) => guard
            .as_mut()
            .is_some_and(|child| matches!(child.try_wait(), Ok(None))),
        Err(_) => true,
    }
}

/// The blocking lifecycle state or an unavailable framed authority in `root`.
///
/// Reads `session.json` the same way `commands.rs::session_state_summary()`
/// does for legacy state. An unreadable legacy record does not block update.
/// A framed state journal makes the legacy projection insufficient to prove idle.
fn blocking_session_state_in(root: &Path, blocking_states: &[&str]) -> Option<String> {
    let entries = std::fs::read_dir(root).ok()?;
    for entry in entries.flatten() {
        if entry
            .file_type()
            .is_ok_and(|kind| !kind.is_dir() && !kind.is_symlink())
        {
            continue;
        }
        let path = entry.path();
        let marker = path.join("ordinary-state.frames");
        let framed_state_absent = || {
            matches!(
                std::fs::symlink_metadata(&marker),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound
            )
        };
        if !framed_state_absent() {
            return Some(SESSION_AUTHORITY_UNAVAILABLE.into());
        }
        let raw = std::fs::read_to_string(path.join("session.json"));
        if !framed_state_absent() {
            return Some(SESSION_AUTHORITY_UNAVAILABLE.into());
        }
        let Ok(raw) = raw else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
            continue;
        };
        let state = value
            .get("lifecycle_state")
            .or_else(|| value.get("state"))
            .and_then(|item| item.as_str());
        if let Some(state) = state {
            if blocking_states.contains(&state) {
                return Some(state.to_string());
            }
        }
    }
    None
}

/// A live capture child outranks the ledger: audio is flowing even during the
/// gap before the sidecar has written the session's first `session.json`.
pub(crate) fn observed_session_state(capture_live: bool, root: &Path) -> Option<String> {
    if capture_live {
        return Some("recording".into());
    }
    blocking_session_state_in(root, &BLOCKING_SESSION_STATES)
}

/// The activity legs the *backend* can verify on its own, i.e. the rule minus
/// the consent leg (consent is a renderer-side dialog, so passing `true` here
/// simply means "consent is not what this particular gate is about").
pub(crate) fn install_deferral(sources: &UpdateActivitySources) -> Option<UpdateInstallRefusal> {
    match sources.observe(true) {
        Ok(activity) => update_install_block_reason(&activity).or_else(dev_runtime_refusal),
        Err(error) => Some(policy_observation_refusal(error)),
    }
}

fn policy_observation_refusal(error: String) -> UpdateInstallRefusal {
    eprintln!("[updater] recordings root could not be resolved: {error}");
    UpdateInstallRefusal::POLICY_UNAVAILABLE
}

/// Build the signed-updater plugin with the in-session deferral wired into its
/// version comparator.
///
/// The plugin is retained as Malbit's internal signed-update engine, while all
/// of its renderer IPC capabilities are denied. Returning `false` here means a
/// native `Updater::check()` yields `Ok(None)` during live/finalizing work. The
/// `else` branch reproduces the plugin's own default comparator
/// (`release.version > current`) verbatim.
pub(crate) fn updater_plugin<R: tauri::Runtime>(
    sources: UpdateActivitySources,
) -> tauri::plugin::TauriPlugin<R, tauri_plugin_updater::Config> {
    tauri_plugin_updater::Builder::new()
        .default_version_comparator(move |current, release| {
            if let Some(refusal) = install_deferral(&sources) {
                println!("[updater] update check deferred: {}", refusal.reason);
                return false;
            }
            release.version > current
        })
        .build()
}

/// Add or remove the internal `updater` implementation while session work is
/// active. Raw renderer IPC is denied at all times by capability policy; this
/// reconciliation is an additional native availability backstop.
///
/// With the plugin unregistered, even Malbit's native signed check is
/// unavailable until reconciliation restores it. Existing checked resources
/// still cannot install during that window because `update_install_reserved`
/// independently observes lifecycle state under the Start/install authority.
///
/// Idempotent and self-healing: it is called from every command that can move
/// the app between live and idle, plus `runtime_status`, which
/// `updateManager.ts` already invokes immediately before every update check —
/// so the restore always runs before the updater is next needed. If a
/// re-registration ever fails, `updater_registered` stays `false` and the next
/// reconcile retries; the app is left without an updater, which is the
/// fail-safe direction for this invariant.
pub(crate) fn reconcile_updater_plugin<R: tauri::Runtime>(app: &tauri::AppHandle<R>) {
    let Some(sources) = app.try_state::<UpdateActivitySources>() else {
        return;
    };
    let deferral = install_deferral(&sources);
    let registered = sources.updater_registered.load(Ordering::SeqCst);
    match (deferral, registered) {
        (Some(refusal), true) => {
            app.remove_plugin("updater");
            sources.updater_registered.store(false, Ordering::SeqCst);
            println!("[updater] install path withdrawn: {}", refusal.reason);
        }
        (None, false) => {
            let plugin = updater_plugin::<R>(UpdateActivitySources::clone(&sources));
            match app.plugin(plugin) {
                Ok(()) => {
                    sources.updater_registered.store(true, Ordering::SeqCst);
                    println!("[updater] install path restored");
                }
                Err(error) => eprintln!("[updater] install path could not be restored: {error}"),
            }
        }
        _ => {}
    }
}

/// The backend's answer to "may this update be installed right now?".
///
/// The guard runs inside the command body against state the *backend* observes,
/// so it is reached identically whether the caller is the HUD's update panel or
/// a raw `invoke("update_install_guard", ...)`. The only thing a caller can
/// assert is its own restart consent, and asserting it cannot unblock a live
/// session — the session leg is checked first and is not caller-supplied.
#[tauri::command]
pub(crate) fn update_install_guard(
    explicit_restart_consent: Option<bool>,
    sources: State<UpdateActivitySources>,
) -> Result<(), UpdateInstallRefusal> {
    let activity = sources
        .observe(explicit_restart_consent.unwrap_or(false))
        .map_err(policy_observation_refusal)?;
    match update_install_block_reason(&activity).or_else(dev_runtime_refusal) {
        Some(refusal) => Err(refusal),
        None => Ok(()),
    }
}

/// Signed bytes are never accepted from a path, URL, or renderer byte array.
/// They can only be constructed by downloading through the exact `Update`
/// resource minted by the pinned updater plugin's signed check. The originating
/// resource id remains bound to the bytes and is re-checked at install time.
struct VerifiedUpdateBytes {
    update_rid: ResourceId,
    bytes: Vec<u8>,
}

impl Resource for VerifiedUpdateBytes {}

#[derive(Debug, serde::Serialize)]
pub(crate) struct UpdateInstallOutcome {
    installed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    code: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<&'static str>,
    verified_bytes_consumed: bool,
}

impl UpdateInstallOutcome {
    fn installed() -> Self {
        Self {
            installed: true,
            code: None,
            reason: None,
            verified_bytes_consumed: true,
        }
    }

    fn refused(refusal: UpdateInstallRefusal, verified_bytes_consumed: bool) -> Self {
        Self {
            installed: false,
            code: Some(refusal.code),
            reason: Some(refusal.reason),
            verified_bytes_consumed,
        }
    }
}

#[derive(Debug, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct CheckedUpdateMetadata {
    rid: ResourceId,
    current_version: String,
    version: String,
    date: Option<String>,
    body: Option<String>,
    raw_json: serde_json::Value,
}

/// Perform the signed check with no renderer-controlled URL, proxy, target,
/// downgrade flag, or version. The target is derived from the persisted native
/// channel and this binary's platform; current-version and trust anchor remain
/// owned by the pinned updater plugin. Raw plugin check IPC is denied alongside
/// raw install so a caller cannot mint a differently-scoped Update resource.
#[tauri::command]
pub(crate) async fn update_check_signed(
    webview: Webview,
) -> Result<Option<CheckedUpdateMetadata>, String> {
    crate::network_guard::require_offline_runtime()?;
    if updater_pubkey_is_placeholder() {
        return Err("The signed updater trust anchor is not configured.".into());
    }
    with_admitted_update_policy(crate::policy::managed_policy(), || ())
        .map_err(|refusal| refusal.reason.to_string())?;
    let (channel, _) = crate::paths::configured_update_channel();
    let platform = if cfg!(target_os = "windows") {
        "windows"
    } else {
        "darwin"
    };
    let updater = webview
        .updater_builder()
        .target(format!("{platform}-{channel}"))
        .build()
        .map_err(|error| format!("Signed update check could not start: {error}"))?;
    let Some(update) = updater
        .check()
        .await
        .map_err(|error| format!("Signed update check failed: {error}"))?
    else {
        return Ok(None);
    };
    let metadata = CheckedUpdateMetadata {
        current_version: update.current_version.clone(),
        version: update.version.clone(),
        date: update.date.map(|date| date.to_string()),
        body: update.body.clone(),
        raw_json: update.raw_json.clone(),
        rid: webview.resources_table().add(update),
    };
    Ok(Some(metadata))
}

/// Download and signature-verify the exact checked updater resource without
/// exposing either the archive bytes or a caller-chosen URL/path to the
/// renderer. Installation is deliberately a separate native command so the
/// user can consent *after* verification while the destructive capability
/// remains denied to raw plugin IPC.
#[tauri::command]
pub(crate) async fn update_download_verified(
    webview: Webview,
    update_rid: ResourceId,
) -> Result<ResourceId, String> {
    crate::network_guard::require_offline_runtime()?;
    with_admitted_update_policy(crate::policy::managed_policy(), || ())
        .map_err(|refusal| refusal.reason.to_string())?;
    let update = webview
        .resources_table()
        .get::<tauri_plugin_updater::Update>(update_rid)
        .map_err(|_| "The checked update is no longer available; check again.".to_string())?;

    let bytes = update
        .download(|_, _| {}, || {})
        .await
        .map_err(|error| format!("Signed update download or verification failed: {error}"))?;

    Ok(webview
        .resources_table()
        .add(VerifiedUpdateBytes { update_rid, bytes }))
}

/// Release a verified archive that the renderer has superseded or abandoned.
/// The opaque id can only remove this exact native resource type; arbitrary
/// files, paths, Update resources, and other webview resources are unaffected.
#[tauri::command]
pub(crate) fn update_discard_verified(webview: Webview, bytes_rid: ResourceId) -> bool {
    webview
        .resources_table()
        .take::<VerifiedUpdateBytes>(bytes_rid)
        .is_ok()
}

/// The only install path exposed to the renderer. It reserves the Rust-owned
/// Start/update authority, re-observes native capture + lifecycle + model
/// state, consumes bytes signature-verified for this exact checked update, and
/// keeps the RAII reservation alive through the complete destructive install.
///
/// `updater:deny-install` and `updater:deny-download-and-install` remove the
/// vendor plugin's bypass paths from the webview capability surface.
#[tauri::command]
pub(crate) fn update_install_reserved(
    webview: Webview,
    update_rid: ResourceId,
    bytes_rid: ResourceId,
    explicit_restart_consent: Option<bool>,
    sources: State<UpdateActivitySources>,
) -> UpdateInstallOutcome {
    let _reservation =
        match sources.reserve_update_install(explicit_restart_consent.unwrap_or(false)) {
            Ok(reservation) => reservation,
            Err(refusal) => return UpdateInstallOutcome::refused(refusal, false),
        };

    match with_admitted_update_policy(crate::policy::managed_policy(), || {
        install_verified_update(&webview, update_rid, bytes_rid)
    }) {
        Ok(outcome) => outcome,
        Err(refusal) => UpdateInstallOutcome::refused(refusal, false),
    }
}

fn install_verified_update(
    webview: &Webview,
    update_rid: ResourceId,
    bytes_rid: ResourceId,
) -> UpdateInstallOutcome {
    let update = match webview
        .resources_table()
        .get::<tauri_plugin_updater::Update>(update_rid)
    {
        Ok(update) => update,
        Err(_) => {
            return UpdateInstallOutcome::refused(
                UpdateInstallRefusal::VERIFIED_UPDATE_REQUIRED,
                false,
            )
        }
    };
    let verified = match webview
        .resources_table()
        .get::<VerifiedUpdateBytes>(bytes_rid)
    {
        Ok(verified) => verified,
        Err(_) => {
            return UpdateInstallOutcome::refused(
                UpdateInstallRefusal::VERIFIED_UPDATE_REQUIRED,
                false,
            )
        }
    };
    if verified.update_rid != update_rid {
        return UpdateInstallOutcome::refused(
            UpdateInstallRefusal::UPDATE_IDENTITY_MISMATCH,
            false,
        );
    }

    // Consume exactly once before installation. A concurrent or stale replay
    // can no longer reuse the same verified archive, even if the first install
    // fails part-way through. The local Arc keeps the bytes alive for this call.
    if webview
        .resources_table()
        .take::<VerifiedUpdateBytes>(bytes_rid)
        .is_err()
    {
        return UpdateInstallOutcome::refused(
            UpdateInstallRefusal::VERIFIED_UPDATE_REQUIRED,
            false,
        );
    }

    match update.install(&verified.bytes) {
        Ok(()) => UpdateInstallOutcome::installed(),
        Err(error) => {
            eprintln!("[updater] reserved signed update installation failed: {error}");
            UpdateInstallOutcome::refused(UpdateInstallRefusal::INSTALL_FAILED, true)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;

    #[test]
    fn pending_capture_stop_is_busy_even_without_live_child() {
        let pending = Arc::new(AtomicBool::new(true));
        let sources = UpdateActivitySources::new(
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
        )
        .with_pending_capture_stops(vec![pending.clone()]);
        // No filesystem, Child, updater or network operation is exercised.
        assert!(sources.capture_busy());
        pending.store(false, Ordering::SeqCst);
        assert!(!sources.capture_busy());
    }

    #[test]
    fn close_intent_blocks_update_without_fabricating_a_recording() {
        let closing = Arc::new(AtomicBool::new(true));
        let sources = UpdateActivitySources::new(
            Arc::new(Mutex::new(None)),
            Arc::new(Mutex::new(None)),
            Arc::new(AtomicBool::new(false)),
        )
        .with_capture_exit_pending(closing.clone());
        assert!(sources.capture_busy_for_update());
        assert!(!sources.capture_busy());
        closing.store(false, Ordering::SeqCst);
        assert!(!sources.capture_busy_for_update());
    }

    #[test]
    fn capture_observation_busy_slot_is_live_without_waiting_on_startup() {
        let slot = Mutex::new(None::<Child>);
        let _held = slot.lock().unwrap();
        assert!(capture_child_alive(&slot)); // no Child/OS poll, no blocking lock
    }

    /// Scratch directory helper, in the style of `commands.rs`'s
    /// `create_unique_file_suffixes_instead_of_overwriting`.
    fn scratch_dir(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("malbit-update-guard-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_session(root: &Path, id: &str, body: serde_json::Value) {
        let dir = root.join(id);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("session.json"), body.to_string()).unwrap();
    }

    fn consented(session_state: Option<&str>) -> UpdateActivity {
        UpdateActivity {
            session_state: session_state.map(str::to_string),
            model_installing: false,
            explicit_restart_consent: true,
        }
    }

    #[test]
    fn update_and_model_work_exclude_both_admission_orders() {
        let authority = Arc::new(UpdateCaptureCoordination::default());
        let installing = AtomicBool::new(false);
        let update = authority.reserve_update_install().unwrap();
        assert!(!installing.load(Ordering::SeqCst));
        assert_eq!(
            authority.reserve_model_work().unwrap_err().code,
            "update_installing"
        );
        assert!(!installing.load(Ordering::SeqCst));
        drop(update);
        let model = authority.reserve_model_work().unwrap();
        assert!(installing
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok());
        assert_eq!(
            authority.reserve_update_install().unwrap_err().code,
            "model_installing"
        );
        installing.store(false, Ordering::SeqCst);
        assert_eq!(
            authority.reserve_update_install().unwrap_err().code,
            "model_installing"
        );
        drop(model);
        assert!(authority.reserve_update_install().is_ok());
    }

    #[test]
    fn model_work_leases_survive_nested_resume_and_release_on_failure() {
        let authority = Arc::new(UpdateCaptureCoordination::default());
        let install = authority.reserve_model_work().unwrap();
        let resume = authority.reserve_model_work().unwrap();
        drop(resume);
        assert_eq!(
            authority.reserve_update_install().unwrap_err().code,
            "model_installing"
        );
        drop(install);
        let failed: Result<(), ()> = {
            let _lease = authority.reserve_model_work().unwrap();
            Err(())
        };
        assert!(failed.is_err());
        let cancelled = authority.reserve_model_work().unwrap();
        std::thread::spawn(move || drop(cancelled)).join().unwrap();
        let panicking = Arc::clone(&authority);
        assert!(std::panic::catch_unwind(move || {
            let _lease = panicking.reserve_model_work().unwrap();
            panic!("inert model operation failed");
        })
        .is_err());
        assert!(authority.reserve_update_install().is_ok());
    }

    #[test]
    fn simultaneous_model_update_admission_has_one_winner() {
        for _ in 0..100 {
            let authority = Arc::new(UpdateCaptureCoordination::default());
            let ready = Arc::new(Barrier::new(2));
            let attempted = Arc::new(Barrier::new(2));
            let model_authority = Arc::clone(&authority);
            let model_ready = Arc::clone(&ready);
            let model_attempted = Arc::clone(&attempted);
            let model = std::thread::spawn(move || {
                model_ready.wait();
                let lease = model_authority.reserve_model_work().ok();
                model_attempted.wait();
                lease.is_some()
            });
            ready.wait();
            let update = authority.reserve_update_install().ok();
            attempted.wait();
            assert_ne!(update.is_some(), model.join().unwrap());
        }
    }

    #[test]
    fn install_winner_refuses_both_capture_lanes_until_drop() {
        for source in ["mic", "system"] {
            let authority = UpdateCaptureCoordination::default();
            let install = authority.reserve_update_install().unwrap();
            let refusal = authority.reserve_capture_start().unwrap_err();
            assert_eq!(refusal.code, "update_installing", "source={source}");
            assert_eq!(authority.snapshot().unwrap(), (0, true));
            drop(install);
            let start = authority.reserve_capture_start().unwrap();
            assert_eq!(authority.snapshot().unwrap(), (1, false));
            drop(start);
        }
    }

    #[test]
    fn either_capture_lane_winner_refuses_install_as_session_active() {
        for source in ["mic", "system"] {
            let authority = UpdateCaptureCoordination::default();
            let start = authority.reserve_capture_start().unwrap();
            let refusal = authority.reserve_update_install().unwrap_err();
            assert_eq!(refusal.code, "session_active", "source={source}");
            assert_eq!(authority.snapshot().unwrap(), (1, false));
            drop(start);
            let install = authority.reserve_update_install().unwrap();
            drop(install);
        }
    }

    #[test]
    fn simultaneous_start_install_races_have_exactly_one_winner() {
        // Exercise the actual mutex transition rather than testing a copied
        // decision function. Both contenders hold their successful lease until
        // the other has attempted admission, making every iteration a real
        // mutual-exclusion assertion instead of a scheduler-dependent sequence.
        for iteration in 0..1_000 {
            let authority = Arc::new(UpdateCaptureCoordination::default());
            let go = Arc::new(Barrier::new(3));
            let attempted = Arc::new(Barrier::new(3));

            let capture_authority = Arc::clone(&authority);
            let capture_go = Arc::clone(&go);
            let capture_attempted = Arc::clone(&attempted);
            let capture = std::thread::spawn(move || {
                capture_go.wait();
                let lease = capture_authority.reserve_capture_start().ok();
                capture_attempted.wait();
                let won = lease.is_some();
                drop(lease);
                won
            });

            let install_authority = Arc::clone(&authority);
            let install_go = Arc::clone(&go);
            let install_attempted = Arc::clone(&attempted);
            let install = std::thread::spawn(move || {
                install_go.wait();
                let lease = install_authority.reserve_update_install().ok();
                install_attempted.wait();
                let won = lease.is_some();
                drop(lease);
                won
            });

            go.wait();
            attempted.wait();
            let capture_won = capture.join().unwrap();
            let install_won = install.join().unwrap();
            assert_ne!(capture_won, install_won, "iteration {iteration}");
            assert_eq!(authority.snapshot().unwrap(), (0, false));
        }
    }

    #[test]
    fn dual_lane_starts_share_one_capture_side_and_exclude_install() {
        let authority = Arc::new(UpdateCaptureCoordination::default());
        let go = Arc::new(Barrier::new(3));
        let holding = Arc::new(Barrier::new(3));
        let release = Arc::new(Barrier::new(3));
        let mut threads = Vec::new();
        for _source in ["mic", "system"] {
            let authority = Arc::clone(&authority);
            let go = Arc::clone(&go);
            let holding = Arc::clone(&holding);
            let release = Arc::clone(&release);
            threads.push(std::thread::spawn(move || {
                go.wait();
                let lease = authority.reserve_capture_start().unwrap();
                holding.wait();
                release.wait();
                drop(lease);
            }));
        }
        go.wait();
        holding.wait();
        assert_eq!(authority.snapshot().unwrap(), (2, false));
        assert_eq!(
            authority.reserve_update_install().unwrap_err().code,
            "session_active"
        );
        release.wait();
        for thread in threads {
            thread.join().unwrap();
        }
        assert_eq!(authority.snapshot().unwrap(), (0, false));
    }

    #[test]
    fn failed_spawn_failed_install_and_panic_release_reservations() {
        let authority = UpdateCaptureCoordination::default();

        let spawn_result: Result<(), &str> = {
            let _lease = authority.reserve_capture_start().unwrap();
            Err("spawn failed")
        };
        assert_eq!(spawn_result, Err("spawn failed"));
        assert_eq!(authority.snapshot().unwrap(), (0, false));

        let install_result: Result<(), &str> = {
            let _lease = authority.reserve_update_install().unwrap();
            Err("install failed")
        };
        assert_eq!(install_result, Err("install failed"));
        assert_eq!(authority.snapshot().unwrap(), (0, false));

        let panic_result = std::panic::catch_unwind(|| {
            let _lease = authority.reserve_update_install().unwrap();
            panic!("simulated updater panic");
        });
        assert!(panic_result.is_err());
        assert_eq!(authority.snapshot().unwrap(), (0, false));
    }

    #[test]
    fn policy_flip_and_read_failure_do_not_consume_verified_bytes() {
        use std::cell::Cell;

        for (policy, expected_code) in [
            (
                {
                    Ok(crate::policy::ManagedPolicy {
                        disable_updater: true,
                        ..Default::default()
                    })
                },
                "update_disabled",
            ),
            (
                Err("policy became unreadable".to_string()),
                "update_policy_unavailable",
            ),
        ] {
            let bytes_consumed = Cell::new(false);
            let refusal = with_admitted_update_policy(policy, || {
                bytes_consumed.set(true);
            })
            .unwrap_err();
            assert_eq!(refusal.code, expected_code);
            assert!(!bytes_consumed.get());
        }

        let bytes_consumed = Cell::new(false);
        with_admitted_update_policy(Ok(crate::policy::ManagedPolicy::default()), || {
            bytes_consumed.set(true);
        })
        .unwrap();
        assert!(bytes_consumed.get());
    }

    #[test]
    fn duplicate_install_is_refused_and_then_admitted_after_finalization() {
        let authority = UpdateCaptureCoordination::default();
        let first = authority.reserve_update_install().unwrap();
        let duplicate = authority.reserve_update_install().unwrap_err();
        assert_eq!(duplicate.code, "update_installing");
        drop(first);
        let next = authority.reserve_update_install().unwrap();
        assert_eq!(authority.snapshot().unwrap(), (0, true));
        drop(next);
        assert_eq!(authority.snapshot().unwrap(), (0, false));
    }

    #[test]
    fn poisoned_coordination_fails_closed_for_start_and_install() {
        let authority = Arc::new(UpdateCaptureCoordination::default());
        let poison = Arc::clone(&authority);
        let _ = std::thread::spawn(move || {
            let _guard = poison.state.lock().unwrap();
            panic!("poison coordination state");
        })
        .join();

        assert_eq!(
            authority.reserve_capture_start().unwrap_err().code,
            "update_coordination_unavailable"
        );
        assert_eq!(
            authority.reserve_update_install().unwrap_err().code,
            "update_coordination_unavailable"
        );
        assert_eq!(
            authority.reserve_model_work().unwrap_err().code,
            "update_coordination_unavailable"
        );
    }

    #[test]
    fn raw_plugin_install_capabilities_are_denied() {
        let capability: serde_json::Value =
            serde_json::from_str(include_str!("../capabilities/default.json")).unwrap();
        let permissions = capability["permissions"].as_array().unwrap();
        let has = |permission: &str| permissions.iter().any(|item| item == permission);
        assert!(has("updater:deny-check"));
        assert!(has("updater:deny-download"));
        assert!(has("updater:deny-install"));
        assert!(has("updater:deny-download-and-install"));
        assert!(!has("updater:default"));
        assert!(!has("updater:allow-check"));
        assert!(!has("updater:allow-download"));
        assert!(!has("updater:allow-install"));
        assert!(!has("updater:allow-download-and-install"));
    }

    #[test]
    fn refuses_while_a_session_is_live_or_finalizing() {
        for state in BLOCKING_SESSION_STATES {
            assert_eq!(
                update_install_block_reason(&consented(Some(state))),
                Some(UpdateInstallRefusal::SESSION_ACTIVE),
                "an install was allowed during session state {state:?}"
            );
        }
    }

    #[test]
    fn allows_when_idle_and_consented() {
        assert_eq!(update_install_block_reason(&consented(None)), None);
        // Terminal/absent lifecycle states are not blocking -- otherwise every
        // finished session on disk would wedge the updater forever.
        for state in ["idle", "complete", "complete_degraded", "failed"] {
            assert_eq!(
                update_install_block_reason(&consented(Some(state))),
                None,
                "a terminal session state {state:?} blocked the install"
            );
        }
    }

    #[test]
    fn model_install_and_missing_consent_block_in_the_frontend_order() {
        let model_busy = UpdateActivity {
            model_installing: true,
            ..consented(None)
        };
        assert_eq!(
            update_install_block_reason(&model_busy),
            Some(UpdateInstallRefusal::MODEL_INSTALLING)
        );
        assert_eq!(
            update_install_block_reason(&UpdateActivity::default()),
            Some(UpdateInstallRefusal::RESTART_CONSENT_REQUIRED)
        );
        // A live session outranks both, exactly as in updateManager.ts.
        let everything = UpdateActivity {
            session_state: Some("recording".into()),
            model_installing: true,
            explicit_restart_consent: false,
        };
        assert_eq!(
            update_install_block_reason(&everything),
            Some(UpdateInstallRefusal::SESSION_ACTIVE)
        );
    }

    #[test]
    fn meeting_reminder_can_resume_during_previous_finalization() {
        let root = scratch_dir("meeting-reminder");
        write_session(
            &root,
            "previous",
            serde_json::json!({"lifecycle_state": "finalizing"}),
        );
        assert_eq!(
            blocking_session_state_in(&root, MEETING_CAPTURE_STATES),
            None
        );
        assert_eq!(
            observed_session_state(false, &root).as_deref(),
            Some("finalizing")
        );
        write_session(
            &root,
            "next",
            serde_json::json!({"lifecycle_state": "starting"}),
        );
        assert_eq!(
            blocking_session_state_in(&root, MEETING_CAPTURE_STATES).as_deref(),
            Some("starting"),
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn session_state_is_observed_from_the_ledger_not_from_the_caller() {
        let root = scratch_dir("ledger");
        write_session(
            &root,
            "done",
            serde_json::json!({"lifecycle_state": "complete"}),
        );
        assert_eq!(observed_session_state(false, &root), None);

        write_session(
            &root,
            "live",
            serde_json::json!({"lifecycle_state": "finalizing"}),
        );
        assert_eq!(
            observed_session_state(false, &root).as_deref(),
            Some("finalizing")
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn framed_state_cannot_look_idle_to_update_or_maintenance() {
        let root = scratch_dir("framed-state");
        write_session(
            &root,
            "meeting",
            serde_json::json!({"lifecycle_state": "complete"}),
        );
        let marker = root.join("meeting/ordinary-state.frames");
        std::fs::write(root.join("readme.txt"), b"archive notes").unwrap();
        assert_eq!(observed_session_state(false, &root), None);
        std::fs::write(&marker, b"MBS2").unwrap();
        let observed = observed_session_state(false, &root);
        assert_eq!(observed.as_deref(), Some(SESSION_AUTHORITY_UNAVAILABLE));
        assert_eq!(
            update_install_block_reason(&consented(observed.as_deref())),
            Some(UpdateInstallRefusal::POLICY_UNAVAILABLE)
        );
        std::fs::remove_file(root.join("meeting/session.json")).unwrap();
        assert_eq!(
            observed_session_state(false, &root).as_deref(),
            Some(SESSION_AUTHORITY_UNAVAILABLE)
        );
        std::fs::remove_file(marker).unwrap();
        assert_eq!(observed_session_state(false, &root), None);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn ledger_reader_matches_the_diagnostics_reader_and_tolerates_junk() {
        let root = scratch_dir("junk");
        // Legacy `state` key -- the same fallback session_state_summary() uses.
        write_session(&root, "legacy", serde_json::json!({"state": "sealed"}));
        assert_eq!(
            observed_session_state(false, &root).as_deref(),
            Some("sealed")
        );

        // A corrupt or stateless session must be skipped, never treated as
        // blocking: one bad directory must not wedge updates permanently.
        let root = scratch_dir("junk2");
        std::fs::create_dir_all(root.join("broken")).unwrap();
        std::fs::write(root.join("broken/session.json"), "{not json").unwrap();
        write_session(&root, "nostate", serde_json::json!({"post_jobs": {}}));
        std::fs::create_dir_all(root.join("empty")).unwrap();
        assert_eq!(observed_session_state(false, &root), None);
        assert_eq!(
            observed_session_state(false, Path::new("/nonexistent/malbit")),
            None
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn a_live_capture_child_blocks_before_the_ledger_has_been_written() {
        // The sidecar writes session.json a beat after capture starts. That gap
        // is exactly when "the ledger says nothing" must not mean "idle".
        let root = scratch_dir("no-ledger");
        assert_eq!(observed_session_state(false, &root), None);
        assert_eq!(
            observed_session_state(true, &root).as_deref(),
            Some("recording")
        );
        assert_eq!(
            update_install_block_reason(&UpdateActivity {
                session_state: observed_session_state(true, &root),
                model_installing: false,
                explicit_restart_consent: true,
            }),
            Some(UpdateInstallRefusal::SESSION_ACTIVE)
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn restart_consent_does_not_override_active_recording() {
        let recording = UpdateActivity {
            session_state: Some("recording".into()),
            model_installing: false,
            explicit_restart_consent: true,
        };
        assert_eq!(
            update_install_block_reason(&recording),
            Some(UpdateInstallRefusal::SESSION_ACTIVE)
        );
    }

    #[test]
    fn the_dev_runtime_leg_is_additive_and_never_reorders_the_mirrored_rule() {
        // R-24. Two properties at once:
        //   1. the extra leg is checked only when the mirrored rule is silent,
        //      so a live session still reports SESSION_ACTIVE (not dev_runtime)
        //      and the user-visible ordering the frontend mirrors is intact;
        //   2. it is not part of `update_install_block_reason` at all, which is
        //      what keeps `rule_matches_the_frontend_gate_verbatim` honest.
        let live = UpdateActivity {
            session_state: Some("recording".into()),
            model_installing: false,
            explicit_restart_consent: true,
        };
        assert_eq!(
            update_install_block_reason(&live).or_else(dev_runtime_refusal),
            Some(UpdateInstallRefusal::SESSION_ACTIVE)
        );
        assert_eq!(update_install_block_reason(&consented(None)), None);

        // Whichever profile this test binary runs under, the composed answer
        // when idle is exactly the dev-runtime leg's own answer -- nothing
        // else can appear there.
        assert_eq!(
            update_install_block_reason(&consented(None)).or_else(dev_runtime_refusal),
            dev_runtime_refusal()
        );
        assert_eq!(UpdateInstallRefusal::DEV_RUNTIME.code, "dev_runtime");
    }

    #[test]
    fn detects_the_placeholder_pubkey_in_a_synthetic_config() {
        assert!(conf_has_placeholder_pubkey(
            r#"{"plugins":{"updater":{"pubkey":"REPLACE_WITH_TAURI_UPDATER_PUBLIC_KEY_AT_RELEASE_TIME"}}}"#
        ));
    }

    #[test]
    fn does_not_flag_a_real_looking_base64_key() {
        // Shaped like what `pnpm tauri signer generate` actually emits --
        // base64, no "REPLACE_WITH" substring anywhere.
        assert!(!conf_has_placeholder_pubkey(
            r#"{"plugins":{"updater":{"pubkey":"dW50cnVzdGVkIGNvbW1lbnQ6IG1pbmlzaWduIHB1YmxpYyBrZXk="}}}"#
        ));
    }
}
