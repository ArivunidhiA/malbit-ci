import { Update, type DownloadEvent } from "@tauri-apps/plugin-updater";
import type { SessionLifecycleState } from "../types";
import { isTauri } from "./tauriWindow";
import { runtimeStatus } from "./services";
import { invokeMalbit } from "./tauriInvoke";

export type UpdateChannel = "pilot" | "stable";

export interface UpdateActivity {
  sessionState: SessionLifecycleState;
  modelInstalling: boolean;
  explicitRestartConsent: boolean;
}

export interface UpdateInfo {
  version: string;
  currentVersion: string;
  date?: string;
  body?: string;
}

export type UpdateCheckResult =
  | { status: "available"; update: UpdateInfo }
  | { status: "current" }
  | { status: "unavailable"; reason: "not_tauri" | "disabled" | "not_configured" | "failed" };

let pendingUpdate: Update | null = null;
let pendingVerifiedBytesRid: number | null = null;

interface NativeInstallOutcome {
  installed: boolean;
  code?: string;
  reason?: string;
  verified_bytes_consumed: boolean;
}

interface CheckedUpdateMetadata {
  rid: number;
  currentVersion: string;
  version: string;
  date?: string;
  body?: string;
  rawJson: Record<string, unknown>;
}

export function updateTarget(platform: string | undefined, channel: UpdateChannel): string {
  return `${platform?.startsWith("windows-") ? "windows" : "darwin"}-${channel}`;
}

/** 2026-07-26 (audit MAC-02): window.confirm() always returns false inside
 * wry's WKWebView on macOS, so the install step was permanently
 * unreachable. Uses the Tauri dialog plugin's native `ask` in-app; falls
 * back to window.confirm only in a plain browser dev context. Extracted as
 * a pure function of `message` so it's independently testable without a
 * Tauri runtime. */
export async function confirmInstall(message: string): Promise<boolean> {
  if (isTauri()) {
    const { ask } = await import("@tauri-apps/plugin-dialog");
    return ask(message, { title: "Install update", kind: "info" });
  }
  return window.confirm(message);
}

export function updateInstallBlockReason(activity: UpdateActivity): string | null {
  if (["starting", "recording", "quiescing", "sealed", "finalizing"].includes(activity.sessionState)) {
    return "Meeting still finishing";
  }
  if (activity.modelInstalling) return "Model installing";
  if (!activity.explicitRestartConsent) return "Restart not approved";
  return null;
}

/** Check only the selected signed rollout channel. */
export async function updateCheck(_channel: UpdateChannel): Promise<UpdateCheckResult> {
  if (!isTauri()) return { status: "unavailable", reason: "not_tauri" };
  try {
    if (pendingVerifiedBytesRid !== null) {
      await invokeMalbit<boolean>("update_discard_verified", {
        bytesRid: pendingVerifiedBytesRid,
      }).catch(() => false);
      pendingVerifiedBytesRid = null;
    }
    pendingUpdate?.close().catch(() => undefined);
    const runtime = await runtimeStatus();
    if (runtime?.managed_policy?.disable_updater) {
      pendingUpdate = null;
      console.info("[updater] disabled by managed policy");
      return { status: "unavailable", reason: "disabled" };
    }
    // AUDIT_FINDINGS.md 3.5: a placeholder pubkey can never verify a real
    // signature, so don't attempt the round-trip at all until the owner
    // completes packaging/KEY_MANAGEMENT.md. Checked only here (not in
    // updateDownload/updateInstall too, unlike disable_updater above) because
    // it is a build-time fact, not something a managed policy can flip mid-
    // session -- downstream calls already no-op safely on a null pendingUpdate.
    if (runtime?.updater_configured === false) {
      pendingUpdate = null;
      console.info("[updater] not configured yet (placeholder signing key) — see packaging/KEY_MANAGEMENT.md");
      return { status: "unavailable", reason: "not_configured" };
    }
    // The renderer does not supply target, URL, proxy, downgrade policy, or
    // current version. Native code derives the selected persisted channel and
    // platform, then lets the pinned updater plugin mint the exact resource.
    const metadata = await invokeMalbit<CheckedUpdateMetadata | null>("update_check_signed");
    pendingUpdate = metadata ? new Update(metadata) : null;
    if (!pendingUpdate) return { status: "current" };
    return {
      status: "available",
      update: {
        version: pendingUpdate.version,
        currentVersion: pendingUpdate.currentVersion,
        date: pendingUpdate.date,
        body: pendingUpdate.body,
      },
    };
  } catch (error) {
    console.warn("[updater] signed update check failed:", error);
    pendingUpdate = null;
    return { status: "unavailable", reason: "failed" };
  }
}

/** Download and verify the pending signed archive without installing it. */
export async function updateDownload(_onEvent?: (event: DownloadEvent) => void): Promise<boolean> {
  if (!pendingUpdate) return false;
  const update = pendingUpdate;
  try {
    if ((await runtimeStatus())?.managed_policy?.disable_updater) return false;
    if (pendingVerifiedBytesRid !== null) {
      await invokeMalbit<boolean>("update_discard_verified", {
        bytesRid: pendingVerifiedBytesRid,
      }).catch(() => false);
      pendingVerifiedBytesRid = null;
    }
    const bytesRid = await invokeMalbit<number>("update_download_verified", {
      updateRid: update.rid,
    });
    // A newer check superseded this download while the network request was in
    // flight. Never bind its bytes to the new Update resource.
    if (pendingUpdate !== update) {
      await invokeMalbit<boolean>("update_discard_verified", { bytesRid }).catch(() => false);
      return false;
    }
    pendingVerifiedBytesRid = bytesRid;
    return true;
  } catch (error) {
    console.warn("[updater] signed update download failed:", error);
    return false;
  }
}

/** Install only after capture/finalization/model work is idle and consented. */
export async function updateInstall(
  activity: Pick<UpdateActivity, "explicitRestartConsent">,
): Promise<{ installed: boolean; reason?: string }> {
  if (!pendingUpdate) return { installed: false, reason: "No verified update has been downloaded." };
  if (pendingVerifiedBytesRid === null) return { installed: false, reason: "No verified update has been downloaded." };
  const update = pendingUpdate;
  const verifiedBytesRid = pendingVerifiedBytesRid;
  try {
    if ((await runtimeStatus())?.managed_policy?.disable_updater) {
      return { installed: false, reason: "Updates are disabled by your organization." };
    }
    // The native wrapper owns the only destructive install capability. It
    // atomically reserves against both capture Start commands, re-observes the
    // lifecycle/model state, binds these bytes to this exact signed Update
    // resource, and holds its RAII lease through Update::install.
    const outcome = await invokeMalbit<NativeInstallOutcome>("update_install_reserved", {
      updateRid: update.rid,
      bytesRid: verifiedBytesRid,
      explicitRestartConsent: activity.explicitRestartConsent,
    });
    if (outcome.verified_bytes_consumed) {
      pendingVerifiedBytesRid = null;
    }
    if (!outcome.installed) {
      return { installed: false, reason: outcome.reason ?? "The signed update could not be installed." };
    }
    await update.close();
    if (pendingUpdate === update) pendingUpdate = null;
    return { installed: true };
  } catch (error) {
    console.warn("[updater] signed update installation failed:", error);
    // Transport cancellation can happen after the native command consumed the
    // resource. Drop the local handle pessimistically; a retry must re-download
    // and can never replay uncertain bytes.
    pendingVerifiedBytesRid = null;
    return { installed: false, reason: "The signed update could not be installed." };
  }
}
