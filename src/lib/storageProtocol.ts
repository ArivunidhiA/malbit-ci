import type {
  CompleteRetentionView,
  RetentionPolicyView,
  RetentionView,
  RetentionPreview,
  StorageCompactionPreview,
  StorageCompactionResult,
} from "../stores/slices/preferencesSlice";
import type { PurgeReport, StorageUsageSummary } from "../types";
import { storageEpoch } from "./storageEpoch";

type Frame = Record<string, unknown>;

type StorageCommand =
  | "storage_status"
  | "retention_policy_preview"
  | "set_retention_policy"
  | "storage_compaction_preview"
  | "storage_compaction_apply"
  | "purge_expired_preview"
  | "purge_expired"
  | "purge_session_preview"
  | "purge_session";

interface PendingStorageCommand {
  command: StorageCommand;
  expectedType: string;
  lane: string;
  requestId: string;
  sessionId?: string;
  expectsPreview: boolean;
  previewId?: string | null;
  mutation: boolean;
  epoch: number;
  timeout?: ReturnType<typeof setTimeout>;
}

export interface PreparedStorageCommand {
  message: Frame;
  requestId: string;
}

export const STORAGE_REPLY_TIMEOUT_MS = 60_000;

export type PurgeFrameDecision =
  | { kind: "preview"; sessionId: string; previewId: string; report: PurgeReport }
  | { kind: "done"; sessionId: string; report: PurgeReport }
  | { kind: "error"; sessionId: string; reason: string };

export interface StorageFrameDecision {
  retention?: RetentionView;
  retentionPreview?: RetentionPreview;
  compactionPreview?: StorageCompactionPreview;
  compaction?: StorageCompactionResult;
  clear?: "retention" | "compaction";
  notice?: string;
  purge?: PurgeFrameDecision;
}

const ARTIFACT_CLASSES = new Set([
  "directory", "export", "export_root", "external_artifact", "journal",
  "learning_queue", "lock", "meeting_memory", "pcm", "projection",
  "recovery", "search_index", "session_dir", "session_record", "temp",
  "term_candidates", "unknown", "user_artifact", "voiceprint", "wal",
]);
const STORAGE_USAGE_KEYS = [
  "total_bytes", "total_gb", "session_count", "largest_bytes",
  "unreadable_count", "expired_session_count",
] as const;
const RETENTION_POLICY_KEYS = ["retain_days", "description"] as const;
const LEGACY_STORAGE_DETAIL_KEYS = [
  "expired_session_ids", "largest_session_id", "oldest_started_at",
  "per_root", "unreadable",
] as const;
const pendingByLane = new Map<string, PendingStorageCommand>();
const revisionByLane = new Map<string, number>();
const MAX_PENDING_LANES = 64;
const MAX_REVISION_LANES = 256;
const GIB_BYTES = 1024 ** 3;
const ROUNDED_GIB_TOLERANCE = 0.005000001;
let sweepRevision = 0;
let requestSequence = 0;
let protocolEpoch = storageEpoch();

const invalid = (subject: string): StorageFrameDecision => ({
  notice: `${subject} not confirmed — refresh`,
});

function record(value: unknown): Frame | null {
  return value !== null && typeof value === "object" && !Array.isArray(value)
    ? value as Frame : null;
}

function uint(value: unknown, positive = false): value is number {
  return typeof value === "number" && Number.isSafeInteger(value)
    && value >= (positive ? 1 : 0);
}

function own(frame: Frame, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(frame, key);
}

function hasLegacyStorageDetails(frame: Frame): boolean {
  return LEGACY_STORAGE_DETAIL_KEYS.some((key) => own(frame, key));
}

function hex(value: unknown, length: number): value is string {
  return typeof value === "string"
    && value.length === length
    && /^[0-9a-f]+$/.test(value);
}

function sessionId(value: unknown): value is string {
  return typeof value === "string" && value.length <= 128
    && /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(value) && !value.includes("..");
}

function commandSpec(frame: Frame): Omit<PendingStorageCommand, "requestId" | "epoch"> | null {
  const command = frame.type;
  if (command === "storage_status") {
    return { command, expectedType: command, lane: "status", expectsPreview: false, mutation: false };
  }
  if (command === "retention_policy_preview") {
    return { command, expectedType: command, lane: "retention", expectsPreview: false, mutation: false };
  }
  if (command === "set_retention_policy") {
    const days = frame.retain_days;
    if (days !== null && (!uint(days, true) || days > 3_650)) return null;
    let previewId: string | null = null;
    if (days !== null) {
      if (!hex(frame.preview_id, 24)) return null;
      previewId = frame.preview_id;
    }
    return {
      command, expectedType: "retention_policy_saved", lane: "retention",
      expectsPreview: true, previewId, mutation: true,
    };
  }
  if (command === "storage_compaction_preview") {
    return { command, expectedType: command, lane: "compaction", expectsPreview: false, mutation: false };
  }
  if (command === "storage_compaction_apply") {
    if (!hex(frame.preview_id, 64) || !uint(frame.confirm_session_count, true)) return null;
    return {
      command, expectedType: "storage_compaction_done", lane: "compaction",
      expectsPreview: true, previewId: frame.preview_id, mutation: true,
    };
  }
  if (command === "purge_expired_preview") {
    return { command, expectedType: command, lane: "purge-expired", expectsPreview: false, mutation: false };
  }
  if (command === "purge_expired") {
    if (!hex(frame.preview_id, 24)) return null;
    return {
      command, expectedType: "purge_expired_done", lane: "purge-expired",
      expectsPreview: true, previewId: frame.preview_id, mutation: true,
    };
  }
  if (command === "purge_session_preview" || command === "purge_session") {
    if (!sessionId(frame.session_id)) return null;
    if (command === "purge_session" && !hex(frame.preview_id, 64)) return null;
    return {
      command,
      expectedType: command === "purge_session" ? "purge_done" : "purge_preview",
      lane: `purge-session:${frame.session_id}`,
      sessionId: frame.session_id,
      expectsPreview: command === "purge_session",
      previewId: command === "purge_session" ? frame.preview_id as string : undefined,
      mutation: command === "purge_session",
    };
  }
  return null;
}

function nextRequestId(): string {
  requestSequence += 1;
  return `malbit-${Date.now().toString(36)}-${requestSequence.toString(36)}`;
}

function synchronizeEpoch(): void {
  const current = storageEpoch();
  if (current === protocolEpoch) return;
  protocolEpoch = current;
  for (const pending of pendingByLane.values()) clearTimeout(pending.timeout);
  pendingByLane.clear();
  revisionByLane.clear();
  sweepRevision = 0;
}

/** Register before send so even a synchronous test transport cannot overtake us. */
export function prepareStorageCommand(
  frame: Frame,
  onTimeout?: () => void,
): PreparedStorageCommand | null {
  synchronizeEpoch();
  const spec = commandSpec(frame);
  if (!spec) return null;
  if (spec.command === "set_retention_policy") {
    clearPending("status");
  }
  const current = pendingByLane.get(spec.lane);
  // A one-shot apply is never replaced: a double click could otherwise hide
  // the first real success behind the second request's inevitable refusal.
  if (current?.mutation || spec.mutation && current !== undefined) return null;
  if (!current && pendingByLane.size >= MAX_PENDING_LANES) return null;
  const requestId = nextRequestId();
  if (current) clearPending(spec.lane);
  const pending: PendingStorageCommand = { ...spec, requestId, epoch: protocolEpoch };
  if (onTimeout) {
    pending.timeout = setTimeout(() => {
      if (pendingByLane.get(spec.lane)?.requestId !== requestId) return;
      pendingByLane.delete(spec.lane);
      onTimeout();
    }, STORAGE_REPLY_TIMEOUT_MS);
  }
  pendingByLane.set(spec.lane, pending);
  return {
    message: {
      ...frame,
      ...(spec.command === "set_retention_policy" && spec.previewId === null
        ? { preview_id: null } : {}),
      request_id: requestId,
    },
    requestId,
  };
}

/** Cancel only the exact registration whose transport send did not happen. */
export function cancelStorageCommand(requestId: string): void {
  for (const [lane, pending] of pendingByLane) {
    if (pending.requestId === requestId) clearPending(lane);
  }
}

function clearPending(lane: string): void {
  const pending = pendingByLane.get(lane);
  if (pending?.timeout) clearTimeout(pending.timeout);
  pendingByLane.delete(lane);
}

export function resetStorageProtocol(): void {
  for (const pending of pendingByLane.values()) clearTimeout(pending.timeout);
  pendingByLane.clear();
  revisionByLane.clear();
  sweepRevision = 0;
}

export function synchronizeStorageEpoch(): void {
  synchronizeEpoch();
}

function storageUsage(value: unknown): StorageUsageSummary | null {
  const usage = record(value);
  if (!usage) return null;
  const keys = Object.keys(usage);
  if (
    keys.length !== STORAGE_USAGE_KEYS.length
    || !keys.every((key) => (STORAGE_USAGE_KEYS as readonly string[]).includes(key))
    || !uint(usage.total_bytes)
    || typeof usage.total_gb !== "number" || !Number.isFinite(usage.total_gb)
    || usage.total_gb < 0
    || !uint(usage.session_count)
    || !uint(usage.largest_bytes)
    || !uint(usage.unreadable_count)
    || !uint(usage.expired_session_count)
    || usage.largest_bytes > usage.total_bytes
    || usage.session_count === 0 && usage.largest_bytes !== 0
    || usage.expired_session_count > usage.session_count
    || Math.abs(usage.total_gb - usage.total_bytes / GIB_BYTES) > ROUNDED_GIB_TOLERANCE
  ) return null;
  return {
    total_bytes: usage.total_bytes,
    total_gb: usage.total_gb,
    session_count: usage.session_count,
    largest_bytes: usage.largest_bytes,
    unreadable_count: usage.unreadable_count,
    expired_session_count: usage.expired_session_count,
  };
}

function retentionPolicy(frame: Frame): RetentionPolicyView | null {
  const policy = record(frame.retention);
  if (!policy) return null;
  const keys = Object.keys(policy);
  const days = policy.retain_days;
  if (
    keys.length !== RETENTION_POLICY_KEYS.length
    || !keys.every((key) => (RETENTION_POLICY_KEYS as readonly string[]).includes(key))
    || (days !== null && !uint(days, true))
    || typeof days === "number" && days > 3_650
    || typeof policy.description !== "string"
    || policy.description.trim().length === 0
    || policy.description.length > 512
  ) return null;
  return {
    retainDays: days,
    description: policy.description,
  };
}

function retention(frame: Frame): CompleteRetentionView | null {
  const policy = retentionPolicy(frame);
  const usage = storageUsage(frame.usage);
  if (!policy || !usage) return null;
  return {
    ...policy,
    sessionCount: usage.session_count,
    totalBytes: usage.total_bytes,
  };
}

function incompleteRetentionReport(report: PurgeReport): boolean {
  return !report.ok
    && report.sessionCount === 1
    && report.successfulSessionCount === 0
    && report.failedSessionCount === 1
    && report.totalBytes === 0
    && report.artifactPathCount === 0
    && report.artifactClassCounts.length === 0;
}

function reportSummary(frame: Frame, oneSession = false): PurgeReport | null {
  if (own(frame, "report") || own(frame, "reports")) return null;
  const summary = record(frame.report_summary);
  if (!summary || typeof frame.ok !== "boolean") return null;
  const keys = Object.keys(summary);
  if (
    keys.length !== 6
    || !keys.every((key) => [
      "session_count", "successful_session_count", "failed_session_count",
      "total_bytes", "artifact_path_count", "artifact_class_counts",
    ].includes(key))
  ) return null;
  const classes = record(summary.artifact_class_counts);
  if (
    !classes || !uint(summary.session_count) || summary.session_count > 100_000
    || oneSession && summary.session_count !== 1
    || !uint(summary.successful_session_count) || !uint(summary.failed_session_count)
    || summary.successful_session_count + summary.failed_session_count !== summary.session_count
    || !uint(summary.total_bytes) || !uint(summary.artifact_path_count)
    || frame.ok !== (summary.failed_session_count === 0)
  ) return null;
  let artifactPathCount = 0;
  const artifactClassCounts: PurgeReport["artifactClassCounts"] = [];
  const classKeys = Object.keys(classes);
  if (classKeys.length > ARTIFACT_CLASSES.size) return null;
  for (const artifactClass of classKeys.sort()) {
    const count = classes[artifactClass];
    if (!ARTIFACT_CLASSES.has(artifactClass) || !uint(count, true)) return null;
    artifactPathCount += count;
    if (!Number.isSafeInteger(artifactPathCount)) return null;
    artifactClassCounts.push({ artifactClass, count });
  }
  if (artifactPathCount !== summary.artifact_path_count) return null;
  return {
    sessionCount: summary.session_count,
    successfulSessionCount: summary.successful_session_count,
    failedSessionCount: summary.failed_session_count,
    totalBytes: summary.total_bytes,
    artifactPathCount: summary.artifact_path_count,
    artifactClassCounts,
    ok: frame.ok,
  };
}

function storageStatus(frame: Frame): RetentionView | null {
  const parsed = retention(frame);
  if (
    !parsed || hasLegacyStorageDetails(frame)
    || (frame.level !== "ok" && frame.level !== "warning" && frame.level !== "critical")
    || typeof frame.message !== "string" || !frame.message.trim()
    || frame.message.length > 2_048
    || !uint(frame.threshold_bytes, true) || !uint(frame.critical_bytes, true)
    || frame.critical_bytes < frame.threshold_bytes
  ) return null;
  return parsed;
}

function terminalRetirement(pending: PendingStorageCommand, notice = true): StorageFrameDecision {
  const message = notice
    ? "Storage not confirmed — refresh"
    : undefined;
  if (pending.command === "purge_session" || pending.command === "purge_session_preview") {
    return {
      purge: {
        kind: "error",
        sessionId: pending.sessionId as string,
        reason: "Delete not confirmed",
      },
    };
  }
  return {
    ...(pending.command === "set_retention_policy" ? { clear: "retention" as const } : {}),
    ...(pending.command === "storage_compaction_apply" ? { clear: "compaction" as const } : {}),
    notice: message,
  };
}

interface AcceptedFrame {
  pending: PendingStorageCommand;
  revision: number;
}

function correlate(frame: Frame): AcceptedFrame | StorageFrameDecision | null {
  if (typeof frame.request_id !== "string") return null;
  const entry = [...pendingByLane.entries()].find(([, value]) => (
    value.requestId === frame.request_id
  ));
  if (!entry) return null;
  const [lane, pending] = entry;
  const expected = frame.type === "error"
    ? frame.cmd === pending.command
    : frame.type === pending.expectedType;
  if (!expected) {
    clearPending(lane);
    return terminalRetirement(pending);
  }
  const exactSession = pending.sessionId === undefined
    || own(frame, "session_id") && frame.session_id === pending.sessionId;
  const exactPreview = !pending.expectsPreview
    || own(frame, "preview_id") && frame.preview_id === pending.previewId;
  if (!exactSession || !exactPreview || !uint(frame.storage_revision, true)) {
    clearPending(lane);
    return terminalRetirement(pending);
  }
  const revision = frame.storage_revision;
  if (revision <= (revisionByLane.get(lane) ?? 0)) {
    clearPending(lane);
    return terminalRetirement(pending, false);
  }
  clearPending(lane);
  if (!revisionByLane.has(lane) && revisionByLane.size >= MAX_REVISION_LANES) {
    revisionByLane.delete(revisionByLane.keys().next().value as string);
  }
  revisionByLane.set(lane, revision);
  if (pending.command === "set_retention_policy") {
    // Admission-order revisions cannot order a slow commit against a faster
    // passive scan. The mutation terminal is authoritative; invalidate any
    // status admitted while it was in flight so that scan cannot roll it back.
    clearPending("status");
  }
  return { pending, revision };
}

function validError(frame: Frame, command: StorageCommand): boolean {
  if (frame.type !== "error") return false;
  return command === "storage_compaction_preview" || command === "storage_compaction_apply"
    ? frame.code === "storage_compaction_refused" || frame.code === "storage_compaction_failed"
    : frame.code === "purge_refused" || frame.code === "purge_failed";
}

export function validateStorageFrame(
  frame: Frame,
  receivedEpoch = storageEpoch(),
): StorageFrameDecision | null {
  synchronizeEpoch();
  if (receivedEpoch !== protocolEpoch) return null;
  if (frame.type === "retention_sweep_done") {
    if (!uint(frame.storage_revision, true) || frame.storage_revision <= sweepRevision) return null;
    sweepRevision = frame.storage_revision;
    if (hasLegacyStorageDetails(frame)) return invalid("Retention cleanup");
    const report = reportSummary(frame);
    return report ? {
      notice: report.ok ? "Retention cleanup finished"
        : "Cleanup incomplete",
    } : invalid("Retention cleanup");
  }

  const match = correlate(frame);
  if (!match || !("pending" in match)) return match;
  const { pending } = match;
  if (hasLegacyStorageDetails(frame)) return terminalRetirement(pending);
  if (frame.type === "error") {
    if (!validError(frame, pending.command)) return terminalRetirement(pending);
    if (pending.command === "purge_session" || pending.command === "purge_session_preview") {
      return {
        purge: {
          kind: "error",
          sessionId: pending.sessionId as string,
          reason: "Couldn't delete this meeting",
        },
      };
    }
    return {
      ...(pending.command === "set_retention_policy" ? { clear: "retention" as const } : {}),
      ...(pending.command === "storage_compaction_apply" ? { clear: "compaction" as const } : {}),
      notice: pending.command.startsWith("storage_compaction")
        ? "Space cleanup unfinished"
        : "Cleanup unfinished",
    };
  }

  if (frame.type === "storage_status") {
    const parsed = storageStatus(frame);
    return parsed ? { retention: parsed } : invalid("Storage status");
  }
  if (frame.type === "retention_policy_preview") {
    const parsed = retention(frame);
    const report = reportSummary(frame);
    if (!parsed || !report || !hex(frame.preview_id, 24)) {
      return { ...invalid("Retention preview"), clear: "retention" };
    }
    if (!report.ok) return {
      clear: "retention",
      notice: "Preview incomplete",
    };
    return {
      retentionPreview: {
        ...parsed,
        previewId: frame.preview_id,
        expiredSessionCount: report.sessionCount,
        expiredBytes: report.totalBytes,
      },
    };
  }
  if (frame.type === "retention_policy_saved") {
    const policy = retentionPolicy(frame);
    const report = reportSummary(frame);
    if (!policy || !report || typeof frame.usage_complete !== "boolean") {
      return { ...invalid("Retention update"), clear: "retention" };
    }
    if (frame.usage_complete === false) {
      if (frame.usage !== null || !incompleteRetentionReport(report)) {
        return { ...invalid("Retention update"), clear: "retention" };
      }
      return {
        retention: {
          ...policy,
          usageComplete: false,
          sessionCount: null,
          totalBytes: null,
        },
        clear: "retention",
        notice: "Saved — storage totals unavailable",
      };
    }
    const parsed = retention(frame);
    if (!parsed) return { ...invalid("Retention update"), clear: "retention" };
    return {
      retention: parsed,
      clear: "retention",
      notice: report.ok ? undefined
        : "Saved — cleanup incomplete",
    };
  }
  if (frame.type === "storage_compaction_preview") {
    if (
      !hex(frame.preview_id, 64) || frame.schema_version !== 1
      || typeof frame.ready !== "boolean" || !uint(frame.session_count)
      || !uint(frame.reclaimable_bytes) || !uint(frame.scanned_session_count)
      || !uint(frame.ineligible_session_count)
      || frame.scanned_session_count !== frame.session_count + frame.ineligible_session_count
      || frame.ready !== (frame.session_count > 0)
    ) return { ...invalid("Storage cleanup preview"), clear: "compaction" };
    return {
      compactionPreview: {
        previewId: frame.preview_id,
        sessionCount: frame.session_count,
        reclaimableBytes: frame.reclaimable_bytes,
        scannedSessionCount: frame.scanned_session_count,
        ineligibleSessionCount: frame.ineligible_session_count,
      },
    };
  }
  if (frame.type === "storage_compaction_done") {
    if (
      !uint(frame.session_count, true) || !uint(frame.reclaimed_bytes, true)
      || !uint(frame.removed_file_count, true)
      || frame.removed_file_count < frame.session_count
    ) return { ...invalid("Storage cleanup result"), clear: "compaction" };
    return {
      clear: "compaction",
      compaction: {
        sessionCount: frame.session_count,
        reclaimedBytes: frame.reclaimed_bytes,
        removedFileCount: frame.removed_file_count,
      },
    };
  }
  if (frame.type === "purge_preview" || frame.type === "purge_done") {
    const report = reportSummary(frame, true);
    if (!report || !hex(frame.preview_id, 64) || !sessionId(frame.session_id)) {
      return terminalRetirement(pending);
    }
    if (frame.type === "purge_preview" && !report.ok) {
      return {
        purge: {
          kind: "error", sessionId: frame.session_id,
          reason: "Couldn't list this meeting",
        },
      };
    }
    return {
      purge: frame.type === "purge_preview"
        ? { kind: "preview", sessionId: frame.session_id, previewId: frame.preview_id, report }
        : { kind: "done", sessionId: frame.session_id, report },
    };
  }
  if (frame.type === "purge_expired_preview" || frame.type === "purge_expired_done") {
    const report = reportSummary(frame);
    return report ? {
      notice: report.ok ? undefined
        : "Cleanup incomplete",
    } : invalid("Retention cleanup");
  }
  return terminalRetirement(pending);
}
