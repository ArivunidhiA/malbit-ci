// Typed, failure-tolerant wrappers around backend Tauri commands.
//
// Every wrapper returns `null` (or `false` for fire-and-forget commands) when
// the command is unavailable — running in a plain browser (`pnpm dev` without
// Tauri) or against a Rust shell that hasn't shipped the command yet. Callers
// must treat `null` as "feature not available here" and degrade gracefully.
// Nothing here ever throws.

import { isTauri } from "./tauriWindow";
import { invokeMalbit } from "./tauriInvoke";
import { isArtifactSemanticRefusal } from "./artifactRefusal";
import type { TauriCommand } from "../types/generatedProtocol";
import type { PostJobKind } from "../stores/slices/eomSlice";

export interface SidecarStatus {
  running: boolean;
  pid?: number;
}

export interface OllamaStatus {
  running: boolean;
}

export interface RuntimeStatus {
  app_version: string;
  bundled: boolean;
  python_ready: boolean;
  model_manager_ready: boolean;
  ollama_ready: boolean;
  asr_runtime_ready: boolean;
  asr_runtime_artifact?: string;
  active_model_release?: string;
  previous_model_release?: string;
  model_installing: boolean;
  model_paused: boolean;
  model_progress: {
    phase: "idle" | "preflight" | "downloading" | "verifying" | "smoke_test" | "installed" | "paused" | "cancelled" | "failed";
    artifact?: string;
    downloaded_bytes: number;
    total_bytes: number;
    detail?: string;
  };
  model_ready: boolean;
  platform: string;
  architecture: string;
  /** False whenever the updater's baked-in pubkey is still the unreplaced
   * placeholder (every build until packaging/KEY_MANAGEMENT.md is completed) —
   * it can never verify a real signature, so updateManager.ts must not
   * attempt a check/download/install regardless of managed_policy. */
  updater_configured: boolean;
  /** Persisted signed feed subscription. Missing/invalid config fails to
   * stable; configured distinguishes that fallback during legacy migration. */
  update_channel: "pilot" | "stable";
  update_channel_configured: boolean;
  /** Latest schema-validated, content-free operational capture event.  The
   * backend deliberately omits session identity and never returns raw ledger
   * text here. */
  latest_capture_incident: {
    ts_unix_ms: number;
    event: string;
    outcome: string;
    source?: string | null;
    code?: number | null;
    reason?: string | null;
  } | null;
  capture_incident_ledger: {
    files: number;
    rows: number;
    malformed_rows: number;
  };
  managed_policy: {
    valid: boolean;
    path?: string;
    error?: string;
    disable_updater?: boolean;
    disable_model_downloads?: boolean;
    disable_diagnostics_export?: boolean;
    require_content_encryption?: boolean;
    recording_enabled?: boolean;
    shared_model_root?: string;
    managed_recordings_root?: string;
  };
  device_profile: {
    capabilities?: Record<string, unknown>;
    candidate_selection?: {
      selected?: string | null;
      candidate_only?: boolean;
      advisory_only?: boolean;
      rejected?: Array<{ id?: string; reasons?: string[] }>;
    };
    selection?: {
      selected?: string | null;
      valid?: boolean;
      reason?: string;
      rejected?: Array<{ id?: string; reasons?: string[] }>;
    };
    valid?: boolean;
    reason?: string;
  };
}

export interface LegacyMigrationStatus {
  available: boolean;
  source?: string;
  session_count: number;
  bytes: number;
  imported: boolean;
}

// Distinguishes "command succeeded and returned null/undefined" (unit-returning
// Rust commands resolve with null) from "command unavailable/failed".
async function tryInvoke<T>(
  cmd: TauriCommand,
  args?: Record<string, unknown>
): Promise<{ value: T } | null> {
  if (!isTauri()) return null;
  try {
    return { value: await invokeMalbit<T>(cmd, args) };
  } catch (e) {
    // Expected when the command isn't merged yet — log once at debug level.
    console.warn(`[services] ${cmd} unavailable or failed:`, e);
    return null;
  }
}

/** Is the Python ML sidecar process alive? null = can't tell (no backend). */
export async function sidecarStatus(): Promise<SidecarStatus | null> {
  const res = await tryInvoke<Partial<SidecarStatus>>("sidecar_status");
  if (!res || typeof res.value !== "object" || res.value === null) return null;
  return {
    running: Boolean(res.value.running),
    pid: typeof res.value.pid === "number" ? res.value.pid : undefined,
  };
}

/** Kill + respawn the sidecar. Returns true if the command was accepted. */
export async function restartSidecar(): Promise<boolean> {
  return (await tryInvoke<unknown>("restart_sidecar")) !== null;
}

/** Is Ollama reachable on localhost? null = can't tell (no backend). */
export async function ollamaStatus(): Promise<OllamaStatus | null> {
  const res = await tryInvoke<Partial<OllamaStatus>>("ollama_status");
  if (!res || typeof res.value !== "object" || res.value === null) return null;
  return { running: Boolean(res.value.running) };
}

/** Report whether the self-contained runtime and verified models are ready. */
export async function runtimeStatus(): Promise<RuntimeStatus | null> {
  const res = await tryInvoke<RuntimeStatus>("runtime_status");
  return res && typeof res.value === "object" && res.value !== null ? res.value : null;
}

/** Persist only the selected signed updater feed in native config.json. */
export async function setUpdateChannel(
  channel: "pilot" | "stable",
): Promise<"pilot" | "stable" | null> {
  const res = await tryInvoke<unknown>("set_update_channel", { channel });
  return res?.value === "pilot" || res?.value === "stable" ? res.value : null;
}

export async function modelInstallStart(): Promise<Record<string, unknown> | null> {
  const res = await tryInvoke<Record<string, unknown>>("model_install_start");
  return res?.value ?? null;
}

export async function modelInstallPause(): Promise<boolean> {
  return (await tryInvoke<unknown>("model_install_pause")) !== null;
}

export async function modelInstallResume(): Promise<Record<string, unknown> | null> {
  const res = await tryInvoke<Record<string, unknown>>("model_install_resume");
  return res?.value ?? null;
}

export async function modelInstallCancel(): Promise<boolean> {
  return (await tryInvoke<unknown>("model_install_cancel")) !== null;
}

export async function modelRestorePrevious(): Promise<boolean> {
  return (await tryInvoke<unknown>("model_restore_previous")) !== null;
}

export async function legacyMigrationStatus(): Promise<LegacyMigrationStatus | null> {
  const res = await tryInvoke<LegacyMigrationStatus>("legacy_migration_status");
  return res && typeof res.value === "object" && res.value !== null ? res.value : null;
}

export async function legacyImportStart(): Promise<boolean> {
  return (await tryInvoke<unknown>("legacy_import_start")) !== null;
}

/**
 * Generate a ZIP locally. Private transcript/correction content is excluded
 * unless the caller separately confirms inclusion; audio is never included.
 */
export async function diagnosticsExport(includePrivateContent = false): Promise<string | null> {
  if (!isTauri()) return null;
  try {
    const { save } = await import("@tauri-apps/plugin-dialog");
    const destination = await save({
      defaultPath: `Malbit Diagnostics ${new Date().toISOString().slice(0, 10)}.zip`,
      filters: [{ name: "ZIP archive", extensions: ["zip"] }],
    });
    if (!destination) return null;
    const res = await tryInvoke<string>("diagnostics_export", {
      destination,
      includeContent: includePrivateContent,
      include_content: includePrivateContent,
      contentConfirmation: includePrivateContent ? "INCLUDE_PRIVATE_SESSION_CONTENT" : null,
      content_confirmation: includePrivateContent ? "INCLUDE_PRIVATE_SESSION_CONTENT" : null,
    });
    return res && typeof res.value === "string" ? res.value : null;
  } catch (error) {
    console.warn("[services] diagnostics export unavailable or cancelled:", error);
    return null;
  }
}

/** Content-free text intended for a user-controlled clipboard copy. */
export async function diagnosticsSummary(): Promise<string | null> {
  const res = await tryInvoke<unknown>("diagnostics_summary");
  return res && typeof res.value === "string" && res.value.trim()
    ? res.value
    : null;
}

/**
 * Read the normalized typed MalbitConfig document.
 * Returns the raw string ("" when the file doesn't exist yet), or null when
 * the backend command is unavailable.
 */
export async function readSidecarConfig(): Promise<string | null> {
  const res = await tryInvoke<string>("read_sidecar_config");
  if (!res) return null;
  return typeof res.value === "string" ? res.value : "";
}

/** Persist typed settings. Model changes may require an engine restart. */
export async function writeSidecarConfig(json: string): Promise<boolean> {
  return (await tryInvoke<unknown>("write_sidecar_config", { json })) !== null;
}

/**
 * Save transcript content to disk via the backend (native save dialog or
 * default location). Returns the written path, or null when unavailable /
 * cancelled — callers should fall back to the clipboard.
 */
export async function exportTranscript(
  content: string,
  suggestedName: string,
  sessionId: string
): Promise<string | null> {
  // Pass both key spellings: Tauri v2 maps camelCase JS keys onto snake_case
  // Rust params, but the extra snake_case key is harmlessly ignored either
  // way, so this works regardless of how the Rust side declares the arg.
  const res = await tryInvoke<string>("export_transcript", {
    content,
    suggestedName,
    suggested_name: suggestedName,
    sessionId,
    session_id: sessionId,
  });
  if (!res || typeof res.value !== "string" || !res.value) return null;
  return res.value;
}

/** Reveal the recordings directory in Finder or Windows Explorer. */
export async function openRecordingsDir(): Promise<boolean> {
  return (await tryInvoke<unknown>("open_recordings_dir")) !== null;
}

/** Open a sidecar-resolved original from Malbit's managed knowledge folder. */
export async function openKnowledgeSource(path: string): Promise<boolean> {
  if (!path) return false;
  return (await tryInvoke<unknown>("open_knowledge_source", { path })) !== null;
}

/** Metadata for one recorded session (see list_sessions in the Rust shell). */
export interface SessionInfo {
  name: string;
  /** Authoritative RFC3339 creation time from session.json. Absent for legacy
   * sessions, which retain folder-name/mtime fallback in the UI. */
  created_at?: string | null;
  modified: number; // unix seconds
  size_bytes: number;
  has_transcript: boolean;
  has_summary: boolean;
  transcript_revision?: string | null;
  summary_revision?: string | null;
  summary_json_revision?: string | null;
  recovery_revision?: string | null;
  manifest_revision?: string | null;
  drops_revision?: string | null;
  has_audio: boolean;
  /** END_OF_MEETING_UX §5.3: the F2 worker copies minutes.docx into the
   * session dir on completion. */
  has_minutes: boolean;
  /** §5.3: false until the owner's first open-items export for this
   * session (F3 copies open_items.xlsx in only then) -- expected, not a bug. */
  has_open_items: boolean;
  /** Exact verified receipt outcome. Missing means no trustworthy terminal
   * open-items publication; a workbook's existence is never sufficient. */
  open_items_receipt?: "complete" | "skipped_no_items" | null;
  preview: string;
  duration_seconds?: number | null;
  mode?: "presentation" | "meeting" | "online" | null;
  language?: string | null;
  /** Additive reconnect snapshot read from the durable session manifest. */
  /** Native snapshots retain bounded unknown summary/open-items states for refusal. */
  post_jobs?: Partial<Record<PostJobKind, string>>;
  post_job_requests?: Partial<Record<"minutes" | "open_items" | "meeting_memory", string>>;
  summary_recovery_request_id?: string | null;
  lifecycle_state?: string | null;
  transcript_needs_review?: boolean;
  /** Display only; does not authorize capture recovery or document creation. */
  capture_recovery_status?: "open_requires_terminal_authority" | "open_requires_lane_admission_authority" | null;
}

/**
 * List recorded sessions, newest first. null = no backend / unavailable.
 *
 * 2026-08-08: `list_sessions` is now BOUNDED — at most 200 rows by default,
 * 1000 with an explicit limit. It used to walk the whole archive and read a
 * whole transcript per session for a one-line preview, which on the audit
 * machine was 246 meetings' worth of I/O on every panel open. Callers must
 * therefore never treat a result as the complete archive; pair it with
 * `countSessions()`, which is cheap and authoritative.
 */
export const SESSION_PAGE_LIMIT = 200;
/** The Rust side's own hard ceiling on a single call. */
export const SESSION_LIMIT_MAX = 1000;

export async function listSessions(
  limit?: number,
  offset?: number
): Promise<SessionInfo[] | null> {
  const args =
    limit === undefined && offset === undefined
      ? undefined
      : { limit, offset };
  const res = await tryInvoke<SessionInfo[]>("list_sessions", args);
  if (!res || !Array.isArray(res.value)) return null;
  return res.value;
}

/** Load the complete bounded archive for a question whose visible scope is
 * "all meetings". Each native call remains capped; paging prevents the first
 * 1,000 folders from being mislabeled as the whole archive. */
export async function listAllSessions(): Promise<SessionInfo[] | null> {
  const rows: SessionInfo[] = [];
  const seen = new Set<string>();
  for (let page = 0; page < 100; page += 1) {
    const batch = await listSessions(SESSION_LIMIT_MAX, rows.length);
    // “All meetings” is a security/accuracy scope, not a best-effort list.
    // A later-page failure must not return a partial archive that the HUD then
    // labels complete.
    if (batch === null) return null;
    let added = 0;
    for (const session of batch) {
      if (seen.has(session.name)) continue;
      seen.add(session.name);
      rows.push(session);
      added += 1;
    }
    if (batch.length < SESSION_LIMIT_MAX) return rows;
    if (added === 0) return null;
  }
  // One hundred full pages without a terminal page means completeness was not
  // established. Refuse the “All” scope instead of silently truncating it.
  return null;
}

/** How many recorded sessions actually exist. null = unavailable (an older
 *  shell without the command — callers then fall back to what they loaded). */
export async function countSessions(): Promise<number | null> {
  const res = await tryInvoke<unknown>("count_sessions");
  if (!res) return null;
  const value = res.value;
  if (typeof value === "number") return value;
  // Tolerate a wrapped shape from a future revision rather than crashing.
  if (value && typeof value === "object" && typeof (value as { count?: unknown }).count === "number") {
    return (value as { count: number }).count;
  }
  return null;
}

export interface StorageStatus {
  recordingsDir: string;
  sessionCount: number;
  totalBytes: number;
  capacityBytes: number;
  availableBytes: number;
  /** "unknown" is NOT a warning — it means the volume could not be measured. */
  pressure: "ok" | "low" | "critical" | "unknown";
  sizeTruncated: boolean;
}

export interface CaptureHelperIdentity {
  path: string;
  present: boolean;
  executable: boolean;
  capability_present: boolean;
  sha256?: string;
}

export interface CaptureHelperStatus {
  ready: boolean;
  expected_capability: string;
  microphone: CaptureHelperIdentity;
  system_audio: CaptureHelperIdentity;
}

/** Passive binary identity check. It never launches capture or opens audio. */
export async function captureHelperStatus(): Promise<CaptureHelperStatus | null> {
  const res = await tryInvoke<CaptureHelperStatus>("capture_helper_status");
  return res && typeof res.value === "object" && res.value !== null ? res.value : null;
}

const PRESSURE_VALUES = ["ok", "low", "critical", "unknown"] as const;

/** Disk headroom for the recordings directory. null = unavailable. */
export async function storageStatus(): Promise<StorageStatus | null> {
  const res = await tryInvoke<Record<string, unknown>>("storage_status");
  if (!res || typeof res.value !== "object" || res.value === null) return null;
  const v = res.value;
  const num = (key: string) => (typeof v[key] === "number" ? (v[key] as number) : 0);
  return {
    recordingsDir: typeof v.recordings_dir === "string" ? v.recordings_dir : "",
    sessionCount: num("session_count"),
    totalBytes: num("total_bytes"),
    capacityBytes: num("capacity_bytes"),
    availableBytes: num("available_bytes"),
    pressure: PRESSURE_VALUES.includes(v.pressure as never)
      ? (v.pressure as StorageStatus["pressure"])
      : "unknown",
    sizeTruncated: v.size_truncated === true,
  };
}

/**
 * Read one text artifact of a session ("transcript.txt" | "summary.txt" |
 * "summary.json" | "diarization.txt"). Returns the content, or null when the
 * artifact is unavailable, unsafe, corrupt, above the native bound, or the
 * backend cannot provide it.
 */
export async function readSessionFile(
  name: string,
  file: "transcript.txt" | "summary.txt" | "summary.json" | "diarization.txt" | "utterances.jsonl" | "corrections.jsonl" | "asr_drops.jsonl" | "recovery_ranges.jsonl"
): Promise<string | null> {
  const res = await tryInvoke<string>("read_session_file", { name, file });
  if (!res || typeof res.value !== "string") return null;
  return res.value;
}

export interface SessionCorrectionInput {
  utt_id: string;
  /** E-10 (2026-08-06): "none" means a human confirmed the line was already
   * correct — a verified reference pair, not the absence of a verdict. */
  error_side: "asr" | "mt" | "both" | "none";
  corrected_asr?: string;
  corrected_mt?: string;
  note?: string;
}

export async function appendSessionCorrection(
  name: string,
  correction: SessionCorrectionInput
): Promise<{ rowId: string | null } | null> {
  const response = await tryInvoke<{ row_id?: unknown }>("append_session_correction", { name, correction });
  if (!response) return null;
  const rowId = response.value?.row_id;
  return { rowId: typeof rowId === "string" ? rowId : null };
}

export interface RecoveryTranscription {
  rangeKey: string;
  audioSha256: string;
  text: string;
  review?: "no_speech" | "unintelligible";
}

export function isRecoveryTranscription(value: unknown): value is RecoveryTranscription {
  if (typeof value !== "object" || value === null) return false;
  const draft = value as Record<string, unknown>;
  if (typeof draft.rangeKey !== "string" || typeof draft.audioSha256 !== "string"
      || typeof draft.text !== "string") return false;
  return "review" in draft
    ? (draft.review === "no_speech" || draft.review === "unintelligible") && draft.text === ""
    : draft.text.trim().length > 0;
}

/** Save an annotation tied to the verified audio. The ordinary correction log is separate. */
export async function saveRecoveryTranscription(
  name: string,
  recoveryTranscript: RecoveryTranscription,
): Promise<RecoveryTranscription | null> {
  if (!isRecoveryTranscription(recoveryTranscript)) return null;
  const saved = (await tryInvoke<Partial<RecoveryTranscription>>(
    "append_session_correction", { name, recoveryTranscript },
  ))?.value;
  return isRecoveryTranscription(saved) && saved.rangeKey === recoveryTranscript.rangeKey
    && saved.audioSha256 === recoveryTranscript.audioSha256
    && saved.text === recoveryTranscript.text && saved.review === recoveryTranscript.review
    ? { rangeKey: saved.rangeKey, audioSha256: saved.audioSha256, text: saved.text,
        ...(saved.review === undefined ? {} : { review: saved.review }) }
    : null;
}

/** One resolved row out of `corrections.jsonl` — what the human currently
 *  claims about that utterance. Every field optional: this crosses a process
 *  boundary and an older file has no revision bookkeeping at all. */
export interface SavedCorrection {
  utt_id: string;
  rowId?: string;
  error_side: "asr" | "mt" | "both" | "none";
  corrected_asr?: string;
  corrected_mt?: string;
  note?: string;
  /** >1 means this line has been revised before. */
  revisions: number;
}

const ERROR_SIDES = ["asr", "mt", "both", "none"] as const;

/**
 * F-17 (2026-08-08 audit): read a session's corrections back.
 *
 * The review UI kept its verdicts in component-local state and nothing ever
 * read the file, so reviewed state vanished on reload and re-reviewing the
 * same session appended contradictory rows. The Rust side resolves the
 * append-only log (revision chain, sidecar rows included); this parses the
 * result defensively and hands back a plain map. `{}` means "nothing saved
 * yet"; `null` means the backend could not answer, which the UI must not
 * present as "nothing saved".
 */
export async function readSessionCorrections(
  name: string
): Promise<Record<string, SavedCorrection> | null> {
  const res = await tryInvoke<unknown>("read_session_corrections", { name });
  if (!res || typeof res.value !== "object" || res.value === null) return null;
  const payload = res.value as Record<string, unknown>;
  const latest = payload.latest;
  if (typeof latest !== "object" || latest === null) return {};
  const revisions = (typeof payload.revisions === "object" && payload.revisions !== null
    ? payload.revisions
    : {}) as Record<string, unknown>;

  const out: Record<string, SavedCorrection> = {};
  for (const [uttId, raw] of Object.entries(latest as Record<string, unknown>)) {
    if (typeof raw !== "object" || raw === null) continue;
    const row = raw as Record<string, unknown>;
    const side = ERROR_SIDES.includes(row.error_side as never)
      ? (row.error_side as SavedCorrection["error_side"])
      : null;
    if (!side) continue;
    const count = revisions[uttId];
    out[uttId] = {
      utt_id: uttId,
      ...(typeof row.row_id === "string" ? { rowId: row.row_id } : {}),
      error_side: side,
      corrected_asr: typeof row.corrected_asr === "string" ? row.corrected_asr : undefined,
      corrected_mt: typeof row.corrected_mt === "string" ? row.corrected_mt : undefined,
      note: typeof row.note === "string" ? row.note : undefined,
      revisions: typeof count === "number" && count > 0 ? count : 1,
    };
  }
  return out;
}

/** Read a local per-utterance WAV. Audio never leaves the computer. */
export type CitationAudioRange = {
  channel: "mic" | "system";
  startSeconds: number;
  endSeconds: number;
};

export async function readSessionAudio(
  name: string,
  relativePath: string,
  citation?: CitationAudioRange,
): Promise<Blob | null> {
  const res = await tryInvoke<string>("read_session_audio", {
    name,
    relativePath,
    relative_path: relativePath,
    ...(citation && { citation }),
  });
  if (!res || typeof res.value !== "string") return null;
  try {
    const raw = atob(res.value);
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i += 1) bytes[i] = raw.charCodeAt(i);
    return new Blob([bytes], { type: "audio/wav" });
  } catch {
    return null;
  }
}

/** Reveal a single session folder in Finder or Windows Explorer. */
export async function openSessionDir(name: string): Promise<boolean> {
  return (await tryInvoke<unknown>("open_session_dir", { name })) !== null;
}

/**
 * Open one derived meeting artifact with the OS default application
 * (END_OF_MEETING_UX §5.1). `file` mirrors the Rust command's fixed
 * allowlist exactly -- widening it on either side without the other is the
 * contract-drift class of bug documented throughout CONTRACTS.md.
 */
export async function openSessionArtifact(
  name: string,
  file: "minutes.docx" | "open_items.xlsx" | "summary.txt" | "transcript.txt"
): Promise<boolean>;
export async function openSessionArtifact(
  name: string,
  file: "minutes.docx" | "open_items.xlsx" | "summary.txt" | "transcript.txt",
  options: { semanticResult: true },
): Promise<boolean | "refused">;
export async function openSessionArtifact(
  name: string,
  file: "minutes.docx" | "open_items.xlsx" | "summary.txt" | "transcript.txt",
  options?: { semanticResult: true },
): Promise<boolean | "refused"> {
  if (!isTauri()) return false;
  try {
    await invokeMalbit<unknown>("open_session_artifact", { name, file });
    return true;
  } catch (error) {
    if (isArtifactSemanticRefusal(error)) return options?.semanticResult ? "refused" : false;
    console.warn("[services] open_session_artifact unavailable or failed:", error);
    return false;
  }
}
