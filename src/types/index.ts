import type { SidecarErrorCode } from "../lib/sidecarErrors";
import type { SidecarMessageType } from "./generatedProtocol";

export interface TranscriptChunk {
  id: string;
  uid?: number;
  /** Capture source used with session + uid for late identity-safe patches. */
  channel?: "mic" | "system";
  /** The line's recorded-audio span in seconds on the session audio clock.
   *  Set only when the sidecar reported a real span (end after start). */
  audio_start?: number;
  audio_end?: number;
  /**
   * 2026-08-08 audit (F-10): the session this row belongs to.
   *
   * `chunks` is one flat in-memory array that survives Stop (scrollback is
   * worth keeping) and is only ever emptied by the Settings panel's Clear
   * button, so without this field every derived number — the wrap-up's
   * utterance count, a TXT/SRT export, the search counter — silently spanned
   * whatever meetings happened to still be in memory. Stamped once at
   * creation from the message's own `session_id`, falling back to
   * `activeSessionId`; undefined only for a legacy sidecar that sends
   * neither, which the consumers below treat as "untagged", never as
   * "belongs to the session being asked about".
   */
  sessionId?: string;
  timestamp: number;
  speaker?: string;
  speakerColor?: string;
  /** V18 (Meeting Plan V2): true unless the label came from a confident direct
   * match. The live tracker's job is now a stable PROVISIONAL label; the
   * offline diarization pass corrects it via a `speaker_update` message
   * (which also clears this flag). Undefined on an older sidecar — renders
   * as confirmed (not provisional) so nothing dims unexpectedly. */
  speakerProvisional?: boolean;
  original: string;
  translation: string;
  isHypothesis: boolean;
  /**
   * WP-H2 (2026-08-19): optional -- absent means the pipeline did not decide
   * (an unrecognized/malformed wire value, a future third language, or a
   * genuine "not yet known"). Never coerce absence to "en": TranscriptRow's
   * badge renders it honestly as "—" instead. See docs/CONTRACTS.md's
   * "Frontend `language` parsing" entry.
   */
  language?: "ko" | "en" | "zh";
  /** WP-H2: per-utterance LID confidence. Reserved for plan 02's wire
   *  signal -- no sidecar sends this yet, and nothing reads it yet. */
  languageConfidence?: number;
  /** Optional upstream signal that the source row contains mixed speech. */
  mixed?: boolean;
  direction?: TranslationDirection;
  /** Exact replay identity after the recovered row enters the frontend store.
   * This proves application receipt, not a browser paint or human sighting. */
  terminalDelivery?: {
    uid: string;
    jobId: string;
    resultBundleSha256: string;
    manifestSha256: string;
    payloadSha256: string;
  };
  confidence?: number;
  error?: string;
  /** The model completed this translation, but its durable result record did
   * not commit. Keep the exact text visible and label it as retrying rather
   * than treating it as a translation failure. */
  translationUnsaved?: boolean;
  pending?: boolean;
  /** V23 (Meeting Plan V2): revision counter — bumped when the second-thought
   * pass replaces this line's translation. Keyed for the crossfade. */
  rev?: number;
  /** V23: timestamp (ms) of the last revision, for a transient "updated" glyph. */
  revisedAt?: number;
  /**
   * Monotonic source-revision sequence for M-53's low-confidence ASR retry.
   * This is reducer bookkeeping only: it is never rendered or exported.  It
   * stays separate from `rev`, whose sequence belongs to translation-only
   * second-thought updates.
   */
  asrRevision?: number;
  /** V22 (Meeting Plan V2): true for the single ephemeral live-draft line (the
   * Apple SpeechAnalyzer rough caption shown while an utterance is still in
   * progress). Rendered dimmed/italic; removed the moment the real committed/
   * confirmed line for that utterance arrives. */
  draft?: boolean;
  /** Low-confidence recognition: internal metadata only, never rendered. */
  unclear?: boolean;
  /** The Korean clause stopped before its verb; the same row is re-sent with
   * the joined text, and the dimmed provisional style clears then. */
  incompleteClause?: boolean;
  /** 2026-08-03: true (once, at creation) when this chunk's uid replaced the
   * ephemeral draft line in the SAME store update. The draft and final are
   * different React keys (the sidecar can't allocate a real uid until the
   * utterance finalizes), so they're always a mount, not an update -- but a
   * mount that immediately follows removing a draft should read as "this
   * line got polished," not "a brand new line arrived." TranscriptPanel
   * uses this to skip the normal slide-up entrance in favor of a plain
   * fade, matching the `rev`-keyed crossfade technique used for revisions. */
  justReplacedDraft?: boolean;
  /** 2026-07-25 (MALBIT_OVERLAP_LIVE, default off): true when a background
   * per-utterance check found 2+ speakers overlapping for a significant
   * fraction of this line's audio. Arrives AFTER the line is already shown
   * (an `overlap_update` follow-up, same pattern as `revision`) — tag-only,
   * never suppresses or delays the live translation. Render dimmed/flagged,
   * never hidden: a crosstalk line is still real signal, just lower-confidence. */
  crosstalk?: boolean;
  /** 2026-07-25: the measured overlap fraction (0..1) behind `crosstalk`. */
  overlapRatio?: number;
}

export interface Session {
  id: string;
  createdAt: string;
  duration: number;
  chunks: TranscriptChunk[];
}

export type TranslationDirection = "en-ko" | "ko-en" | "zh-en" | "zh-ko";
// Internal protocol names are retained for persisted-settings compatibility:
// presentation = Conference room (microphone); meeting = Online meeting
// (microphone + native system audio); online = advanced Computer-only capture.
export type HudMode = "presentation" | "meeting" | "online";
export type TranslationEngine = "quality" | "fast";
export type ConnectionStatus = "connecting" | "connected" | "disconnected" | "error";
export type PrimaryLang = "auto" | "ko" | "en";
/** Language used by Malbit-authored interface copy. Meeting/source content is
 * never translated by this setting. */
export type UiLanguage = "en" | "ko";

/** The language of every AUTHORED document — minutes, open items, summary.
 *  Not notes: those are text the user typed, and translating someone's own
 *  words is a different act from choosing what language this app writes in.
 *  Not the transcript: that records what was actually said. */
export type DocLangs = "en" | "ko" | "en+ko";

/** Which documents a meeting produces on THIS machine. Independent, because
 *  five attendees each generating minutes gives the team five minutes
 *  documents to reconcile — minutes are the meeting owner's artifact. */
export interface MeetingArtifacts {
  summary: boolean;
  minutes: boolean;
  open_items: boolean;
  notes: boolean;
  documents: boolean;
}

/** Starting points over those five switches, not a separate concept. */
export type MeetingRole = "participant" | "notetaker" | "owner" | "custom";
export type SessionLifecycleState =
  | "idle"
  | "starting"
  | "recording"
  | "quiescing"
  | "sealed"
  | "finalizing"
  | "complete"
  | "complete_degraded"
  | "failed";

export interface SessionLifecycle {
  sessionId: string | null;
  state: SessionLifecycleState;
  phase?: string;
  completed: number;
  total: number;
  detail: string | null;
  recoverable: boolean;
  /** False means canonical audio is sealed but ASR/MT journals are still
   * converging; the session must not be presented as a complete record. */
  recordComplete?: boolean;
  /** False only for Windows development captures, which carry no power-loss
   * guarantee. Absent for every power-loss-safe recording. */
  powerLossContract?: boolean;
  /** True means authoritative ASR dropped captured speech before decoding.
   * Canonical audio is intact, but the transcript is known to omit speech. */
  transcriptIncomplete?: boolean;
  pendingFinalJobs?: number;
  pendingMtJobs?: number;
}

export type ModelInstallPhase =
  | "idle"
  | "preflight"
  | "downloading"
  | "verifying"
  | "smoke_test"
  | "installed"
  | "paused"
  | "cancelled"
  | "failed";

export interface ModelInstallProgress {
  phase: ModelInstallPhase;
  artifact?: string;
  downloadedBytes: number;
  totalBytes: number;
  detail?: string;
}

export type UpdaterPhase = "idle" | "checking" | "available" | "downloading" | "ready" | "installing" | "failed";

export interface UpdaterProgress {
  phase: UpdaterPhase;
  version?: string;
  downloadedBytes: number;
  totalBytes?: number;
  detail?: string;
}

export interface LatencyMetrics {
  stt_p50: number;
  stt_p95: number;
  mt_first_p50: number;
  mt_total_p50: number;
  e2e_p50: number;
  e2e_p95: number;
  count: number;
  /** U14 (meeting-upgrade-plan): cumulative ms of audio dropped this session
   * due to queue overrun (both channels combined in dual meeting mode).
   * Optional — an older sidecar never sends it. */
  audio_dropped_ms?: number;
  /** Structured verdict: captured speech was shed before authoritative ASR. */
  transcript_incomplete?: boolean;
  /** V6 (Meeting Plan V2): count of detected sleep/suspend gaps this session.
   * >0 means the computer slept while recording.
   * Optional — an older sidecar never sends it. */
  sleep_events?: number;
  /** V7 (Meeting Plan V2): cumulative fraction (0..1) of captured samples that
   * clipped this session. High = the mic is too hot (the 2026-07-13 evening
   * capture clipped 5.2%). Optional — an older sidecar never sends it. */
  clip_ratio?: number;
  draft_dropped_ms?: number;
  /** P2-4: discrete counterpart of audio_dropped_ms -- a running ms total
   * can't tell one stray drop from a sustained overrun. Optional — an older
   * sidecar never sends it. */
  audio_shed_count?: number;
  /** P2-4: increments once per detected shed BURST (several drops in quick
   * succession), not once per drop -- a one-shot signal to pulse on, not a
   * number that only ever climbs. Optional — an older sidecar never sends it. */
  shed_burst_seq?: number;
  /** P2-4: count of swallowed draft-ASR-caption-tier failures this session
   * (spawn, broadcast, correction, retraction). The swallowing is unchanged;
   * this just makes a half-dead draft tier visible. Optional. */
  draft_asr_failures?: number;
  /** P2-4: count of swallowed draft-tier MT failures (the fast preview loop
   * + translate_draft()). Separate from draft_asr_failures -- a broken
   * caption and a broken fast-preview translation are different failures.
   * Optional. */
  draft_mt_failures?: number;
  /** P2-4: how far THIS utterance's on-screen draft caption diverged from
   * what the authoritative final actually said (0 = identical, 1 = totally
   * different) -- per-utterance, not cumulative. null when no draft preceded
   * it (draft tier off, or the first utterance of the session). Absent
   * entirely on an older sidecar or the periodic (non-per-commit) broadcast. */
  draft_final_divergence?: number | null;
  /** R0.001: CPU%/RSS(KB) of the live speech-draft (Apple draft ASR) child
   * process, sampled every ~5s while recording -- the resource arbiter has
   * no visibility into this default-on subprocess otherwise. null when
   * draft ASR isn't running (unavailable, off, or between samples' first
   * tick). Absent entirely on an older sidecar. */
  draft_asr_resource_sample?: { cpu_percent: number; rss_kb: number } | null;
  thermal_state?: "nominal" | "fair" | "serious" | "critical" | "unknown";
  pressure_state?: "nominal" | "fair" | "serious" | "critical" | "unknown";
  audio_queue_age_p99?: number;
  scheduler_queue_ms_p95?: number;
  event_loop_lag_p99?: number;
  active_resource_job?: string | null;
  deferred_job_count?: number;
  deferred_job_lifetime_total?: number;
  runtime_version?: string;
  model_digest?: string;
  channels?: ChannelLatencyMetrics;
}

export interface ChannelLatencySummary {
  active: boolean;
  stt_p50: number;
  stt_p95: number;
  mt_first_p50: number;
  mt_total_p50: number;
  e2e_p50: number;
  e2e_p95: number;
  /** Null means no VAD-dated listener-latency sample exists; zero is a real
   * measured value and must never be used as the missing-data sentinel. */
  speech_end_p50?: number | null;
  speech_end_p95?: number | null;
  speech_end_count?: number;
  count: number;
  commit_lag_p50: number;
  commit_lag_p95: number;
  mt_commit_first_p50: number;
  mt_commit_first_p95: number;
  audio_queue_age_p99: number;
  event_loop_lag_p99: number;
  asr_final_count?: number;
  asr_dropped_final_count?: number;
  asr_cut_reason_counts?: Record<string, number>;
  asr_drop_reason_counts?: Record<string, number>;
}

export interface ChannelLatencyMetrics {
  mic: ChannelLatencySummary;
  system: ChannelLatencySummary;
  combined: ChannelLatencySummary;
}

// Component-level health broadcast by the sidecar on connect + on change.
// Values are open strings so an older/newer sidecar can never crash the UI.
export interface SidecarHealthComponents {
  stt?: string; // "loading" | "ready" | "error"
  mt?: string; // "warming" | "ready" | "degraded" | "down"
  ollama?: string; // "up" | "down"
}

export interface SidecarHealth {
  components: SidecarHealthComponents;
  detail: string;
}

// F4 (2026-08-03) §5.2/§7.1: the structured summary.json shape. Always null
// on the wire until PR-3 (summarize.py v2) lands -- reserved now so
// WrapUpOverlay's structured rendering path activates with no further
// frontend change once it does.
export interface MeetingSummaryItem {
  text: string;
  source_line_ids: number[];
  owner?: string | null;
  due?: string | null;
}
export interface MeetingSummarySourceLine {
  line_id: number;
  original: string;
  translation: string;
  session_id?: string;
  utterance_id?: string;
  channel?: "mic" | "system";
  audio_start?: number;
  audio_end?: number;
  speaker?: string;
}
export interface MeetingSummaryJson {
  rolling?: { complete: boolean; last_line_id: number };
  meeting_type?: string;
  schema: number;
  mode: "v2" | "v1_fallback";
  model: string;
  generated_at: string;
  decisions: MeetingSummaryItem[];
  action_items: MeetingSummaryItem[];
  open_questions: MeetingSummaryItem[];
  key_points: MeetingSummaryItem[];
  dropped_uncited: number;
  source_lines?: MeetingSummarySourceLine[];
}

/**
 * M-53 source-changing revision emitted only after the corrected ASR text and
 * its fresh translation have been durably paired by the sidecar.
 *
 * Deliberately excludes `previous_text`, reason strings, and persistence IDs:
 * those are sidecar diagnostics, not UI state.  The reducer validates this
 * exact public subset again at runtime before changing a visible row.
 */
export interface AsrRevisionSidecarMessage {
  type: "asr_revision";
  session_id: string;
  id: number;
  rev: number;
  text: string;
  translation: string;
  language: "ko" | "en";
  direction: TranslationDirection;
  channel: "mic" | "system";
}

/**
 * Privacy-safe storage measurement projected onto the WebSocket boundary.
 * Local roots, unreadable paths, meeting identities, and timestamps are
 * intentionally absent from this fixed public shape.
 */
export interface StorageUsageSummary {
  total_bytes: number;
  total_gb: number;
  session_count: number;
  largest_bytes: number;
  unreadable_count: number;
  expired_session_count: number;
}

export interface SidecarMessage {
  type: SidecarMessageType;
  id?: number;
  /** Finalized-line audio span (seconds); null/0.0 mean "unknown". */
  audio_start?: number | null;
  audio_end?: number | null;
  cmd?: string;
  /** Cited-chat response correlation; stale/other-client replies are ignored. */
  request_id?: string;
  /** One mounted chat workspace incarnation; prevents a late document-open
   * reply from crossing panel close/reopen or capture-start boundaries. */
  client_session_id?: string;
  stage?: "searching" | "reading" | "checking" | "preparing";
  /** Manual archived-session speaker-label acknowledgement fields. */
  old?: string;
  new?: string;
  changed?: number;
  /** E-10: `verify_batch` payload. eomSlice parses the shape, like every
   * other feature payload above. */
  segments?: unknown[];
  eligible?: number;
  verified?: number;
  corpus_total?: number;
  /** E-10: carried on a `correction` ack AND on a `correction_rejected`
   * error, so an optimistic save can be confirmed or rolled back against the
   * exact line it belonged to rather than the most recent one. */
  utt_id?: string;
  /** P1: reduced note state broadcast by the sidecar's append-only log. */
  notes?: unknown[];
  rules?: unknown[];
  retention?: unknown;
  /** Saved-retention terminals use an exact discriminated pair:
   * complete=true carries this aggregate; complete=false carries null. */
  usage?: StorageUsageSummary | null;
  usage_complete?: boolean;
  storage_level?: "warning" | "critical";
  free_bytes?: number | null;
  projects?: unknown[];
  sources?: unknown[];
  source?: unknown;
  project?: unknown;
  removed?: boolean;
  source_id?: string;
  project_id?: string;
  segment_id?: string;
  preview_id?: string | null;
  /** Correlated storage replies are ordered only within the current socket. */
  storage_revision?: number;
  /** Constant-size, content-free deletion outcome; paths never cross the wire. */
  report_summary?: unknown;
  /** M-36 lossless helper-PCM compaction preview/result totals. */
  session_count?: number;
  reclaimable_bytes?: number;
  reclaimed_bytes?: number;
  scanned_session_count?: number;
  ineligible_session_count?: number;
  removed_file_count?: number;
  /** P2-P6 payloads; each feature slice parses its own shape. */
  deferred?: boolean;
  hits?: unknown[];
  scope?: unknown;
  answer?: unknown;
  markdown?: string;
  candidates?: unknown[];
  comparisons?: unknown;
  projection?: unknown;
  candidate?: unknown;
  /**
   * WP-G2/G3/G5 (`term_candidate` broadcast + its `confirm_candidate_term`
   * ack/error): `candidate_id` identifies the one candidate a `term_candidate`
   * push, a `confirm_candidate_term` ack, or a `confirm_candidate_term_rejected`
   * error is about. `kind`/`count`/`translation`/`reason` above are already
   * generic wire fields this interface reuses; the rest below have no other
   * meaning on the wire today.
   */
  candidate_id?: string;
  variants?: string[];
  sessions?: number;
  samples?: string[];
  suggested_action?: string;
  suggested_translation?: string | null;
  /** Echoed back on the `confirm_candidate_term` ack/error — which of
   * protected_terms/user_dictionary/domain_glossary/reject the human chose. */
  action?: string;
  /** `confirm_candidate_term` ack outcome — mirrors `add_local_*`'s own
   * {"added","reason"} shape (term_variants.confirm_candidate). */
  added?: boolean;
  text?: string;
  text_delta?: string;
  full_text?: string;
  translation?: string;
  thought_id?: number;
  utterance_ids?: number[];
  thought_complete?: boolean;
  speaker?: string;
  speakerColor?: string;
  language?: string;
  direction?: string;
  timestamp?: number;
  confidence?: number;
  level?: number;
  status?: string;
  /** Observational capture-storage phase; never meeting lifecycle authority. */
  operation?: string;
  episode_id?: string;
  // P0-8 (Jul 21 follow-up audit): server-owned session identity + authoritative
  // recording flag, carried on status messages so a reconnecting client can
  // observe/resume an in-progress session instead of re-issuing "start".
  recording?: boolean;
  /** Startup recovery and model loading are separate gates. A connected
   * socket may report capture_ready=false while it cooperatively reconciles
   * interrupted sessions; loading+true means recording is safe even though
   * live transcription is still warming. */
  capture_ready?: boolean;
  recovery_ms?: number;
  session_id?: string | null;
  /** Stable reason from error-reason-registry-v1.json (type="error"). */
  code?: SidecarErrorCode;
  /** Exact helper generation for capture recovery incidents. */
  stream_epoch?: number;
  error?: string;
  /** Wire form of TranscriptChunk.translationUnsaved. */
  translation_unsaved?: boolean;
  done?: boolean;
  /** Durable terminal-translation replay/ack identity. */
  delivery_uid?: string;
  job_id?: string;
  result_bundle_sha256?: string;
  manifest_sha256?: string;
  payload_sha256?: string;
  // metrics fields
  stt_p50?: number;
  stt_p95?: number;
  mt_first_p50?: number;
  mt_total_p50?: number;
  e2e_p50?: number;
  e2e_p95?: number;
  count?: number;
  audio_dropped_ms?: number;
  sleep_events?: number;
  clip_ratio?: number;
  // speaker_count_update / confirmed speaker count fields
  speaker_count?: number;
  // V18 (Meeting Plan V2): confirmed.speaker_provisional + speaker_update fields
  speaker_provisional?: boolean;
  updates?: {
    thought_id: number;
    channel?: "mic" | "system";
    speaker: string;
    speakerColor?: string;
  }[];
  final?: boolean;
  // V23 (Meeting Plan V2): revision message fields
  rev?: number;
  reason?: string;
  // Optional `confirmed` flags; ignored when absent.
  unclear?: boolean;
  incomplete_clause?: boolean;
  // 2026-07-25: overlap_update message fields (MALBIT_OVERLAP_LIVE)
  overlap_ratio?: number;
  crosstalk?: boolean;
  // V22 (Meeting Plan V2): draft-tier message fields (draft_asr/draft_mt).
  volatile?: boolean;
  engine?: string;
  channel?: "mic" | "system";
  temporary?: boolean;
  state?: SessionLifecycleState;
  phase?: string;
  completed?: number;
  total?: number;
  recoverable?: boolean;
  record_complete?: boolean;
  power_loss_contract?: boolean;
  transcript_incomplete?: boolean;
  pending_final_jobs?: number;
  pending_mt_jobs?: number;
  // END_OF_MEETING_UX §2.2: post_job_update fields. `kind`/`status` share the
  // wire name with existing loosely-typed fields on this interface (`status`
  // above is already `string`); eomSlice narrows both when it builds an
  // EomJobCard. Exact field names are the contract -- see CONTRACTS.md's
  // "Post-job lifecycle" section for the `lang`-vs-`language` drift trap
  // this guards against.
  kind?: string;
  blocked_reason?: "recording" | "admission_timeout" | null;
  artifact?: string | null;
  // F4 (2026-08-03): post_job_complete fields, additive to the same
  // `kind`/`status`/`detail` this interface already carries for
  // post_job_update. `artifact_path` is a SEPARATE field from `artifact`
  // above (post_job_update's session-relative filename) -- this one is an
  // absolute path, only present on this message type. See CONTRACTS.md's
  // "Meeting-end summary" section.
  artifact_path?: string | null;
  summary_text?: string;
  summary_json?: MeetingSummaryJson | null;
  draft_dropped_ms?: number;
  // P2-4: see the matching doc comments on LatencyMetrics above.
  audio_shed_count?: number;
  shed_burst_seq?: number;
  draft_asr_failures?: number;
  draft_mt_failures?: number;
  draft_final_divergence?: number | null;
  draft_asr_resource_sample?: { cpu_percent: number; rss_kb: number } | null;
  thermal_state?: "nominal" | "fair" | "serious" | "critical" | "unknown";
  pressure_state?: "nominal" | "fair" | "serious" | "critical" | "unknown";
  audio_queue_age_p99?: number;
  scheduler_queue_ms_p95?: number;
  event_loop_lag_p99?: number;
  active_resource_job?: string | null;
  deferred_job_count?: number;
  deferred_job_lifetime_total?: number;
  runtime_version?: string;
  model_digest?: string;
  channels?: ChannelLatencyMetrics;
  // health message fields
  components?: SidecarHealthComponents;
  // Widened to include null (was string-only): post_job_update's `detail` is
  // explicitly null on the wire for queued/running/complete, not omitted.
  detail?: string | null;
  /**
   * CM.005 / M0.011: capture->committed-render span correlation. Each entry
   * is the trace ID of one protocol-v3 audio frame whose audio is inside this
   * message's utterance, derived by the capture helper from the frame's own
   * identity. Present only during explicit evaluation tracing;
   * absent (and unused) in every normal run.
   */
  trace_ids?: string[];
  // F3 (2026-08-04): open_items_update/open_items_export/open_items_exported
  // fields. `candidates` reuses the existing loosely-typed field above
  // (shape: {decision_id, kind, text, uids, utt_ids}[] on open_items_update).
  // Deliberately NO `lang`/`language` field anywhere here -- see
  // CONTRACTS.md's "Open items" section on the draft-tier drift trap this
  // guards against. `session_dir`/`title` are sent on the FE->sidecar
  // `open_items_export` request; `path`/`rows` come back on
  // `open_items_exported`.
  counts?: { candidates: number; confirmed: number; rejected: number };
  session_dir?: string;
  title?: string;
  path?: string;
  rows?: number;
  /** MX.003b: the report's own ok flag, hoisted onto the envelope. */
  ok?: boolean;
}

/**
 * Content-free deletion summary accepted from the WebSocket boundary. The
 * sidecar deliberately never sends paths, refusal text, or session ids inside
 * this object; only bounded counts are eligible for consent UI.
 */
export interface PurgeReport {
  sessionCount: number;
  successfulSessionCount: number;
  failedSessionCount: number;
  totalBytes: number;
  artifactPathCount: number;
  artifactClassCounts: Array<{ artifactClass: string; count: number }>;
  ok: boolean;
}

export type MeetingType = "quality_review" | "change_control" | "daily_production" | "supplier" | "maintenance" | "other";

/** Notch: compact top-edge captions while recording. Window: the normal
 * movable, resizable HUD. Fullscreen: the HUD fills the current display. */
export type ViewMode = "notch" | "window" | "fullscreen";

export interface HudSettings {
  opacity: number;
  viewMode: ViewMode;
  fontSize: "small" | "medium" | "large" | "room";
  autoPlayTts: boolean;
  mode: HudMode;
  /** Preserve the user's Online meeting mic choice while Conference room is
   * selected. `mode` still describes the exact current capture graph. */
  onlineIncludeMyVoice: boolean;
  contentProtected: boolean;
  clickThrough: boolean;
  primaryLang: PrimaryLang;
  docLangs: DocLangs;
  artifacts: MeetingArtifacts;
  audioDeviceId: string;
  /** Note template for the next meeting; "other" is General notes. */
  meetingType: MeetingType;
  /** 2026-08-03 (END_OF_MEETING_UX §9.1): show the post-Stop wrap-up takeover
   * (transcript/notes/summary confirmation). Default true — it is the
   * feature; this is the explicit off-switch. */
  showWrapUp: boolean;
  /** English/Korean interface switch. Safe to change during capture because
   * it affects renderer copy only, never the capture graph or sidecar. */
  uiLanguage: UiLanguage;
}
