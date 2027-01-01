import { useEffect, useMemo, useRef, useState } from "react";
import { useShallow } from "zustand/react/shallow";
import {
  appendSessionCorrection,
  readSessionCorrections,
  readSessionFile,
  type SavedCorrection,
  type SessionCorrectionInput,
} from "../lib/services";
import { useAppStore } from "../stores/appStore";
import { storageEpoch } from "../lib/storageEpoch";
import { singleTermReplacement } from "../lib/liveCorrection";
import { uiText } from "../lib/uiLanguage";
import { matchesCitationTranslation } from "../lib/transcript";
import type { MeetingSummarySourceLine, UiLanguage } from "../types";
import type { SendOutcome } from "../lib/commandOutbox";
import {
  CorrectionEditor,
  defaultDraft,
  draftFromSaved,
  isDuplicateVerdict,
  playSessionClip,
  toConfirmationInput,
  translationReviewAdvisory,
  verdictForDraft,
  type DraftCorrection,
  type UtteranceRow,
} from "./SessionCorrection";
export {
  CorrectionEditor,
  defaultDraft,
  draftFromSaved,
  isDuplicateVerdict,
  playSessionClip,
  toConfirmationInput,
  toCorrectionInput,
  verdictForDraft,
  type DraftCorrection,
  type UtteranceRow,
} from "./SessionCorrection";

let speakerRenameSequence = 0;

function parseReviewRows(raw: string): UtteranceRow[] {
  const rows = raw.split("\n").flatMap((line) => {
    if (!line.trim()) return [];
    try {
      const row = JSON.parse(line) as UtteranceRow;
      return row.id ? [row] : [];
    } catch {
      return [];
    }
  });
  const position = ({ audio_start }: UtteranceRow) =>
    typeof audio_start === "number" && Number.isFinite(audio_start) && audio_start >= 0
      ? audio_start : Number.POSITIVE_INFINITY;
  return rows.sort((a, b) => {
    const left = position(a);
    const right = position(b);
    return left === right ? 0 : left - right;
  });
}

function nextSpeakerRenameRequestId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  speakerRenameSequence += 1;
  return `speaker-${Date.now()}-${speakerRenameSequence}`;
}

export function SessionReview({
  sessionName,
  reviewRevision = null,
  allowSavedRangeAudio = false,
  focusUtteranceId = null,
  focusSource = null,
  sendCommand,
  language = "en",
}: {
  sessionName: string;
  reviewRevision?: string | null;
  allowSavedRangeAudio?: boolean;
  focusUtteranceId?: string | null;
  focusSource?: MeetingSummarySourceLine | null;
  sendCommand?: (data: Record<string, unknown>) => SendOutcome | void;
  language?: UiLanguage;
}) {
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const { speakerRenameReplies, isRecording, capturePending, connectionStatus } = useAppStore(
    useShallow((state) => ({
      speakerRenameReplies: state.speakerRenameReplies,
      isRecording: state.isRecording,
      capturePending: state.capturePending,
      connectionStatus: state.connectionStatus,
    })),
  );
  const reviewEpoch = useRef(storageEpoch());
  const suggested = useAppStore((state) => state.suggestedTerms);
  const [rows, setRows] = useState<UtteranceRow[]>([]);
  const [drafts, setDrafts] = useState<Record<string, DraftCorrection>>({});
  const [editingRows, setEditingRows] = useState<Set<string>>(new Set());
  // F-17: what is already on disk for this session, so reviewed state survives
  // a reload and a second identical save cannot be filed.
  const [saved, setSaved] = useState<Record<string, SavedCorrection>>({});
  const loadedReviewRevision = useRef(reviewRevision);
  const reviewSnapshot = useRef({ rows, saved });
  reviewSnapshot.current = { rows, saved };
  const pendingRetention = useRef(new Set<string>());
  const pendingRef = useRef<Set<string>>(new Set());
  const [pending, setPending] = useState<Set<string>>(new Set());
  const [playingRowId, setPlayingRowId] = useState<string | null>(null);
  const playbackAbortRef = useRef<AbortController | null>(null);
  const [loadState, setLoadState] = useState<"loading" | "ready" | "unavailable">("loading");
  const [loadAttempt, setLoadAttempt] = useState(0);
  const rowRefs = useRef<Record<string, HTMLDivElement | null>>({});
  const [speakerNames, setSpeakerNames] = useState<Record<string, string>>({});
  const speakerRenameInFlight = useRef<string | null>(null);
  const [pendingSpeakerRename, setPendingSpeakerRename] = useState<{
    requestId: string;
    old: string;
    name: string;
    utteranceIds: string[];
    delivery: "sent" | "held";
  } | null>(null);

  useEffect(() => {
    setPlayingRowId(null);
    return () => {
      playbackAbortRef.current?.abort();
      playbackAbortRef.current = null;
    };
  }, [sessionName]);

  useEffect(() => {
    if (!pendingSpeakerRename) return;
    const requestId = pendingSpeakerRename.requestId;
    const timer = window.setTimeout(() => {
      if (speakerRenameInFlight.current !== requestId) return;
      speakerRenameInFlight.current = null;
      setPendingSpeakerRename(null);
    }, 10_000);
    return () => window.clearTimeout(timer);
  }, [pendingSpeakerRename]);

  useEffect(() => {
    let cancelled = false;
    let settled = false;
    reviewEpoch.current = storageEpoch();
    loadedReviewRevision.current = reviewRevision;
    setLoadState("loading");
    setRows([]);
    setDrafts({});
    setSaved({});
    pendingRetention.current.clear();
    setSpeakerNames({});
    speakerRenameInFlight.current = null;
    setPendingSpeakerRename(null);
    pendingRef.current.clear();
    setPending(new Set());
    const timeout = window.setTimeout(() => {
      if (cancelled || settled) return;
      settled = true;
      setLoadState("unavailable");
    }, 8000);
    void Promise.all([
      readSessionFile(sessionName, "utterances.jsonl"),
      readSessionCorrections(sessionName),
    ]).then(([raw, corrections]) => {
      if (cancelled || settled) return;
      settled = true;
      window.clearTimeout(timeout);
      if (raw == null) {
        setLoadState("unavailable");
        return;
      }
      const parsed = parseReviewRows(raw);
      // A backend that cannot answer must not be rendered as "nothing saved":
      // that is what would let the user re-file a verdict they already gave.
      // Unknown correction history is not the same as a confirmed-empty
      // history. Keep the editor usable, but make no reviewed/fixed claim.
      const resolved = corrections ?? {};
      for (const correction of Object.values(resolved)) {
        if (correction.rowId && correction.error_side !== "asr") {
          pendingRetention.current.add(correction.rowId);
        }
      }
      setRows(parsed);
      setSaved(resolved);
      setDrafts(Object.fromEntries(
        parsed.map((row) => [row.id, draftFromSaved(row, resolved[row.id])])
      ));
      setLoadState("ready");
    }).catch(() => {
      if (cancelled || settled) return;
      settled = true;
      window.clearTimeout(timeout);
      setLoadState("unavailable");
    });
    return () => {
      cancelled = true;
      window.clearTimeout(timeout);
    };
  }, [sessionName, loadAttempt]);

  useEffect(() => {
    const pendingRename = pendingSpeakerRename;
    if (!pendingRename || speakerRenameInFlight.current !== pendingRename.requestId) return;
    const reply = speakerRenameReplies.find(
      (item) => item.requestId === pendingRename.requestId,
    );
    if (!reply) return;
    if (reply.sessionId !== sessionName) return;
    const finishRename = () => {
      speakerRenameInFlight.current = null;
      setPendingSpeakerRename(null);
    };
    if (!reply.ok) {
      finishRename();
      return;
    }
    if (reply.old !== pendingRename.old || reply.name !== pendingRename.name) return;
    if (!((reply.changed ?? 0) > 0)) {
      // A receipt can be lost after the native rewrite commits. The owner's
      // retry then honestly returns zero because the old label is gone. Read
      // the canonical archive before calling that a failure: if it contains
      // the requested name and no old label, reconcile the UI to disk.
      let cancelled = false;
      void readSessionFile(sessionName, "utterances.jsonl").then((raw) => {
        if (cancelled || speakerRenameInFlight.current !== pendingRename.requestId) return;
        const authoritative = parseReviewRows(raw ?? "");
        const byId = new Map(authoritative.map((row) => [row.id, row]));
        const alreadyApplied = pendingRename.utteranceIds.length > 0
          && pendingRename.utteranceIds.every(
            (id) => byId.get(id)?.speaker === pendingRename.name,
          );
        // Whether the prior retry applied or another writer won, disk is the
        // authority. Never preserve a stale local label after this check.
        if (authoritative.length > 0) setRows(authoritative);
        if (alreadyApplied) {
          setSpeakerNames((current) => {
            const next = { ...current };
            delete next[pendingRename.old];
            return next;
          });
        }
        finishRename();
      }).catch(() => {
        if (cancelled || speakerRenameInFlight.current !== pendingRename.requestId) return;
        finishRename();
      });
      return () => {
        cancelled = true;
      };
    }
    setRows((current) => current.map((row) => (
      row.speaker === pendingRename.old ? { ...row, speaker: pendingRename.name } : row
    )));
    setSpeakerNames((current) => {
      const next = { ...current };
      delete next[pendingRename.old];
      return next;
    });
    finishRename();
  }, [speakerRenameReplies, pendingSpeakerRename, sessionName, language]);

  // Manifest changes can append earlier speech while review is already open.
  // Read once per revision, retrying only refused or write-blocked reads.
  useEffect(() => {
    if (loadState !== "ready" || isRecording || capturePending
      || loadedReviewRevision.current === reviewRevision) return;
    let cancelled = false;
    let reading = false;
    const refresh = async () => {
      if (reading || pendingRef.current.size || speakerRenameInFlight.current) return;
      reading = true;
      const before = reviewSnapshot.current;
      const epoch = storageEpoch();
      let timeout: number | undefined;
      try {
        const result = await Promise.race([
          Promise.all([
            readSessionFile(sessionName, "utterances.jsonl"),
            readSessionCorrections(sessionName),
          ]),
          new Promise<null>((resolve) => {
            timeout = window.setTimeout(() => resolve(null), 8000);
          }),
        ]);
        if (!result) return;
        const [raw, corrections] = result;
        if (cancelled || epoch !== storageEpoch() || raw == null || corrections == null
          || pendingRef.current.size || speakerRenameInFlight.current
          || before.saved !== reviewSnapshot.current.saved
          || before.rows !== reviewSnapshot.current.rows) return;
        const parsed = parseReviewRows(raw);
        loadedReviewRevision.current = reviewRevision;
        window.clearInterval(timer);
        if (JSON.stringify(parsed) === JSON.stringify(before.rows)
          && JSON.stringify(corrections) === JSON.stringify(before.saved)) return;
        const previous = new Map(before.rows.map((row) => [row.id, row]));
        setDrafts((current) => Object.fromEntries(parsed.map((row) => {
          const old = previous.get(row.id);
          const draft = current[row.id];
          const original = old && draftFromSaved(old, before.saved[row.id]);
          const dirty = draft && original && (draft.side !== original.side
            || draft.asr !== original.asr || draft.mt !== original.mt || draft.note !== original.note);
          return [row.id, dirty ? draft : draftFromSaved(row, corrections[row.id])];
        })));
        setRows(parsed);
        setSaved(corrections);
      } catch {
        // Keep usable rows and edits; the next serialized poll retries.
      } finally {
        window.clearTimeout(timeout);
        reading = false;
      }
    };
    const timer = window.setInterval(() => void refresh(), 5000);
    void refresh();
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [sessionName, reviewRevision, loadState, isRecording, capturePending]);

  const focusedRowId = useMemo(() => {
    if (!focusSource) return focusUtteranceId;
    const matches = rows.filter((row) =>
      typeof row.asr_text === "string" && row.asr_text.trim() === focusSource.original.trim()
      && matchesCitationTranslation(typeof row.mt_text === "string" ? row.mt_text : "", focusSource.translation)
    );
    return matches.length === 1 ? matches[0].id : null;
  }, [focusSource, focusUtteranceId, rows]);

  const focusedRowPresent = rows.some((row) => row.id === focusedRowId);
  useEffect(() => {
    if (loadState !== "ready" || !focusedRowId || !focusedRowPresent) return;
    const row = rowRefs.current[focusedRowId];
    row?.scrollIntoView?.({ block: "center" });
    row?.focus?.({ preventScroll: true });
  }, [focusedRowId, loadState, focusedRowPresent]);

  const speakers = useMemo(() => Array.from(new Set(
    rows.map((row) => row.speaker?.trim()).filter((speaker): speaker is string => Boolean(speaker)),
  )), [rows]);

  useEffect(() => {
    if (loadState !== "ready" || connectionStatus !== "connected" || !sendCommand) return;
    for (const rowId of pendingRetention.current) {
      const delivery = sendCommand({
        type: "correction",
        request_id: `archive-${rowId}`,
        session_id: sessionName,
        saved_row_id: rowId,
      });
      if (delivery === "sent" || delivery === "held") pendingRetention.current.delete(rowId);
    }
  }, [connectionStatus, loadState, sendCommand, sessionName]);

  const renameSpeaker = (old: string) => {
    if (!sendCommand || isRecording || capturePending || speakerRenameInFlight.current !== null) return;
    const name = (speakerNames[old] ?? old).normalize("NFC").trim();
    if (!name || name === old || name.length > 80) return;
    const requestId = nextSpeakerRenameRequestId();
    speakerRenameInFlight.current = requestId;
    const outcome = sendCommand({
      type: "rename_speaker",
      request_id: requestId,
      session_id: sessionName,
      old,
      new: name,
    });
    if (outcome !== "sent") {
      speakerRenameInFlight.current = null;
      return;
    }
    setPendingSpeakerRename({
      requestId,
      old,
      name,
      utteranceIds: rows
        .filter((row) => row.speaker === old)
        .map((row) => row.id),
      delivery: "sent",
    });
  };

  const update = (id: string, patch: Partial<DraftCorrection>) => {
    setDrafts((current) => ({ ...current, [id]: { ...current[id], ...patch } }));
  };

  const write = async (correction: SessionCorrectionInput) => {
    // The state-driven disabled button is useful feedback, but React does not
    // commit that state synchronously. A ref is the actual write mutex: two
    // clicks in the same event turn cannot append the same verdict twice.
    if (pendingRef.current.has(correction.utt_id)) return;
    pendingRef.current.add(correction.utt_id);
    setPending(new Set(pendingRef.current));
    const epoch = storageEpoch();
    const source = rows.find((row) => row.id === correction.utt_id);
    const term = (correction.error_side === "asr" || correction.error_side === "both") && source
      ? singleTermReplacement(source.asr_text ?? "", correction.corrected_asr ?? "") : null;
    let savedRow: Awaited<ReturnType<typeof appendSessionCorrection>>;
    try {
      savedRow = await appendSessionCorrection(sessionName, correction);
      if (epoch !== storageEpoch()) return;
      if (savedRow?.rowId && term) {
        useAppStore.getState().offerTerm(term.term, term.heard);
      }
      if (savedRow?.rowId && correction.error_side !== "asr") {
        sendCommand?.({
          type: "correction",
          request_id: `archive-${savedRow.rowId}`,
          session_id: sessionName,
          saved_row_id: savedRow.rowId,
        });
      }
    } finally {
      pendingRef.current.delete(correction.utt_id);
      setPending(new Set(pendingRef.current));
    }
    // F-17: record the write locally the instant it succeeds, so the button
    // reads "Saved" without a second round trip — and so a double-click on a
    // slow disk cannot file the same row twice.
    if (savedRow) {
      const rowId = savedRow.rowId ?? undefined;
      setSaved((current) => ({
        ...current,
        [correction.utt_id]: {
          utt_id: correction.utt_id,
          rowId,
          error_side: correction.error_side,
          corrected_asr: correction.corrected_asr,
          corrected_mt: correction.corrected_mt,
          note: correction.note,
          revisions: (current[correction.utt_id]?.revisions ?? 0) + 1,
        },
      }));
    }
  };

  const save = (row: UtteranceRow) =>
    write(verdictForDraft(row.id, drafts[row.id] ?? defaultDraft(row), row));

  // E-10: confirming a line that is already right is a first-class verdict, not
  // the absence of one — it produces a verified reference pair for the eval
  // corpus. It records the ORIGINAL text, not the draft's (possibly
  // half-edited) text, because the claim being made is "what the pipeline
  // produced was correct".
  const confirm = (row: UtteranceRow) => write(toConfirmationInput(row.id, row));

  const play = async (row: UtteranceRow, path: string) => {
    playbackAbortRef.current?.abort();
    if (playingRowId === row.id) {
      playbackAbortRef.current = null;
      setPlayingRowId(null);
      return;
    }
    const controller = new AbortController();
    playbackAbortRef.current = controller;
    setPlayingRowId(row.id);
    const played = await playSessionClip(sessionName, path, {
      signal: controller.signal,
    });
    if (playbackAbortRef.current === controller) {
      playbackAbortRef.current = null;
      setPlayingRowId(null);
    }
  };

  if (loadState === "loading") {
    return <p role="status" className="py-3 text-xs text-white/65">{t("Loading review…", "검토 불러오는 중…")}</p>;
  }

  if (loadState === "unavailable") {
    return <div className="flex flex-wrap items-center gap-2 py-3 text-xs text-white/65">
      <p role="alert">{t("Review is unavailable.", "검토를 사용할 수 없습니다.")}</p>
      <button type="button" className="glass-button px-2 py-1" onClick={() => setLoadAttempt(loadAttempt + 1)}>
        {t("Retry review", "검토 다시 시도")}
      </button>
    </div>;
  }

  if (!rows.length) {
    return <p className="py-3 text-xs text-white/50">{t("Nothing to review", "검토할 문장 없음")}</p>;
  }

  return (
    <div className="space-y-2">
      {sendCommand && speakers.length > 0 && (
        <details data-malbit-e2e="speaker-names" className="rounded-md border border-white/10 bg-black/15 p-2 text-[11px]">
          <summary className="cursor-pointer select-none text-white/75">{t("Name speakers", "발표자 이름 지정")}</summary>
          <div className="mt-2 space-y-1.5">
            {speakers.map((speaker) => {
              const draft = speakerNames[speaker] ?? speaker;
              const busy = pendingSpeakerRename?.old === speaker;
              const blocked = isRecording || capturePending || pendingSpeakerRename !== null;
              return (
                <div key={speaker} className="flex items-center gap-2">
                  <span className="w-20 shrink-0 break-words text-white/55">{speaker}</span>
                  <input
                    data-malbit-e2e-speaker-input={speaker}
                    aria-label={language === "ko" ? `${speaker} 이름 지정` : `Name ${speaker}`}
                    value={draft}
                    maxLength={80}
                    disabled={blocked}
                    onChange={(event) => setSpeakerNames((current) => ({
                      ...current, [speaker]: event.target.value,
                    }))}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") renameSpeaker(speaker);
                    }}
                    className="min-w-0 flex-1 rounded border border-white/15 bg-black/25 px-2 py-1 text-white/85 disabled:opacity-50"
                  />
                  <button
                    type="button"
                    data-malbit-e2e-speaker-save={speaker}
                    onClick={() => renameSpeaker(speaker)}
                    disabled={blocked || !draft.trim() || draft.trim() === speaker}
                    className="glass-button px-2 py-1 text-[10px] disabled:opacity-40"
                  >
                    {busy ? t("Saving…", "저장 중…") : t("Save", "저장")}
                  </button>
                </div>
              );
            })}
          </div>
          {(isRecording || capturePending) && (
            <p className="mt-1 text-[10px] text-white/45">{t("Available after recording stops.", "녹음이 끝난 후 사용할 수 있습니다.")}</p>
          )}
        </details>
      )}
      {focusSource && focusedRowId === null && loadState === "ready" && (
        <p role="status" className="text-[11px] text-white/65">
          {t("Could not match this source to a review line.", "검토 목록에서 이 근거를 찾을 수 없습니다.")}
        </p>
      )}
      {rows.map((row) => {
        const [sourceLanguage, targetLanguage] =
          /^(ko|en|zh)-(ko|en)$/.exec(row.direction ?? "")?.slice(1) ?? [];
        const draft = drafts[row.id] ?? defaultDraft(row);
        const savedRow = saved[row.id];
        const reviewedMt = savedRow && ["mt", "both", "none"].includes(savedRow.error_side)
          ? savedRow.corrected_mt?.trim() : null;
        const advisory = reviewedMt ? null : translationReviewAdvisory(row.translation_safety);
        const duplicate = isDuplicateVerdict(verdictForDraft(row.id, draft, row), savedRow);
        const projectedAsr = savedRow
          && ["asr", "both", "none"].includes(savedRow.error_side)
          && savedRow.corrected_asr?.trim()
          && savedRow.corrected_asr.trim() !== (row.asr_text ?? "").trim()
          ? savedRow.corrected_asr.trim() : null;
        const replacement = projectedAsr && savedRow?.rowId
          && (savedRow.error_side === "asr" || savedRow.error_side === "both")
          ? singleTermReplacement(row.asr_text ?? "", projectedAsr) : null;
        const queued = replacement && suggested.some(
          (term) => term.term === replacement.term && term.heard === replacement.heard,
        );
        const projectedMt = reviewedMt && reviewedMt !== (row.mt_text ?? "").trim() ? reviewedMt : null;
        const focused = focusedRowId === row.id;
        // Native playback can reconstruct an exact clip from the sealed archive.
        const canRequestRange = (allowSavedRangeAudio || (focused && focusSource))
          && row.session_id === sessionName
          && /^[a-zA-Z0-9_-]{1,128}$/.test(row.id)
          && (row.channel === "mic" || row.channel === "system")
          && typeof row.audio_start === "number" && Number.isFinite(row.audio_start) && row.audio_start >= 0
          && typeof row.audio_end === "number" && Number.isFinite(row.audio_end)
          && row.audio_end > row.audio_start && row.audio_end - row.audio_start <= 30;
        const audioPath = row.audio_filepath || (canRequestRange ? `clips/${row.id}.wav` : null);
        return (
          <div
            key={row.id}
            data-malbit-e2e-review-row={row.id}
            ref={(node) => { rowRefs.current[row.id] = node; }}
            tabIndex={-1}
            aria-label={language === "ko" ? `${row.id} 검토` : `Review ${row.id}`}
            className={`rounded-md p-2 text-[11px] outline-none ${focused
              ? "bg-accent-warn/15 ring-1 ring-accent-warn/50"
              : "bg-black/20"}`}
          >
            <div className="mb-1 flex items-center gap-2 text-white/50">
              {/* F-17: the one piece of state a reviewer needs — have I already
                  answered this line? Replaces nothing; there was no such
                  indication at all before, so a reopened session looked
                  untouched. */}
              {savedRow && (
                <span data-malbit-e2e-correction-status={row.id} className="rounded-sm bg-white/10 px-1 py-px text-[9px] uppercase tracking-wide text-white/55">
                  {savedRow.error_side === "none" ? t("confirmed", "확인됨") : t("fixed", "수정됨")}
                </span>
              )}
              {advisory && (
                <span role="status" className="text-accent-warn">
                  {advisory === "negation"
                    ? t("Check the meaning of the negative phrase", "부정 표현의 의미를 확인해 주세요")
                    : t("Check the translation", "번역 의미를 확인해 주세요")}
                </span>
              )}
              {row.diarization_overlap === true && (
                <span className="text-accent-warn">{t("Overlapping speech", "겹치는 음성")}</span>
              )}
              {audioPath && (
                <button
                  type="button"
                  onClick={() => void play(row, audioPath)}
                  disabled={playingRowId !== null && playingRowId !== row.id}
                  className="ml-auto flex items-center gap-1 disabled:opacity-40"
                  aria-label={playingRowId === row.id ? t("Stop audio", "음성 재생 중지") : t("Play this line's audio", "이 문장의 오디오 재생")}
                >
                  {playingRowId === row.id ? t("Stop", "중지") : t("Listen", "듣기")}
                </button>
              )}
              {focused && focusSource && !audioPath && (
                <span className="ml-auto">{t("No audio clip saved for this line.", "이 문장에는 저장된 오디오 클립이 없습니다.")}</span>
              )}
            </div>
            <div className="space-y-1.5">
              <div>
                <span className="type-label text-white/65">{t("Original transcript", "원문 대화록")}</span>
                <p className="mt-0.5 text-xs text-white/90" lang={sourceLanguage}>{row.asr_text || "—"}</p>
              </div>
              <div>
                <span className="type-label text-white/65">{t("Translation", "번역")}</span>
                <p className="mt-0.5 text-xs text-white/90" lang={targetLanguage}>{row.mt_text || "—"}</p>
              </div>
              {projectedAsr && (
                <div>
                  <span className="type-label text-white/65">{t("Corrected transcript", "수정된 대화록")}</span>
                  <p className="mt-0.5 text-xs text-white/90">{projectedAsr}</p>
                  {replacement && (queued ? (
                    <span className="text-xs text-white/70">{t("Suggested in Settings → Glossary", "설정 → 용어집에 제안됨")}</span>
                  ) : (
                    <button
                      type="button"
                      className="glass-button mt-1 px-2 py-1 text-xs"
                      onClick={() => {
                        if (reviewEpoch.current !== storageEpoch()) return;
                        useAppStore.getState().offerTerm(replacement.term, replacement.heard);
                      }}
                    >
                      {t(`Suggest ${replacement.term} in Glossary`, `용어집에 ${replacement.term} 제안`)}
                    </button>
                  ))}
                </div>
              )}
              {projectedMt && (
                <div>
                  <span className="type-label text-white/65">{t("Corrected translation", "수정된 번역")}</span>
                  <p className="mt-0.5 text-xs text-white/90">{projectedMt}</p>
                </div>
              )}
            </div>
            {editingRows.has(row.id) ? (
              <div className="mt-2 border-t border-white/10 pt-2">
                <CorrectionEditor
                  draft={draft}
                  onChange={(patch) => update(row.id, patch)}
                  onSave={() => void save(row)}
                  saveDisabled={duplicate}
                  saveTitle={duplicate ? t("Already saved — edit the text to revise it", "이미 저장됨 — 내용을 변경하려면 텍스트를 수정하세요") : undefined}
                  busy={pending.has(row.id)}
                  language={language}
                />
                <button type="button" onClick={() => setEditingRows((current) => { const next = new Set(current); next.delete(row.id); return next; })} className="mt-1 text-[11px] text-white/65 hover:text-white">{t("Close editor", "편집기 닫기")}</button>
              </div>
            ) : (
              <div className="mt-2 flex justify-end gap-2">
                {(row.asr_text ?? "").trim() && (row.mt_text ?? "").trim() && !isDuplicateVerdict(toConfirmationInput(row.id, row), savedRow) && (
                  <button type="button" onClick={() => void confirm(row)} disabled={pending.has(row.id)} className="rounded-md bg-white px-2.5 py-1 text-xs font-medium text-black disabled:opacity-50">{t("Looks right", "정확함")}</button>
                )}
                <button type="button" data-malbit-e2e-correct={row.id} onClick={() => setEditingRows((current) => new Set(current).add(row.id))} className="glass-button px-2.5 py-1 text-xs">{t("Correct", "수정")}</button>
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
}
