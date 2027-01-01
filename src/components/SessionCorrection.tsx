import {
  readSessionAudio,
  type SavedCorrection,
  type SessionCorrectionInput,
} from "../lib/services";
import { uiText } from "../lib/uiLanguage";
import type { UiLanguage } from "../types";

export interface UtteranceRow {
  diarization_overlap?: boolean;
  translation_safety?: unknown;
  id: string;
  session_id?: string;
  speaker?: string;
  asr_text?: string;
  mt_text?: string;
  direction?: string;
  audio_start?: number;
  audio_end?: number;
  channel?: string;
  audio_filepath?: string | null;
}

/** Advisory coverage from the original saved pair, never a rejection verdict. */
export function translationReviewAdvisory(report: unknown): "negation" | "meaning" | null {
  const record = (value: unknown): Record<string, unknown> =>
    value !== null && typeof value === "object" && !Array.isArray(value)
      ? value as Record<string, unknown> : {};
  const safety = record(report);
  const dimensions = record(safety.semantic_dimensions);
  const negation = record(dimensions.declared_negation_constructions).state;
  if ((negation === "checked_pass" || negation === "checked_fail")
      && record(dimensions.unrestricted_negation_scope).state === "uncertified") {
    return "negation";
  }
  return safety.defer_to_human_review === true ? "meaning" : null;
}

export interface DraftCorrection {
  side: "asr" | "mt" | "both";
  asr: string;
  mt: string;
  note: string;
}

export const defaultDraft = (
  row: Pick<UtteranceRow, "asr_text" | "mt_text">,
): DraftCorrection => ({
  side: "mt",
  asr: row.asr_text ?? "",
  mt: row.mt_text ?? "",
  note: "",
});

/** The correction the writer receives for an edited line. */
export function toCorrectionInput(
  uttId: string,
  draft: DraftCorrection,
): SessionCorrectionInput {
  return {
    utt_id: uttId,
    error_side: draft.side,
    corrected_asr: draft.side !== "mt" ? draft.asr : undefined,
    corrected_mt: draft.side !== "asr" ? draft.mt : undefined,
    note: draft.note,
  };
}

/** E-10: a line the owner found already correct is a confirmation, not a fix. */
export function toConfirmationInput(
  uttId: string,
  row: Pick<UtteranceRow, "asr_text" | "mt_text">,
): SessionCorrectionInput {
  return {
    utt_id: uttId,
    error_side: "none",
    corrected_asr: row.asr_text ?? "",
    corrected_mt: row.mt_text ?? "",
    note: "",
  };
}

/** Resolve an editor draft to either a correction or an honest confirmation. */
export function verdictForDraft(
  uttId: string,
  draft: DraftCorrection,
  row: Pick<UtteranceRow, "asr_text" | "mt_text">,
): SessionCorrectionInput {
  const asrUnchanged = draft.asr.trim() === (row.asr_text ?? "").trim();
  const mtUnchanged = draft.mt.trim() === (row.mt_text ?? "").trim();
  const untouched =
    (draft.side === "mt" && mtUnchanged)
    || (draft.side === "asr" && asrUnchanged)
    || (draft.side === "both" && asrUnchanged && mtUnchanged);
  if (untouched && (row.asr_text ?? "").trim() && (row.mt_text ?? "").trim()) {
    return { ...toConfirmationInput(uttId, row), note: draft.note };
  }
  return toCorrectionInput(uttId, draft);
}

/** Project the last durable verdict back into the editor after a reload. */
export function draftFromSaved(
  row: Pick<UtteranceRow, "asr_text" | "mt_text">,
  saved: SavedCorrection | undefined,
): DraftCorrection {
  const base = defaultDraft(row);
  if (!saved) return base;
  return {
    side: saved.error_side === "none" ? base.side : saved.error_side,
    asr: saved.corrected_asr ?? base.asr,
    mt: saved.corrected_mt ?? base.mt,
    note: saved.note ?? "",
  };
}

/** True when submitting would append the same durable claim a second time. */
export function isDuplicateVerdict(
  next: SessionCorrectionInput,
  saved: SavedCorrection | undefined,
): boolean {
  if (!saved) return false;
  if (next.error_side !== saved.error_side) return false;
  const same = (a: string | undefined, b: string | undefined) =>
    (a ?? "").trim() === (b ?? "").trim();
  const side = next.error_side;
  const asrMatters = side === "asr" || side === "both" || side === "none";
  const mtMatters = side === "mt" || side === "both" || side === "none";
  return (
    (!asrMatters || same(next.corrected_asr, saved.corrected_asr))
    && (!mtMatters || same(next.corrected_mt, saved.corrected_mt))
    && same(next.note, saved.note)
  );
}

/** Read and play one local utterance clip without mutating the archive. */
export async function playSessionClip(
  sessionName: string,
  relativePath: string,
  options: { signal?: AbortSignal; timeoutMs?: number } = {},
): Promise<boolean> {
  if (options.signal?.aborted) return false;
  const timeoutMs = Math.max(1, options.timeoutMs ?? 60_000);
  const deadline = Date.now() + timeoutMs;
  const readResult = await new Promise<Blob | null>((resolve) => {
    let settled = false;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const finish = (blob: Blob | null) => {
      if (settled) return;
      settled = true;
      if (timer !== null) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
      resolve(blob);
    };
    const onAbort = () => finish(null);
    try {
      options.signal?.addEventListener("abort", onAbort, { once: true });
      timer = setTimeout(() => finish(null), timeoutMs);
    } catch {
      finish(null);
      return;
    }
    if (options.signal?.aborted) {
      finish(null);
      return;
    }
    // Resolve both success and failure through `finish`: if timeout/abort wins,
    // these attached handlers still consume a late native rejection instead
    // of leaking an unhandled promise after the caller has moved on.
    void Promise.resolve()
      .then(() => readSessionAudio(sessionName, relativePath))
      .then((blob) => finish(blob), () => finish(null));
  });
  if (!readResult || options.signal?.aborted) return false;
  const blob = readResult;
  let url: string;
  try {
    url = URL.createObjectURL(blob);
  } catch {
    // URL setup is part of playback setup too. Keep the caller on the same
    // boolean/visible-error path as constructor, listener, and play failures.
    return false;
  }
  let revoked = false;
  const cleanup = () => {
    if (revoked) return;
    // Set the guard before calling the platform API: even a hostile/test shim
    // that throws must not make a later media event attempt a second revoke.
    revoked = true;
    try {
      URL.revokeObjectURL(url);
    } catch {
      // Cleanup failure cannot turn a local preview error into an unhandled
      // rejection. The caller still receives `false` and shows its error UI.
    }
  };

  let audio: HTMLAudioElement;
  try {
    audio = new Audio(url);
  } catch {
    cleanup();
    return false;
  }
  return new Promise<boolean>((resolve) => {
    let settled = false;
    const remainingMs = Math.max(1, deadline - Date.now());
    let timer: ReturnType<typeof setTimeout> | null = null;
    const onEnded = () => finish(true);
    const onError = () => finish(false, true);
    const onAbort = () => finish(false, true);
    const finish = (played: boolean, stopAudio = false) => {
      if (settled) return;
      settled = true;
      if (timer !== null) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onAbort);
      try {
        audio.removeEventListener("ended", onEnded);
        audio.removeEventListener("error", onError);
      } catch {
        // Some embedded media implementations do not expose symmetric
        // listener removal. The settled guard still makes late events inert.
      }
      if (stopAudio) {
        try {
          audio.pause();
        } catch {
          // Revoking the object URL remains the authoritative cleanup.
        }
      }
      cleanup();
      resolve(played);
    };

    // Resolve only when playback has actually completed or failed. Both
    // consumers already surface `false` as a visible local-audio error; this
    // also catches failures delivered after `play()` initially resolved.
    try {
      audio.addEventListener("ended", onEnded, { once: true });
      audio.addEventListener("error", onError, { once: true });
      options.signal?.addEventListener("abort", onAbort, { once: true });
      timer = setTimeout(() => finish(false, true), remainingMs);
    } catch {
      finish(false, true);
      return;
    }
    if (options.signal?.aborted) {
      finish(false, true);
      return;
    }
    void (async () => {
      try {
        await audio.play();
      } catch {
        finish(false, true);
      }
    })();
  });
}

/** Shared correction editor used by archive review and the eager wrap-up. */
export function CorrectionEditor({
  draft, onChange, onSave, onConfirm, busy, confirmLabel, saveDisabled, saveTitle,
  language = "en",
}: {
  draft: DraftCorrection;
  onChange: (patch: Partial<DraftCorrection>) => void;
  onSave: () => void;
  onConfirm?: () => void;
  busy?: boolean;
  confirmLabel?: string;
  saveDisabled?: boolean;
  saveTitle?: string;
  language?: UiLanguage;
}) {
  const t = (english: string, korean: string) => uiText(language, english, korean);
  return (
    <>
      <select
        value={draft.side}
        onChange={(event) => onChange({ side: event.target.value as DraftCorrection["side"] })}
        className="mb-1 rounded border border-white/15 bg-black/30 px-1 py-0.5 text-white/80"
        aria-label={t("Which side is wrong", "어느 쪽이 잘못되었나요")}
      >
        <option value="asr">{t("Original transcript", "원문 대화록")}</option>
        <option value="mt">{t("Translation", "번역")}</option>
        <option value="both">{t("Both", "둘 다")}</option>
      </select>
      <textarea
        data-malbit-e2e="correction-source"
        value={draft.asr}
        disabled={draft.side === "mt"}
        onChange={(event) => onChange({ asr: event.target.value })}
        className="mb-1 w-full rounded bg-black/25 p-1 text-white/85 disabled:opacity-60"
        aria-label={t("Corrected source transcript", "수정된 원문 대화록")}
      />
      <textarea
        data-malbit-e2e="correction-translation"
        value={draft.mt}
        disabled={draft.side === "asr"}
        onChange={(event) => onChange({ mt: event.target.value })}
        className="mb-1 w-full rounded bg-black/25 p-1 text-white/85 disabled:opacity-60"
        aria-label={t("Corrected translation", "수정된 번역")}
      />
      <div className="flex gap-1">
        <input
          value={draft.note}
          aria-label={t("Optional review note", "선택 사항 검토 메모")}
          onChange={(event) => onChange({ note: event.target.value })}
          placeholder={t("Optional note", "선택 사항 메모")}
          className="min-w-0 flex-1 rounded bg-black/25 px-1 text-white/70"
        />
        {onConfirm && (
          <button
            type="button"
            onClick={onConfirm}
            disabled={busy}
            className="glass-button flex items-center gap-1 px-2 py-1 disabled:opacity-50"
          >
            {confirmLabel ?? t("Already correct", "이미 정확함")}
          </button>
        )}
        <button
          type="button"
          data-malbit-e2e="correction-save"
          onClick={onSave}
          disabled={busy || saveDisabled}
          title={saveTitle}
          className="glass-button flex items-center gap-1 px-2 py-1 disabled:opacity-50"
        >
          {busy ? t("Saving…", "저장 중…") : saveDisabled ? t("Saved", "저장됨") : t("Save", "저장")}
        </button>
      </div>
    </>
  );
}
