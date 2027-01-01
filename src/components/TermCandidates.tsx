import { useEffect, useState } from "react";
import { Check } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import type {
  TermCandidate, TermCandidateAction, TermCandidateSuggestedAction,
} from "../stores/slices/termLearningSlice";
import { correctSpellingIssue } from "../stores/slices/termLearningSlice";
import type { UiLanguage } from "../types";
import type { SendOutcome } from "../lib/commandOutbox";
import { uiText } from "../lib/uiLanguage";
import { nextActionRequestId } from "../lib/actionRequestId";

interface TermCandidatesProps {
  sendCommand: (data: Record<string, unknown>) => SendOutcome | void;
}

/** Badge text for a candidate's mined kind. Deliberately not "proper noun" —
 * that term_variants.py label means a generic capitalized phrase (a part or
 * process name the miner spotted), and showing that word in the UI invites
 * exactly the "is this guessing who said this" misreading the product owner
 * ruled out for this whole feature. "Term" says what a user can act on
 * without importing the miner's own internal vocabulary. */
function kindLabel(kind: TermCandidate["kind"], language: UiLanguage): string {
  if (kind === "acronym") return language === "ko" ? "약어" : "Acronym";
  if (kind === "hangul") return language === "ko" ? "한국어 단어" : "Korean word";
  return language === "ko" ? "용어" : "Term";
}

/** One selectable action pill's label. All four are always offered — see the
 * comment on ACTION_ORDER below for why `suggested_action` is a default and
 * not a constraint. */
function actionLabel(
  action: TermCandidateAction, language: UiLanguage, koreanSource = false,
): string {
  switch (action) {
    case "protected_terms":
      return language === "ko" ? "그대로 유지 (번역 안 함)" : "Keep as-is (never translate)";
    case "user_dictionary":
      return language === "ko" ? "잘못 들은 발음 수정" : "Fix a mishearing";
    case "domain_glossary":
      if (!koreanSource) return language === "ko" ? "번역 추가" : "Add a translation";
      return language === "ko"
        ? "번역 추가 (한국어 → 영어 전용)"
        : "Add a translation (Korean → English only)";
    case "reject":
      return language === "ko" ? "거부" : "Reject";
  }
}

// §3's suggested_action is a pre-filled default, not a mandate (the wire
// contract's own words) — the mining heuristic can be wrong about which
// bucket a candidate belongs in (e.g. a proper noun the miner treated as
// generic but that is really a never-translate acronym-like brand name), and
// term_variants.confirm_candidate accepts any of these three for any
// non-hangul kind. So every card offers all three (minus the one exception
// right below), pre-selecting only the suggestion.
const ACTION_ORDER: readonly TermCandidateSuggestedAction[] = [
  "protected_terms", "user_dictionary", "domain_glossary",
];

// Wave A item 6: term_variants.confirm_candidate now refuses protected_terms
// for a hangul-kind candidate — passing a Hangul surface through untranslated
// leaks it into otherwise-English output (terminology.py documents this
// hazard directly). Offering the pill anyway would just trade a clean
// disabled-button state for a round trip that comes back an error.
function availableActions(kind: TermCandidate["kind"]): readonly TermCandidateSuggestedAction[] {
  if (kind === "hangul") return ACTION_ORDER.filter((a) => a !== "protected_terms");
  return ACTION_ORDER;
}

function TermCandidateCard({
  candidate, sendCommand,
}: { candidate: TermCandidate; sendCommand: TermCandidatesProps["sendCommand"] }) {
  const {
    buildConfirmCandidateRequest, termCandidateWriteSent, rejectTermCandidateWrite,
    pendingWrites, pendingRequests, writeErrors, language,
  } = useAppStore(
    useShallow((s) => ({
      buildConfirmCandidateRequest: s.buildConfirmCandidateRequest,
      termCandidateWriteSent: s.termCandidateWriteSent,
      rejectTermCandidateWrite: s.rejectTermCandidateWrite,
      pendingWrites: s.pendingTermCandidateWrites,
      pendingRequests: s.pendingTermCandidateRequests,
      writeErrors: s.termCandidateWriteErrors,
      language: s.settings.uiLanguage,
    }))
  );
  const t = (english: string, korean: string) => uiText(language, english, korean);
  const [action, setAction] = useState<TermCandidateSuggestedAction>(candidate.suggested_action);
  const [translation, setTranslation] = useState(candidate.suggested_translation ?? "");
  const [correctSpelling, setCorrectSpelling] = useState(candidate.canonical);
  const busy = pendingWrites.includes(candidate.candidate_id);
  const pendingRequestId = pendingRequests[candidate.candidate_id];
  const writeError = writeErrors[candidate.candidate_id];
  const translationMissing = action === "domain_glossary" && !translation.trim();
  const spelling = correctSpelling.normalize("NFC").trim();
  const spellingInvalid = action === "user_dictionary" && correctSpellingIssue(correctSpelling);
  const rewriteVariants = [...new Set([candidate.canonical, ...candidate.variants])]
    .filter((v) => v.normalize("NFC").trim() !== spelling);

  const send = (decision: TermCandidateAction) => {
    if (busy) return;
    const payload = buildConfirmCandidateRequest(
      candidate.candidate_id, decision, translation, correctSpelling,
    );
    // Invalid explicit input is refused both here and by the disabled button.
    if (!payload) return;
    const requestId = nextActionRequestId("term");
    const outcome = sendCommand({ ...payload, request_id: requestId });
    if (outcome !== "sent" && outcome !== "held") {
      rejectTermCandidateWrite(
        candidate.candidate_id,
        undefined,
        t("Decision was not sent — try again", "결정이 전송되지 않았습니다. 다시 시도하세요"),
      );
      return;
    }
    termCandidateWriteSent(candidate.candidate_id, requestId, decision);
  };

  useEffect(() => {
    if (!busy || !pendingRequestId) return;
    const timer = window.setTimeout(() => {
      rejectTermCandidateWrite(
        candidate.candidate_id,
        pendingRequestId,
        uiText(language, "Save could not be confirmed — try again", "저장을 확인하지 못했습니다. 다시 시도하세요"),
      );
    }, 10_000);
    return () => window.clearTimeout(timer);
  }, [busy, candidate.candidate_id, language, pendingRequestId, rejectTermCandidateWrite]);

  return (
    <div className="rounded-md bg-black/25 p-2 text-[11px]">
      <div className="flex items-start justify-between gap-2">
        <span className="select-text text-[13px] font-medium leading-snug text-white/85">
          {candidate.canonical}
        </span>
        <span className="shrink-0 rounded-full border border-white/12 px-1.5 py-0.5 text-[10px] text-white/40">
          {kindLabel(candidate.kind, language)}
        </span>
      </div>

      {candidate.samples[0] && (
        <p className="mt-1 select-text break-words text-white/50">“{candidate.samples[0]}”</p>
      )}

      <div className="mt-2 flex flex-wrap gap-1">
        {availableActions(candidate.kind).map((a) => (
          <button
            key={a}
            type="button"
            onClick={() => setAction(a)}
            disabled={busy}
            aria-pressed={action === a}
            className={`rounded-full border px-2 py-0.5 text-[10px] transition-colors disabled:opacity-50 ${
              action === a
                ? "border-white/40 bg-white/15 text-white"
                : "border-white/12 text-white/50 hover:text-white/80"
            }`}
          >
            {actionLabel(a, language, /[가-힣ᄀ-ᇿ㄰-㆏]/u.test(candidate.canonical))}
          </button>
        ))}
      </div>

      {action === "domain_glossary" && (
        <input
          type="text"
          value={translation}
          onChange={(e) => setTranslation(e.target.value)}
          disabled={busy}
          placeholder={t("English translation", "영어 번역")}
          aria-label={t("English translation", "영어 번역")}
          className="mt-2 w-full rounded border border-white/12 bg-black/30 px-2 py-1 text-[11px] text-white placeholder:text-white/40 focus:border-white/30 focus:outline-none disabled:opacity-50"
        />
      )}

      {action === "user_dictionary" && (
        <input
          type="text"
          value={correctSpelling}
          onChange={(e) => setCorrectSpelling(e.target.value)}
          disabled={busy}
          aria-invalid={spellingInvalid}
          aria-label={t("Correct spelling", "올바른 표기")}
          className="mt-2 w-full rounded border border-white/12 bg-black/30 px-2 py-1 text-[11px] text-white focus:border-white/30 focus:outline-none disabled:opacity-50"
        />
      )}
      {action === "user_dictionary" && !spellingInvalid && rewriteVariants.length > 0 && (
        <p className="mt-2 text-white/40">
          {t(
            `Will rewrite ${rewriteVariants.join(", ")} to “${spelling}”`,
            `${rewriteVariants.join(", ")}을(를) “${spelling}”(으)로 수정합니다`,
          )}
        </p>
      )}

      <div className="mt-2 flex items-center gap-1.5">
        <button
          type="button"
          onClick={() => send(action)}
          disabled={busy || translationMissing || spellingInvalid}
          className="glass-button flex items-center gap-1 px-2 py-1 text-[11px] disabled:opacity-50"
        >
          <Check size={11} aria-hidden />
          {busy ? t("Saving…", "저장 중…") : t("Accept", "수락")}
        </button>
        <button
          type="button"
          onClick={() => send("reject")}
          disabled={busy}
          className="ml-auto text-[11px] text-white/40 transition-colors hover:text-white/70 disabled:opacity-40"
        >
          {actionLabel("reject", language)}
        </button>
      </div>
      {writeError && (
        <p role="alert" className="mt-1.5 text-[11px] text-accent-alert/90">
          {writeError}
        </p>
      )}
    </div>
  );
}

/**
 * Settings → Glossary: terms the sidecar mined across meetings (term_candidate),
 * one card each, in any order. A card leaves only on the sidecar's ack or error
 * (termLearningSlice); nothing is shown when there are none.
 */
export function TermCandidates({ sendCommand }: { sendCommand: TermCandidatesProps["sendCommand"] }) {
  const {
    pendingTermCandidates,
    language,
  } = useAppStore(
    useShallow((s) => ({
      pendingTermCandidates: s.pendingTermCandidates,
      language: s.settings.uiLanguage,
    }))
  );
  const t = (english: string, korean: string) => uiText(language, english, korean);
  // One heading for both lists: the corrected-terms section above owns it when shown.
  const headed = useAppStore((s) => s.suggestedTerms.length === 0);

  if (pendingTermCandidates.length === 0) return null;

  return (
    <section className="mt-3" aria-label={t("Suggested terms", "추천 용어")}>
      {headed && (
        <h4 className="type-label mb-1.5 text-[10px] text-white/50">{t("Suggested terms", "추천 용어")}</h4>
      )}
      <div className="space-y-2">
        {pendingTermCandidates.map((candidate) => (
          <TermCandidateCard
            key={candidate.candidate_id}
            candidate={candidate}
            sendCommand={sendCommand}
          />
        ))}
      </div>
    </section>
  );
}

