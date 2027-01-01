import type { MeetingSummaryItem, MeetingSummaryJson, MeetingSummarySourceLine, UiLanguage } from "../types";
import { uiText } from "../lib/uiLanguage";

// Owner (2026-12-16): the recap is ONE summary. Decisions, action items, open
// questions and key points are all part of it, so they read as a single bullet
// list under the "Summary" heading the wrap-up already shows -- not four
// sub-headings (and never a second "Decisions" heading). Every section is
// still validated on parse; only the sub-headings are gone.
type SummaryKey = keyof Pick<MeetingSummaryJson, "decisions" | "action_items" | "open_questions" | "key_points">;
const SUMMARY_KEYS: readonly SummaryKey[] = ["key_points", "decisions", "action_items", "open_questions"];

function clock(seconds: number): string {
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)]
    .map((part) => String(part).padStart(2, "0")).join(":");
}

/** §7.5: "owner/due rendered as in §5.6" -- `<owner>: <text> (due <due>)`,
 * degrading gracefully when either half is absent (action items only). */
function itemBody(item: MeetingSummaryItem, isAction: boolean, language: UiLanguage): string {
  if (!isAction) return item.text;
  const owner = item.owner ? `${item.owner}: ` : "";
  const due = item.due ? (language === "ko" ? ` (기한 ${item.due})` : ` (due ${item.due})`) : "";
  return `${owner}${item.text}${due}`;
}

export function summaryCoverageNotice(json: MeetingSummaryJson | null, language: UiLanguage) {
  return json?.rolling?.complete === false
    ? uiText(language, "This summary does not cover the full transcript.", "이 요약에는 대화록의 일부 내용이 빠져 있습니다.")
    : null;
}

/** F4 (2026-08-03): renders `eomSummaryJson`, populated whenever
 * summarize.py's v2 pipeline (PR-3, `summarize_v2`) succeeded for that
 * meeting. `summary_json` is `null` on the wire when v1 ran instead
 * (`MALBIT_SUMMARY_V2=0` or a v2 failure) -- WrapUpOverlay falls back to
 * the raw `summary.txt` text in that case, so this component is never
 * required to render. */
export function StructuredSummary({ json, language, onOpenSource }: {
  json: MeetingSummaryJson;
  language: UiLanguage;
  /** Each bullet gets one quiet jump to its first cited line in the transcript. */
  onOpenSource?: (line: MeetingSummarySourceLine) => void;
}) {
  const sources = new Map<number, MeetingSummarySourceLine | null>();
  for (const line of Array.isArray(json.source_lines) ? json.source_lines : []) {
    if (!line || !Number.isInteger(line.line_id)) continue;
    sources.set(line.line_id, !sources.has(line.line_id)
      && typeof line.original === "string" && typeof line.translation === "string" ? line : null);
  }
  const bullets = SUMMARY_KEYS.flatMap((key) => json[key].map((item) => ({ key, item })));
  const notice = summaryCoverageNotice(json, language);
  if (bullets.length === 0) {
    return (
      <p className="text-xs text-white/60">
        {notice ?? uiText(language, "Nothing to summarize", "요약할 내용 없음")}
      </p>
    );
  }
  return <>
    {notice && <p className="mb-1 text-xs text-white/70">{notice}</p>}
    <ul className="max-w-[68ch] select-text space-y-1 text-[13px] leading-relaxed">
      {bullets.map(({ key, item }, i) => {
        const target = [...new Set(item.source_line_ids)]
          .map((id) => sources.get(id)).find((line) => line != null && line.original.trim() !== "");
        const at = target && typeof target.audio_start === "number"
          && Number.isFinite(target.audio_start) && target.audio_start >= 0
          ? clock(target.audio_start) : null;
        return (
          <li key={`${key}:${i}`} className="text-white/85">
            {"- "}
            {itemBody(item, key === "action_items", language)}
            {onOpenSource && target && (
              <button
                type="button"
                aria-label={at
                  ? uiText(language, `Go to ${at} in transcript`, `대화록 ${at}(으)로 이동`)
                  : uiText(language, "Go to source in transcript", "대화록의 근거로 이동")}
                className="ml-2 rounded px-1 text-[11px] text-white/45 hover:text-white focus-visible:outline focus-visible:outline-1 focus-visible:outline-white/70"
                onClick={() => onOpenSource(target)}
              >
                {at ?? "↗"}
              </button>
            )}
          </li>
        );
      })}
    </ul>
  </>;
}

/** The v1 `summary.txt` the sidecar writes carries its own all-caps section
 * headings (DECISIONS, ACTION ITEMS, …) and "(none stated)" fillers. The recap
 * is one summary, so those are dropped and only the bullets remain. */
const V1_HEADING = /^\s*(?:DECISIONS|ACTION ITEMS|OPEN QUESTIONS|KEY POINTS|[A-Z][A-Z ]{2,}[A-Z])\s*:?\s*$/;
const V1_FILLER = /^\s*-?\s*\((?:none stated|언급 없음)\)\s*$/;
export function plainSummaryText(text: string): string {
  return text.split("\n").filter((line) => !V1_HEADING.test(line) && !V1_FILLER.test(line))
    .join("\n").replace(/\n{3,}/g, "\n\n").trim();
}

export function parseStructuredSummary(raw: string): MeetingSummaryJson | null {
  try {
    const json: MeetingSummaryJson = JSON.parse(raw);
    if (json?.mode === "v2" && json.schema === 1 && SUMMARY_KEYS.every((key) =>
      Array.isArray(json[key]) && json[key].every((item) =>
        item && typeof item.text === "string" && Array.isArray(item.source_line_ids)
        && item.source_line_ids.every(Number.isInteger)
        && (item.owner == null || typeof item.owner === "string")
        && (item.due == null || typeof item.due === "string")))) return json;
  } catch {
    // The text artifact is still available for older or unreadable JSON.
  }
  return null;
}
