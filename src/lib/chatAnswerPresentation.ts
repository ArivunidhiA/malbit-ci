// Presentation helpers used by the on-demand chat panel.

import type { UiLanguage } from "../types";
import {
  keyedUiMessage,
  renderKeyedUiMessage,
  type KeyedUiMessage,
  type UiMessageKey,
} from "./uiLanguage";
import {
  ABSTAIN_MODEL_DECLINED,
  ABSTAIN_MODEL_UNAVAILABLE,
  ABSTAIN_NO_EVIDENCE,
  ABSTAIN_NO_SUPPORTED_CLAUSE,
  ABSTAIN_UNPARSEABLE,
  type ChatAnswer,
  type ChatScope,
  type CitedClaim,
  type CitedSpan,
} from "./chatAnswer";

// Mirrors cited_chat.ABSTAIN_TEXT_EN / ABSTAIN_TEXT_KO verbatim. Both are
// shown: this is a Korean/English product, and an abstention the Korean
// speaker in the room cannot read is an abstention that did not happen.
export const ABSTAIN_TEXT_EN =
  "I don't know — the sources you selected don't contain an answer to that.";
export const ABSTAIN_TEXT_KO =
  "모르겠습니다 — 선택하신 자료에서는 그 답을 찾을 수 없습니다.";

/**
 * Is this an abstention? Fails CLOSED.
 *
 * `abstained === true` is the sidecar saying so outright. The second arm —
 * zero surviving clauses — is the load-bearing one: an answer body with no
 * clauses has nothing to tell the user, and rendering it as "an answer" would
 * show an empty box that reads as a UI glitch rather than as "I don't know".
 * Any future sidecar that manages to emit a clause-less non-abstention still
 * comes out of here as an abstention, which is the direction that cannot hurt
 * anyone.
 */
export function isAbstention(answer: ChatAnswer): boolean {
  return answer.abstained || answer.clauses.length === 0;
}

/**
 * Why the system declined, in a sentence a person can act on.
 *
 * NEVER returns "". An abstention rendered with a blank reason is exactly the
 * "empty answer" failure this module exists to prevent, so the fallback branch
 * still says something true, and an unrecognised reason from a newer sidecar
 * is appended verbatim rather than swallowed.
 */
export function explainAbstention(
  reason: string | null,
  language: UiLanguage = "en",
): string {
  const explanation = abstentionExplanation(reason);
  const rendered = renderKeyedUiMessage(language, explanation);
  return explanation.unknownReason ? `${rendered} (${explanation.unknownReason}).` : rendered;
}

export interface AbstentionExplanation extends KeyedUiMessage {
  unknownReason: string | null;
}

/** Stable producer identity plus English diagnostic text; renderers choose
 * the locale only after the explanation crosses the component boundary. */
export function abstentionExplanation(reason: string | null): AbstentionExplanation {
  let key: UiMessageKey;
  switch (reason) {
    case ABSTAIN_NO_EVIDENCE:
      key = "chat.abstain.noEvidence";
      break;
    case ABSTAIN_MODEL_UNAVAILABLE:
      key = "chat.abstain.modelUnavailable";
      break;
    case ABSTAIN_UNPARSEABLE:
      key = "chat.abstain.unparseable";
      break;
    case ABSTAIN_MODEL_DECLINED:
      key = "chat.abstain.modelDeclined";
      break;
    case ABSTAIN_NO_SUPPORTED_CLAUSE:
      key = "chat.abstain.noSupportedClause";
      break;
    case null:
    case "":
      key = "chat.abstain.fallback";
      break;
    default:
      key = "chat.abstain.fallback";
      break;
  }
  return { ...keyedUiMessage(key), unknownReason: reason && key === "chat.abstain.fallback" ? reason : null };
}

/**
 * Seconds as `M:SS.ss`, matching cited_chat.render_answer's two decimals.
 *
 * Two decimals rather than one because this number's only job is to let
 * someone scrub to the moment in the recording; rounding it to a tenth would
 * make it a nicer-looking number and a slightly worse citation.
 */
export function formatTimestamp(seconds: number): string {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds < 0) {
    return "?";
  }
  const minutes = Math.floor(seconds / 60);
  const rest = seconds - minutes * 60;
  return `${minutes}:${rest < 10 ? "0" : ""}${rest.toFixed(2)}`;
}

/**
 * `mic 0:12.30–0:15.80` — channel and the exact seconds to go listen to.
 * F1.C: a backfilled pre-P5 session has no real audio offsets, only
 * wall-clock deltas derived from transcript.txt — `≈` marks them as
 * approximate rather than implying a precision they don't have.
 */
export function formatSpan(span: CitedSpan): string {
  if (span.source_type === "document") return formatLocator(span.locator);
  if (span.source_type === "meeting_memory") {
    const lines = span.source_line_ids ?? [];
    return lines.length === 1
      ? `transcript line L${lines[0]}`
      : `transcript lines ${lines.map((line) => `L${line}`).join(", ")}`;
  }
  const channel = span.channel || "audio";
  const range = `${formatTimestamp(span.audio_start)}–${formatTimestamp(span.audio_end)}`;
  return channel === "transcript" ? `transcript ≈${range}` : `${channel} ${range}`;
}

/** Human wording for a canonical document locator from knowledge_base.py. */
export function formatLocator(locator: Record<string, unknown> | undefined): string {
  const row = locator ?? {};
  switch (row.kind) {
    case "pdf_page":
      return typeof row.page === "number" ? `page ${row.page}` : "document";
    case "docx_paragraph":
      return typeof row.paragraph === "number" ? `paragraph ${row.paragraph}` : "document";
    case "docx_table_row":
      return typeof row.table === "number" && typeof row.row === "number"
        ? `table ${row.table}, row ${row.row}` : "document";
    case "pptx_shape":
      return typeof row.slide === "number" ? `slide ${row.slide}` : "document";
    case "xlsx_range":
      return typeof row.sheet === "string" && typeof row.range === "string"
        ? `${row.sheet} ${row.range}` : "spreadsheet";
    case "csv_row":
      return typeof row.row === "number" ? `row ${row.row}` : "document";
    case "json_pointer":
      return typeof row.pointer === "string" ? `path ${row.pointer}` : "document";
    case "html_block":
      return typeof row.block === "number" ? `section ${row.block}` : "document";
    case "lines": {
      const start = typeof row.line_start === "number" ? row.line_start : null;
      const end = typeof row.line_end === "number" ? row.line_end : start;
      if (start === null) return "document";
      return start === end ? `line ${start}` : `lines ${start}–${end}`;
    }
    default:
      return "document";
  }
}

/** A clause with no surviving evidence. Must be shown as such, never as fact. */
export function isUncited(claim: CitedClaim): boolean {
  return claim.evidence.length === 0;
}

/** True when any shown clause would appear without a checkable citation. */
export function hasUncitedClause(answer: ChatAnswer): boolean {
  return answer.clauses.some(isUncited);
}

/** True when any cited span came from a backfilled (transcript.txt-derived)
 * pre-P5 session — the UI shows one extra "approximate timestamps" note. */
export function hasDerivedSpan(answer: ChatAnswer): boolean {
  return answer.clauses.some((claim) =>
    claim.evidence.some((span) => span.channel === "transcript"));
}

/**
 * The scope, as a sentence — shown next to every answer.
 *
 * P5.001's scope guarantee is only meaningful if the user can SEE what it was;
 * a scope the UI keeps to itself is indistinguishable from a scope that was
 * silently widened. An empty scope is reported as such rather than as
 * "everything", because there is no "ask everything" mode to report.
 */
/**
 * A project id as a name.
 *
 * 2026-08-14 (M-41 fix): the scope sentence printed `project coolant-manifold`
 * — a storage slug, verbatim, in the one line whose job is to tell the user in
 * their own words what the answer was allowed to read. There is no project
 * registry to look a display name up in, so it gets the same treatment the
 * artifact labels already get: separators become spaces and words are
 * capitalised. Information is preserved (the user can still tell WHICH
 * project); only the look of a database key is removed.
 */
export function projectDisplayName(projectId: string): string {
  return projectId
    .replace(/[_-]+/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\b\p{Ll}/gu, (letter) => letter.toUpperCase());
}

export function describeScope(scope: ChatScope): string {
  const knowledgeProjects = scope.knowledgeProjectIds ?? [];
  const sources = scope.sourceIds ?? [];
  if (!scope.allMeetings && scope.sessionIds.length === 0 && knowledgeProjects.length === 0 && sources.length === 0) {
    return "no source selected";
  }
  const parts: string[] = scope.allMeetings ? ["All meetings"] : [];
  if (scope.sessionIds.length > 0) {
    parts.push(scope.sessionIds.length === 1
      ? (scope.label || "1 meeting")
      : `${scope.sessionIds.length} meetings`);
  }
  if (scope.projectId) parts.push(`project ${projectDisplayName(scope.projectId)}`);
  if (sources.length > 0) {
    parts.push(`${sources.length} document${sources.length === 1 ? "" : "s"}`);
  } else if (knowledgeProjects.length > 0) {
    parts.push(`${knowledgeProjects.length} knowledge project${knowledgeProjects.length === 1 ? "" : "s"}`);
  }
  if (scope.label && !(scope.sessionIds.length === 1 && parts[0] === scope.label)) {
    parts.push(scope.label);
  }
  return parts.join(" · ");
}
