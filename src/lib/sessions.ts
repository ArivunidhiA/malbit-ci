// Pure helpers for the session browser (the React component stays thin; this
// logic is unit-tested, matching the codebase's "test lib/, not components"
// convention).

import type { SessionInfo } from "./services";
import type { UiLanguage } from "../types";
import { uiLocale } from "./uiLanguage";

export type { SessionInfo };

const SESSION_NAMES_KEY = "malbit.session-display-names.v1";

function savedSessionNames(): Record<string, string> {
  try {
    const parsed: unknown = JSON.parse(
      localStorage.getItem(SESSION_NAMES_KEY) ?? "{}",
    );
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return {};
    // A null-prototype result prevents inherited names such as "constructor"
    // from being mistaken for saved strings. Ignore individually corrupt
    // values instead of letting one valid-but-wrong JSON shape crash every
    // session-title caller.
    const names: Record<string, string> = Object.create(null);
    for (const [key, value] of Object.entries(parsed)) {
      if (typeof value === "string") names[key] = value;
    }
    return names;
  } catch {
    return {};
  }
}

export function sessionDisplayName(name: string): string | null {
  const value = savedSessionNames()[name]?.trim();
  return value || null;
}

export function saveSessionDisplayName(name: string, displayName: string): boolean {
  try {
    const names = savedSessionNames();
    const cleaned = displayName.trim().slice(0, 80);
    if (cleaned) names[name] = cleaned;
    else delete names[name];
    localStorage.setItem(SESSION_NAMES_KEY, JSON.stringify(names));
    try {
      window.dispatchEvent(new CustomEvent("malbit-session-names-changed"));
    } catch {
      // Persistence already succeeded. Cross-component refresh is best effort.
    }
    return true;
  } catch {
    return false;
  }
}

/** Parse a session folder name "YYYY-MM-DD_HH-MM-SS" into a Date, or null. */
export function parseSessionName(name: string): Date | null {
  const m = name.match(/^(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})$/);
  if (!m) return null;
  const dt = new Date(
    Number(m[1]),
    Number(m[2]) - 1,
    Number(m[3]),
    Number(m[4]),
    Number(m[5]),
    Number(m[6])
  );
  if (Number.isNaN(dt.getTime())) return null;
  // The Date constructor silently normalizes impossible input (February 31,
  // hour 99, etc.). A folder identity must round-trip exactly or it is not a
  // timestamp and the browser should use its safer metadata fallbacks.
  return dt.getFullYear() === Number(m[1])
    && dt.getMonth() === Number(m[2]) - 1
    && dt.getDate() === Number(m[3])
    && dt.getHours() === Number(m[4])
    && dt.getMinutes() === Number(m[5])
    && dt.getSeconds() === Number(m[6])
    ? dt
    : null;
}

/** Authoritative meeting date, with backward-compatible legacy fallbacks. */
export function sessionDate(s: SessionInfo): Date | null {
  if (s.created_at) {
    const created = new Date(s.created_at);
    if (!Number.isNaN(created.getTime())) return created;
  }
  const folderDate = parseSessionName(s.name);
  if (folderDate) return folderDate;
  if (typeof s.modified === "number" && Number.isFinite(s.modified) && s.modified > 0) {
    const modified = new Date(s.modified * 1000);
    if (!Number.isNaN(modified.getTime())) return modified;
  }
  return null;
}

/** Human-readable session title from session.json (falls back to the legacy
 * folder name, then mtime, then the raw name). */
export function sessionTitle(s: SessionInfo, language?: UiLanguage): string {
  const custom = sessionDisplayName(s.name);
  if (custom) return custom;
  const dt = sessionDate(s);
  if (!dt) return s.name;
  return dt.toLocaleString(language ? uiLocale(language) : undefined, {
    month: "short",
    day: "numeric",
    hour: "numeric",
    minute: "2-digit",
    ...(language === "ko" ? { dayPeriod: "short" as const } : {}),
  });
}

export function sessionMetadata(s: SessionInfo, language?: UiLanguage): string {
  const bits: string[] = [];
  // An unnamed meeting's title is already its date.
  const date = sessionDisplayName(s.name) ? sessionDate(s) : null;
  if (date) {
    bits.push(date.toLocaleString(language ? uiLocale(language) : undefined, {
      month: "short", day: "numeric", hour: "numeric", minute: "2-digit", second: "2-digit",
      ...(language === "ko" ? { dayPeriod: "short" as const } : {}),
    }));
  }
  if (s.duration_seconds && s.duration_seconds > 0) {
    const minutes = Math.max(1, Math.round(s.duration_seconds / 60));
    bits.push(language === "ko" ? `${minutes}분` : `${minutes} min`);
  }
  if (s.mode) {
    bits.push(language === "ko"
      ? (s.mode === "presentation" ? "회의실" : s.mode === "meeting" ? "온라인 회의" : "컴퓨터 오디오만")
      : (s.mode === "presentation" ? "Conference room" : s.mode === "meeting" ? "Online meeting" : "Computer audio only"));
  }
  if (s.language && s.language !== "auto") bits.push(s.language.toUpperCase());
  return bits.join(" · ");
}

/** Compact human byte size, e.g. 3100402 -> "3.0 MB". */
export function formatBytes(n: number): string {
  if (!n || n < 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let v = n;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  const rounded = i === 0 ? Math.round(v) : v < 10 ? Number(v.toFixed(1)) : Math.round(v);
  return `${rounded} ${units[i]}`;
}

/** Short badge list for a session ("transcript · summary · audio"). */
export function sessionBadges(s: SessionInfo, language?: UiLanguage): string[] {
  const out: string[] = [];
  if (s.has_transcript) out.push(language === "ko" ? "대화록" : "transcript");
  if (s.has_summary) out.push(language === "ko" ? "요약" : "summary");
  if (s.has_audio) out.push(language === "ko" ? "오디오" : "audio");
  if (s.has_minutes) out.push(language === "ko" ? "회의록" : "minutes");
  if (s.has_open_items) out.push(language === "ko" ? "할 일" : "action items");
  return out;
}

// ---------------------------------------------------------------------------
// Finding one meeting among many (2026-08-08 audit, F-21)
// ---------------------------------------------------------------------------

/**
 * The browser rendered EVERY session, eagerly, into a 60vh scroller with no
 * search, no filter and no windowing — on the audit machine that was 246
 * meetings, and the only way to reach a specific one was to scroll. These
 * three knobs are the whole answer, and they live here (not in the component)
 * so the behaviour is unit-testable, matching this codebase's convention.
 */
export type SessionFilter = "all" | "minutes" | "open_items" | "audio";
export type SessionAge = "any" | "week" | "month";

export interface SessionQuery {
  text: string;
  filter: SessionFilter;
  age: SessionAge;
}

const AGE_DAYS: Record<Exclude<SessionAge, "any">, number> = { week: 7, month: 30 };

/** Best-effort epoch ms for a session — session.json first, with the same
 * legacy fallbacks used by the visible title. */
function sessionTime(s: SessionInfo): number {
  return sessionDate(s)?.getTime() ?? 0;
}

export function matchesSessionQuery(
  s: SessionInfo,
  query: SessionQuery,
  now: number = Date.now()
): boolean {
  const text = query.text.trim().toLowerCase();
  if (text) {
    // Title as well as raw name: the list shows "Aug 3, 9:00 AM", so typing
    // what you can see has to work.
    const haystack = `${s.name} ${sessionTitle(s, "en")} ${sessionTitle(s, "ko")} ${s.preview ?? ""}`.toLocaleLowerCase();
    if (!haystack.includes(text)) return false;
  }
  if (query.filter === "minutes" && !s.has_minutes) return false;
  if (query.filter === "open_items" && !s.has_open_items) return false;
  if (query.filter === "audio" && !s.has_audio) return false;
  if (query.age !== "any") {
    const t = sessionTime(s);
    // A session whose date cannot be read is never hidden by a date filter:
    // silently dropping a real recording is worse than showing an extra row.
    if (t > 0 && now - t > AGE_DAYS[query.age] * 86_400_000) return false;
  }
  return true;
}

export function filterSessions(
  sessions: readonly SessionInfo[],
  query: SessionQuery,
  now: number = Date.now()
): SessionInfo[] {
  return sessions.filter((s) => matchesSessionQuery(s, query, now));
}

/** How many rows the list mounts before "Show more". Windowing rather than
 *  virtualization: the row is one button with three lines, the page size is
 *  small, and a scroller with real DOM in it keeps find-in-page and the
 *  keyboard working. */
export const SESSION_PAGE_SIZE = 25;
