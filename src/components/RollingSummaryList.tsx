import { ROLLING_SUMMARY_SECTIONS, type RollingSummaryView } from "../stores/slices/eomSlice";
import type { UiLanguage } from "../types";
import { uiText } from "../lib/uiLanguage";

// Owner (2026-12-16): one summary, one list. The running notes keep their four
// kinds in the data but read as a single bullet list, with no sub-headings
// (and no separate "Decisions" heading).
export function hasRollingPoints(view: RollingSummaryView | null): boolean {
  return view !== null && ROLLING_SUMMARY_SECTIONS.some((key) => view.sections[key].length > 0);
}

/** The sidecar's running notes as a list that grows while the meeting goes on
 * and while Stop finishes the tail. Each point fades in once, on arrival
 * (keyed by its position, so an update re-renders only what is new). */
export function RollingSummaryList({ view, language }: { view: RollingSummaryView; language: UiLanguage }) {
  const points = ROLLING_SUMMARY_SECTIONS.flatMap((key) => view.sections[key].map((point) => ({ key, point })));
  return (
    <ul className="max-w-[68ch] select-text list-disc space-y-1 pl-4 text-[13px] leading-relaxed marker:text-white/30" aria-live="polite">
      {points.map(({ key, point }, index) => {
        const owner = key === "open_items" && point.owner ? `${point.owner}: ` : "";
        const due = key === "open_items" && point.due
          ? uiText(language, ` (due ${point.due})`, ` (기한 ${point.due})`) : "";
        return (
          <li key={`${index}:${point.text}`} className="malbit-caption-enter text-white/85">
            {owner}{point.text}{due}
          </li>
        );
      })}
    </ul>
  );
}
