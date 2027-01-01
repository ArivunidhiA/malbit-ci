import { useEffect } from "react";
import { useAppStore } from "../stores/appStore";
import { termIssue } from "../lib/liveCorrection";

/**
 * A corrected term used to pop a "Remember this term?" pill over the live
 * transcript. That interrupted p[omitted]le who were reading. It now renders nothing:
 * the offer is moved into a quiet queue and shown later under
 * Settings > Glossary & Data > Suggested [omitted] (see Suggested[omitted].tsx).
 */
export function TermPrompt() {
  const termPrompt = useAppStore((s) => s.termPrompt);
  useEffect(() => {
    if (!termPrompt) return;
    const { queueSuggestedTerm, dismissTermPrompt } = useAppStore.getState();
    if (termIssue(termPrompt.term) === null) queueSuggestedTerm(termPrompt);
    dismissTermPrompt();
  }, [termPrompt]);
  return null;
}
