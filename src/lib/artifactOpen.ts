import { openSessionArtifact, openSessionDir } from "./services";
import { isArtifactSemanticRefusal } from "./artifactRefusal";

export type SessionArtifact =
  | "minutes.docx"
  | "open_items.xlsx"
  | "summary.txt"
  | "transcript.txt";

/**
 * Open a generated meeting file, with the session folder as an honest fallback.
 *
 * Semantic refusal never grants a folder fallback. "revealed" is useful recovery, while
 * "failed" must never be described as though Finder/Explorer opened. Keep the
 * two attempts here so every artifact affordance follows the same rule.
 */
export async function openArtifactOrRevealDir(
  sessionName: string,
  file: SessionArtifact,
  mayReveal: () => boolean = () => true,
): Promise<"opened" | "revealed" | "failed" | "refused" | "cancelled"> {
  try {
    const outcome = await openSessionArtifact(sessionName, file, { semanticResult: true });
    if (outcome === "refused") return "refused";
    if (outcome === true) return "opened";
  } catch (error) {
    if (isArtifactSemanticRefusal(error)) return "refused";
    // A rejected shell bridge is still eligible for the folder fallback.
  }

  if (!mayReveal()) return "cancelled";
  try {
    if (await openSessionDir(sessionName)) return "revealed";
  } catch {
    // The caller will surface the terminal failure without claiming success.
  }

  return "failed";
}
