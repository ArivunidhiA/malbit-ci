/** Fixed shell refusal only; arbitrary error text is not semantic authority. */
export function isMinutesSemanticRefusal(error: unknown): boolean {
  return error === "minutes_semantics_refused" || (
    typeof error === "object" && error !== null &&
    "code" in error && error.code === "minutes_semantics_refused"
  );
}

export function isArtifactSemanticRefusal(error: unknown): boolean {
  return isMinutesSemanticRefusal(error) || error === "summary_semantics_refused" || error === "open_items_semantics_refused" || (
    typeof error === "object" && error !== null &&
    "code" in error && (error.code === "open_items_semantics_refused" || error.code === "summary_semantics_refused")
  );
}
