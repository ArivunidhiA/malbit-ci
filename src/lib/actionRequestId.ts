let fallbackSequence = 0;

/**
 * A renderer-owned correlation id for one user mutation.
 *
 * The fallback is only for test/browser runtimes without randomUUID. It is
 * process-local, but still unique within the only process that may consume the
 * matching reply. The sidecar treats this as an opaque bounded token.
 */
export function nextActionRequestId(prefix: string): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  fallbackSequence += 1;
  return `${prefix}-${Date.now()}-${fallbackSequence}`;
}
