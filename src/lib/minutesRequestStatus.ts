/** Informational wire data only; never authorizes creation or opening a file. */
export type MinutesRequestPhase =
  | "unavailable"
  | "not_renewable"
  | "renewal_available"
  | "pending_explicit_request"
  | "accepted_request";

export interface MinutesRequestStatus {
  readonly schema: "malbit.minutes-request-status.v1";
  readonly session_id: string;
  readonly phase: MinutesRequestPhase;
  readonly owner_request_id: string | null;
  readonly prior_request_id: string | null;
  readonly pending_sha256: string | null;
}

const keys = ["schema", "session_id", "phase", "owner_request_id", "prior_request_id", "pending_sha256"];
const phases: readonly string[] = ["unavailable", "not_renewable", "renewal_available", "pending_explicit_request", "accepted_request"];
const digest = (value: unknown): value is string => typeof value === "string" && /^[0-9a-f]{64}$/.test(value);
const owner = (value: unknown): value is string => typeof value === "string" && /^[!-~]{1,128}$/.test(value);

/** Missing, cross-session or malformed status is unavailable, never permissive. */
export function decodeMinutesRequestStatus(value: unknown, selectedSessionId: string): MinutesRequestStatus | null {
  try {
    if (!value || typeof value !== "object" || Array.isArray(value)) return null;
    const prototype = Object.getPrototypeOf(value);
    if (prototype !== Object.prototype && prototype !== null) return null;
    if (Reflect.ownKeys(value).length !== keys.length) return null;
    // Capture each descriptor once. Validation and copying must use the same
    // primitives, never reread a Proxy's potentially changing get trap.
    const row: Record<string, unknown> = Object.create(null);
    for (const key of keys) {
      const descriptor = Object.getOwnPropertyDescriptor(value, key);
      if (!descriptor || !("value" in descriptor) || !descriptor.enumerable) return null;
      row[key] = descriptor.value;
    }
    if (row.schema !== "malbit.minutes-request-status.v1" || row.session_id !== selectedSessionId
        || typeof row.session_id !== "string" || row.session_id.length === 0 || row.session_id.length > 255
        || typeof row.phase !== "string" || !phases.includes(row.phase)) return null;
    const pending = row.phase === "pending_explicit_request" || row.phase === "accepted_request";
    if (pending) {
      if (!owner(row.owner_request_id) || !digest(row.prior_request_id) || !digest(row.pending_sha256)) return null;
    } else if (row.phase === "renewal_available") {
      if (row.owner_request_id !== null || !digest(row.prior_request_id) || row.pending_sha256 !== null) return null;
    } else if (row.owner_request_id !== null || row.prior_request_id !== null || row.pending_sha256 !== null) return null;
    // Copy primitive fields so later mutation of a received object cannot
    // substitute another owner. Connection/correlation checks belong to routing.
    return Object.freeze({ schema: row.schema, session_id: row.session_id,
      phase: row.phase as MinutesRequestPhase, owner_request_id: row.owner_request_id as string | null,
      prior_request_id: row.prior_request_id as string | null, pending_sha256: row.pending_sha256 as string | null });
  } catch {
    return null;
  }
}
