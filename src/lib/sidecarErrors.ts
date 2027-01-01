import registry from "../../sidecar/error-reason-registry-v1.json";

export type SidecarErrorCode = keyof typeof registry.codes;

export const SIDECAR_ERROR_REGISTRY_VERSION = registry.registryVersion;
export const SIDECAR_ERROR_CODES = Object.freeze(
  Object.keys(registry.codes) as SidecarErrorCode[]
);

export function isSidecarErrorCode(code: unknown): code is SidecarErrorCode {
  return typeof code === "string" && Object.prototype.hasOwnProperty.call(registry.codes, code);
}

/**
 * Resolve an error at the untrusted WebSocket boundary.
 *
 * Registered codes may carry richer compatibility text from the sidecar.
 * Unknown codes deliberately collapse to one bounded fallback instead of
 * letting an unversioned reason silently become frontend behavior.
 */
export function sidecarErrorText(code: unknown, compatibilityError?: unknown): string {
  if (isSidecarErrorCode(code)) {
    return typeof compatibilityError === "string" && compatibilityError.trim()
      ? compatibilityError
      : registry.codes[code].defaultError;
  }
  // A code-less message is a legacy v0 sidecar: preserve its old human text.
  if (code == null && typeof compatibilityError === "string" && compatibilityError.trim()) {
    return compatibilityError;
  }
  return "Unexpected sidecar error";
}
