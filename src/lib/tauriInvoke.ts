import {
  isTauriCommand,
  type TauriCommand,
} from "../types/generatedProtocol";

/**
 * The only frontend-to-Tauri command boundary.
 *
 * Command names are generated from the reviewed interface manifest, so a new
 * literal or computed invocation cannot compile until the protocol source of
 * truth is updated and regenerated.
 */
export async function invokeMalbit<T>(
  command: TauriCommand,
  args?: Record<string, unknown>,
): Promise<T> {
  if (!isTauriCommand(command)) {
    throw new TypeError("unregistered Tauri command");
  }
  const { invoke } = await import("@tauri-apps/api/core");
  return invoke<T>(command, args);
}
