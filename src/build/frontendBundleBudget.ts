import type { Plugin } from "vite";

/**
 * The reviewed production entry is 510,933 emitted UTF-8 bytes. The 512,000
 * byte ceiling leaves 1,067 bytes (0.21%) of deliberate regression headroom;
 * it is not a native startup-latency claim. Byte length matters here because
 * Korean and other non-ASCII source text occupies multiple emitted bytes per
 * JavaScript UTF-16 code unit.
 */
export const FRONTEND_ENTRY_CHUNK_MAX_UTF8_BYTES = 512_000;

interface ChunkLike {
  type: "chunk";
  code: string;
  isEntry: boolean;
  imports?: string[];
  dynamicImports?: string[];
  modules?: Record<string, unknown>;
}

interface AssetLike {
  type: "asset";
}

export type FrontendBundleLike = Record<string, ChunkLike | AssetLike>;

const OPTIONAL_PANEL_MODULES = [
  "src/components/MeetingDetectionFeature.tsx",
  "src/lib/meetingDetection.ts",
  "src/components/SettingsPanel.tsx",
  "src/components/ChatPanel.tsx",
  "src/components/SessionBrowser.tsx",
  "src/components/SessionReview.tsx",
  "src/components/WrapUpOverlay.tsx",
  "src/components/SavedNotesList.tsx",
] as const;

/** Fail closed if Rollup's output shape or the accepted entry budget drifts. */
export function assertFrontendBundleBudget(bundle: FrontendBundleLike): void {
  const entries = Object.entries(bundle).filter(
    (output): output is [string, ChunkLike] =>
      output[1].type === "chunk" && output[1].isEntry,
  );
  if (entries.length !== 1) {
    throw new Error(
      `[frontend-budget] expected exactly one entry chunk; found ${entries.length}`,
    );
  }

  const [fileName, entry] = entries[0];
  const observed = Buffer.byteLength(entry.code, "utf8");
  if (observed > FRONTEND_ENTRY_CHUNK_MAX_UTF8_BYTES) {
    throw new Error(
      `[frontend-budget] ${fileName} contains ${observed} emitted UTF-8 bytes; `
      + `accepted ceiling is ${FRONTEND_ENTRY_CHUNK_MAX_UTF8_BYTES} bytes`,
    );
  }

  // `imports` are fetched/evaluated with the entry; `dynamicImports` are not.
  // Traverse the actual emitted graph so an optional panel pulled through an
  // indirect helper cannot evade the faster source-level boundary test.
  const pending = [fileName];
  const visited = new Set<string>();
  while (pending.length > 0) {
    const currentName = pending.pop() as string;
    if (visited.has(currentName)) continue;
    visited.add(currentName);
    const current = bundle[currentName];
    if (!current || current.type !== "chunk") {
      throw new Error(
        `[frontend-budget] static import ${currentName} is not present as an output chunk`,
      );
    }
    pending.push(...(current.imports ?? []));
    for (const rawModuleId of Object.keys(current.modules ?? {})) {
      const moduleId = rawModuleId.replace(/\\/g, "/");
      const forbidden = OPTIONAL_PANEL_MODULES.find((suffix) =>
        moduleId.endsWith(suffix),
      );
      if (forbidden) {
        throw new Error(
          `[frontend-budget] ${forbidden} entered eager startup via ${currentName}`,
        );
      }
    }
  }
}

/** Production-build gate; lazy chunks intentionally do not count as startup. */
export function frontendBundleBudget(): Plugin {
  return {
    name: "malbit-frontend-entry-budget",
    apply: "build",
    enforce: "post",
    generateBundle(_options, bundle) {
      assertFrontendBundleBudget(bundle as unknown as FrontendBundleLike);
    },
    // Vite's later generateBundle hooks can still rewrite preload metadata.
    // Recheck finalized output rather than accepting the earlier byte count.
    writeBundle(_options, bundle) {
      assertFrontendBundleBudget(bundle as unknown as FrontendBundleLike);
    },
  };
}
