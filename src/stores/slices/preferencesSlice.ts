import type { StateCreator } from "zustand";
import type { AppState } from "../types";
import { storageEpoch } from "../../lib/storageEpoch";

export interface LearnedRewrite {
  id: string;
  from: string;
  to: string;
  lang: "ko" | "en" | "any";
  enabled: boolean;
  createdAt: string;
  updatedAt: string;
}

export interface RetentionPolicyView {
  retainDays: number | null;
  description: string;
}

export type CompleteRetentionView = RetentionPolicyView & {
  usageComplete?: true;
  sessionCount: number;
  totalBytes: number;
};

export type RetentionView = CompleteRetentionView | RetentionPolicyView & {
  usageComplete: false;
  sessionCount: number | null;
  totalBytes: number | null;
};

export type RetentionPreview = CompleteRetentionView & {
  previewId: string;
  expiredSessionCount: number;
  expiredBytes: number;
};

export interface StorageCompactionPreview {
  previewId: string;
  sessionCount: number;
  reclaimableBytes: number;
  scannedSessionCount: number;
  ineligibleSessionCount: number;
}

export interface StorageCompactionResult {
  sessionCount: number;
  reclaimedBytes: number;
  removedFileCount: number;
}

type DictionaryUpdate =
  | { phase: "write-refused" | "activation-required" }
  | { phase: "activating" | "refreshing"; requestId: string };

export interface PreferencesSlice {
  learnedRewrites: LearnedRewrite[];
  dictionaryUpdate: DictionaryUpdate | null;
  expireDictionaryUpdate: (requestId: string) => void;
  retention: RetentionView | null;
  retentionDaysDraft: string;
  retentionDraftAuthority: number | null | undefined;
  setRetentionDaysDraft: (days: string) => void;
  syncRetentionDraftAuthority: (days: number | null | undefined) => void;
  retentionPreview: RetentionPreview | null;
  storageCompactionPreview: StorageCompactionPreview | null;
  storageCompactionResult: StorageCompactionResult | null;
  applyPreferencesMessage: (msg: Record<string, unknown>) => void;
  resetStorageEpoch: () => void;
  dismissRetentionPreview: () => void;
  dismissStorageCompactionPreview: () => void;
  clearStorageCompactionResult: () => void;
}

let storageFrameQueue: Promise<typeof import("../../lib/storageProtocol")> | undefined;

function object(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? value as Record<string, unknown> : {};
}

export const createPreferencesSlice: StateCreator<AppState, [], [], PreferencesSlice> = (set, get) => ({
  learnedRewrites: [],
  dictionaryUpdate: null,
  expireDictionaryUpdate: (requestId) => set((state) => {
    const pending = state.dictionaryUpdate;
    return pending && "requestId" in pending && pending.requestId === requestId
      ? { dictionaryUpdate: { phase: "activation-required" } } : {};
  }),
  retention: null,
  retentionDaysDraft: "90",
  retentionDraftAuthority: undefined,
  setRetentionDaysDraft: (days) => set({ retentionDaysDraft: days }),
  syncRetentionDraftAuthority: (days) => set((state) => ({
    retentionDraftAuthority: days,
    ...(days && days !== state.retentionDraftAuthority ? { retentionDaysDraft: String(days) } : {}),
  })),
  retentionPreview: null,
  storageCompactionPreview: null,
  storageCompactionResult: null,

  applyPreferencesMessage: (msg) => {
    const update = get().dictionaryUpdate;
    const ruleWrite = msg.cmd === "delete_dictionary_term" || msg.cmd === "set_dictionary_term_enabled";
    if (ruleWrite && msg.type === "error" && msg.code === "dictionary_term_rejected") {
      if (msg.persisted === true) {
        set({ dictionaryUpdate: { phase: "activation-required" } });
      } else if (!update) {
        set({ dictionaryUpdate: { phase: "write-refused" } });
      }
      return;
    }
    if (ruleWrite && msg.type === "ack") {
      if (update?.phase === "write-refused") set({ dictionaryUpdate: null });
      return;
    }
    if (msg.cmd === "reload_glossary") {
      if (!update || update.phase !== "activating" || update.requestId !== msg.request_id
          || get().connectionStatus !== "connected") return;
      if (msg.type === "ack") {
        set({ dictionaryUpdate: { phase: "refreshing", requestId: update.requestId } });
      } else if (msg.type === "error" && msg.code === "glossary_reload_failed") {
        get().expireDictionaryUpdate(update.requestId);
      }
      return;
    }
    if (msg.type === "dictionary_terms") {
      const recovering = update !== null && update.phase !== "write-refused";
      if (recovering && !(update.phase === "refreshing" && update.requestId === msg.request_id
                          && get().connectionStatus === "connected")) return;
      const rules = Array.isArray(msg.rules) ? msg.rules : null;
      if (!rules) return;
      const learnedRewrites = rules.flatMap((raw): LearnedRewrite[] => {
          const row = object(raw);
          if (
            typeof row.id !== "string" || typeof row.from !== "string"
            || typeof row.to !== "string" || (recovering && typeof row.enabled !== "boolean")
          ) return [];
          const lang = row.lang === "ko" || row.lang === "en" ? row.lang : "any";
          return [{
            id: row.id,
            from: row.from,
            to: row.to,
            lang,
            enabled: row.enabled !== false,
            createdAt: typeof row.created_at === "string" ? row.created_at : "",
            updatedAt: typeof row.updated_at === "string" ? row.updated_at : "",
          }];
        });
      if (recovering && learnedRewrites.length !== rules.length) return;
      set(recovering ? { learnedRewrites, dictionaryUpdate: null } : { learnedRewrites });
      return;
    }

    // Serialize every storage frame behind one memoized import. Correlation
    // state lives in that cold module, and arrival order must survive its
    // first fetch just as it survives every later dispatch.
    const receivedEpoch = storageEpoch();
    storageFrameQueue = (storageFrameQueue ?? import("../../lib/storageProtocol")).then((module) => {
      const decision = module.validateStorageFrame(msg, receivedEpoch);
      if (!decision) return module;
      if (decision.retention) {
        if (decision.retention.usageComplete === false) {
          const previous = get().retention;
          set({
            retention: {
              ...decision.retention,
              sessionCount: previous?.sessionCount ?? null,
              totalBytes: previous?.totalBytes ?? null,
            },
          });
        } else {
          set({ retention: decision.retention });
        }
      }
      if (decision.retentionPreview) set({ retentionPreview: decision.retentionPreview });
      if (decision.compactionPreview) {
        set({
          storageCompactionPreview: decision.compactionPreview,
          storageCompactionResult: null,
        });
      }
      if (decision.clear === "retention") set({ retentionPreview: null });
      if (decision.clear === "compaction") set({ storageCompactionPreview: null });
      if (decision.compaction) set({ storageCompactionResult: decision.compaction });
      if (decision.purge) {
        const current = get().purge;
        if (current?.sessionId === decision.purge.sessionId) {
          if (decision.purge.kind === "preview" && current.phase === "previewing") {
            set({
              purge: {
                phase: "confirm",
                sessionId: decision.purge.sessionId,
                previewId: decision.purge.previewId,
                report: decision.purge.report,
                reason: null,
              },
            });
          } else if (decision.purge.kind === "done" && current.phase === "deleting") {
            set({
              purge: {
                phase: "done",
                sessionId: decision.purge.sessionId,
                previewId: null,
                report: decision.purge.report,
                reason: null,
              },
            });
          } else if (decision.purge.kind === "error") {
            set({
              purge: {
                ...current,
                phase: "refused",
                previewId: null,
                reason: decision.purge.reason,
              },
            });
          }
        }
      }
      return module;
    }).catch(() => {
      set({ retentionPreview: null, storageCompactionPreview: null, purge: null });
      return import("../../lib/storageProtocol");
    });

  },

  resetStorageEpoch: () => {
    const update = get().dictionaryUpdate;
    if (update && "requestId" in update) get().expireDictionaryUpdate(update.requestId);
    storageFrameQueue = (storageFrameQueue ?? import("../../lib/storageProtocol")).then((module) => {
      module.synchronizeStorageEpoch();
      return module;
    }).catch(() => import("../../lib/storageProtocol").then((module) => {
      module.synchronizeStorageEpoch();
      return module;
    }));
  },

  dismissRetentionPreview: () => set({ retentionPreview: null }),
  dismissStorageCompactionPreview: () => set({ storageCompactionPreview: null }),
  clearStorageCompactionResult: () => set({ storageCompactionResult: null }),
});
