import type { StateCreator } from "zustand";
import type { AppState } from "../types";

export const DEFAULT_KNOWLEDGE_PROJECT_ID = "default";

export interface KnowledgeProject {
  projectId: string;
  instructions: string;
  updatedAt: number;
}

export interface KnowledgeSource {
  sourceId: string;
  projectId: string;
  title: string;
  originalFilename: string;
  extension: string;
  sizeBytes: number;
  segmentCount: number;
  importedAt: number;
  ready: boolean;
}

export interface KnowledgeHealth {
  ready: boolean;
  sources: number;
  corruptSources: number;
  networkRequired: boolean;
  parsers: Record<string, "available" | "unavailable" | string>;
}

export interface ResolvedKnowledgeSource {
  requestId: string;
  clientSessionId: string;
  projectId: string;
  sourceId: string;
  segmentId: string;
  path: string;
}

export interface PendingKnowledgeResolve {
  requestId: string;
  clientSessionId: string;
  projectId: string;
  sourceId: string;
  segmentId: string;
}

export interface KnowledgeSlice {
  knowledgeProjects: KnowledgeProject[];
  knowledgeInstructionDrafts: Map<string, string>;
  setKnowledgeInstructionDraft: (projectId: string, instructions: string) => void;
  knowledgeSources: KnowledgeSource[];
  knowledgeHealth: KnowledgeHealth | null;
  resolvedKnowledgeSource: ResolvedKnowledgeSource | null;
  pendingKnowledgeResolve: PendingKnowledgeResolve | null;
  knowledgeResolveError: string | null;
  knowledgeResolveErrorSessionId: string | null;
  knowledgeBusy: boolean;
  /** Number of mutation replies still owed. Read-only list/health traffic must
   * never clear this while a multi-file import is draining. */
  knowledgePendingMutations: number;
  knowledgeNotice: string | null;
  knowledgeError: string | null;

  knowledgeStarted: (count?: number) => void;
  knowledgeResolveStarted: (request: PendingKnowledgeResolve) => void;
  clearKnowledgeResolve: (clientSessionId?: string) => void;
  applyKnowledgeMessage: (msg: Record<string, unknown>) => void;
  knowledgeFailed: (
    message: string,
    deferred?: boolean,
    cmd?: string,
    requestId?: string,
    clientSessionId?: string,
  ) => void;
  clearKnowledgeNotice: () => void;
  clearResolvedKnowledgeSource: () => void;
}

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value)
    ? value as Record<string, unknown>
    : {};
}

function finiteNumber(value: unknown): number {
  return typeof value === "number" && Number.isFinite(value) ? value : 0;
}

function parseProject(value: unknown): KnowledgeProject | null {
  const row = record(value);
  if (typeof row.project_id !== "string" || !row.project_id) return null;
  return {
    projectId: row.project_id,
    instructions: typeof row.instructions === "string" ? row.instructions : "",
    updatedAt: finiteNumber(row.updated_at),
  };
}

function parseSource(value: unknown): KnowledgeSource | null {
  const row = record(value);
  if (
    typeof row.source_id !== "string" || !row.source_id
    || typeof row.project_id !== "string" || !row.project_id
  ) return null;
  return {
    sourceId: row.source_id,
    projectId: row.project_id,
    title: typeof row.title === "string" && row.title
      ? row.title
      : typeof row.original_filename === "string" ? row.original_filename : "Document",
    originalFilename: typeof row.original_filename === "string" ? row.original_filename : "",
    extension: typeof row.extension === "string" ? row.extension : "",
    sizeBytes: finiteNumber(row.size_bytes),
    segmentCount: finiteNumber(row.segment_count),
    importedAt: finiteNumber(row.imported_at),
    ready: row.status === "ready",
  };
}

function parseHealth(value: unknown): KnowledgeHealth {
  const row = record(value);
  const parsers = Object.fromEntries(
    Object.entries(record(row.parsers)).flatMap(([extension, state]) =>
      typeof state === "string" ? [[extension, state]] : []),
  );
  return {
    ready: row.ready === true,
    sources: finiteNumber(row.sources),
    corruptSources: finiteNumber(row.corrupt_sources),
    networkRequired: row.network_required === true,
    parsers,
  };
}

function upsertBy<T>(rows: T[], next: T, key: (row: T) => string): T[] {
  const id = key(next);
  return [...rows.filter((row) => key(row) !== id), next];
}

export const createKnowledgeSlice: StateCreator<AppState, [], [], KnowledgeSlice> = (set, get) => ({
  knowledgeProjects: [],
  knowledgeInstructionDrafts: new Map(),
  setKnowledgeInstructionDraft: (projectId, instructions) => set((state) => ({
    knowledgeInstructionDrafts: new Map(state.knowledgeInstructionDrafts).set(projectId, instructions),
  })),
  knowledgeSources: [],
  knowledgeHealth: null,
  resolvedKnowledgeSource: null,
  pendingKnowledgeResolve: null,
  knowledgeResolveError: null,
  knowledgeResolveErrorSessionId: null,
  knowledgeBusy: false,
  knowledgePendingMutations: 0,
  knowledgeNotice: null,
  knowledgeError: null,

  knowledgeStarted: (count = 1) => set((state) => {
    const added = Number.isSafeInteger(count) && count > 0 ? count : 1;
    return {
      knowledgePendingMutations: state.knowledgePendingMutations + added,
      knowledgeBusy: true,
      knowledgeNotice: null,
      knowledgeError: null,
    };
  }),

  knowledgeResolveStarted: (request) => set({
    pendingKnowledgeResolve: request,
    resolvedKnowledgeSource: null,
    knowledgeResolveError: null,
    knowledgeResolveErrorSessionId: null,
  }),

  clearKnowledgeResolve: (clientSessionId) => set((state) => {
    if (
      clientSessionId
      && state.pendingKnowledgeResolve?.clientSessionId !== clientSessionId
      && state.resolvedKnowledgeSource?.clientSessionId !== clientSessionId
      && state.knowledgeResolveErrorSessionId !== clientSessionId
    ) return {};
    return {
      pendingKnowledgeResolve: null,
      resolvedKnowledgeSource: null,
      knowledgeResolveError: null,
      knowledgeResolveErrorSessionId: null,
    };
  }),

  applyKnowledgeMessage: (msg) => {
    if (msg.type === "knowledge_sources") {
      const projects = Array.isArray(msg.projects)
        ? msg.projects.map(parseProject).filter((row): row is KnowledgeProject => row !== null)
        : [];
      const sources = Array.isArray(msg.sources)
        ? msg.sources.map(parseSource).filter((row): row is KnowledgeSource => row !== null)
        : [];
      set((state) => ({
        knowledgeProjects: projects, knowledgeSources: sources,
        knowledgeInstructionDrafts: new Map(
          Array.from(state.knowledgeInstructionDrafts).filter(([projectId]) => {
            const previous = state.knowledgeProjects.find((project) => project.projectId === projectId);
            const incoming = projects.find((project) => project.projectId === projectId);
            return incoming && incoming.instructions === (previous?.instructions ?? "");
          }),
        ),
      }));
      return;
    }

    if (msg.type === "knowledge_imported") {
      const source = parseSource(msg.source);
      if (!source) {
        set((state) => {
          const pending = Math.max(0, state.knowledgePendingMutations - 1);
          return { knowledgePendingMutations: pending, knowledgeBusy: pending > 0,
            knowledgeError: "Document record unreadable" };
        });
        return;
      }
      set((state) => {
        const sources = upsertBy(state.knowledgeSources, source, (row) => row.sourceId);
        const pending = Math.max(0, state.knowledgePendingMutations - 1);
        return {
          knowledgeSources: sources,
          knowledgeHealth: state.knowledgeHealth
            ? { ...state.knowledgeHealth, sources: sources.length }
            : state.knowledgeHealth,
          knowledgePendingMutations: pending,
          knowledgeBusy: pending > 0,
          knowledgeError: null,
          knowledgeNotice: `${source.title} added`,
        };
      });
      return;
    }

    if (msg.type === "knowledge_project") {
      const project = parseProject(msg.project);
      if (!project) {
        set((state) => {
          const pending = Math.max(0, state.knowledgePendingMutations - 1);
          return { knowledgePendingMutations: pending, knowledgeBusy: pending > 0,
            knowledgeError: "Malbit could not read the saved instructions." };
        });
        return;
      }
      set((state) => {
        const pending = Math.max(0, state.knowledgePendingMutations - 1);
        return {
          knowledgeProjects: upsertBy(state.knowledgeProjects, project, (row) => row.projectId),
          knowledgeInstructionDrafts: new Map(
            Array.from(state.knowledgeInstructionDrafts).filter(([projectId]) => projectId !== project.projectId),
          ),
          knowledgePendingMutations: pending,
          knowledgeBusy: pending > 0,
          knowledgeError: null,
          knowledgeNotice: "Answer instructions saved",
        };
      });
      return;
    }

    if (msg.type === "knowledge_deleted") {
      const sourceId = typeof msg.source_id === "string" ? msg.source_id : "";
      set((state) => {
        const pending = Math.max(0, state.knowledgePendingMutations - 1);
        const sources = sourceId
          ? state.knowledgeSources.filter((source) => source.sourceId !== sourceId)
          : state.knowledgeSources;
        return {
          knowledgeSources: sources,
          knowledgeHealth: state.knowledgeHealth
            ? { ...state.knowledgeHealth, sources: sources.length }
            : state.knowledgeHealth,
          chatScope: sourceId ? {
            ...state.chatScope,
            sourceIds: (state.chatScope.sourceIds ?? []).filter((id) => id !== sourceId),
          } : state.chatScope,
          knowledgePendingMutations: pending,
          knowledgeBusy: pending > 0,
          knowledgeError: null,
          knowledgeNotice: msg.removed === true ? "Document removed" : "Document was already removed",
        };
      });
      return;
    }

    if (msg.type === "knowledge_health") {
      set({ knowledgeHealth: parseHealth(msg.health) });
      return;
    }

    if (msg.type === "knowledge_source_resolved") {
      const pending = get().pendingKnowledgeResolve;
      if (
        pending
        && get().showChat
        && !get().isRecording
        && !get().capturePending
        && msg.request_id === pending.requestId
        && msg.client_session_id === pending.clientSessionId
        && msg.project_id === pending.projectId
        && msg.source_id === pending.sourceId
        && msg.segment_id === pending.segmentId
        && typeof msg.path === "string" && msg.path
      ) {
        set({
          pendingKnowledgeResolve: null,
          knowledgeResolveError: null,
          knowledgeResolveErrorSessionId: null,
          resolvedKnowledgeSource: {
            requestId: pending.requestId,
            clientSessionId: pending.clientSessionId,
            projectId: msg.project_id,
            sourceId: msg.source_id,
            segmentId: typeof msg.segment_id === "string" ? msg.segment_id : "",
            path: msg.path,
          },
        });
      }
    }
  },

  knowledgeFailed: (message, deferred = false, cmd = "", requestId, clientSessionId) => set((state) => {
    if (cmd === "knowledge_resolve") {
      const pending = state.pendingKnowledgeResolve;
      if (
        !pending
        || requestId !== pending.requestId
        || clientSessionId !== pending.clientSessionId
      ) return {};
      return {
        pendingKnowledgeResolve: null,
        resolvedKnowledgeSource: null,
        knowledgeResolveError: deferred
          ? "Finish the meeting first"
          : message,
        knowledgeResolveErrorSessionId: pending.clientSessionId,
      };
    }
    const mutation = ["knowledge_import", "knowledge_delete", "knowledge_project_update"]
      .includes(cmd);
    const pending = mutation
      ? Math.max(0, state.knowledgePendingMutations - 1)
      : state.knowledgePendingMutations;
    return {
      knowledgePendingMutations: pending,
      knowledgeBusy: pending > 0,
      knowledgeNotice: null,
      knowledgeError: deferred
        ? "Finish the meeting first"
        : message,
    };
  }),

  clearKnowledgeNotice: () => set({ knowledgeNotice: null, knowledgeError: null }),
  clearResolvedKnowledgeSource: () => set({ resolvedKnowledgeSource: null }),
});
