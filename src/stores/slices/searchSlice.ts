import type { StateCreator } from "zustand";
import type { AppState } from "../types";

// P4 — search over the meeting archive.
//
// Three things about sidecar/search_index.py shape this slice, and none of
// them are optional:
//
// 1. THE CATALOG HOLDS NO MEETING TEXT. A `SearchHit` is a POINTER back into
//    a session folder — doc id, session id, project id, how many tokens
//    matched — and deliberately has no snippet field, so the catalog can
//    never quietly become the source of truth. This slice therefore stores
//    pointers and nothing that pretends to be transcript text.
//
// 2. THERE IS NO "SEARCH EVERYTHING". `search_index.Scope` has no
//    `everything()` and an empty scope is refused by the sidecar rather than
//    resolved into all sessions (P4.003). So `buildSearchRequest` returns
//    null on an empty scope instead of sending a scope-less query and letting
//    the UI look broken when the refusal comes back.
//
// 3. AN EXPANDED QUERY IS ONE THE USER DID NOT TYPE (P4.004). Every hit
//    carries the `Expansion` that found it, expansion can be turned off
//    wholesale, and individual glossary entries can be disabled by term. An
//    unexplained extra result is indistinguishable from a bug, and a user who
//    reads it as a bug stops trusting search altogether.
//
// A fourth rule is this slice's own: what is on screen is labelled with the
// query/scope/expansion settings THE RESULTS CAME FROM (`searchRun`), never
// with the current control state. Otherwise toggling the expansion switch
// while a search is in flight relabels results that did not run that way.

/** search_index.Expansion — the glossary entry that produced a hit. */
export interface SearchExpansion {
  source_term: string;
  expanded_term: string;
  /** "en->ko" or "ko->en". */
  direction: string;
}

/** search_index.SearchHit. A pointer into a session folder, not a result. */
export interface SearchHit {
  doc_id: string;
  session_id: string;
  project_id: string;
  matched_tokens: number;
  /** null when the user's own words found this hit. */
  expansion: SearchExpansion | null;
  /**
   * True when the sidecar said an expansion found this hit but did not name
   * it. Distinct from `expansion: null`, which means the user's own words
   * found it -- collapsing the two would tell the user their query matched
   * when a glossary term actually did.
   */
  expansionUnnamed: boolean;
}

export interface SearchScope {
  sessionIds: string[];
  projectIds: string[];
}

/** Exactly what a set of on-screen hits was produced by. */
export interface SearchRun {
  query: string;
  scope: SearchScope;
  expand: boolean;
  disabledExpansions: string[];
}

/** The `search_reindexed` payload. */
export interface SearchReindexStats {
  sessions: number;
  documents: number;
  postings: number;
  /** "rebuild" (whole catalog) or "incremental" (named sessions only). */
  mode: string;
}

export const emptySearchScope = (): SearchScope => ({
  sessionIds: [],
  projectIds: [],
});

export function searchScopeIsEmpty(scope: SearchScope): boolean {
  return scope.sessionIds.length === 0 && scope.projectIds.length === 0;
}

/**
 * "manifold → 매니폴드" — the glossary entry behind a hit, in one glance.
 *
 * The arrow direction is always source → expanded, so the user reads what
 * they typed on the left and what search ALSO looked for on the right,
 * regardless of which language they started in.
 */
export function expansionLabel(expansion: SearchExpansion): string {
  return `${expansion.source_term} → ${expansion.expanded_term}`;
}

/** Stable identity for one expansion, used as the disable key and React key. */
export function expansionKey(expansion: SearchExpansion): string {
  return expansion.source_term;
}

export function parseSearchHit(raw: unknown): SearchHit | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const row = raw as Record<string, unknown>;
  const docId = typeof row.doc_id === "string" ? row.doc_id : "";
  if (!docId) return null;
  const expansion = row.expansion;
  let parsedExpansion: SearchExpansion | null = null;
  if (typeof expansion === "object" && expansion !== null) {
    const e = expansion as Record<string, unknown>;
    const source = typeof e.source_term === "string" ? e.source_term : "";
    const expanded = typeof e.expanded_term === "string" ? e.expanded_term : "";
    // An expansion we cannot NAME still has to be VISIBLE as an expansion.
    // Silently folding it in with the user's own words is worse than an
    // unexplained result: it actively misattributes the hit, so the user has
    // no signal that a glossary term was involved at all. Drop the unusable
    // label, keep the fact, and let the grouping give it its own heading.
    if (source && expanded) {
      parsedExpansion = {
        source_term: source,
        expanded_term: expanded,
        direction: typeof e.direction === "string" ? e.direction : "",
      };
    }
  }
  return {
    doc_id: docId,
    session_id: typeof row.session_id === "string" ? row.session_id : "",
    project_id: typeof row.project_id === "string" ? row.project_id : "",
    matched_tokens:
      typeof row.matched_tokens === "number" && Number.isFinite(row.matched_tokens)
        ? row.matched_tokens
        : 0,
    expansion: parsedExpansion,
    expansionUnnamed:
      parsedExpansion === null &&
      typeof expansion === "object" &&
      expansion !== null,
  };
}

export interface HitGroup {
  /** null = found by the words the user actually typed, unless `unnamed`. */
  expansion: SearchExpansion | null;
  /** True for the group of hits an unnameable expansion found. */
  unnamed?: boolean;
  hits: SearchHit[];
}

/**
 * Split hits into "you asked for this" and one group per glossary expansion.
 *
 * Grouping rather than badging is the point: the user's own results come
 * first and unmixed, and everything the glossary added is under a heading
 * that says which entry added it and can be switched off from there.
 */
export function groupHitsByExpansion(hits: SearchHit[]): HitGroup[] {
  const direct: SearchHit[] = [];
  const unnamed: SearchHit[] = [];
  const byExpansion = new Map<string, HitGroup>();
  for (const hit of hits) {
    if (!hit.expansion) {
      (hit.expansionUnnamed ? unnamed : direct).push(hit);
      continue;
    }
    const key = expansionKey(hit.expansion);
    const group = byExpansion.get(key);
    if (group) group.hits.push(hit);
    else byExpansion.set(key, { expansion: hit.expansion, hits: [hit] });
  }
  const groups: HitGroup[] = [];
  if (direct.length > 0) groups.push({ expansion: null, hits: direct });
  if (unnamed.length > 0) {
    groups.push({ expansion: null, unnamed: true, hits: unnamed });
  }
  for (const key of [...byExpansion.keys()].sort()) {
    groups.push(byExpansion.get(key)!);
  }
  return groups;
}

export interface SearchSlice {
  searchQuery: string;
  searchScope: SearchScope;
  /** P4.004: glossary expansion is opt-OUT, so this starts on. */
  searchExpand: boolean;
  /** Individually switched-off glossary source terms. */
  disabledExpansions: string[];
  searchHits: SearchHit[];
  /** What the visible hits were actually produced by. Never the live controls. */
  searchRun: SearchRun | null;
  searchPending: boolean;
  searchError: string | null;
  searchReindex: SearchReindexStats | null;

  setSearchQuery: (query: string) => void;
  setSearchScope: (scope: SearchScope) => void;
  toggleSearchSession: (sessionId: string) => void;
  setSearchExpand: (on: boolean) => void;
  /** Switch one glossary entry off (or back on) by its source term. */
  toggleExpansion: (sourceTerm: string) => void;
  /** Why search cannot run right now, or null. */
  searchBlockedReason: () => string | null;
  /** The `search_query` payload, or null when it must not be sent. */
  buildSearchRequest: () => Record<string, unknown> | null;
  /** The `search_reindex` payload for the current scope. */
  buildReindexRequest: () => Record<string, unknown>;
  searchStarted: () => void;
  /**
   * A reindex is in flight. Deliberately NOT `searchStarted`: reindexing runs
   * no query, so stamping a new `searchRun` would relabel the hits already on
   * screen with a query that never ran against them.
   */
  reindexStarted: () => void;
  applySearchResults: (msg: unknown) => void;
  applySearchReindexed: (msg: unknown) => void;
  searchFailed: (message: string) => void;
}

export const createSearchSlice: StateCreator<AppState, [], [], SearchSlice> = (
  set,
  get,
) => ({
  searchQuery: "",
  searchScope: emptySearchScope(),
  searchExpand: true,
  disabledExpansions: [],
  searchHits: [],
  searchRun: null,
  searchPending: false,
  searchError: null,
  searchReindex: null,

  setSearchQuery: (query) => set({ searchQuery: query }),
  setSearchScope: (scope) => set({ searchScope: scope }),

  toggleSearchSession: (sessionId) =>
    set((state) => {
      const has = state.searchScope.sessionIds.includes(sessionId);
      return {
        searchScope: {
          ...state.searchScope,
          sessionIds: has
            ? state.searchScope.sessionIds.filter((id) => id !== sessionId)
            : [...state.searchScope.sessionIds, sessionId],
        },
      };
    }),

  setSearchExpand: (on) => set({ searchExpand: on }),

  toggleExpansion: (sourceTerm) =>
    set((state) => ({
      disabledExpansions: state.disabledExpansions.includes(sourceTerm)
        ? state.disabledExpansions.filter((t) => t !== sourceTerm)
        : [...state.disabledExpansions, sourceTerm],
    })),

  // Mirrors what the sidecar would refuse anyway. Doing the check here means
  // the UI can explain WHY the button is dead instead of firing a query that
  // comes back as `search_rejected` and reads like a malfunction.
  searchBlockedReason: () => {
    const { searchQuery, searchScope } = get();
    if (!searchQuery.trim()) return "Type something to search for.";
    if (searchScopeIsEmpty(searchScope)) {
      return "Pick a meeting or project first";
    }
    return null;
  },

  buildSearchRequest: () => {
    const state = get();
    if (state.searchBlockedReason() !== null) return null;
    return {
      type: "search_query",
      query: state.searchQuery,
      session_ids: state.searchScope.sessionIds,
      project_ids: state.searchScope.projectIds,
      expand: state.searchExpand,
      disabled_expansions: state.disabledExpansions,
    };
  },

  // Reindex is scoped the same way a query is: naming sessions takes the
  // sidecar's incremental per-document upsert, and an unscoped call is a full
  // rebuild — safe, because the catalog is derivable, but slow enough that
  // the difference belongs in the UI rather than as a surprise.
  buildReindexRequest: () => {
    const { searchScope } = get();
    const payload: Record<string, unknown> = { type: "search_reindex" };
    if (searchScope.sessionIds.length > 0) {
      payload.session_dirs = searchScope.sessionIds;
    }
    if (searchScope.projectIds.length === 1) {
      payload.project_id = searchScope.projectIds[0];
    }
    return payload;
  },

  searchStarted: () =>
    set((state) => ({
      searchPending: true,
      searchError: null,
      searchRun: {
        query: state.searchQuery,
        scope: {
          sessionIds: [...state.searchScope.sessionIds],
          projectIds: [...state.searchScope.projectIds],
        },
        expand: state.searchExpand,
        disabledExpansions: [...state.disabledExpansions],
      },
    })),

  reindexStarted: () => set({ searchPending: true, searchError: null }),

  applySearchResults: (msg) => {
    const row = (typeof msg === "object" && msg !== null ? msg : {}) as
      Record<string, unknown>;
    const scope = (typeof row.scope === "object" && row.scope !== null
      ? row.scope
      : {}) as Record<string, unknown>;
    const inFlight = get().searchRun;
    set({
      searchPending: false,
      searchError: null,
      searchHits: Array.isArray(row.hits)
        ? row.hits.map(parseSearchHit).filter((h): h is SearchHit => h !== null)
        : [],
      // The query and scope are taken from the SIDECAR's echo, not from the
      // local controls: if the two ever disagree, what ran is the truth and
      // the label has to say so.
      searchRun: {
        query: typeof row.query === "string" ? row.query : inFlight?.query ?? "",
        scope: {
          sessionIds: Array.isArray(scope.session_ids)
            ? scope.session_ids.filter((v): v is string => typeof v === "string")
            : inFlight?.scope.sessionIds ?? [],
          projectIds: Array.isArray(scope.project_ids)
            ? scope.project_ids.filter((v): v is string => typeof v === "string")
            : inFlight?.scope.projectIds ?? [],
        },
        expand: inFlight?.expand ?? false,
        disabledExpansions: inFlight?.disabledExpansions ?? [],
      },
    });
  },

  applySearchReindexed: (msg) => {
    const row = (typeof msg === "object" && msg !== null ? msg : {}) as
      Record<string, unknown>;
    const num = (value: unknown) =>
      typeof value === "number" && Number.isFinite(value) ? value : 0;
    set({
      searchPending: false,
      searchError: null,
      searchReindex: {
        sessions: num(row.sessions),
        documents: num(row.documents),
        postings: num(row.postings),
        mode: typeof row.mode === "string" ? row.mode : "",
      },
    });
  },

  // Hits are cleared rather than left on screen under a failure banner. Stale
  // results labelled with a query that did not run are the search equivalent
  // of the false "saved" P1.006 forbids.
  searchFailed: (message) =>
    set({
      searchPending: false,
      searchError: message,
      searchHits: [],
      searchRun: null,
    }),
});
