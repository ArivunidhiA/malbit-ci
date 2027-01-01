import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Search, X } from "lucide-react";
import { useShallow } from "zustand/react/shallow";
import { useAppStore } from "../stores/appStore";
import {
  chunksForSession,
  copyRowText,
  filterChunks,
} from "../lib/transcript";
import { copyToClipboard } from "../lib/clipboard";
import { TranscriptRow, type SendCommand } from "./TranscriptRow";
import type { TranscriptChunk } from "../types";
import { uiMessage, uiText } from "../lib/uiLanguage";
import { useFlipRows } from "../hooks/useFlipRows";
import { CAPTION_SIZES } from "../lib/captionSize";

const SCROLL_THRESHOLD = 40;
// The store keeps far fewer rows today; this ceiling only bounds what a replay
// tool or a future store change can hand the panel. Only the rows near the
// viewport are ever in the DOM (see windowRange), so it can be generous.
const RECENT_TRANSCRIPT_ROW_LIMIT = 2000;

// Windowing. Short transcripts render in full; past WINDOW_MIN_ROWS only the
// rows near the viewport do, with a spacer standing in for the rest. Heights
// are measured once a row has been on screen; until then a row is estimated.
const WINDOW_MIN_ROWS = 80;
const WINDOW_MIN_RENDER = 40;
const ROW_ESTIMATE_PX = 72;
const ROW_GAP_PX = 12; // space-y-3 on the scroller
const OVERSCAN_PX = 800;

interface KeyedRow { id: string; key: string; draft: boolean; channel?: string; sessionId?: string }

/**
 * React keys for the visible rows. A row keeps its key for as long as its id
 * is on screen; and a confirmed line that replaces a draft (the store gives
 * them different ids) inherits the draft's key, so the same element carries
 * the line from draft to confirmed instead of being rebuilt. A later draft
 * that would reuse that key is given a fresh one.
 */
function assignRowKeys(
  chunks: readonly TranscriptChunk[],
  previous: readonly KeyedRow[],
  nextSuffix: () => number,
): KeyedRow[] {
  const byId = new Map(previous.map((row) => [row.id, row]));
  const present = new Set(chunks.map((chunk) => chunk.id));
  const used = new Set<string>();
  const out: Array<KeyedRow | null> = chunks.map((chunk) => {
    const kept = byId.get(chunk.id);
    if (!kept) return null;
    used.add(kept.key);
    return { ...kept, draft: Boolean(chunk.draft) };
  });
  const orphanDrafts = previous.filter((row) => row.draft && !present.has(row.id) && !used.has(row.key));
  chunks.forEach((chunk, index) => {
    if (out[index] || chunk.draft || !chunk.justReplacedDraft) return;
    const match = orphanDrafts.findIndex((draft) => draft.sessionId === chunk.sessionId
      && (!draft.channel || !chunk.channel || draft.channel === chunk.channel));
    if (match < 0) return;
    const [draft] = orphanDrafts.splice(match, 1);
    used.add(draft.key);
    out[index] = { id: chunk.id, key: draft.key, draft: false, channel: chunk.channel, sessionId: chunk.sessionId };
  });
  return chunks.map((chunk, index) => {
    const done = out[index];
    if (done) return done;
    let key = chunk.id;
    while (used.has(key)) key = `${chunk.id}~${nextSuffix()}`;
    used.add(key);
    return { id: chunk.id, key, draft: Boolean(chunk.draft), channel: chunk.channel, sessionId: chunk.sessionId };
  });
}

/** Which rows to render. `pinned` means the reader is following the newest line. */
function windowRange(
  rows: readonly TranscriptChunk[],
  heights: ReadonlyMap<string, number>,
  pinned: boolean,
  scrollTop: number,
  viewport: number,
): { start: number; end: number; before: number; after: number } {
  const n = rows.length;
  const size = (index: number) => (heights.get(rows[index].id) ?? ROW_ESTIMATE_PX) + ROW_GAP_PX;
  if (n <= WINDOW_MIN_ROWS) return { start: 0, end: n, before: 0, after: 0 };
  let start = 0;
  let end = n;
  if (pinned) {
    let covered = 0;
    start = n;
    while (start > 0 && (covered < viewport + OVERSCAN_PX || n - start < WINDOW_MIN_RENDER)) {
      start -= 1;
      covered += size(start);
    }
  } else {
    let offset = 0;
    start = n;
    for (let index = 0; index < n; index += 1) {
      const next = offset + size(index);
      if (next > scrollTop - OVERSCAN_PX) { start = index; break; }
      offset = next;
    }
    end = start;
    let covered = offset;
    while (end < n && (covered < scrollTop + viewport + OVERSCAN_PX || end - start < WINDOW_MIN_RENDER)) {
      covered += size(end);
      end += 1;
    }
    while (end - start < WINDOW_MIN_RENDER && start > 0) start -= 1;
  }
  let before = 0;
  for (let index = 0; index < start; index += 1) before += size(index);
  let after = 0;
  for (let index = end; index < n; index += 1) after += size(index);
  return { start, end, before, after };
}

function exportableRows(chunks: TranscriptChunk[]): TranscriptChunk[] {
  return chunks.filter((chunk) => !chunk.draft && Boolean(chunk.original?.trim()));
}

type TranscriptActionsProps = import("./TranscriptActions").TranscriptActionsProps;

function LazyTranscriptActions(props: TranscriptActionsProps) {
  const [Actions, setActions] = useState<typeof import("./TranscriptActions").TranscriptActions | null>(null);
  const [actionsFailed, setActionsFailed] = useState(false);
  const [loadAttempt, setLoadAttempt] = useState(0);
  useEffect(() => {
    let current = true;
    setActionsFailed(false);
    import("./TranscriptActions").then((module) => {
      if (current) setActions(() => module.TranscriptActions);
    }).catch(() => { if (current) setActionsFailed(true); });
    return () => { current = false; };
  }, [loadAttempt]);
  const t = (english: string, korean: string) => uiText(props.language, english, korean);
  return Actions ? <Actions {...props} />
    : actionsFailed ? <span role="alert"><button type="button" onClick={() => setLoadAttempt((value) => value + 1)}
      className="icon-button px-2 text-xs">
      {t("Transcript actions unavailable — retry", "대화록 작업을 불러오지 못했습니다 — 다시 시도")}
    </button></span> : <button type="button" disabled aria-busy="true" className="icon-button px-2 text-xs">
      {t("Loading transcript actions…", "대화록 작업 불러오는 중…")}
    </button>;
}

export function TranscriptPanel({ sendCommand }: { sendCommand?: SendCommand } = {}) {
  // 2026-08-06 audit (L-4): selector form, not a bare `useAppStore()` — see
  // the note in stores/appStore.ts. This is the one panel that genuinely has
  // to re-render for the transcript; what the selector buys is that it stops
  // re-rendering for everything else, the input meter above all.
  const {
    chunks: allChunks, hypothesis: liveHypothesis, hypothesisLang, settings,
    openItemUids, activeSessionId, viewedSessionId, isRecording, capturePending,
    transcriptTools, setTranscriptTools, speechNotIncluded,
  } = useAppStore(
    useShallow((s) => ({
      chunks: s.chunks, hypothesis: s.hypothesis, hypothesisLang: s.hypothesisLang,
      settings: s.settings, openItemUids: s.openItemUids,
      activeSessionId: s.activeSessionId, viewedSessionId: s.viewedSessionId,
      isRecording: s.isRecording, capturePending: s.capturePending,
      transcriptTools: s.transcriptTools, setTranscriptTools: s.setTranscriptTools,
      speechNotIncluded: s.speechNotIncluded,
    }))
  );
  const t = (english: string, korean: string) => uiText(settings.uiLanguage, english, korean);

  // 2026-08-08 audit (F-10): the meeting this panel is showing. `viewedSessionId`
  // wins because opening a past session for review is an explicit request to
  // look at THAT meeting — and the message gate deliberately admits its rows
  // into the same `chunks` array the live capture writes to, so without this
  // scoping the two are interleaved on screen with nothing to tell them apart.
  const shownSessionId = viewedSessionId ?? activeSessionId;
  const chunks = useMemo(
    () => chunksForSession(allChunks, shownSessionId),
    [allChunks, shownSessionId]
  );

  // 2026-08-08 audit (F-12): a hypothesis is a guess about a sentence somebody
  // is still saying. Once capture has stopped, nothing will confirm or correct
  // it — the store retracts it on `status:stopped`, and this is the render-side
  // half of the same rule, so a message the store never sees (or an old
  // sidecar that never sends `stopped`) cannot strand a partial caption on
  // screen after the meeting ended.
  const showingLiveMeeting = isRecording && shownSessionId === activeSessionId;
  const hypothesis = showingLiveMeeting ? liveHypothesis : "";
  const emptyTranscriptMessage = isRecording
    ? t("Listening…", "듣는 중…")
    : capturePending
      ? t("Starting…", "시작 중…")
      : t("Press Record to begin", "녹음을 눌러 시작");
  const [query, setQuery] = useState("");
  const [searchOpen, setSearchOpen] = useState(false);
  // While recording only live captions show; Search and Transcript options
  // live in the header "…" menu and appear here once chosen. A meeting that is
  // over (or never started) keeps its toolbar.
  const toolsVisible = !isRecording || transcriptTools !== null;
  useEffect(() => {
    if (transcriptTools === "search") setSearchOpen(true);
  }, [transcriptTools]);
  useEffect(() => {
    if (!isRecording) setTranscriptTools(null);
  }, [isRecording, setTranscriptTools]);
  const [showSourceText, setShowSourceText] = useState(true);
  // The row currently being corrected, if any. Exactly one at a time: two open
  // cards would push the transcript around twice and neither would be the
  // "one tap" this is meant to be.
  const [fixing, setFixing] = useState<string | null>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const previewRef = useRef<HTMLParagraphElement>(null);
  // Track whether the user is "stuck" to the bottom. We only auto-follow new
  // lines while this is true, so scrolling up to read history isn't yanked back.
  const stuckToBottom = useRef(true);
  // "Latest" pill: shown once the reader has left the bottom AND a newer line
  // has arrived since. `leftAtKey` is the newest row at the moment they left.
  const [showLatest, setShowLatest] = useState(false);
  const [jumpTick, setJumpTick] = useState(0);
  const leftAtKey = useRef<string | null>(null);
  const newestKey = useRef<string | null>(null);
  // Windowing bookkeeping: measured row heights, the last viewport seen, and
  // the range last rendered (so a scroll only re-renders when it changes).
  const rowHeights = useRef(new Map<string, number>());
  const viewport = useRef({ top: 0, height: 0 });
  const renderedRange = useRef({ start: 0, end: 0 });
  const rowsForScroll = useRef<TranscriptChunk[]>([]);
  const [, setWindowTick] = useState(0);
  const keyState = useRef<{ input: readonly TranscriptChunk[] | null; rows: KeyedRow[]; suffix: number }>(
    { input: null, rows: [], suffix: 0 });
  const seenRows = useRef<{ session: string | null; keys: Set<string> } | null>(null);

  const filtering = query.trim().length > 0;
  const sourceTextVisible = showSourceText || filtering;

  useLayoutEffect(() => {
    const preview = previewRef.current;
    if (preview) preview.scrollTop = preview.scrollHeight;
  }, [filtering, hypothesis]);

  // Layout effect so it still runs before the follow effect below (also a
  // layout effect), exactly as when both were passive.
  useLayoutEffect(() => {
    if (shownSessionId !== null) stuckToBottom.current = true;
    leftAtKey.current = null;
    if (showLatest) setShowLatest(false);
    if (query !== "") setQuery("");
    if (fixing !== null) setFixing(null);
    // Interaction state resets only when the displayed meeting changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [shownSessionId]);

  // The toolbar (and its clear button) only exists while there are chunks, so
  // drop any leftover query when the transcript is cleared — otherwise an
  // invisible filter would still apply when new lines arrive.
  useEffect(() => {
    if (chunks.length === 0) {
      setQuery("");
      // The row being corrected no longer exists; leaving the card mounted
      // would let a stale edit be committed against a line that is gone.
      setFixing(null);
    }
  }, [chunks.length]);

  const handleScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const atBottom = el.scrollTop + el.clientHeight >= el.scrollHeight - SCROLL_THRESHOLD;
    if (atBottom) {
      leftAtKey.current = null;
      setShowLatest(false);
    } else if (stuckToBottom.current) {
      leftAtKey.current = newestKey.current;
    }
    stuckToBottom.current = atBottom;
    viewport.current = { top: el.scrollTop, height: el.clientHeight };
    const next = windowRange(rowsForScroll.current, rowHeights.current, atBottom, el.scrollTop, el.clientHeight);
    if (next.start !== renderedRange.current.start || next.end !== renderedRange.current.end) {
      setWindowTick((tick) => tick + 1);
    }
  };

  const jumpToLatest = () => {
    stuckToBottom.current = true;
    leftAtKey.current = null;
    setShowLatest(false);
    setJumpTick((tick) => tick + 1);
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  };

  // 2026-07-26 (audit UI-05): "primary"/"secondary" here name the VISUAL
  // roles (large/prominent vs small/dim), not source-vs-translation — the
  // hierarchy swap below assigns translation -> primary, original ->
  // secondary, since the translation is the room's actual payload. "room"
  // is a new scale step for reading a translated line from 2-3m away.
  const captionSize = CAPTION_SIZES[settings.fontSize] ?? CAPTION_SIZES.small;
  const primarySize: string = captionSize.primary;
  const secondarySize: string = captionSize.secondary;

  // Render a large window so scrollback actually has content. Presentation mode
  // keeps a tighter window for a cleaner stage view; both stay scrollable.
  // Searching scans the bounded recent window, not just the smaller
  // presentation-mode slice currently rendered.
  const historyLimit = settings.mode === "presentation" ? 200 : RECENT_TRANSCRIPT_ROW_LIMIT;
  // `chunks` is intentionally only the store's recent in-memory display
  // window, not the durable meeting transcript. Defensively keep the same
  // 500-row ceiling here as well: tests, replay tools, and future store
  // refactors can otherwise hand this panel more rows than production does.
  const recentChunks = useMemo(
    () => chunks.slice(-RECENT_TRANSCRIPT_ROW_LIMIT),
    [chunks]
  );
  const displayChunks = useMemo(
    () => filtering ? filterChunks(recentChunks, query) : recentChunks.slice(-historyLimit),
    [filtering, recentChunks, query, historyLimit]
  );
  const exportChunks = useMemo(() => exportableRows(recentChunks), [recentChunks]);
  const copyChunks = useMemo(
    () => filtering ? exportableRows(displayChunks) : exportChunks,
    [filtering, displayChunks, exportChunks]
  );

  // Keys, window and entrance flags for the rows that are actually rendered.
  if (keyState.current.input !== displayChunks) {
    const rows = assignRowKeys(displayChunks, keyState.current.rows, () => (keyState.current.suffix += 1));
    keyState.current = { input: displayChunks, rows, suffix: keyState.current.suffix };
  }
  const rowKeys = keyState.current.rows;
  rowsForScroll.current = displayChunks;
  const newestId = displayChunks.length ? displayChunks[displayChunks.length - 1].id : null;
  newestKey.current = newestId;
  const range = windowRange(
    displayChunks, rowHeights.current, stuckToBottom.current,
    viewport.current.top, viewport.current.height,
  );
  renderedRange.current = { start: range.start, end: range.end };
  const visibleStart = range.start;
  const visibleEnd = range.end;

  // 2026-08-06 audit (F-4): the card lives inside the rendered row, so it is
  // gone the moment its row leaves the visible window — a search, or simply
  // enough new lines to push it past `historyLimit`. Keying the follow
  // suspension below off the ROW rather than off the `fixing` id means a
  // stale id can never silently freeze auto-scroll for the rest of a meeting
  // with no visible card to explain why.
  const fixingRow = fixing
    ? (displayChunks.find((chunk) => chunk.id === fixing) ?? null)
    : null;

  // A layout effect, not a passive one: the follow must land in the same frame
  // as the new row, or one frame paints the list un-scrolled and the whole
  // transcript visibly jumps before it settles.
  useLayoutEffect(() => {
    // Only snap to the bottom when the user is already following the latest
    // line — and never while a search filter is active (reading, not following).
    if (filtering) return;
    // Nor while a correction card is on screen. "One tap" means nothing if the
    // row slides upward the instant the next utterance lands; the follow
    // resumes (and catches up in one jump) on close.
    if (fixingRow) return;
    if (scrollRef.current && stuckToBottom.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [chunks, hypothesis, filtering, fixingRow, shownSessionId, jumpTick]);

  // Rows glide to their new place when one is added above or below them (or a
  // draft settles into a taller final line) instead of snapping.
  useFlipRows(scrollRef, [displayChunks, visibleStart, visibleEnd, primarySize, secondarySize, sourceTextVisible, fixingRow]);

  // A newer line has arrived while the reader is looking at older ones.
  useEffect(() => {
    if (!filtering && !stuckToBottom.current && newestKey.current !== leftAtKey.current) {
      setShowLatest(true);
    }
  }, [newestId, filtering]);

  // Remember what has been shown (so only genuinely new lines animate in) and
  // how tall each rendered row is (so the spacers stay honest).
  useLayoutEffect(() => {
    seenRows.current = { session: shownSessionId, keys: new Set(rowKeys.map((row) => row.key)) };
    const scroller = scrollRef.current;
    if (!scroller) return;
    scroller.querySelectorAll<HTMLElement>("[data-chunk-id]").forEach((el) => {
      const height = el.offsetHeight;
      if (height > 0) rowHeights.current.set(el.dataset.chunkId as string, height);
    });
    // Rows only change shape when their content, the window or the type size
    // does; measuring on every preview tick would force a layout each time.
  }, [displayChunks, rowKeys, visibleStart, visibleEnd, shownSessionId, primarySize, secondarySize, sourceTextVisible]);

  // 2026-08-06 audit (L-4): the three row callbacks are memoized because
  // TranscriptRow is memoized. A fresh closure per render would fail the
  // memo's shallow prop compare on all 500 rows and quietly restore the exact
  // cost the memo exists to remove — with nothing on screen to show for it.
  const handleCopyRow = useCallback(
    async (chunk: TranscriptChunk) => {
      // WP-H3: reader-first order on the clipboard, same as the live row.
      await copyToClipboard(copyRowText(chunk, settings.uiLanguage));
    },
    [settings.uiLanguage]
  );

  const handleToggleFix = useCallback((chunkId: string) => {
    setFixing((current) => (current === chunkId ? null : chunkId));
  }, []);

  const handleCloseFix = useCallback(() => setFixing(null), []);

  // One line plays at a time: opening another row's audio closes this one.
  // Tagged with its session so a session switch drops it without an effect.
  const [playingAudio, setPlayingAudio] = useState<{ session: string | null; id: string } | null>(null);
  const handleToggleAudio = useCallback((chunkId: string) => {
    setPlayingAudio((current) =>
      current?.session === shownSessionId && current.id === chunkId ? null : { session: shownSessionId, id: chunkId });
  }, [shownSessionId]);
  const playingAudioId = playingAudio?.session === shownSessionId ? playingAudio.id : null;

  // Membership test, not a scan per row: `openItemUids` grows with the meeting
  // and `displayChunks` is up to 500 long, so the naive form is a 500xN string
  // compare on every message.
  const openItemUidSet = useMemo(() => new Set(openItemUids), [openItemUids]);

  // Preview updates reuse the settled rows without repeating their memo comparisons.
  const transcriptRows = useMemo(
    () => displayChunks.slice(visibleStart, visibleEnd).map((chunk, offset) => {
      const keyed = rowKeys[visibleStart + offset];
      const seen = seenRows.current;
      return (
      <TranscriptRow
        key={keyed.key}
        enter={seen !== null && seen.session === shownSessionId && !seen.keys.has(keyed.key)}
        chunk={chunk}
        query={query}
        primarySize={primarySize}
        secondarySize={secondarySize}
        showSourceText={sourceTextVisible}
        // String(chunk.uid) compare: uids are opaque strings on the
        // wire, never coerced to a number.
        actionItem={chunk.uid != null && openItemUidSet.has(String(chunk.uid))}
        // This compact editor writes against the currently recording
        // session. Historical corrections use SessionReview's explicit
        // session-bound command instead of whichever recorder happens
        // to be current when a bare live correction arrives.
        sendCommand={isRecording ? sendCommand : undefined}
        fixing={fixing === chunk.id}
        onToggleFix={handleToggleFix}
        onCopy={handleCopyRow}
        onCloseFix={handleCloseFix}
        uiLanguage={settings.uiLanguage}
        // No per-line player while recording: live rows carry Copy and Fix only.
        audioSessionId={isRecording ? undefined : shownSessionId ?? undefined}
        audioActive={playingAudioId === chunk.id}
        onToggleAudio={handleToggleAudio}
      />
      );
    }),
    [displayChunks, rowKeys, visibleStart, visibleEnd, query, primarySize, secondarySize, sourceTextVisible, openItemUidSet,
      isRecording, sendCommand, fixing, handleToggleFix, handleCopyRow, handleCloseFix, settings.uiLanguage,
      shownSessionId, playingAudioId, handleToggleAudio]
  );

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      {chunks.length > 0 && toolsVisible && (
        <div className="no-drag flex items-center justify-end gap-2 px-4 py-1">
          {searchOpen || filtering ? (
            <>
              <Search size={12} className="shrink-0 text-white/60" aria-hidden />
              <input
                type="text"
                autoFocus={searchOpen && !filtering}
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    e.stopPropagation();
                    setQuery("");
                    setSearchOpen(false);
                  }
                }}
                placeholder={t("Search transcript…", "대화록 검색…")}
                aria-label={t("Search transcript", "대화록 검색")}
                spellCheck={false}
                className="min-w-0 flex-1 rounded bg-transparent text-xs text-white/80 placeholder:text-white/60 focus:outline-none focus-visible:ring-1 focus-visible:ring-white/40"
              />
              {filtering && (
                <span className="shrink-0 text-xs tabular-nums text-white/60">
                  {displayChunks.length}/{recentChunks.length}
                </span>
              )}
              <button
                type="button"
                onClick={() => { setQuery(""); setSearchOpen(false); }}
                title={t("Clear search (Esc)", "검색 지우기 (Esc)")}
                aria-label={t("Clear search", "검색 지우기")}
                className="icon-button shrink-0 text-white/50 transition-colors hover:text-white/80"
              >
                <X size={12} />
              </button>
            </>
          ) : (
            <button
              type="button"
              onClick={() => setSearchOpen(true)}
              title={t("Search transcript", "대화록 검색")}
              aria-label={t("Search transcript", "대화록 검색")}
              className="icon-button shrink-0 text-white/50 transition-colors hover:text-white/80"
            >
              <Search size={13} aria-hidden />
            </button>
          )}
          <LazyTranscriptActions key={shownSessionId ?? ""}
            copyChunks={copyChunks}
            exportChunks={exportChunks} filtering={filtering}
            language={settings.uiLanguage} sessionId={shownSessionId ?? ""}
            sourceTextVisible={sourceTextVisible}
            onToggleSource={() => setShowSourceText((visible) => !visible)} />
        </div>
      )}

      <div className="relative flex min-h-0 flex-1 flex-col">
      <div
        ref={scrollRef}
        onScroll={handleScroll}
        // F-23: this is a live caption surface, so it has to announce itself as
        // one. `role="log"` is the ARIA role for exactly this — an append-only
        // stream — and carries an implicit polite live region, so a screen
        // reader reads new lines as they land instead of only when the user
        // happens to navigate here. `aria-relevant="additions"` keeps the
        // in-place translation/revision updates from re-reading a whole line.
        role="log"
        aria-live="polite"
        aria-relevant="additions"
        aria-label={t("Live transcript", "실시간 대화록")}
        className="hud-scroll relative min-h-0 flex-1 space-y-3 overflow-y-auto px-4 py-4"
      >
        {range.before > 0 && <div aria-hidden style={{ height: range.before }} />}
        {transcriptRows}
        {range.after > 0 && <div aria-hidden style={{ height: range.after }} />}

        {/* 2026-07-25 (audit UI-03): the live hypothesis is actual caption
            content the room is reading in real time, not decoration — it
            needs to clear WCAG AA like every other informative string. */}
        {/* UI-02: carry the store's language onto the live line so
            :lang(ko) rules (no fake-oblique, keep-all wrapping) and screen
            readers both see Korean as Korean. Provisionality is conveyed by
            the dimmed ink alone — `italic` would shear Hangul glyphs. */}
        {!filtering && showingLiveMeeting && (
          <p
            ref={previewRef}
            lang={hypothesisLang || undefined}
            // F-23: the in-progress line is a status, not part of the log —
            // it is rewritten several times a second, and letting the log's
            // live region announce every revision would make the whole panel
            // unusable with a screen reader.
            role="status"
            aria-live="off"
            aria-hidden={!hypothesis || undefined}
            aria-label={t("In progress", "진행 중")}
            className={`${primarySize} h-[2lh] overflow-y-auto [scrollbar-width:none] select-text text-white/60 leading-relaxed`}
          >
            {hypothesis}
          </p>
        )}

        {filtering && displayChunks.length === 0 && (
          <div className="flex h-full items-center justify-center">
            <p className="text-sm text-white/60">{t("No matches for", "검색 결과 없음")}{settings.uiLanguage === "en" ? " " : " — "}“{query.trim()}”</p>
          </div>
        )}

        {chunks.length === 0 && !hypothesis && !speechNotIncluded && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center">
            <p className="text-white/60 text-sm">
              {emptyTranscriptMessage}
            </p>
          </div>
        )}
      </div>
      {showLatest && !filtering && (
        <button
          type="button"
          onClick={jumpToLatest}
          className="malbit-pill-enter no-drag absolute bottom-4 right-4 rounded-full border border-white/25 bg-black/85 px-3 py-1 text-xs font-medium text-white/90 shadow-lg shadow-black/50 transition-colors duration-press ease-press hover:bg-black hover:text-white"
        >
          {uiMessage(settings.uiLanguage, "plain.liveLatest")}
        </button>
      )}
      </div>
    </div>
  );
}
