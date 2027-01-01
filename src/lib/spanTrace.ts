/**
 * CM.005 / M0.011 / E0aM.009 — the HUD's two stages of the
 * `capture_to_render` span defined in `eval/harness/trace.py`.
 *
 * The span asks one question: did ONE trace ID, derived from a protocol-v3
 * audio frame's own identity, reach a render paint opportunity? Seven of its nine
 * stages are emitted by the capture helper and the sidecar. The last two —
 * `ui_message_received` and `ui_render_committed` — can only be emitted here,
 * inside the frontend that receives the message and updates the line,
 * which is why they live in production code rather than in a test harness.
 *
 * Cost when disabled (i.e. always, in a real meeting): `sink` is null, so both
 * emitters are a module-scoped null check. Nothing is allocated, nothing is
 * enumerated, and `SidecarMessage.trace_ids` is simply absent.
 *
 * The sink receives the EVENT half of a trace record only. Wrapping it in the
 * versioned envelope (boot id, process instance, sequence, loss counter,
 * sampling) is the harness's job — the HUD has no way to read a kernel boot
 * id, and inventing one would let two boots' records be stitched together.
 */

export type UiSpanStage = "ui_message_received" | "ui_render_committed";

export interface UiSpanStageEvent {
  event: "span_stage";
  span: "capture_to_render";
  span_schema_version: 1;
  trace_id: string;
  span_stage: UiSpanStage;
  process_role: "app_frontend";
}

/** Renderer Performance clock only. Correlation with hardware clocks is separate. */
export interface UiSpanClock {
  renderer_time_origin_ms: number;
  renderer_elapsed_ms: number;
}

export type UiSpanSink = (event: UiSpanStageEvent, clock: UiSpanClock) => void;

const TRACE_ID_PATTERN = /^cr1-[0-9a-f]{32}$/;

let sink: UiSpanSink | null = null;
let emitted: Set<string> | null = null;
let sinkGeneration = 0;

/**
 * Install (or remove, with null) the span-trace sink. Only the eval harness
 * ever calls this; the packaged app never does, so tracing stays off.
 */
export function setUiSpanSink(next: UiSpanSink | null): void {
  sinkGeneration += 1;
  sink = next;
  emitted = next === null ? null : new Set<string>();
}

export function uiSpanTracingEnabled(): boolean {
  return sink !== null;
}

/**
 * Emit one span stage per trace ID carried by a sidecar message.
 *
 * A stage is recorded at its FIRST occurrence for a given trace ID: a single
 * utterance legitimately re-broadcasts (`confirmed` then `translation`), while
 * the span contract counts each stage once and fails closed on duplicates.
 * A malformed trace ID is dropped rather than forwarded — the validator would
 * reject it anyway, and a silently-mangled ID is worse than a missing stage.
 */
export function emitUiSpanStage(
  stage: UiSpanStage,
  traceIds: readonly string[] | undefined
): void {
  if (sink === null || emitted === null || traceIds === undefined) return;
  if (stage === "ui_render_committed" && typeof requestAnimationFrame !== "function") return;
  for (const traceId of traceIds) {
    if (typeof traceId !== "string" || !TRACE_ID_PATTERN.test(traceId)) continue;
    const key = `${stage}:${traceId}`;
    if (emitted.has(key)) continue;
    emitted.add(key);
    const event: UiSpanStageEvent = {
      event: "span_stage",
      span: "capture_to_render",
      span_schema_version: 1,
      trace_id: traceId,
      span_stage: stage,
      process_role: "app_frontend",
    };
    if (stage === "ui_render_committed") {
      // The store update precedes React's DOM commit. Two frame callbacks
      // allow a paint opportunity between them, without claiming an observed
      // compositor presentation or comparing unrelated clock origins.
      const generation = sinkGeneration;
      requestAnimationFrame(() => {
        if (generation !== sinkGeneration) return;
        requestAnimationFrame(() => {
          if (generation === sinkGeneration) sink?.(event, {
            renderer_time_origin_ms: performance.timeOrigin,
            renderer_elapsed_ms: performance.now(),
          });
        });
      });
    } else {
      sink(event, {
        renderer_time_origin_ms: performance.timeOrigin,
        renderer_elapsed_ms: performance.now(),
      });
    }
  }
}
