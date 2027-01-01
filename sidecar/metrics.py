"""Rolling end-to-end latency and content-free ASR disposition metrics."""

from collections import Counter, deque


def percentile(values, pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * pct
    lo = int(k)
    hi = min(lo + 1, len(ordered) - 1)
    frac = k - lo
    return ordered[lo] * (1 - frac) + ordered[hi] * frac


class LatencyMetrics:
    """Tracks per-stage durations (ms) over a sliding window.

    The original batch-pipeline stages (stt / mt_first / mt_total / e2e) keep
    their exact summary() keys so the frontend dashboard contract is unchanged.
    Phase 3 adds two streaming stages, recorded via dedicated methods so the
    batch record() signature stays backward-compatible:

    - commit_lag_ms:      audio-arrival -> first LocalAgreement committed token.
    - mt_commit_first_ms: first incremental clause enqueue -> first MT token.
    """

    def __init__(self, window: int = 50):
        self.stt = deque(maxlen=window)
        self.mt_first = deque(maxlen=window)
        self.mt_total = deque(maxlen=window)
        self.e2e = deque(maxlen=window)
        # Listener-perceived latency, measured from the VAD-derived physical
        # end of speech rather than from the later post-hangover finalize call.
        self.speech_end = deque(maxlen=window)
        self.commit_lag = deque(maxlen=window)
        self.mt_commit_first = deque(maxlen=window)
        self.audio_queue_age = deque(maxlen=window * 4)
        self.event_loop_lag = deque(maxlen=window * 4)
        # Session-lifetime counters (not sliding-window values). They contain
        # categorical reasons only, never transcript/model text.
        self.asr_cut_reasons: Counter[str] = Counter()
        self.asr_drop_reasons: Counter[str] = Counter()
        self.asr_final_count = 0
        self.asr_dropped_final_count = 0

    def record(
        self,
        stt_ms: float,
        mt_first_ms: float,
        mt_total_ms: float,
        e2e_ms: float,
        *,
        speech_end_ms: float | None = None,
    ):
        self.stt.append(stt_ms)
        self.mt_first.append(mt_first_ms)
        self.mt_total.append(mt_total_ms)
        self.e2e.append(e2e_ms)
        if speech_end_ms is not None:
            self.speech_end.append(speech_end_ms)

    def record_commit_lag(self, ms: float):
        self.commit_lag.append(ms)

    def record_mt_commit_first(self, ms: float):
        self.mt_commit_first.append(ms)

    def record_audio_queue_age(self, ms: float):
        self.audio_queue_age.append(max(0.0, ms))

    def record_event_loop_lag(self, ms: float):
        self.event_loop_lag.append(max(0.0, ms))

    def record_asr_final(self, cut_reason: str, *, drop_reason: str | None = None):
        self.asr_final_count += 1
        self.asr_cut_reasons[str(cut_reason or "unknown")] += 1
        if drop_reason:
            self.asr_dropped_final_count += 1
            self.asr_drop_reasons[str(drop_reason)] += 1

    def asr_diagnostic_summary(self) -> dict:
        return {
            "asr_final_count": self.asr_final_count,
            "asr_dropped_final_count": self.asr_dropped_final_count,
            "asr_cut_reason_counts": dict(sorted(self.asr_cut_reasons.items())),
            "asr_drop_reason_counts": dict(sorted(self.asr_drop_reasons.items())),
        }

    def reset(self) -> None:
        for field in (
            self.stt, self.mt_first, self.mt_total, self.e2e, self.speech_end,
            self.commit_lag, self.mt_commit_first,
            self.audio_queue_age, self.event_loop_lag,
        ):
            field.clear()
        self.asr_cut_reasons.clear()
        self.asr_drop_reasons.clear()
        self.asr_final_count = 0
        self.asr_dropped_final_count = 0

    def summary(self) -> dict:
        speech_end_count = len(self.speech_end)
        return {
            "stt_p50": round(percentile(self.stt, 0.5)),
            "stt_p95": round(percentile(self.stt, 0.95)),
            "mt_first_p50": round(percentile(self.mt_first, 0.5)),
            "mt_total_p50": round(percentile(self.mt_total, 0.5)),
            "e2e_p50": round(percentile(self.e2e, 0.5)),
            "e2e_p95": round(percentile(self.e2e, 0.95)),
            # Missing dated speech is UNKNOWN, never zero latency. A meeting
            # made only of stop-flush/cap/backlog rows must not look perfect
            # on the headline listener-perceived latency bar.
            "speech_end_p50": (
                round(percentile(self.speech_end, 0.5))
                if speech_end_count
                else None
            ),
            "speech_end_p95": (
                round(percentile(self.speech_end, 0.95))
                if speech_end_count
                else None
            ),
            "speech_end_count": speech_end_count,
            "count": len(self.e2e),
            # Streaming stages (Phase 3). Extra keys; existing keys above are
            # untouched so the dashboard keeps working.
            "commit_lag_p50": round(percentile(self.commit_lag, 0.5)),
            "commit_lag_p95": round(percentile(self.commit_lag, 0.95)),
            "mt_commit_first_p50": round(percentile(self.mt_commit_first, 0.5)),
            "mt_commit_first_p95": round(percentile(self.mt_commit_first, 0.95)),
            "audio_queue_age_p99": round(percentile(self.audio_queue_age, 0.99)),
            "event_loop_lag_p99": round(percentile(self.event_loop_lag, 0.99)),
            **self.asr_diagnostic_summary(),
        }


def channel_summaries(
    mic: LatencyMetrics,
    system: LatencyMetrics | None,
) -> dict:
    """Return explicit mic/system/combined metrics without averaging percentiles."""
    combined = LatencyMetrics(
        window=max(
            mic.e2e.maxlen or 50,
            system.e2e.maxlen if system is not None and system.e2e.maxlen else 0,
            50,
        ) * 2
    )
    fields = (
        "stt", "mt_first", "mt_total", "e2e", "speech_end", "commit_lag",
        "mt_commit_first", "audio_queue_age", "event_loop_lag",
    )
    for field in fields:
        target = getattr(combined, field)
        target.extend(getattr(mic, field))
        if system is not None:
            target.extend(getattr(system, field))
    combined.asr_cut_reasons.update(mic.asr_cut_reasons)
    combined.asr_drop_reasons.update(mic.asr_drop_reasons)
    combined.asr_final_count = mic.asr_final_count
    combined.asr_dropped_final_count = mic.asr_dropped_final_count
    if system is not None:
        combined.asr_cut_reasons.update(system.asr_cut_reasons)
        combined.asr_drop_reasons.update(system.asr_drop_reasons)
        combined.asr_final_count += system.asr_final_count
        combined.asr_dropped_final_count += system.asr_dropped_final_count
    empty = LatencyMetrics().summary()
    return {
        "mic": {"active": True, **mic.summary()},
        "system": {
            "active": system is not None,
            **(system.summary() if system is not None else empty),
        },
        "combined": {
            "active": True,
            **combined.summary(),
        },
    }
