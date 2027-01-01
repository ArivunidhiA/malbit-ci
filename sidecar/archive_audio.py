"""Select and read canonical audio for archived-session processing."""
import json
from pathlib import Path


# The capture clock stores mono 16 kHz PCM.
FINALIZE_SAMPLE_RATE = 16_000
FINALIZE_PAD_SECONDS = 0.3


def _recorded_channels(session: Path) -> set[str]:
    """Best-effort channel inventory from the durable session record."""
    try:
        state = json.loads((session / "session.json").read_text(encoding="utf-8"))
        counts = state.get("channel_sample_counts") or {}
        if isinstance(counts, dict):
            return {
                channel
                for channel in ("mic", "system")
                if isinstance(counts.get(channel), int)
                and not isinstance(counts.get(channel), bool)
                and counts[channel] > 0
            }
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, AttributeError):
        pass
    return set()


def channel_audio_path(session: Path, channel: str) -> Path | None:
    """Resolve authoritative audio without substituting a dual-channel mix.

    PCM remains first choice.  A verified compaction may remove it after all
    post-jobs finish, so the channel's lossless WAV is the second choice.  The
    mixed ``audio.wav`` is safe only for a proven single-stream session (or an
    old session with no channel ledger and no evidence of another channel).
    """
    pcm_path = session / f"{channel}.pcm"
    if pcm_path.is_file() and not pcm_path.is_symlink():
        return pcm_path
    channel_wav = session / f"{channel}.wav"
    if channel_wav.is_file() and not channel_wav.is_symlink():
        return channel_wav

    mixed = session / "audio.wav"
    if not mixed.is_file() or mixed.is_symlink():
        return None
    recorded = _recorded_channels(session)
    if recorded:
        return mixed if recorded == {channel} else None
    other = "system" if channel == "mic" else "mic"
    if any((session / f"{other}{suffix}").exists() for suffix in (".pcm", ".wav")):
        return None
    return mixed


def load_audio_slice(
    session: Path,
    channel: str,
    start_sec: float,
    end_sec: float,
    pad_sec: float = FINALIZE_PAD_SECONDS,
    sample_rate: int = FINALIZE_SAMPLE_RATE,
    *,
    start_sample_exact: int | None = None,
    end_sample_exact: int | None = None,
):
    """Read one padded [start_sec, end_sec] slice of canonical session audio
    as float32 in [-1, 1] — the format StreamingSTT.utterance expects.
    Prefers the channel's own crash-safe ``.pcm``; falls back to that channel's
    lossless WAV after verified compaction.  The mixed ``audio.wav`` is used
    only when the durable record proves this was a single-stream session."""
    import numpy as np

    audio_path = channel_audio_path(session, channel)
    if audio_path is None:
        return None
    if audio_path.suffix == ".pcm":
        total_samples = audio_path.stat().st_size // 2
        pad_samples = max(0, int(pad_sec * sample_rate))
        start_sample = max(
            0,
            int(start_sample_exact) - pad_samples
            if start_sample_exact is not None
            else int((start_sec - pad_sec) * sample_rate),
        )
        end_sample = min(
            total_samples,
            int(end_sample_exact) + pad_samples
            if end_sample_exact is not None
            else int((end_sec + pad_sec) * sample_rate),
        )
        if end_sample <= start_sample:
            return None
        with audio_path.open("rb") as handle:
            handle.seek(start_sample * 2)
            raw = handle.read((end_sample - start_sample) * 2)
        if not raw:
            return None
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0

    import wave as _wave

    with _wave.open(str(audio_path), "rb") as handle:
        if (
            handle.getnchannels() != 1
            or handle.getsampwidth() != 2
            or handle.getframerate() != sample_rate
            or handle.getcomptype() != "NONE"
        ):
            raise RuntimeError("canonical WAV must be mono 16-bit PCM at 16 kHz")
        total_samples = handle.getnframes()
        pad_samples = max(0, int(pad_sec * sample_rate))
        start_sample = max(
            0,
            int(start_sample_exact) - pad_samples
            if start_sample_exact is not None
            else int((start_sec - pad_sec) * sample_rate),
        )
        end_sample = min(
            total_samples,
            int(end_sample_exact) + pad_samples
            if end_sample_exact is not None
            else int((end_sec + pad_sec) * sample_rate),
        )
        if end_sample <= start_sample:
            return None
        handle.setpos(start_sample)
        raw = handle.readframes(end_sample - start_sample)
    if not raw:
        return None
    return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
