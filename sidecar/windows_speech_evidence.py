"""Windows finalize: may a near-silent span's decode become a transcript line?"""
import vad_silero

# Silero's own default. The live threshold (0.3) credited 0.52 s of speech to a
# near-silent span (peak -52 dBFS) whose decode was an invented sentence.
THRESHOLD = 0.5
# Peak floor for closing a range as silent. Silero misses very quiet speech: at
# -50 dBFS it closed 8 of 96 short public/TTS cases, at -60 all 96; at -61 none
# of them. In practice only digital near-silence is closed.
SILENT_PEAK = 10 ** (-61 / 20)
_gate = None


def no_speech_heard(audio) -> bool:
    """True only when a working detector hears nothing; no verdict is False."""
    global _gate
    if _gate is None:
        _gate = vad_silero.SileroSpeechGate(threshold=THRESHOLD)
    return _gate.available and _gate.speech_seconds(audio) == 0.0


def proven_silent(audio) -> bool:
    """No sample reaches the floor and the detector hears nothing.

    A peak under SILENT_PEAK also satisfies the shared `low_energy_silence`
    proof (no 30 ms frame at RMS 0.0032), which every ledger fold re-checks.
    """
    peak = float(abs(audio).max()) if len(audio) else 1.0
    return peak < SILENT_PEAK and no_speech_heard(audio)
