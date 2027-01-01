"""Bounded content-free timing diagnostics in the existing Unix wall clock."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import stat

MAX_BYTES = 5 * 1024 * 1024
NAME = 'latency_spans.jsonl'


def append_latency_span(directory, *, utterance_id, channel, eos_t, stt_done,
                        first_token_t, done_t, speech_end_t=None, capture_clock=None,
                        mt_wait_asr_ms=None, first_text_t=None):
    """Append under the caller's exact-session producer and operation leases.

    These inputs are existing time.time() values. They provide no hardware
    origin, monotonic-clock correlation or compositor-presentation evidence.
    """
    if (not all(hasattr(os, name) for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'O_NONBLOCK', 'geteuid'))
            or os.open not in os.supports_dir_fd):
        raise NotImplementedError('private directory-relative telemetry is unavailable')
    if type(utterance_id) is not int or utterance_id < 0 or type(channel) is not int or channel not in (1, 2):
        raise ValueError('numeric utterance and channel identity required')
    timings = [eos_t, stt_done, first_token_t, done_t]
    if speech_end_t is not None:
        timings.insert(0, speech_end_t)
    if (any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in timings)
            or timings != sorted(timings)):
        raise ValueError('finite ordered Unix wall-clock timings required')
    row = dict(schema_version=1, clock_domain='unix_wall_seconds', utterance_id=utterance_id,
               channel=channel, vad_eos_s=eos_t, asr_done_s=stt_done,
               mt_first_s=first_token_t, mt_final_s=done_t)
    if speech_end_t is not None:
        row['speech_end_s'] = speech_end_t
    if first_text_t is not None:
        # When the recognised source text first reached the screen (the early
        # caption); it precedes the translation but is not ordered against it.
        if type(first_text_t) not in (int, float) or not math.isfinite(first_text_t) or first_text_t < 0:
            raise ValueError('finite non-negative first_text_t required')
        row['first_text_s'] = first_text_t
    if mt_wait_asr_ms is not None:
        if type(mt_wait_asr_ms) not in (int, float) or not math.isfinite(mt_wait_asr_ms) or mt_wait_asr_ms < 0:
            raise ValueError('finite non-negative mt_wait_asr_ms required')
        row['mt_wait_asr_ms'] = mt_wait_asr_ms
    if capture_clock is not None:
        fields = {'capture_audio_end_sample', 'capture_audio_end_100ns', 'capture_stream_epoch'}
        if (type(capture_clock) is not dict or set(capture_clock) != fields
                or any(type(value) is not int or not 0 <= value < 2**64 for value in capture_clock.values())
                or capture_clock['capture_audio_end_100ns'] == 0):
            raise ValueError('exact numeric protocol capture coordinate required')
        row.update(capture_clock)
        row['capture_clock_domain'] = 'wasapi-qpc-100ns'
    payload = (json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if len(payload) > MAX_BYTES:
        raise ValueError('latency record exceeds rotation bound')
    descriptor = os.open(Path(directory), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    handle = None
    try:
        def private_file(info):
            if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or info.st_uid != os.geteuid() or info.st_mode & 0o077):
                raise OSError('latency diagnostic must be a private unique regular file')

        handle = os.open(NAME, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                         0o600, dir_fd=descriptor)
        info = os.fstat(handle)
        private_file(info)
        previous_size = info.st_size
        if info.st_size + len(payload) > MAX_BYTES:
            os.close(handle)
            handle = None
            try:
                backup = os.stat(NAME + '.1', dir_fd=descriptor, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                private_file(backup)
            os.replace(NAME, NAME + '.1', src_dir_fd=descriptor, dst_dir_fd=descriptor)
            handle = os.open(NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                             0o600, dir_fd=descriptor)
            previous_size = 0
        try:
            if os.write(handle, payload) != len(payload):
                raise OSError('incomplete latency diagnostic append')
        except OSError:
            os.ftruncate(handle, previous_size)
            raise
    finally:
        if handle is not None:
            os.close(handle)
        os.close(descriptor)
