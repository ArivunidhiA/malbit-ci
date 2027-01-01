"""Project contiguous admitted PCM coordinates into protocol-v3 capture time.

No hardware-source assertion or conversion to Python/renderer clocks is made.
"""
from __future__ import annotations


def capture_audio_end(parts, end_sample):
    """Return an exact protocol coordinate, or omit any unproved mapping."""
    if type(end_sample) is not int or end_sample < 1:
        return None
    previous_end = None
    previous_frame = None
    for span, metadata, context_only in parts:
        if context_only:
            continue
        if (not isinstance(metadata, dict) or metadata.get('protocol') != 3
                or metadata.get('clock') != 'wasapi-qpc-100ns'
                or type(metadata.get('flags')) is not int or metadata['flags'] not in (0, 1)
                or type(metadata.get('canonical_frame_flags')) is not int
                or metadata['canonical_frame_flags'] not in (0, 1)
                or metadata.get('alignment_prepend_samples') != 0
                or metadata.get('alignment_drop_samples') != 0):
            return None
        fields = ('capture_time', 'stream_epoch', 'sequence', 'timeline_start_sample', 'canonical_frame_count')
        if any(type(metadata.get(key)) is not int or not 0 <= metadata[key] < 2**64 for key in fields):
            return None
        timestamp, epoch, sequence, origin, count = (metadata[key] for key in fields)
        if timestamp == 0 or not 1 <= count <= 16_000:
            return None
        start, end = span
        if (type(start) is not int or type(end) is not int or not origin <= start < end <= origin + count
                or (previous_end is not None and previous_end != start)):
            return None
        current_frame = (timestamp, epoch, sequence, origin, count)
        if previous_frame is not None and current_frame != previous_frame:
            prior_time, prior_epoch, prior_sequence, prior_origin, prior_count = previous_frame
            if (epoch != prior_epoch or sequence != prior_sequence + 1
                    or origin != prior_origin + prior_count
                    or timestamp < prior_time + prior_count * 625):
                return None
        if start < end_sample <= end:
            projected = timestamp + (end_sample - origin) * 625
            if projected >= 2**64:
                return None
            return dict(capture_audio_end_sample=end_sample, capture_audio_end_100ns=projected,
                        capture_stream_epoch=epoch)
        previous_end = end
        previous_frame = current_frame
    return None
