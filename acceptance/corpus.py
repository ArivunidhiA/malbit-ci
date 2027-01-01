"""Stage deterministic mixed-speech and non-speech inputs without playback."""

import json
import re

import numpy as np
import pyarrow.parquet as parquet
import soundfile

from acceptance.inputs import InputClip, convert_replay_wav


SWITCH_LEVELS = ("word", "phrase", "sentence")


def stage_extended_inputs(directory, hike, noise_files, *, complete_hike=False):
    selected = {level: [] for level in SWITCH_LEVELS}
    columns = ("sample_id", "cs_level", "text_normalized", "text_pier_labeled", "loanwords", "audio")
    for batch in parquet.ParquetFile(hike).iter_batches(batch_size=16, columns=columns):
        for row in batch.to_pylist():
            level = row["cs_level"]
            if level not in selected:
                raise ValueError("HiKE input has an unknown switching level")
            if complete_hike:
                selected[level].append(row)
            elif not selected[level] or row["sample_id"] < selected[level][0]["sample_id"]:
                selected[level] = [row]
    if not all(selected.values()):
        raise ValueError("HiKE input lacks a required switching level")

    clips = []
    for level, rows in selected.items():
        for row in sorted(rows, key=lambda row: row["sample_id"]):
            if not re.fullmatch(r"[A-Za-z0-9-]+", row["sample_id"]):
                raise ValueError("unexpected HiKE sample identifier")
            path = directory / f"hike-{level}-{row['sample_id']}.wav"
            convert_replay_wav(row["audio"]["bytes"], path)
            clips.append(InputClip(
                path, "ko-en", row["text_normalized"], (), kind="mixed",
                pier_reference=row["text_pier_labeled"],
                loanwords=tuple((word["Korean"], word["English"]) for word in json.loads(row["loanwords"])),
            ))
    for source in noise_files:
        path = directory / f"esc10-{source.stem}.wav"
        convert_replay_wav(source, path)
        clips.append(InputClip(path, "en-ko", "", (), kind="noise"))
    path = directory / "digital-silence.wav"
    soundfile.write(path, np.zeros(80000, dtype=np.int16), 16000, subtype="PCM_16")
    clips.append(InputClip(path, "en-ko", "", (), kind="noise"))
    return clips
