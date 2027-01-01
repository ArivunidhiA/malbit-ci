#!/usr/bin/env python3
"""Require the one approved derivative wheel before dependency resolution."""

import hashlib
from pathlib import Path
import stat
import sys


def verify(path):
    path = Path(path)
    before = path.lstat()
    if (
        not stat.S_ISREG(before.st_mode)
        or before.st_nlink != 1
        or before.st_size != 2155017
        or path.name != "mlx_whisper-0.4.3+malbit.lazytime.1-py3-none-any.whl"
    ):
        raise ValueError("approved mlx-whisper artifact identity refused")
    if (
        hashlib.sha256(path.read_bytes()).hexdigest()
        != "24fc037a0adcf80cfc83363f17c19cdeaa03a1c3281b603175c52283ebd7e69c"
    ):
        raise ValueError("approved mlx-whisper artifact hash refused")
    after = path.lstat()
    fields = (
        "st_dev",
        "st_ino",
        "st_mode",
        "st_uid",
        "st_gid",
        "st_nlink",
        "st_size",
        "st_mtime_ns",
        "st_ctime_ns",
    )
    if any(getattr(after, key) != getattr(before, key) for key in fields):
        raise ValueError("approved mlx-whisper artifact generation changed")
    notice = path.with_name("LICENSE.upstream")
    if (
        not stat.S_ISREG(notice.lstat().st_mode)
        or notice.lstat().st_nlink != 1
        or hashlib.sha256(notice.read_bytes()).hexdigest()
        != "ccfab7ccb2ea306f71531c8ca77bb55507606cd90768b1e32b8b52ab5b48cf01"
    ):
        raise ValueError("approved upstream license notice refused")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify_mlx_whisper_wheel.py exact-wheel-path")
    verify(sys.argv[1])
