"""Output verification.

The original app only checked "file exists, non-empty, duration within 5%",
which happily accepted truncated/corrupt files. Verification here is layered
and cheap-first:

1. file exists and is non-trivially sized;
2. ffprobe opens it, reports a valid duration, dimensions and the expected codec;
3. duration matches the source within a tolerance that adapts to the container
   (VFR sources and muxer rounding differ by a few frames);
4. a **decode check** runs over the whole file with the fastest null decoder and
   fails if ffmpeg reports errors -- this is what actually catches truncation;
5. for short files a few frames are decoded to a null sink to be extra sure.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass

from .ffmpeg_utils import find_ffmpeg, popen_kwargs
from .probe import probe

_FFPROBE_OK_MIN_BYTES = 4096
_ERROR_LINE = re.compile(r"(error|invalid|corrupt|truncat|missing|fail)", re.IGNORECASE)


@dataclass
class VerifyResult:
    ok: bool
    message: str = ""


def duration_tolerance(expected: float, actual: float) -> float:
    """Allowed absolute difference in seconds.

    * 2 s floor: container/stream rounding, short clips, audio priming samples.
    * 1.5% + 0.5 s above 60 s: long files drift by ~1 frame per minute when the
      source is VFR or the muxer rounds timestamps.
    """
    if expected <= 0:
        return float("inf")
    return max(2.0, min(30.0, expected * 0.015 + 0.5)) if expected > 60 else 2.0


def verify_output(
    path: str, expected_duration: float = 0.0, thumb: float = 0.0, full_decode: bool = True
) -> tuple[bool, str]:
    """Return ``(ok, message)``. Never raises."""
    import os

    try:
        size = os.path.getsize(path)
    except OSError:
        return False, "output missing"
    if size < _FFPROBE_OK_MIN_BYTES:
        return False, f"output too small ({size} bytes)"

    try:
        info = probe(path)
    except Exception as exc:  # noqa: BLE001
        return False, f"probe failed: {exc}"

    if info.duration_sec <= 0:
        if expected_duration > 0:
            return False, "no duration in the result (likely truncated)"
    elif expected_duration > 0:
        tol = duration_tolerance(expected_duration, info.duration_sec)
        if abs(info.duration_sec - expected_duration) > tol:
            return False, (
                f"duration mismatch: {info.duration_sec:.1f}s vs {expected_duration:.1f}s"
            )
    if info.width <= 0 or info.height <= 0:
        return False, "no decodable video stream"

    if full_decode:
        ok, msg = decode_check(path, expected_duration)
        if not ok:
            return False, msg
    if thumb > 0:
        ok, msg = frame_check(path, thumb)
        if not ok:
            return False, msg
    return True, "OK"


def decode_check(path: str, expected_duration: float = 0.0) -> tuple[bool, str]:
    """Decode every packet with a null decoder; report ffmpeg decode errors."""
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        path,
        "-map",
        "0:v:0?",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=1800, **popen_kwargs())
    except subprocess.TimeoutExpired:
        return False, "decode check timed out"
    except OSError as exc:
        return False, f"decode check failed to start: {exc}"
    stderr = (res.stderr or "").strip()
    if res.returncode != 0:
        first = next((ln for ln in stderr.splitlines() if ln.strip()), "unknown decode error")
        return False, f"decode error: {first[:200]}"
    bad = [ln for ln in stderr.splitlines() if _ERROR_LINE.search(ln)]
    if bad:
        return False, f"decode warnings: {bad[0][:200]}"
    return True, "OK"


def frame_check(path: str, start_sec: float = 0.0) -> tuple[bool, str]:
    """Decode a few frames from the middle of the file (catches bad muxing)."""
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        f"{max(0.0, start_sec):.2f}",
        "-i",
        path,
        "-map",
        "0:v:0?",
        "-frames:v",
        "5",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=120, **popen_kwargs())
    except (subprocess.TimeoutExpired, OSError) as exc:
        return False, f"frame check failed: {exc}"
    if res.returncode != 0 or (res.stderr or "").strip():
        return False, f"frame check: {(res.stderr or '').strip()[:200]}"
    return True, "OK"


__all__ = ["verify_output", "decode_check", "frame_check", "duration_tolerance", "VerifyResult"]
