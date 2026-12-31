"""Content analysis: detect what kind of video a file is, plus offline sampling.

Two independent signals:

1. **Packet statistics** (cheap, no decode): compressed frame sizes per second
   over the whole file. Static content has a flat, tiny profile; animation has
   periodic spikes; sports/gaming has sustained high variance.
2. **Decoded frame metrics** (sampled, ~2 seconds of decoding): scene-change rate
   from ffmpeg's ``scdet`` filter, average frame difference and colour count.

The classifier combines them into one of :data:`core.models.CONTENT_TYPES`.
Every step degrades gracefully: if anything is unavailable the caller keeps the
user's choice.
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
from dataclasses import dataclass, field

from .ffmpeg_utils import find_ffmpeg, find_ffprobe, popen_kwargs
from .models import CONTENT_TYPES, VideoRow

_SAMPLE_SECONDS = 3.0
_MAX_SAMPLES = 6
_PACKET_TIMEOUT = 90.0


@dataclass
class AnalysisSignals:
    frame_mean_kb: float = 0.0
    frame_std_ratio: float = 0.0  # std / mean of compressed frame sizes
    static_ratio: float = 0.0  # share of frames < 15% of the mean
    spike_ratio: float = 0.0  # share of frames > 3x the mean
    scene_changes: float = 0.0  # per second (decoded sample)
    motion: float = 0.0  # mean abs diff between consecutive frames (0..1)
    colorfulness: float = 0.0  # 0..1, flat art vs photographic
    notes: list = field(default_factory=list)


# --------------------------------------------------------------------------- #
#  1. Compressed packet statistics (whole file, no decode)
# --------------------------------------------------------------------------- #


def packet_frame_sizes(path: str) -> list[int]:
    """Sizes of every encoded video packet, in bytes (packet tiers: key/nonkey)."""
    ffprobe = find_ffprobe()
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-hide_banner",
        "-select_streams",
        "V:0",
        "-show_entries",
        "packet=size,flags",
        "-print_format",
        "json",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, timeout=_PACKET_TIMEOUT, **popen_kwargs())
    except (OSError, subprocess.SubprocessError):
        return []
    if res.returncode != 0:
        return []
    try:
        packets = json.loads(res.stdout or "{}").get("packets", [])
    except ValueError:
        return []
    sizes = []
    for pkt in packets:
        try:
            sizes.append(int(pkt.get("size") or 0))
        except (TypeError, ValueError):
            continue
    return sizes


def signals_from_packets(sizes: list[int]) -> AnalysisSignals:
    sig = AnalysisSignals()
    sizes = [s for s in sizes if s > 0]
    if len(sizes) < 10:
        sig.notes.append("too few packets")
        return sig
    mean = statistics.fmean(sizes)
    sig.frame_mean_kb = mean / 1024.0
    if mean > 0:
        sig.frame_std_ratio = statistics.pstdev(sizes) / mean
        sig.static_ratio = sum(1 for s in sizes if s < mean * 0.15) / len(sizes)
        sig.spike_ratio = sum(1 for s in sizes if s > mean * 3.0) / len(sizes)
    return sig


# --------------------------------------------------------------------------- #
#  2. Sampled decode metrics
# --------------------------------------------------------------------------- #

_SCDET_RE = re.compile(r"lavfi\.scd\.mafd=([0-9.]+)")
_YAVG_RE = re.compile(r"lavfi\.signalstats\.YAVG=([0-9.]+)")
_SATAVG_RE = re.compile(r"lavfi\.signalstats\.SATAVG=([0-9.]+)")


def _sample_timestamps(duration: float) -> list[float]:
    if duration <= 0:
        return [0.0]
    if duration <= _SAMPLE_SECONDS * 2:
        return [max(0.0, duration / 2.0 - _SAMPLE_SECONDS / 2.0)]
    count = min(_MAX_SAMPLES, max(2, int(duration // 60) + 2))
    return [duration * (i + 0.5) / count for i in range(count)]


def sampled_motion_and_scenes(path: str, duration: float) -> tuple[float, float, float, list]:
    """Decode a few short windows and measure scene changes / motion / flatness.

    ``scdet`` reports the mean absolute frame difference (``mafd``) on a 0..100
    scale; we treat >= 8 as a scene change. ``sigberstats`` values are read from
    the same per-frame metadata dump, so one ffmpeg call yields everything.
    """
    scene_counts = 0
    sampled_frames = 0
    motion_values: list[float] = []
    colour_values: list[float] = []
    notes: list[str] = []
    ffmpeg = find_ffmpeg()
    windows = _sample_timestamps(duration)
    for ts in windows:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-loglevel",
            "level+info",
            "-ss",
            f"{ts:.2f}",
            "-t",
            f"{_SAMPLE_SECONDS:.2f}",
            "-i",
            str(path),
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "scdet=threshold=8,scale=64:36,tblend=all_mode=difference,signalstats,metadata=print",
            "-f",
            "null",
            "-",
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, timeout=60, **popen_kwargs())
        except (OSError, subprocess.SubprocessError) as exc:
            notes.append(f"sample failed: {exc}")
            continue
        err = res.stderr or ""
        for score in _SCDET_RE.findall(err):
            sampled_frames += 1
            if float(score) >= 8.0:
                scene_counts += 1
        motion_values.extend(float(v) for v in _YAVG_RE.findall(err))
        colour_values.extend(float(v) for v in _SATAVG_RE.findall(err))
    seconds = max(_SAMPLE_SECONDS * len(windows), 1.0)
    scenes = scene_counts / seconds if sampled_frames else 0.0
    # Normalise: mafd YAVG is 0..~100 for differences; bring to 0..1.
    motion = statistics.fmean(motion_values) / 100.0 if motion_values else 0.0
    colour = statistics.fmean(colour_values) / 180.0 if colour_values else 0.0
    return scenes, motion, min(colour, 1.0), notes


# --------------------------------------------------------------------------- #
#  Classification
# --------------------------------------------------------------------------- #


def classify(sig: AnalysisSignals, row: VideoRow | None = None) -> str:
    """Map signals to one of :data:`core.models.CONTENT_TYPES`."""
    # --- static material: near-zero bitrate density is the dominant signal ---
    density = _kbps_per_megapixel(sig, row)
    if density is not None and density < 25 and sig.spike_ratio < 0.15:
        return "Static / slideshow"
    if sig.frame_mean_kb and sig.frame_mean_kb < 12 and sig.static_ratio > 0.6:
        return "Static / slideshow"
    if sig.static_ratio > 0.75 and sig.spike_ratio < 0.05:
        return "Static / slideshow"

    # --- flat, low-motion, cutty material: 2D animation / screencasts ---
    animated = sig.colorfulness < 0.22 and sig.motion < 0.04 and sig.scene_changes > 0.4
    if animated:
        if sig.frame_std_ratio > 1.1 or sig.spike_ratio > 0.12:
            return "Detailed 2D animation"
        return "Simple 2D animation"

    fast = sig.scene_changes > 1.6 or sig.motion > 0.16
    if fast:
        if sig.colorfulness > 0.55 and sig.motion > 0.10:
            return "Action / sports"
        if sig.frame_std_ratio > 1.2:
            return "Gaming"
    if sig.scene_changes < 0.35 and sig.frame_std_ratio < 0.65 and sig.static_ratio > 0.2:
        return "Talking head"
    return "Live-action film"


def _kbps_per_megapixel(sig: AnalysisSignals, row: VideoRow | None) -> float | None:
    """Video bitrate per megapixel/sec -- a content-density proxy (None if unknown)."""
    if not row or row.pixel_count <= 0 or row.video_bitrate_kbps <= 0 or row.fps <= 0:
        return None
    mpx_per_sec = row.pixel_count * row.fps / 1_000_000.0
    if mpx_per_sec <= 0:
        return None
    return row.video_bitrate_kbps / mpx_per_sec


def analyze(
    path: str, row: VideoRow | None = None, with_decode: bool = True
) -> tuple[str, AnalysisSignals]:
    """Full analysis. Returns ``(content_type, signals)``; never raises."""
    duration = row.duration_sec if row else 0.0
    sig = signals_from_packets(packet_frame_sizes(path))
    if with_decode:
        try:
            scenes, motion, colour, notes = sampled_motion_and_scenes(path, duration)
            sig.scene_changes = scenes
            sig.motion = motion
            sig.colorfulness = colour
            sig.notes.extend(notes)
        except Exception as exc:  # noqa: BLE001 - analysis must never break the scan
            sig.notes.append(f"decode sample failed: {exc}")
    content = classify(sig, row)
    if content not in CONTENT_TYPES:  # pragma: no cover - defensive
        content = "Live-action film"
    return content, sig


__all__ = [
    "AnalysisSignals",
    "analyze",
    "classify",
    "packet_frame_sizes",
    "signals_from_packets",
    "sampled_motion_and_scenes",
]
