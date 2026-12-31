"""ffprobe wrapper: turn a file into a :class:`~core.models.VideoRow`.

Improvements over the original:
* one ffprobe process per file (``-show_format -show_streams``), UTF-8 safe,
  with a timeout so a corrupt/network file cannot hang the scan forever;
* duration falls back to ``format`` -> stream -> video tags;
* real bitrate estimation per stream when the container omits ``bit_rate``;
* rotation (mobile videos), variable frame rate, pixel format depth, HDR flags;
* audio channel count and every audio/subtitle/data stream index;
* never raises for "weird but playable" files: sets ``probe_error`` instead so
  a row can still be shown (and skipped) in the table.
"""

from __future__ import annotations

import json
import os
import subprocess
from fractions import Fraction

from .ffmpeg_utils import find_ffprobe, popen_kwargs, subprocess_flags
from .models import ColorInfo, VideoRow

PROBE_TIMEOUT = 60.0


# --------------------------------------------------------------------------- #
#  Small parsers (unit tested)
# --------------------------------------------------------------------------- #


def parse_rate(rate_str) -> float:
    """``"30000/1001"`` -> 29.97 ; tolerates ints, floats, 'N/A' and garbage."""
    if rate_str in (None, "", "N/A", "0/0"):
        return 0.0
    try:
        if isinstance(rate_str, str) and "/" in rate_str:
            frac = Fraction(rate_str)
            return float(frac) if frac.denominator else 0.0
        return float(rate_str)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _safe_float(value, default: float = 0.0) -> float:
    try:
        if value in (None, "", "N/A"):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int = 0) -> int:
    try:
        if value in (None, "", "N/A"):
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def bit_depth_from_pix_fmt(pix_fmt: str) -> int:
    """Bits per component, derived from the *explicit* depth suffix.

    Substring matching on a bare "12" wrongly reports nv12/420p12-style names;
    only the documented forms are recognised.
    """
    pix = (pix_fmt or "").lower()
    if not pix:
        return 8
    explicit = (
        ("p016", 16),
        ("yuv420p16", 16),
        ("yuv422p16", 16),
        ("yuv444p16", 16),
        ("rgb48", 16),
        ("gray16", 16),
        ("p012", 12),
        ("yuv420p12", 12),
        ("yuv422p12", 12),
        ("yuv444p12", 12),
        ("gray12", 12),
        ("p010", 10),
        ("p210", 10),
        ("p410", 10),
        ("yuv420p10", 10),
        ("yuv422p10", 10),
        ("yuv444p10", 10),
        ("yuva420p10", 10),
        ("gray10", 10),
        ("p09", 9),
        ("p016le", 16),
        ("p010le", 10),
    )
    for token, depth in explicit:
        if token in pix:
            return depth
    if pix.endswith(("16le", "16be", "16")):
        return 16
    if pix.endswith(("14le", "14")):
        return 14
    return 8


def is_hdr(transfer: str, primaries: str) -> bool:
    t = (transfer or "").lower()
    p = (primaries or "").lower()
    return t in {"smpte2084", "arib-std-b67"} or p in {"bt2020nc", "bt2020c", "bt2020"}


def rotation_from_stream(stream: dict) -> int:
    rot = _safe_int(stream.get("tags", {}).get("rotate"), 0)
    if not rot:
        for side in stream.get("side_data_list") or []:
            if "rotation" in side:
                rot = _safe_int(side.get("rotation"), rot)
    return abs(rot) % 360


def display_size(width: int, height: int, rotation: int) -> tuple[int, int]:
    """90/270 rotation swaps width/height as players display it."""
    if rotation % 180 == 90:
        return height, width
    return width, height


def estimate_video_bitrate_kbps(stream: dict, fmt: dict, duration: float) -> int:
    """Video bitrate in kbps, falling back to (container bitrate - audio) etc."""
    vb = _safe_int(stream.get("bit_rate"))
    if vb > 0:
        return vb // 1000
    tags = stream.get("tags") or {}
    for key in ("BPS", "BPS-eng", "NUMBER_OF_BYTES"):
        if key == "NUMBER_OF_BYTES":
            nbytes = _safe_int(tags.get(key))
            if nbytes > 0 and duration > 0:
                return int(nbytes * 8 / duration / 1000)
        elif key in tags:
            v = _safe_float(tags.get(key))
            if v > 0:
                return int(v / 1000)

    total = _safe_int(fmt.get("bit_rate"))
    if total > 0:
        audio_total = 0
        for s in fmt.get("_audio_streams", []):  # pragma: no cover - convenience
            audio_total += _safe_int(s.get("bit_rate"))
        return max(0, (total - audio_total) // 1000)
    size = _safe_int(fmt.get("size"))
    if size > 0 and duration > 0:
        return int(size * 8 / duration / 1000 * 0.92)  # ~8% container/audio overhead
    return 0


def detect_audio_bitrate_kbps(stream: dict, duration: float) -> int:
    ab = _safe_int(stream.get("bit_rate"))
    if ab > 0:
        return ab // 1000
    tags = stream.get("tags") or {}
    nbytes = _safe_int(tags.get("NUMBER_OF_BYTES") or tags.get("NUMBER_OF_BYTES-eng"))
    if nbytes > 0 and duration > 0:
        return int(nbytes * 8 / duration / 1000)
    return 0


def parse_probe_output(data: dict, path: str, size_hint: int = 0) -> VideoRow:
    """Build a :class:`VideoRow` from ffprobe's JSON. Raises ValueError if no video."""
    fmt = data.get("format") or {}
    streams = data.get("streams") or []

    video_streams = [
        s
        for s in streams
        if s.get("codec_type") == "video" and not (s.get("disposition") or {}).get("attached_pic")
    ]
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    subtitle_streams = [s for s in streams if s.get("codec_type") == "subtitle"]
    data_streams = [s for s in streams if s.get("codec_type") == "data"]

    if not video_streams:
        raise ValueError("No video stream found")
    video = video_streams[0]

    duration = _safe_float(fmt.get("duration"))
    if duration <= 0:
        duration = _safe_float(video.get("duration"))
    if duration <= 0:
        tags = video.get("tags") or {}
        duration = parse_rate(tags.get("DURATION-eng") or tags.get("DURATION")) or 0.0
    duration = max(0.0, duration)

    width = _safe_int(video.get("width"))
    height = _safe_int(video.get("height"))
    rotation = rotation_from_stream(video)
    width, height = display_size(width, height, rotation)

    avg_rate = parse_rate(video.get("avg_frame_rate"))
    r_rate = parse_rate(video.get("r_frame_rate"))
    fps = avg_rate or r_rate
    vfr = bool(avg_rate and r_rate and abs(avg_rate - r_rate) > 0.5)

    pix_fmt = video.get("pix_fmt") or ""
    color_transfer = video.get("color_transfer") or ""
    color_primaries = video.get("color_primaries") or ""
    hdr = is_hdr(color_transfer, color_primaries)

    audio = audio_streams[0] if audio_streams else None
    size = (
        _safe_int(fmt.get("size"))
        or size_hint
        or (os.path.getsize(path) if os.path.exists(path) else 0)
    )

    return VideoRow(
        path=path,
        filename=os.path.basename(path),
        size_bytes=size,
        duration_sec=duration,
        width=width,
        height=height,
        fps=fps,
        video_codec=video.get("codec_name") or "",
        video_bitrate_kbps=estimate_video_bitrate_kbps(video, fmt, duration),
        audio_bitrate_kbps=detect_audio_bitrate_kbps(audio, duration) if audio else 0,
        audio_channels=_safe_int(audio.get("channels")) if audio else 0,
        has_audio=bool(audio),
        audio_codec=(audio.get("codec_name") or "") if audio else "",
        pix_fmt=pix_fmt,
        bit_depth=bit_depth_from_pix_fmt(pix_fmt),
        color=ColorInfo.HDR if hdr else (ColorInfo.SDR if color_transfer else ColorInfo.UNKNOWN),
        color_primaries=color_primaries,
        color_transfer=color_transfer,
        color_space=video.get("color_space") or "",
        rotation=rotation,
        audio_stream_indexes=tuple(_safe_int(a.get("index")) for a in audio_streams),
        subtitle_streams=len(subtitle_streams),
        data_streams=len(data_streams),
        container=(fmt.get("format_name") or "").split(",")[0],
        var_frame_rate=vfr,
        title=(fmt.get("tags") or {}).get("title", "") or "",
    )


# --------------------------------------------------------------------------- #
#  ffprobe invocation
# --------------------------------------------------------------------------- #


def probe(path: str, timeout: float = PROBE_TIMEOUT) -> VideoRow:
    ffprobe = find_ffprobe()
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-hide_banner",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_entries",
        "format=duration,size,bit_rate,format_name:format_tags=title:"
        "stream=index,codec_name,codec_type,width,height,pix_fmt,avg_frame_rate,"
        "r_frame_rate,bit_rate,duration,nb_frames,channels,color_transfer,"
        "color_primaries,color_space,sample_rate,channel_layout,disposition:"
        "stream_tags=rotate,BPS,NUMBER_OF_BYTES,DURATION,title:stream_side_data=rotation",
        str(path),
    ]
    kwargs = popen_kwargs()
    res = subprocess.run(cmd, capture_output=True, timeout=timeout, **kwargs)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {(res.stderr or '').strip()[-400:]}")
    try:
        data = json.loads(res.stdout or "{}")
    except ValueError as exc:
        raise RuntimeError(f"ffprobe returned invalid JSON: {exc}") from exc
    return parse_probe_output(data, str(path))


def probe_or_error(path: str) -> VideoRow:
    """Never raises: on failure returns a row carrying ``probe_error``.

    Such rows are shown greyed out in the table so the user sees *why* a file
    was skipped instead of it silently disappearing from the scan.
    """
    try:
        return probe(path)
    except Exception as exc:  # noqa: BLE001 - surface any probe failure in the UI
        try:
            size = os.path.getsize(path)
        except OSError:
            size = 0
        return VideoRow(
            path=str(path),
            filename=os.path.basename(str(path)),
            size_bytes=size,
            probe_error=str(exc),
        )


def quick_duration(path: str) -> float:
    """Fast duration probe used by the analyzer."""
    row = probe(path)
    return row.duration_sec


__all__ = [
    "probe",
    "probe_or_error",
    "parse_probe_output",
    "parse_rate",
    "bit_depth_from_pix_fmt",
    "is_hdr",
    "rotation_from_stream",
    "display_size",
    "estimate_video_bitrate_kbps",
    "detect_audio_bitrate_kbps",
    "quick_duration",
    "subprocess_flags",
]
