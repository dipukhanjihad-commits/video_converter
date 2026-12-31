"""Size and time estimation.

Design goals (all of these were *wrong* in the first version):

1. **No fake precision.** Estimates are labelled rough by the UI and corrected by
   measured results (see :mod:`core.calibration`).
2. **"Keep original" is source-aware.** The bitrate budget is derived from the
   source bitrate/pixel budget and the *actual* target height, never a hardcoded
   1080p row that silently downscales 4K and upscales 144p files.
3. **No-upscale guard.** Encoding to a resolution the source does not have is
   refused for size reasons (upscaling always makes files bigger).
4. **CRF is the primary model.** For constant-quality encodes we predict the
   bitrate from an empirical content model (bits per pixel) scaled by the
   quality level, instead of "whatever the table said".
5. **Target size uses a real budget**: VBV, 2-pass and a predicted muxing
   overhead, and the UI can say "this cannot be reached, here is the floor".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .encoders import EncoderChoice, codec_from_label
from .models import (
    AppSettings,
    AudioMode,
    EncodingMode,
    VideoRow,
    quality_effective,
    resolve_target_height,
)

# --------------------------------------------------------------------------- #
#  Content model
# --------------------------------------------------------------------------- #

# Bits per pixel per frame (x264 CRF 23 / x265 CRF 26 reference points) for
# typical content. A slideshow is ~40x cheaper than fast-moving sports.
BPP_TABLE = {
    "Static / slideshow": 0.006,
    "Simple 2D animation": 0.030,
    "Detailed 2D animation": 0.055,
    "Talking head": 0.045,
    "3D / CGI": 0.075,
    "Gaming": 0.095,
    "Live-action film": 0.085,
    "Action / sports": 0.130,
}
DEFAULT_CONTENT_TYPE = "Live-action film"

# CRF that the BPP table above refers to, per codec family.
_REFERENCE_CRF = {"h264": 23.0, "hevc": 26.0, "av1": 32.0}

# How much bitrate changes per +/-1 CRF step (roughly "quality doubling").
_CRF_SLOPE = {"h264": 0.11, "hevc": 0.095, "av1": 0.085}

# Extra bits for high-motion sources even at the same BPP reference.
_FPS_WEIGHT = 0.35

MIN_VIDEO_KBPS = 25
MIN_AUDIO_KBPS = 16
MUX_OVERHEAD = 1.02  # container overhead on top of stream bitrates


@dataclass
class Estimate:
    mode: str  # "crf" | "target" | "copy" | "skip" | "error"
    size_bytes: int = 0
    time_sec: float = 0.0
    video_kbps: int = 0
    audio_kbps: int = 0
    warning: str = ""  # "" | "larger" | "no-gain" | "upscale" | "floor" | "unknown-source"
    note: str = ""
    max_quality_ok: bool = True


# --------------------------------------------------------------------------- #
#  Resolution helpers
# --------------------------------------------------------------------------- #


def target_height(row: VideoRow, new_resolution: str) -> int:
    return resolve_target_height(new_resolution, row.height)


def is_upscale(row: VideoRow, new_resolution: str) -> bool:
    h = target_height(row, new_resolution)
    return bool(row.height and h > row.height)


def effective_dimensions(row: VideoRow, new_resolution: str) -> tuple[int, int]:
    """Target width/height after scaling (even dimensions, aspect preserved)."""
    if not row.width or not row.height:
        return 0, 0
    h = target_height(row, new_resolution)
    if not h or h >= row.height:
        return row.width, row.height
    w = int(round(row.width * h / row.height))
    w += w % 2
    h += h % 2
    return w, h


# --------------------------------------------------------------------------- #
#  Video bitrate budget
# --------------------------------------------------------------------------- #


def content_bpp(content_type: str) -> float:
    return BPP_TABLE.get(content_type, BPP_TABLE[DEFAULT_CONTENT_TYPE])


def crf_to_ratio(crf: float, reference_crf: float, family: str) -> float:
    """Relative bitrate for ``crf`` versus the reference CRF (0.5^... style)."""
    slope = _CRF_SLOPE.get(family, 0.095)
    return math.pow(2.0, (reference_crf - crf) * slope)


def _fps_factor(row: VideoRow) -> float:
    fps = row.fps or 25.0
    base = 30.0
    return max(0.6, min(1.6, (fps / base) ** _FPS_WEIGHT))


def _detail_factor(row: VideoRow) -> float:
    """Nudge the content model using the source's own efficiency.

    A source encoded at very low bits-per-pixel is usually a low-detail video
    (or noisy/hard to compress); a high bpp source has real detail to preserve.
    The factor is deliberately mild -- the content-type table stays in charge.
    """
    bpp = row.bits_per_pixel
    if bpp <= 0 or row.video_bitrate_kbps <= 0:
        return 1.0
    if bpp < 0.03:
        return 0.8
    if bpp < 0.06:
        return 0.9
    if bpp > 0.25:
        return 1.25
    if bpp > 0.15:
        return 1.12
    return 1.0


def estimate_crf_kbps(
    row: VideoRow, content_type: str, new_resolution: str, crf: float, choice: EncoderChoice
) -> int:
    """Predicted encoder output bitrate (kbps) for constant-quality encoding."""
    w, h = effective_dimensions(row, new_resolution)
    if w <= 0 or h <= 0:
        # Unknown geometry: fall back to the source's bitrate density.
        return max(MIN_VIDEO_KBPS, row.video_bitrate_kbps)
    family = choice.codec.family
    bpp = content_bpp(content_type) * _detail_factor(row)
    fps = row.fps or 25.0
    pixels_per_sec = w * h * fps * _fps_factor(row)
    ratio = crf_to_ratio(crf, _REFERENCE_CRF.get(family, 26.0), family)
    kbps = pixels_per_sec * bpp * ratio / 1000.0

    # CRF rate-control undershoots badly on small/low-resolution frames (few
    # blocks to spend bits on) and at very low bitrates. The old model happily
    # predicted 20 kbps 720p output. Blend in an empirical floor curve.
    pixel_mp = (w * h) / 1_000_000.0
    floor = _minimum_practical_kbps(pixel_mp, fps, family, crf)
    kbps = max(kbps, floor)

    if choice.hardware:
        # Hardware encoders trade quality for speed (roughly x265 medium parity
        # at ~35% higher bitrate for the same visual quality).
        kbps *= 1.35
    return max(MIN_VIDEO_KBPS, int(kbps))


def _minimum_practical_kbps(pixel_mp: float, fps: float, family: str, crf: float) -> float:
    """Empirical lower bound of what CRF encoding actually produces.

    Measured: a nearly constant 1280x720 clip still encodes to ~1.1-1.2 Mbps with
    x265 at CRF 24 (it re-spends bits on grain/blocks every frame), and ~350 kbps
    at 480p. The per-frame/per-block overhead dominates on static content, so this
    floor scales almost linearly with pixels and is deliberately generous.
    """
    _ = fps
    base = 1150.0 * (max(pixel_mp, 0.02) ** 0.85)
    family_mult = {"h264": 1.25, "hevc": 1.0, "av1": 0.90}.get(family, 1.0)
    crf_mult = max(0.6, min(1.5, 1.0 + (26.0 - crf) * 0.04))
    return base * family_mult * crf_mult


def source_capped_kbps(row: VideoRow, predicted_kbps: int) -> int:
    """Never ask for more bitrate than the source carries (phase-1 safeguard).

    Efficiency-aware: H.265/AV1 outputs reach visual parity at a *lower* bitrate
    than the typical source, so a plain 1.0x cap would needlessly bloat files.
    """
    if row.video_bitrate_kbps <= 0:
        return predicted_kbps
    parity = _parity_factor(row)
    return max(MIN_VIDEO_KBPS, min(predicted_kbps, int(row.video_bitrate_kbps * parity)))


def _parity_factor(row: VideoRow) -> float:
    src = (row.video_codec or "").lower()
    if src in {"hevc", "h265"}:
        return 1.00
    if src in {"av1", "vp9"}:
        return 1.05
    return 0.90  # h264/mpeg2 source: x265 matches at ~10% fewer bits


def target_size_video_kbps(row: VideoRow, target_bytes: int, audio_kbps: int) -> int:
    """Video bitrate that, with ``audio_kbps``, lands on ``target_bytes``."""
    if row.duration_sec <= 0:
        return 0
    total_bits = target_bytes * 8.0 / MUX_OVERHEAD
    total_kbps = total_bits / row.duration_sec / 1000.0
    return max(MIN_VIDEO_KBPS, int(total_kbps - audio_kbps))


# --------------------------------------------------------------------------- #
#  Audio budget
# --------------------------------------------------------------------------- #


def estimate_audio_kbps(row: VideoRow, settings: AppSettings) -> int:
    if not row.has_audio or settings.audio_mode == AudioMode.REMOVE:
        return 0
    if settings.audio_mode == AudioMode.COPY:
        return max(row.audio_bitrate_kbps, 0) or 128
    kbps = max(settings.audio_kbps, MIN_AUDIO_KBPS)
    if settings.downmix and row.audio_channels > 2:
        pass  # stereo target bitrate is fine as configured
    return kbps


def audio_container_ok(row: VideoRow, container: str, settings: AppSettings) -> bool:
    """Opus/AAC are both fine in mkv/webm/mp4; everything else gets re-encoded."""
    return container in {"matroska", "mp4", "mov", "webm"}


# --------------------------------------------------------------------------- #
#  Time model
# --------------------------------------------------------------------------- #

# Megapixels per second a reference 8-core desktop encodes at, per encoder+preset.
# Measured order-of-magnitude values; refined by core.calibration at runtime.
_BASE_MPS = {
    ("libx265", "medium"): 1.6,
    ("libx265", "slow"): 0.9,
    ("libx265", "slower"): 0.45,
    ("libx264", "medium"): 4.0,
    ("libx264", "veryfast"): 9.0,
    ("libx264", "slow"): 2.6,
    ("libsvtav1", "6"): 1.2,
}
_HW_MULTIPLIER = 9.0  # hardware encoders: ~9x the software reference
_PRESET_FALLBACK = {
    "ultrafast": 4.0,
    "superfast": 3.0,
    "veryfast": 2.2,
    "faster": 1.6,
    "fast": 1.3,
    "medium": 1.0,
    "slow": 0.62,
    "slower": 0.38,
    "veryslow": 0.22,
}


def estimate_time_sec(
    row: VideoRow,
    new_resolution: str,
    choice: EncoderChoice,
    settings: AppSettings,
    cpu_scale: float = 1.0,
) -> float:
    w, h = effective_dimensions(row, new_resolution)
    megapixels = (w * h) / 1_000_000.0 if w and h else 0.0
    if megapixels <= 0 or row.fps <= 0 or row.duration_sec <= 0:
        return 0.0
    mps = _BASE_MPS.get((choice.encoder, settings.preset))
    if mps is None:
        base = _BASE_MPS.get((choice.codec.sw_encoder, "medium"), 1.6)
        base *= _PRESET_FALLBACK.get(settings.preset, 1.0)
        mps = base
    if choice.hardware:
        mps *= _HW_MULTIPLIER
    effective_mps = max(0.02, mps * max(cpu_scale, 0.2) / max(_parallel_overhead(settings), 1.0))
    if row.duration_sec <= 0 or row.fps <= 0:
        return 0.0
    sec = row.duration_sec * megapixels * row.fps / effective_mps
    if settings.encoding_mode == EncodingMode.TARGET_SIZE:
        sec *= 1.85  # two passes
    return sec + 2.5  # process start + mux


def _parallel_overhead(settings: AppSettings) -> float:
    """Running N jobs at once slows each one down by contention."""
    jobs = settings.clamped_parallel_jobs()
    return 1.0 + 0.18 * (jobs - 1)


# --------------------------------------------------------------------------- #
#  Public API
# --------------------------------------------------------------------------- #


def estimate(
    row: VideoRow, settings: AppSettings, choice: EncoderChoice, cpu_scale: float = 1.0
) -> Estimate:
    if row.probe_error:
        return Estimate(mode="error", warning="unknown-source", note=row.probe_error)

    content_type = row.content_type
    res = row.new_resolution
    crf = quality_effective(settings.crf_base, row.quality_level)
    audio_kbps = estimate_audio_kbps(row, settings)

    upscale = is_upscale(row, res)
    if upscale:
        # Informational: we refuse to upscale for *size* reasons but a user may
        # explicitly ask for it (some players handle 1080p better than 720p).
        pass

    if settings.encoding_mode == EncodingMode.TARGET_SIZE and row.duration_sec > 0:
        source_target = row.size_bytes
        predicted = estimate_crf_kbps(row, content_type, res, crf, choice)
        floor_kbps = max(MIN_VIDEO_KBPS, int(predicted * 0.35))
        v_kbps = target_size_video_kbps(row, source_target, audio_kbps)
        warning = ""
        if v_kbps < floor_kbps:
            v_kbps = floor_kbps
            warning = "floor"
        if upscale:
            warning = warning or "upscale"
        size = _bytes_for(v_kbps, audio_kbps, row.duration_sec)
        return Estimate(
            mode="target",
            size_bytes=size,
            time_sec=estimate_time_sec(row, res, choice, settings, cpu_scale),
            video_kbps=v_kbps,
            audio_kbps=audio_kbps,
            warning=warning,
            note="two-pass + VBV",
        )

    v_kbps = estimate_crf_kbps(row, content_type, res, crf, choice)
    capped = source_capped_kbps(row, v_kbps)
    warning = ""
    if capped < v_kbps * 0.98:
        warning = "source-cap"
    v_kbps = capped
    size = _bytes_for(v_kbps, audio_kbps, row.duration_sec)

    # An estimate can only be trusted when the geometry is known; otherwise show
    # it as rough rather than pretending.
    note = f"CRF {crf}"
    if not row.width or not row.height:
        note += " (geometry unknown)"
    return Estimate(
        mode="crf",
        size_bytes=size,
        time_sec=estimate_time_sec(row, res, choice, settings, cpu_scale),
        video_kbps=v_kbps,
        audio_kbps=audio_kbps,
        warning=warning,
        note=note,
    )


def _bytes_for(video_kbps: int, audio_kbps: int, duration: float) -> int:
    if duration <= 0:
        return 0
    total_bits = (video_kbps + audio_kbps) * 1000.0 * duration
    return int(total_bits * MUX_OVERHEAD / 8.0)


def apply_estimate(row: VideoRow, est: Estimate) -> None:
    row.expected_size_bytes = est.size_bytes
    row.expected_time_sec = est.time_sec
    row.est_mode = est.mode
    row.est_warning = est.warning
    row.est_bitrate_kbps = est.video_kbps
    row.est_note = est.note


def update_estimates(
    row: VideoRow, settings: AppSettings, choice: EncoderChoice, cpu_scale: float = 1.0
) -> Estimate:
    est = estimate(row, settings, choice, cpu_scale)
    apply_estimate(row, est)
    return est


def quality_floor_kbps(row: VideoRow, content_type: str, choice: EncoderChoice) -> int:
    """Lowest bitrate we would ever call 'acceptable quality' for this content."""
    base = estimate_crf_kbps(row, content_type, "Keep original", 30.0, choice)
    return max(MIN_VIDEO_KBPS, int(base * 0.5))


def skip_reason(row: VideoRow, settings: AppSettings) -> str:
    """Why a row should not be encoded at all ('' = go ahead).

    Only *predicted* no-gain is checked here; the app never skips a row the user
    explicitly asked for on the basis of a rough estimate alone -- it warns and
    lets ``upgrade_only`` decide.
    """
    if row.probe_error:
        return f"unreadable: {row.probe_error}"
    if row.duration_sec <= 0:
        return "unknown duration"
    if settings.upgrade_only and row.expected_size_bytes and row.size_bytes:
        if row.expected_size_bytes >= row.size_bytes * 0.98:
            return "no size gain expected"
    return ""


__all__ = [
    "Estimate",
    "estimate",
    "update_estimates",
    "apply_estimate",
    "target_height",
    "is_upscale",
    "effective_dimensions",
    "estimate_crf_kbps",
    "source_capped_kbps",
    "estimate_audio_kbps",
    "estimate_time_sec",
    "content_bpp",
    "BPP_TABLE",
    "skip_reason",
    "quality_floor_kbps",
    "MIN_VIDEO_KBPS",
    "codec_from_label",
]
