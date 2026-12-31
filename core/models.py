"""Data model for the Video Compressor.

Everything here is plain data: rows, settings and the per-row quality target.
No project imports, no ffmpeg knowledge, no side effects at import time -- this
module must stay trivially importable and unit-testable.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, field, replace
from enum import Enum

# --------------------------------------------------------------------------- #
#  Enums
# --------------------------------------------------------------------------- #


class Action(str, Enum):
    CONVERT = "Convert"  # write a new file next to the source, keep the original
    REPLACE = "Replace"  # swap the original, optionally keeping a verified backup


class Status(str, Enum):
    PENDING = "Pending"
    RUNNING = "Running"
    DONE = "Done"
    FAILED = "Failed"
    SKIPPED = "Skipped"
    CANCELLED = "Cancelled"
    ANALYZING = "Analyzing"


class EncodingMode(str, Enum):
    """How the quality/size target is expressed."""

    QUALITY = "Quality (CRF)"  # constant quality, size is whatever it is
    TARGET_SIZE = "Target size"  # two-pass + VBV to hit a predicted size


class QualityLevel(str, Enum):
    """One dial from 'smallest' to 'best', mapped to per-content CRF values."""

    MAX_COMPRESSION = "Maximum compression"
    SMALL = "Small"
    BALANCED = "Balanced"
    HIGH = "High quality"

    def rank(self) -> int:
        return _QUALITY_ORDER.index(self)


_QUALITY_ORDER = [
    QualityLevel.MAX_COMPRESSION,
    QualityLevel.SMALL,
    QualityLevel.BALANCED,
    QualityLevel.HIGH,
]


class AudioMode(str, Enum):
    COPY = "Keep original (copy)"
    ENCODE = "Re-encode (AAC/Opus)"
    REMOVE = "Remove audio"


class ColorInfo(str, Enum):
    SDR = "SDR"
    HDR = "HDR"
    UNKNOWN = ""


# --------------------------------------------------------------------------- #
#  Platform helpers
# --------------------------------------------------------------------------- #


def platform_tag() -> str:
    """Coarse platform identifier usable for per-machine calibration."""
    sysname = platform.system().lower()
    if sysname == "windows":
        return "windows"
    if sysname == "darwin":
        return "macos"
    if sysname == "linux":
        return "linux"
    return sysname or "other"


# --------------------------------------------------------------------------- #
#  Rows
# --------------------------------------------------------------------------- #


@dataclass
class VideoRow:
    """Everything known about one input file.

    Probe-derived fields are filled by :mod:`core.probe`; the rest are the
    user's / planner's decisions.
    """

    # --- probe output --------------------------------------------------- #
    path: str = ""
    filename: str = ""
    size_bytes: int = 0
    duration_sec: float = 0.0
    width: int = 0
    height: int = 0
    fps: float = 0.0
    video_codec: str = ""
    video_bitrate_kbps: int = 0
    audio_bitrate_kbps: int = 0
    audio_channels: int = 0
    has_audio: bool = False
    audio_codec: str = ""
    pix_fmt: str = ""
    bit_depth: int = 8
    color: ColorInfo = ColorInfo.UNKNOWN
    color_primaries: str = ""
    color_transfer: str = ""
    color_space: str = ""
    rotation: int = 0
    audio_stream_indexes: tuple = ()
    subtitle_streams: int = 0
    data_streams: int = 0
    container: str = ""
    var_frame_rate: bool = False
    probe_error: str = ""
    title: str = ""

    # --- per-row decisions ---------------------------------------------- #
    content_type: str = "Live-action film"
    new_resolution: str = "Keep original"
    action: Action = Action.CONVERT
    quality_level: QualityLevel | None = None  # None = follow settings
    selected: bool = True

    # --- estimate ------------------------------------------------------- #
    expected_size_bytes: int = 0
    expected_time_sec: float = 0.0
    est_mode: str = ""  # "crf" | "target" | "copy" | "skip"
    est_warning: str = ""  # "" | "larger" | "no-gain" | "upscale" | ...
    est_bitrate_kbps: int = 0
    est_note: str = ""

    # --- runtime -------------------------------------------------------- #
    status: Status = Status.PENDING
    status_message: str = ""
    progress: float = 0.0
    speed: str = ""
    eta_sec: float = 0.0
    job_started_at: float = 0.0
    actual_size_bytes: int = 0
    actual_time_sec: float = 0.0
    output_path: str = ""
    backup_path: str = ""
    retries: int = 0

    # ------------------------------------------------------------------ #
    @property
    def duration_hms(self) -> str:
        return clock_time(self.duration_sec)

    @property
    def pixel_count(self) -> int:
        return max(0, self.width) * max(0, self.height)

    @property
    def resolution_label(self) -> str:
        if self.width and self.height:
            return f"{self.width}×{self.height}"
        return "unknown"

    @property
    def bits_per_pixel(self) -> float:
        """Source visual efficiency; low values mean the file is already efficient."""
        if self.duration_sec <= 0 or self.pixel_count <= 0 or self.fps <= 0:
            return 0.0
        pixels_per_sec = self.pixel_count * self.fps
        video_bps = max(self.video_bitrate_kbps, 0) * 1000.0
        if pixels_per_sec <= 0:
            return 0.0
        return video_bps / pixels_per_sec

    @property
    def is_hdr(self) -> bool:
        checks = (
            self.color_transfer.lower() in {"smpte2084", "arib-std-b67", "smpte-st-2084"},
            self.color_primaries.lower() in {"bt2020", "bt2020nc", "bt2020c"},
        )
        return any(checks)

    def size_ratio(self) -> float:
        """Actual or expected result size relative to the source (1.0 = same)."""
        resulting = self.actual_size_bytes or self.expected_size_bytes
        if not self.size_bytes:
            return 0.0
        return resulting / self.size_bytes

    def copy_for_batch(self) -> "VideoRow":
        """Independent copy (used for tests / retries)."""
        return replace(self)


def new_row(**probe_kwargs) -> VideoRow:
    """Create a row and give it a sensible *explicit* default resolution.

    Note: this is a function rather than ``__post_init__`` logic on purpose --
    a dataclass whose default depends on its own other fields is a footgun (and
    in Python 3.13 the class-level default of the *next* field would be baked in).
    """
    row = VideoRow(**probe_kwargs)
    row.new_resolution = default_resolution_for(row.height)
    return row


# --------------------------------------------------------------------------- #
#  Settings
# --------------------------------------------------------------------------- #

DEFAULT_PRESET = "medium"
DEFAULT_CRF_BASE = 24


@dataclass
class AppSettings:
    # --- video ---------------------------------------------------------- #
    codec: str = "H.265 (HEVC)"  # see core.encoders.CODECS
    use_hardware: bool = True
    hardware_encoder: str = "auto"  # "auto" or a concrete encoder name
    encoding_mode: EncodingMode = EncodingMode.QUALITY
    quality_level: QualityLevel = QualityLevel.BALANCED
    crf_base: int = DEFAULT_CRF_BASE  # used for "custom" quality
    preset: str = DEFAULT_PRESET
    max_compression: bool = False  # offline slower preset + 10-bit preference
    parallel_jobs: int = 0  # 0 = auto
    upgrade_only: bool = True  # only offer jobs that shrink the file
    extra_args: str = ""  # power-user escape hatch (video x264/x265)

    # --- audio ---------------------------------------------------------- #
    audio_mode: AudioMode = AudioMode.COPY
    audio_kbps: int = 64
    downmix: bool = True  # >2 channels -> stereo
    loudnorm: bool = False

    # --- output / safety ------------------------------------------------ #
    output_dir: str = ""  # "" = next to the source
    suffix_convert: str = "_converted"
    suffix_add: str = "_small"
    backup_enabled: bool = True
    backup_dir: str = ""  # "" = <output folder>/_backups
    delete_original_after_replace: bool = False
    keep_metadata: bool = True
    keep_subtitles: bool = True
    atomic_replace: bool = True

    # --- scan / misc ---------------------------------------------------- #
    recursive: bool = False
    scan_workers: int = 0  # 0 = auto
    auto_content_type: bool = True  # probe-based content detection
    remember_last_folder: bool = True
    confirm_replace: bool = True
    notify_on_done: bool = True
    log_level: str = "INFO"

    def clamped_parallel_jobs(self) -> int:
        return self.parallel_jobs if self.parallel_jobs > 0 else auto_parallel_jobs()

    def threads_per_job(self) -> int:
        """Threads for one ffmpeg process so N parallel jobs do not fight."""
        import os

        cpus = os.cpu_count() or 4
        jobs = max(1, self.clamped_parallel_jobs())
        return max(1, cpus // jobs)


def auto_parallel_jobs() -> int:
    """How many encodes to run at once.

    Hardware encoders are cheap on CPU (they run on the GPU), so we can afford
    more concurrent jobs than with software encoders.
    """
    import os

    cpus = os.cpu_count() or 4
    return max(1, min(4, cpus // 4)) if cpus > 1 else 1


def auto_scan_workers() -> int:
    import os

    return max(2, min(8, (os.cpu_count() or 4)))


# --------------------------------------------------------------------------- #
#  Formatting helpers
# --------------------------------------------------------------------------- #


def human_size(n: float) -> str:
    """Human readable bytes. Keeps sub-KB precision instead of showing 0.0 B."""
    n = float(n or 0)
    sign = "-" if n < 0 else ""
    n = abs(n)
    if n < 0.95 * 1024:
        return f"{sign}{n:.0f} B"
    for unit in ("KB", "MB", "GB", "TB"):
        n /= 1024.0
        if n < 1024 or unit == "TB":
            return f"{sign}{n:.1f} {unit}"
    return f"{sign}{n:.1f} TB"


def human_time(sec: float) -> str:
    """Human readable duration. 0/None renders as a dash, not a fake '0s'."""
    sec = float(sec or 0)
    if sec <= 0:
        return "\u2014"
    if sec < 60:
        return f"{sec:.0f}s"
    if sec < 3600:
        return f"{sec / 60:.1f} min"
    hours = sec / 3600.0
    if hours < 10:
        return f"{hours:.2f} h"
    return f"{hours:.1f} h"


def clock_time(sec: float) -> str:
    """``H:MM:SS`` style duration used for media lengths."""
    sec = int(max(0.0, float(sec or 0)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def human_bitrate(kbps: int) -> str:
    kbps = int(kbps or 0)
    if kbps >= 1000:
        return f"{kbps / 1000:.1f} Mbps"
    return f"{kbps} kbps"


# --------------------------------------------------------------------------- #
#  Resolution model
# --------------------------------------------------------------------------- #

RESOLUTIONS = ["Keep original", "1080p", "720p", "480p", "360p", "240p", "144p"]

RESOLUTION_HEIGHTS = {
    "1080p": 1080,
    "720p": 720,
    "480p": 480,
    "360p": 360,
    "240p": 240,
    "144p": 144,
}

# "Auto" resolutions pick one step down from the source.
AUTO_RESOLUTION = "Auto (one step down)"


_LADDER = [144, 240, 360, 480, 720, 1080]
STANDARD_HEIGHTS = {144, 180, 240, 270, 360, 480, 540, 576, 720, 1080, 1440, 2160}


def default_resolution_for(height: int) -> str:
    """One step down from the source resolution (explicit, documented default).

    Standard heights (1080/720/480/360/240) always step down even though the
    ``<=`` ladder test below would otherwise say "Keep original" for them.
    """
    h = int(height or 0)
    if h <= 0:
        return "Keep original"
    if h in STANDARD_HEIGHTS:
        lower = [s for s in _LADDER if s < h]
        return f"{max(lower)}p" if lower else "Keep original"
    for step in _LADDER:
        if step >= h:
            return f"{step}p"
    return "1080p"


def resolve_target_height(new_resolution: str, source_height: int) -> int:
    """Pure height resolution -- no row object needed (testable in isolation)."""
    if new_resolution in (None, "", "Keep original"):
        return int(source_height or 0)
    if new_resolution == AUTO_RESOLUTION:
        return RESOLUTION_HEIGHTS.get(
            default_resolution_for(source_height), int(source_height or 0)
        )
    return int(RESOLUTION_HEIGHTS.get(new_resolution, source_height or 0))


def quality_effective(settings_crf: int, level: QualityLevel | None) -> int:
    """Apply a quality level on top of the settings base CRF (+/- 4 per step)."""
    if level is None:
        return settings_crf
    offset = {
        QualityLevel.MAX_COMPRESSION: +6,
        QualityLevel.SMALL: +3,
        QualityLevel.BALANCED: 0,
        QualityLevel.HIGH: -4,
    }[level]
    return max(0, min(51, settings_crf + offset))


# --------------------------------------------------------------------------- #
#  Content types
# --------------------------------------------------------------------------- #

CONTENT_TYPES = [
    "Static / slideshow",
    "Simple 2D animation",
    "Detailed 2D animation",
    "Talking head",
    "3D / CGI",
    "Gaming",
    "Live-action film",
    "Action / sports",
]

DEFAULT_CONTENT_TYPE = "Live-action film"


def coerce_content_type(name: str) -> str:
    if name in CONTENT_TYPES:
        return name
    return DEFAULT_CONTENT_TYPE


def coerce_action(value) -> Action:
    if isinstance(value, Action):
        return value
    for a in Action:
        if a.value == value or a.name == str(value).upper():
            return a
    return Action.CONVERT


def coerce_field_defaults(row: VideoRow) -> VideoRow:
    """Normalise free-form strings (e.g. loaded from a saved session)."""
    row.content_type = coerce_content_type(row.content_type)
    row.action = coerce_action(row.action)
    if row.new_resolution not in RESOLUTIONS and row.new_resolution != AUTO_RESOLUTION:
        row.new_resolution = default_resolution_for(row.height)
    return row


@dataclass
class QueueStats:
    total: int = 0
    selected: int = 0
    runnable: int = 0
    skipped: int = 0
    est_bytes: int = 0
    est_sec: float = 0.0
    source_bytes: int = 0
    done_bytes: int = 0
    finished: int = 0
    failed: int = 0

    @property
    def save_bytes(self) -> int:
        return max(0, self.source_bytes - self.est_bytes)


@dataclass
class SessionState:
    """Persisted between runs (JSON-able)."""

    last_folder: str = ""
    settings: dict = field(default_factory=dict)
