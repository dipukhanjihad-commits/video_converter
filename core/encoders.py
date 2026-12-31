"""Encoder registry: which encoder binary is used, and which args it takes.

Keeps *all* knowledge of specific ffmpeg encoders (libx264 / libx265 / NVENC /
QSV / AMF / VideoToolbox) in one place so the command builder stays readable and
so the UI can offer exactly what this machine's ffmpeg can actually run.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import ffmpeg_utils as fu


@dataclass(frozen=True)
class Codec:
    key: str  # stable id
    label: str  # UI label
    family: str  # "h264" | "hevc" | "av1"
    sw_encoder: str  # software encoder name
    hw_encoders: tuple  # candidate hardware encoders, best first
    container_exts: tuple
    crf_range: tuple
    crf_default: int
    quality_scale: str  # how quality maps


CODECS = [
    Codec(
        key="h265",
        label="H.265 (HEVC)",
        family="hevc",
        sw_encoder="libx265",
        hw_encoders=("hevc_nvenc", "hevc_qsv", "hevc_amf", "hevc_videotoolbox", "hevc_vaapi"),
        container_exts=(".mp4", ".mkv", ".mov"),
        crf_range=(16, 40),
        crf_default=26,
        quality_scale="crf",
    ),
    Codec(
        key="h264",
        label="H.264 (AVC)",
        family="h264",
        sw_encoder="libx264",
        hw_encoders=("h264_nvenc", "h264_qsv", "h264_amf", "h264_videotoolbox", "h264_vaapi"),
        container_exts=(".mp4", ".mkv", ".mov"),
        crf_range=(14, 40),
        crf_default=22,
        quality_scale="crf",
    ),
    Codec(
        key="av1",
        label="AV1 (SVT-AV1)",
        family="av1",
        sw_encoder="libsvtav1",
        hw_encoders=("av1_nvenc", "av1_qsv", "av1_amf"),
        container_exts=(".mp4", ".mkv", ".webm"),
        crf_range=(18, 55),
        crf_default=32,
        quality_scale="crf",
    ),
]

CODEC_BY_KEY = {c.key: c for c in CODECS}
CODEC_BY_LABEL = {c.label: c for c in CODECS}


def codec_from_label(label_or_key: str) -> Codec:
    if label_or_key in CODEC_BY_LABEL:
        return CODEC_BY_LABEL[label_or_key]
    if label_or_key in CODEC_BY_KEY:
        return CODEC_BY_KEY[label_or_key]
    return CODEC_BY_KEY["h265"]


# --------------------------------------------------------------------------- #
#  Selection
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class EncoderChoice:
    codec: Codec
    encoder: str  # ffmpeg encoder name actually used
    hardware: bool

    @property
    def label(self) -> str:
        return self.encoder + (" (hardware)" if self.hardware else " (software)")

    @property
    def stable_key(self) -> str:
        """Identity used for per-encoder calibration (bitrate efficiency differs a lot)."""
        return f"{self.codec.key}:{self.encoder}"


def software_encoder(codec: Codec) -> EncoderChoice:
    name = codec.sw_encoder
    if _usable(name):
        return EncoderChoice(codec, name, False)
    for fallback_key in ("hevc", "h264"):
        fallback = CODEC_BY_KEY[fallback_key]
        if _usable(fallback.sw_encoder):
            return EncoderChoice(fallback, fallback.sw_encoder, False)
    return EncoderChoice(CODEC_BY_KEY["h264"], "libx264", False)


def _usable(name: str) -> bool:
    """Listed *and* not known-broken on this machine."""
    return fu.has_encoder(name) and not fu.encoder_failed(name)


def pick_encoder(codec: Codec, use_hardware: bool, preferred: str = "auto") -> EncoderChoice:
    """Choose the encoder, honouring an explicit preference when still available."""
    if use_hardware and preferred and preferred != "auto":
        if _usable(preferred):
            return EncoderChoice(codec, preferred, True)
    if use_hardware:
        for name in codec.hw_encoders:
            if _usable(name):
                return EncoderChoice(codec, name, True)
    return software_encoder(codec)


def available_encoder_choices(use_hardware: bool = True) -> list[EncoderChoice]:
    """Everything usable on this machine -- drives the Settings dropdown."""
    choices: list[EncoderChoice] = []
    for codec in CODECS:
        if fu.has_encoder(codec.sw_encoder):
            choices.append(EncoderChoice(codec, codec.sw_encoder, False))
        if use_hardware:
            for name in codec.hw_encoders:
                if _usable(name):
                    choices.append(EncoderChoice(codec, name, True))
    return choices


def hardware_summary() -> str:
    names = fu.available_hw_encoders()
    if not names:
        return "No hardware encoder detected (software x265/x264 only)"
    pretty = {
        "_nvenc": "NVIDIA NVENC",
        "_qsv": "Intel Quick Sync",
        "_amf": "AMD AMF",
        "_videotoolbox": "Apple VideoToolbox",
        "_vaapi": "VAAPI",
    }
    kinds = []
    for suffix, label in pretty.items():
        if any(n.endswith(suffix) for n in names):
            kinds.append(label)
    return "Hardware available: " + ", ".join(kinds)


# --------------------------------------------------------------------------- #
#  Presets / containers
# --------------------------------------------------------------------------- #

PRESETS = [
    "ultrafast",
    "superfast",
    "veryfast",
    "faster",
    "fast",
    "medium",
    "slow",
    "slower",
    "veryslow",
]

# Presets that make sense in "maximum compression" mode per encoder family.
SLOW_PRESETS = {"libx264": "veryslow", "libx265": "slower", "libsvtav1": "6"}

NVENC_PRESETS = ["p1", "p2", "p3", "p4", "p5", "p6", "p7"]
NVENC_TUNING = {
    "ultrafast": "p1",
    "superfast": "p1",
    "veryfast": "p2",
    "faster": "p3",
    "fast": "p4",
    "medium": "p5",
    "slow": "p6",
    "slower": "p7",
    "veryslow": "p7",
}

CONTAINER_FOR_EXT = {
    ".mp4": "mp4",
    ".m4v": "mp4",
    ".mov": "mov",
    ".mkv": "matroska",
    ".webm": "webm",
    ".ts": "mpegts",
    ".mts": "mpegts",
    ".3gp": "3gp",
    ".avi": "avi",
    ".flv": "flv",
    ".wmv": "asf",
    ".mpg": "mpeg",
    ".mpeg": "mpeg",
    ".ogv": "ogg",
    ".vob": "vob",
    ".divx": "avi",
}


def container_for_extension(ext: str) -> str:
    return CONTAINER_FOR_EXT.get(ext.lower(), "")


def default_extension(codec: Codec, source_ext: str) -> str:
    """Keep the source extension when the codec fits it, else pick a sane one."""
    ext = source_ext.lower()
    if ext in codec.container_exts:
        return ext
    if codec.family == "av1":
        return ".mkv"
    return ".mp4"


def subtitle_copy_support(codec: Codec, container: str) -> bool:
    """MP4 only supports mov_text; refuse to break a batch on subtitles."""
    return container in {"matroska", "mov", "mp4"}
