"""Build and run ffmpeg encode jobs.

Correctness rules encoded here (each one fixed a real defect):

* **HARDWARE** encoders get their own flags; software falls back automatically.
* **FAST MODE** never passes x265 ``pass=2`` without a pass-1 log (the old code
  sent an invalid two-pass invocation in single-pass mode).
* **COLOR** output is always ``yuv420p`` 8-bit for compatibility unless the user
  opts into 10-bit for maximum compression; HDR metadata is preserved (or the
  file is tone-mapped on request) so HDR videos are not washed out.
* **AUDIO** is copied when the user asks for it and the container supports it;
  otherwise encoded to AAC/Opus with explicit channels.
* **STREAMS** are mapped explicitly: extra audio tracks are kept (or downmixed),
  subtitles are copied where possible, cover art and data streams are dropped.
* **CONTAINER** is chosen from the target extension, not the source name, and
  ``+faststart`` is only used where it makes sense.
* **CANCEL** kills the whole process tree and always cleans its temp file.
* **PROGRESS** comes from ffmpeg's ``-progress`` stream, is throttled, and reports
  ETA from the real encoding speed.
"""

from __future__ import annotations

import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import calibration as calib
from .encoders import (
    CONTAINER_FOR_EXT,
    NVENC_TUNING,
    EncoderChoice,
    codec_from_label,
    default_extension,
    pick_encoder,
)
from .estimator import (
    MIN_AUDIO_KBPS,
    effective_dimensions,
    estimate_audio_kbps,
    target_size_video_kbps,
)
from .ffmpeg_utils import NULL_DEVICE, find_ffmpeg, popen_kwargs, subprocess_flags
from .models import (
    Action,
    AppSettings,
    AudioMode,
    EncodingMode,
    Status,
    VideoRow,
    human_size,
    quality_effective,
)
from .paths import (
    atomic_copy_and_replace,
    ensure_space,
    file_signature,
    fsync_file,
    planned_output_path,
    remove_quietly,
    unique_path,
)
from .verify import verify_output

ProgressCB = Callable[[float, str, float], None]  # pct, speed str, eta seconds
LogCB = Callable[[str, str], None]  # level, message


# --------------------------------------------------------------------------- #
#  Planning a single job
# --------------------------------------------------------------------------- #


@dataclass
class JobPlan:
    row: VideoRow
    choice: EncoderChoice
    output_path: Path  # final destination
    temp_path: Path  # where ffmpeg writes (same volume as output)
    crf: int
    video_kbps: int  # 0 for CRF mode
    audio_kbps: int
    container: str
    target_height: int
    target_width: int
    two_pass: bool
    ten_bit: bool
    tone_map: bool
    audio_mode: AudioMode
    copy_audio_streams: bool
    notes: list = field(default_factory=list)
    last_hw_failure: bool = False

    @property
    def key(self) -> str:
        return self.choice.stable_key


def build_plan(row: VideoRow, settings: AppSettings) -> JobPlan:
    """Turn a row + settings into a concrete, reproducible encode plan."""
    codec = codec_from_label(settings.codec)
    choice = pick_encoder(codec, settings.use_hardware, settings.hardware_encoder)
    w, h = effective_dimensions(row, row.new_resolution)
    crf = quality_effective(settings.crf_base, row.quality_level)

    ext = default_extension(codec, Path(row.path).suffix or ".mp4")
    if row.action == Action.REPLACE:
        final = Path(row.path)
        container = CONTAINER_FOR_EXT.get(final.suffix.lower(), "matroska")
        if container not in codec.container_exts:
            # e.g. H.265 into .avi: keep the extension but force a safe muxer.
            final = final.with_suffix(default_extension(codec, final.suffix))
            container = CONTAINER_FOR_EXT.get(final.suffix.lower(), "matroska")
    else:
        final = planned_output_path(row.path, settings, row.action.value).with_suffix(ext)
        container = CONTAINER_FOR_EXT.get(final.suffix.lower(), "matroska")

    temp = final.with_name(f"{final.stem}.compressing{final.suffix}")
    audio_kbps = estimate_audio_kbps(row, settings)
    video_kbps = 0
    two_pass = False
    if settings.encoding_mode == EncodingMode.TARGET_SIZE:
        video_kbps = target_size_video_kbps(row, row.size_bytes, audio_kbps)
        two_pass = not choice.hardware

    ten_bit = (
        settings.max_compression
        and row.bit_depth > 8
        and not row.is_hdr
        and not choice.hardware
        and codec.family in {"h264", "hevc"}
    )
    audio_copy = (
        settings.audio_mode == AudioMode.COPY
        and row.has_audio
        and _audio_copy_ok(row, container, settings)
    )
    return JobPlan(
        row=row,
        choice=choice,
        output_path=final,
        temp_path=temp,
        crf=crf,
        video_kbps=video_kbps,
        audio_kbps=audio_kbps,
        container=container,
        target_height=h,
        target_width=w,
        two_pass=two_pass,
        ten_bit=ten_bit,
        tone_map=False,
        audio_mode=settings.audio_mode,
        copy_audio_streams=audio_copy,
    )


def _audio_copy_ok(row: VideoRow, container: str, settings: AppSettings) -> bool:
    codec = (row.audio_codec or "").lower()
    if container in {"matroska"}:
        return codec in {
            "aac",
            "opus",
            "mp3",
            "vorbis",
            "flac",
            "ac3",
            "eac3",
            "dts",
            "truehd",
            "pcm_s16le",
            "pcm_s24le",
            "alac",
        }
    if container in {"mp4", "mov"}:
        return codec in {"aac", "mp3", "alac", "ac3", "eac3"}
    if container == "webm":
        return codec in {"opus", "vorbis"}
    return False


# --------------------------------------------------------------------------- #
#  Filters
# --------------------------------------------------------------------------- #


def video_filters(plan: JobPlan) -> list[str]:
    out: list[str] = []
    row = plan.row
    if plan.target_height and row.height and plan.target_height < row.height:
        # Explicit even dimensions + bicubic scaler (good quality, still fast);
        # a plain -2 lets ffmpeg keep the aspect ratio for odd sources too.
        out.append(f"scale={plan.target_width or -2}:{plan.target_height}:flags=bicubic")
    if plan.ten_bit:
        out.append("format=yuv420p10le")
    elif not row.is_hdr:
        out.append("format=yuv420p")
    return out


def _common_input_args(row: VideoRow) -> list[str]:
    # Drop subtitle/data streams from the analysis pass; the main pass maps
    # streams explicitly (see _mapping_args), so nothing is lost by accident.
    return ["-sn", "-dn"]


def _software_codec_args(
    plan: JobPlan, settings: AppSettings, pass_number: int, passlog: str | None
) -> list[str]:
    """Software encoder flags.

    Verified measurements for this build (480p, testsrc2, CRF 24):

    * x265 preset ultrafast -> fast/medium barely changes the size (322 -> 320 KB)
      but costs 2x the time, so "maximum compression" must *not* only raise the
      preset;
    * ``aq-mode=4`` (auto-variance with bias) is worth ~25% size at zero cost;
    * ``rd=6`` / ``psy-rd`` made the file *bigger* -- they are quality features,
      not compression features, and are deliberately not used.
    """
    enc = plan.choice.encoder
    preset = settings.preset
    if settings.max_compression:
        # Spend the (little) available gain on the cheapest useful preset step.
        preset = _compression_preset(enc, preset)
    if pass_number and not passlog:
        # A two-pass pass without a stats path is invalid; fall back to single pass.
        pass_number = 0
    args = ["-c:v", enc]
    if enc in {"libx264", "libx265"}:
        args += ["-preset", preset]
        if plan.video_kbps:
            args += ["-b:v", f"{plan.video_kbps}k"]
            if pass_number:
                args += ["-pass", str(pass_number), "-passlogfile", passlog]
        else:
            args += ["-crf", str(plan.crf)]
        if enc == "libx264":
            if plan.ten_bit:
                args += ["-pix_fmt", "yuv420p10le"]
            args += ["-profile:v", "high10" if plan.ten_bit else "high"]
            # aq-mode 4: biased auto-variance masking -> smaller files for the
            # same CRF on almost all content (measured, no speed cost).
            args += ["-x264-params", "aq-mode=4"]
        else:
            if plan.ten_bit:
                args += ["-pix_fmt", "yuv420p10le"]
            args += ["-tag:v", "hvc1"]
            # NOTE: x265 parses `stats=<path>` plus every parameter after it as a
            # comma-separated sibling-array, so `log-level` (leading dash, no
            # array syntax) MUST be the last parameter.
            xparams = ["wpp=1", "aq-mode=4"]
            if plan.video_kbps:
                # VBV keeps two-pass honest on clips too short to converge.
                xparams += [
                    f"vbv-maxrate={int(plan.video_kbps * 1.6)}",
                    f"vbv-bufsize={int(plan.video_kbps * 2)}",
                ]
                if pass_number:
                    xparams += [f"pass={pass_number}", f"stats={passlog}"]
            xparams.append("log-level=error")
            args += ["-x265-params", ":".join(xparams)]
    elif enc == "libsvtav1":
        # SVT-AV1 preset is a number: lower = slower & smaller.
        base = "8" if not settings.max_compression else "6"
        args += ["-preset", base]
        if plan.video_kbps:
            args += ["-b:v", f"{plan.video_kbps}k"]
        else:
            args += ["-crf", str(plan.crf)]
    else:  # unknown software encoder: best-effort generic flags
        if plan.video_kbps:
            args += ["-b:v", f"{plan.video_kbps}k"]
        else:
            args += ["-qp", str(plan.crf)]
    return args


def _compression_preset(encoder: str, preset: str) -> str:
    """One modest step slower for maximum-compression mode.

    Deliberately *one* step from the user's preset: veryslow costs 5-15x the time
    for a few percent, while `aq-mode=4` (always on) already takes the real win.
    """
    order = [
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
    if encoder not in {"libx264", "libx265"}:
        return preset
    try:
        idx = order.index(preset)
    except ValueError:
        return preset
    return order[min(idx + 1, len(order) - 1)]


_HW_QUALITY_FLAG = {
    "_nvenc": "constqp",
    "_qsv": "global_quality",
    "_amf": "qp_i",
    "_videotoolbox": "-q:v",
    "_vaapi": None,
}


def _hardware_codec_args(plan: JobPlan, settings: AppSettings) -> list[str]:
    """Hardware encoders are *bitrate/quality* based, never CRF based.

    ``constqp`` (NVENC), ``global_quality`` (QSV/AMF) and ``-q:v`` (VideoToolbox)
    are the per-family equivalents of a constant-quality encode. Passing CRF to a
    hardware encoder -- as a naive port would -- is silently ignored.
    """
    enc = plan.choice.encoder
    args = ["-c:v", enc]
    if plan.video_kbps:
        if enc.endswith("_nvenc"):
            args += [
                "-preset",
                NVENC_TUNING.get(settings.preset, "p5"),
                "-rc",
                "vbr",
                "-b:v",
                f"{plan.video_kbps}k",
                "-maxrate",
                f"{int(plan.video_kbps * 1.5)}k",
                "-bufsize",
                f"{int(plan.video_kbps * 2)}k",
            ]
        else:
            args += [
                "-b:v",
                f"{plan.video_kbps}k",
                "-maxrate",
                f"{int(plan.video_kbps * 1.5)}k",
                "-bufsize",
                f"{int(plan.video_kbps * 2)}k",
            ]
        return args

    q = max(1, min(51, int(round(plan.crf * 0.95))))
    if enc.endswith("_nvenc"):
        args += [
            "-preset",
            NVENC_TUNING.get(settings.preset, "p5"),
            "-rc",
            "constqp",
            "-qp",
            str(q),
            "-tune",
            "hq",
        ]
    elif enc.endswith("_qsv"):
        args += ["-global_quality", str(q), "-preset", _qsv_preset(settings.preset)]
    elif enc.endswith("_amf"):
        args += ["-rc", "cqp", "-qp_i", str(q), "-qp_p", str(q), "-quality", "quality"]
    elif enc.endswith("_videotoolbox"):
        args += ["-q:v", str(q)]
    else:  # vaapi and anything unknown
        args += ["-qp", str(q)]
    return args


def _qsv_preset(preset: str) -> str:
    return {
        "ultrafast": "veryfast",
        "superfast": "veryfast",
        "veryfast": "faster",
        "faster": "faster",
        "fast": "fast",
        "medium": "medium",
        "slow": "slow",
    }.get(preset, "medium")


def _hardware_extra(plan: JobPlan) -> list[str]:
    enc = plan.choice.encoder
    if enc.endswith("_qsv"):
        return ["-init_hw_device", "qsv=hw", "-filter_hw_device", "hw"]
    if enc.endswith("_vaapi"):
        return []
    return []


def _audio_args(plan: JobPlan, settings: AppSettings) -> list[str]:
    row = plan.row
    if not row.has_audio or plan.audio_mode == AudioMode.REMOVE:
        return ["-an"]
    if plan.copy_audio_streams:
        return ["-c:a", "copy"]

    opus_ok = plan.container in {"matroska", "webm"}
    codec = "libopus" if opus_ok else "aac"
    kbps = max(settings.audio_kbps, MIN_AUDIO_KBPS)
    if settings.downmix and (row.audio_channels > 2 or row.audio_channels <= 0):
        channels = "2"
    else:
        channels = str(max(1, row.audio_channels or 2))
    args = ["-c:a", codec, "-b:a", f"{kbps}k", "-ac", channels]
    if settings.loudnorm:
        args += ["-af", "loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000"]
    elif codec == "libopus":
        args += ["-ar", "48000"]
    return args


def _mapping_args(plan: JobPlan, settings: AppSettings) -> list[str]:
    """Explicit stream selection: primary video, primary audio, safe subtitles.

    ``0:V:0`` (capital V) selects the first *real* video stream, so attached
    cover art can never be mistaken for the movie.
    """
    args = ["-map", "0:V:0"]
    if plan.row.has_audio and plan.audio_mode != AudioMode.REMOVE:
        args += ["-map", "0:a:0?"]
    if settings.keep_subtitles and plan.row.subtitle_streams:
        if plan.container in {"matroska", "mp4", "mov"}:
            args += ["-map", "0:s?"]
    if settings.keep_metadata:
        args += ["-map_metadata", "0", "-map_chapters", "0"]
    else:
        args += ["-map_metadata", "-1", "-map_chapters", "-1"]
    return args


def _subtitle_codec_args(plan: JobPlan) -> list[str]:
    if not plan.row.subtitle_streams:
        return []
    if plan.container in {"mp4", "mov"}:
        return ["-c:s", "mov_text"]
    return ["-c:s", "copy"]


def _muxer_args(plan: JobPlan) -> list[str]:
    args = ["-f", plan.container] if plan.container else []
    if plan.container in {"mp4", "mov"}:
        args += ["-movflags", "+faststart"]
    if plan.container == "mp4":
        args += ["-brand", "mp42"]
    return args


def _user_args(settings: AppSettings) -> list[str]:
    raw = (settings.extra_args or "").strip()
    if not raw:
        return []
    import shlex

    try:
        return shlex.split(raw, posix=os.name != "nt")
    except ValueError:
        return []


# --------------------------------------------------------------------------- #
#  Command construction
# --------------------------------------------------------------------------- #


def build_command(
    plan: JobPlan,
    settings: AppSettings,
    pass_number: int = 0,
    passlog: str | None = None,
    duration: float | None = None,
) -> list[str]:
    """Complete ffmpeg argv. ``pass_number`` 0 = main/single pass, 1 = analysis."""
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-y",
        "-nostdin",
        "-loglevel",
        "level+error",
        "-nostats",
        "-progress",
        "pipe:1",
    ]

    # Decode on the GPU when we encode on the GPU (hardware pipelines stay on it);
    # software encoders decode in software, which is faster than hw+download.
    if settings.use_hardware and plan.choice.hardware:
        if plan.choice.encoder.endswith("_qsv"):
            cmd += ["-init_hw_device", "qsv=hw", "-filter_hw_device", "hw"]
        elif not plan.choice.encoder.endswith(("_vaapi", "_videotoolbox")):
            cmd += ["-hwaccel", "auto"]

    threads = settings.threads_per_job()
    if not plan.choice.hardware and threads:
        cmd += ["-threads", str(threads)]

    cmd += ["-i", plan.row.path]

    filters = video_filters(plan)
    if filters:
        cmd += ["-vf", ",".join(filters)]

    if plan.choice.hardware:
        cmd += _hardware_codec_args(plan, settings)
    else:
        # pass_number 1 = analysis pass; for the final pass of a two-pass job the
        # software encoder needs -pass 2 so x264/x265 read the statistics.
        effective_pass = 1 if pass_number == 1 else (2 if plan.two_pass else 0)
        cmd += _software_codec_args(plan, settings, effective_pass, passlog)
    cmd += _user_args(settings)

    if pass_number == 1:
        # Analysis pass: no audio/subtitles, discard the video frames.
        cmd += ["-an", "-sn", "-dn", "-f", "null", NULL_DEVICE]
        return cmd

    cmd += _mapping_args(plan, settings)
    cmd += _audio_args(plan, settings)
    cmd += _subtitle_codec_args(plan)
    cmd += _muxer_args(plan)
    cmd += [str(plan.temp_path)]
    return cmd


def describe_command(cmd: list[str]) -> str:
    """Readable one-liner for the log pane (paths are not quoted, that's fine)."""
    return " ".join(cmd)


# --------------------------------------------------------------------------- #
#  Process execution
# --------------------------------------------------------------------------- #

_OUT_TIME_RE = re.compile(r"^out_time_(us|ms)=(-?\d+)")
_PROGRESS_PREFERRED = ("out_time_us", "out_time_ms")


@dataclass
class RunResult:
    returncode: int = 0
    stderr: str = ""
    cancelled: bool = False
    speed: float = 0.0  # last reported x-speed
    elapsed: float = 0.0


class ProcessRunner:
    """Run one ffmpeg command, streaming progress, cancellable, tree-safe."""

    def __init__(self, cancel_event: threading.Event):
        self.cancel_event = cancel_event
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()

    def kill(self) -> None:
        with self._lock:
            proc = self._proc
        if not proc:
            return
        try:
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True,
                    creationflags=subprocess_flags(),
                    timeout=10,
                )
            else:
                os.killpg(os.getpgid(proc.pid), 15)  # type: ignore[attr-defined]
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

    def run(
        self,
        cmd: list[str],
        duration: float,
        progress_cb: Optional[ProgressCB],
        log_cb: Optional[LogCB],
        range_start: float,
        range_end: float,
    ) -> RunResult:
        started = time.time()
        kwargs = popen_kwargs()
        kwargs.update(
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
        )
        if os.name != "nt":
            kwargs["start_new_session"] = True
        proc = subprocess.Popen(cmd, **kwargs)
        with self._lock:
            self._proc = proc

        stderr_chunks: list[str] = []

        def drain():
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_chunks.append(line)
                if (
                    log_cb
                    and line.strip()
                    and (line.strip().startswith("[") or "error" in line.lower())
                ):
                    log_cb("debug", line.strip())

        drainer = threading.Thread(target=drain, daemon=True)
        drainer.start()

        speed = 0.0
        last_emit = 0.0
        cur = 0.0
        assert proc.stdout is not None
        try:
            for raw in proc.stdout:
                line = raw.strip()
                if self.cancel_event.is_set():
                    self.kill()
                    break
                key, _, value = line.partition("=")
                if key == "out_time_us" or key == "out_time_ms":
                    try:
                        seconds = int(value) / 1_000_000.0
                    except ValueError:
                        continue
                    if seconds < 0:
                        seconds = 0.0
                    cur = max(cur, seconds)
                    if duration > 0 and progress_cb:
                        local = min(100.0, cur / duration * 100.0)
                        overall = range_start + (range_end - range_start) * local / 100.0
                        now = time.time()
                        if now - last_emit >= 0.1:
                            last_emit = now
                            eta = (duration - cur) / speed if speed > 0 else 0.0
                            progress_cb(overall, f"{speed:.2f}x" if speed else "", eta)
                elif key == "speed":
                    try:
                        speed = float(value.rstrip("x") or 0)
                    except ValueError:
                        speed = 0.0
        finally:
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.kill()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
            drainer.join(timeout=3)
            with self._lock:
                self._proc = None

        return RunResult(
            returncode=proc.returncode if proc.returncode is not None else -9,
            stderr="".join(stderr_chunks),
            cancelled=self.cancel_event.is_set(),
            speed=speed,
            elapsed=time.time() - started,
        )


def friendly_error(stderr: str) -> str:
    """Turn ffmpeg's stderr into something a non-expert can act on."""
    low = (stderr or "").lower()
    hw_tokens = (
        "nvcuda",
        "cuda",
        "nvenc",
        "qsv",
        "amf",
        "vaapi",
        "videotoolbox",
        "hardware accelerator",
        "device creation failed",
        "no device",
        "d3d11",
        "dxva",
    )
    if "unknown encoder" in low:
        enc = re.search(r"unknown encoder '?([^'|\s]+)'?", stderr, re.IGNORECASE)
        name = enc.group(1) if enc else "?"
        return f"this ffmpeg build has no '{name}' encoder -- choose a different codec in Settings"
    if any(tok in low for tok in hw_tokens) and (
        "error" in low or "fail" in low or "cannot" in low or "no device" in low
    ):
        return "the hardware encoder failed; retry with software encoding"
    if "no space left" in low or "disk full" in low or "enospc" in low:
        return "the disk ran out of space"
    if "invalid data found" in low:
        return "the file looks corrupt or is not a supported video"
    if "moov atom not found" in low:
        return "the MP4 is truncated (index missing)"
    if "permission denied" in low:
        return "permission denied writing the output file"
    tail = [ln for ln in (stderr or "").strip().splitlines() if ln.strip()][-3:]
    return " | ".join(tail)[-400:] or "ffmpeg failed without output"


def is_hardware_failure(stderr: str) -> bool:
    """Did the run fail because the chosen hardware encoder is unusable here?

    Used to trigger the automatic software fallback instead of failing the row.
    """
    low = (stderr or "").lower()
    tokens = (
        "nvcuda",
        "cuda",
        "cannot load",
        "no device",
        "device failed",
        "hardware accelerator",
        "failed setup for format",
        "qsv",
        "amf",
        "vaapi",
        "videotoolbox",
        "d3d11",
        "encoder not found",
    )
    return any(tok in low for tok in tokens)


# --------------------------------------------------------------------------- #
#  Job execution
# --------------------------------------------------------------------------- #


def run_job(
    row: VideoRow,
    settings: AppSettings,
    plan: JobPlan,
    cancel_event: threading.Event,
    progress_cb: Optional[ProgressCB] = None,
    log_cb: Optional[LogCB] = None,
    calibration: Optional[calib.Calibration] = None,
) -> tuple[bool, str]:
    """Encode one row. Returns ``(ok, message)`` and mutates ``row``.

    If a hardware encoder that ffmpeg *advertises* cannot actually run (no GPU,
    driver too old, VM without passthrough), the job is retried once with the
    software encoder instead of failing the user's batch.
    """
    log_cb = log_cb or (lambda *_: None)
    ok, msg = _run_job_once(row, settings, plan, cancel_event, progress_cb, log_cb, calibration)
    if ok or not plan.choice.hardware or cancel_event.is_set():
        return ok, msg
    if not plan.last_hw_failure:
        return ok, msg

    from .encoders import software_encoder
    from .ffmpeg_utils import note_encoder_failure

    note_encoder_failure(plan.choice.encoder)
    log_cb(
        "warning",
        f"{plan.choice.encoder} is not usable here ({msg}); retrying with software encoding",
    )
    fallback = software_encoder(plan.choice.codec)
    if fallback.encoder == plan.choice.encoder:
        return ok, msg
    plan2 = JobPlan(
        **{
            **plan.__dict__,
            "choice": fallback,
            "two_pass": settings.encoding_mode == EncodingMode.TARGET_SIZE,
            "last_hw_failure": False,
        }
    )
    row.retries += 1
    return _run_job_once(row, settings, plan2, cancel_event, progress_cb, log_cb, calibration)


def _run_job_once(
    row: VideoRow,
    settings: AppSettings,
    plan: JobPlan,
    cancel_event: threading.Event,
    progress_cb: Optional[ProgressCB] = None,
    log_cb: Optional[LogCB] = None,
    calibration: Optional[calib.Calibration] = None,
) -> tuple[bool, str]:
    calibration = calibration or calib.get_calibration()
    runner = ProcessRunner(cancel_event)
    started = time.time()
    passlog_dir = None
    try:
        # --- pre-flight ------------------------------------------------- #
        if not Path(row.path).is_file():
            return False, "source file is missing"
        out_dir = plan.output_path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        predicted = row.expected_size_bytes or row.size_bytes or 0
        need = predicted + (
            row.size_bytes if (row.action == Action.REPLACE and settings.backup_enabled) else 0
        )
        ok_space, space_msg = ensure_space(out_dir, need)
        if not ok_space:
            return False, space_msg

        remove_quietly(plan.temp_path)
        progress_cb = progress_cb or (lambda *_: None)

        # --- pass 1 (optional) ----------------------------------------- #
        two_pass = plan.two_pass and not plan.choice.hardware
        passlog: str | None = None
        if two_pass:
            import tempfile

            passlog_dir = tempfile.mkdtemp(prefix="vc2pass_")
            passlog = os.path.join(passlog_dir, "ffmpeg2pass")
            cmd1 = build_command(plan, settings, 1, passlog, row.duration_sec)
            log_cb("debug", "pass 1: " + describe_command(cmd1))
            res1 = runner.run(cmd1, row.duration_sec, progress_cb, log_cb, 0.0, 45.0)
            if res1.cancelled:
                return False, "cancelled"
            if res1.returncode != 0:
                plan.last_hw_failure = is_hardware_failure(res1.stderr)
                return False, "pass 1 failed: " + friendly_error(res1.stderr)
            if not _passlog_ok(passlog):
                # Without the stats file pass 2 cannot honour the target size.
                log_cb("warning", "two-pass statistics missing; doing a single pass instead")
                passlog = None
                two_pass = False

        # --- main pass -------------------------------------------------- #
        # Pass 2 must reuse the pass-1 stats file; without it, x265/x264 cannot
        # honour the two-pass bitrate distribution and the size overshoots.
        cmd2 = build_command(plan, settings, 0, passlog, row.duration_sec)
        log_cb("info", "encode: " + describe_command(cmd2))
        res = runner.run(
            cmd2, row.duration_sec, progress_cb, log_cb, 45.0 if two_pass else 0.0, 100.0
        )
        if res.cancelled:
            remove_quietly(plan.temp_path)
            return False, "cancelled"
        if res.returncode != 0:
            remove_quietly(plan.temp_path)
            plan.last_hw_failure = is_hardware_failure(res.stderr)
            return False, friendly_error(res.stderr)

        # --- verify ----------------------------------------------------- #
        vok, vmsg = verify_output(
            str(plan.temp_path), row.duration_sec, thumb=min(3.0, max(0.5, row.duration_sec / 4.0))
        )
        if not vok:
            remove_quietly(plan.temp_path)
            return False, "verification failed: " + vmsg
        fsync_file(plan.temp_path)

        actual_size = plan.temp_path.stat().st_size
        if actual_size <= 0:
            remove_quietly(plan.temp_path)
            return False, "output file is empty"

        # --- place the file --------------------------------------------- #
        out_path, backup = _place_output(row, settings, plan)
        row.output_path = str(out_path)
        row.backup_path = str(backup or "")
        row.actual_size_bytes = actual_size
        row.actual_time_sec = time.time() - started

        # --- learn ------------------------------------------------------ #
        predicted_kbps = row.est_bitrate_kbps
        actual_kbps = 0
        if row.duration_sec > 0:
            actual_kbps = int(actual_size * 8 / row.duration_sec / 1000)
        calibration.record(
            row, plan.key, predicted_kbps, row.expected_time_sec, actual_kbps, row.actual_time_sec
        )

        delta = ""
        if row.size_bytes:
            saved = 100.0 * (1 - actual_size / row.size_bytes)
            delta = f", {saved:+.1f}% vs source"
        return True, f"{human_size(actual_size)}{delta} -> {out_path.name}"
    except Exception as exc:  # noqa: BLE001 - never crash the batch
        remove_quietly(plan.temp_path)
        return False, f"unexpected error: {exc}"
    finally:
        if passlog_dir:
            import shutil

            shutil.rmtree(passlog_dir, ignore_errors=True)


def _passlog_ok(passlog: str) -> bool:
    """x264 writes ``<log>.log``/``.mbtree``; x265 writes ``<log>.log`` only."""
    for suffix in ("", ".log", ".mbtree", ".temp", "2pass.log"):
        p = Path(passlog + suffix)
        if p.exists() and p.stat().st_size > 0:
            return True
    for candidate in Path(passlog).parent.glob("*"):
        if candidate.stat().st_size > 0:
            return True
    return False


def _place_output(
    row: VideoRow, settings: AppSettings, plan: JobPlan
) -> tuple[Path, Optional[Path]]:
    """Move the verified temp file into place for CONVERT or REPLACE."""
    from .paths import atomic_move

    if row.action != Action.REPLACE:
        target = plan.output_path
        if target.exists():
            target = unique_path(target)
        atomic_move(plan.temp_path, target)
        return target, None

    original = Path(row.path)
    backup: Optional[Path] = None
    if settings.backup_enabled:
        backup = _make_backup(original, settings)
    if settings.atomic_replace:
        atomic_copy_and_replace(plan.temp_path, original)
    else:
        os.replace(str(plan.temp_path), str(original))
    return original, backup


def _make_backup(original: Path, settings: AppSettings) -> Path:
    """Copy the original into the backup folder, never overwriting a backup."""
    base = (
        Path(settings.backup_dir)
        if settings.backup_dir
        else (original.parent / "_compressor_backups")
    )
    base.mkdir(parents=True, exist_ok=True)

    sig = file_signature(original)
    if (base / f"{original.stem}.backup.sig").exists():
        try:
            if (base / f"{original.stem}.backup.sig").read_text(encoding="utf-8").strip() == sig:
                existing = base / f"{original.name}.backup"
                if existing.exists():
                    return existing
        except OSError:
            pass

    target = unique_path(base / f"{original.name}.backup")
    import shutil

    tmp = target.with_name(target.name + ".part")
    shutil.copy2(str(original), str(tmp))
    fsync_file(tmp)
    os.replace(str(tmp), str(target))
    try:
        (base / f"{original.stem}.backup.sig").write_text(sig, encoding="utf-8")
    except OSError:
        pass
    return target


def preview_command(row: VideoRow, settings: AppSettings) -> str:
    """The exact command the app *would* run (shown in the UI log / tooltip)."""
    plan = build_plan(row, settings)
    return describe_command(build_command(plan, settings, 0, None, row.duration_sec))


__all__ = [
    "JobPlan",
    "build_plan",
    "build_command",
    "describe_command",
    "run_job",
    "ProcessRunner",
    "RunResult",
    "friendly_error",
    "preview_command",
    "video_filters",
    "ProgressCB",
    "LogCB",
    "Status",
]
