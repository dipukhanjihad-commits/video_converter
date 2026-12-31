"""Shared fixtures. Tests are hermetic: no network, and encode tests are skipped
when ffmpeg is unavailable."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from core import ffmpeg_utils
from core.models import AppSettings, VideoRow

FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")

requires_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or FFPROBE is None, reason="ffmpeg/ffprobe not installed"
)


@pytest.fixture(scope="session")
def sample_video(tmp_path_factory) -> Path:
    """A short 720p clip with tone audio, generated once per session."""
    if FFMPEG is None:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "sample.mp4"
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "testsrc2=size=1280x720:rate=30:duration=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=3",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


@pytest.fixture(scope="session")
def static_video(tmp_path_factory) -> Path:
    if FFMPEG is None:
        pytest.skip("ffmpeg not installed")
    out = tmp_path_factory.mktemp("media") / "static.mp4"
    cmd = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=gray:size=640x360:rate=10:duration=6",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out


@pytest.fixture
def settings_factory():
    def make(**kwargs) -> AppSettings:
        base = dict(use_hardware=False, preset="ultrafast", parallel_jobs=1)
        base.update(kwargs)
        return AppSettings(**base)

    return make


@pytest.fixture
def row_factory():
    def make(**kwargs) -> VideoRow:
        base = dict(
            path="C:/media/clip.mp4",
            filename="clip.mp4",
            size_bytes=100 * 1024 * 1024,
            duration_sec=600.0,
            width=1920,
            height=1080,
            fps=30.0,
            video_codec="h264",
            video_bitrate_kbps=8000,
            audio_bitrate_kbps=128,
            has_audio=True,
            audio_codec="aac",
            audio_channels=2,
            pix_fmt="yuv420p",
            bit_depth=8,
            content_type="Live-action film",
            new_resolution="720p",
        )
        base.update(kwargs)
        return VideoRow(**base)

    return make


@pytest.fixture
def isolated_calibration(tmp_path, monkeypatch):
    """Point calibration at a temp file and reset the process-wide instance."""
    from core import calibration as cal_mod

    cal = cal_mod.Calibration(tmp_path / "calibration.json")
    cal_mod.set_calibration(cal)
    monkeypatch.setattr(ffmpeg_utils, "_FAILED_ENCODERS", set())
    return cal
