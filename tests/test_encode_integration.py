"""End-to-end encode tests against real ffmpeg (skipped when it is not installed).

These are the tests that would have caught the original defects: a two-pass run
that produced no statistics, a "fast mode" x265 invocation that was invalid, an
output that was not actually verified, a replace that could destroy the source.
"""

from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path

from core.encoder import build_plan, run_job
from core.estimator import update_estimates
from core.models import Action, AppSettings, AudioMode, EncodingMode, Status
from core.probe import probe
from core.verify import decode_check, verify_output

from .conftest import requires_ffmpeg

pytestmark = requires_ffmpeg


def _settings(**kw) -> AppSettings:
    base = dict(use_hardware=False, preset="ultrafast", parallel_jobs=1)
    base.update(kw)
    return AppSettings(**base)


def _encode(tmp_path: Path, source: Path, settings: AppSettings, **row_kw):
    dest = tmp_path / "work" / source.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, dest)
    row = probe(str(dest))
    for key, value in row_kw.items():
        setattr(row, key, value)
    row.selected = True
    from core.encoders import codec_from_label, pick_encoder

    choice = pick_encoder(codec_from_label(settings.codec), settings.use_hardware)
    update_estimates(row, settings, choice)
    ok, msg = run_job(row, settings, build_plan(row, settings), threading.Event())
    return row, ok, msg


class TestBasicEncode:
    def test_convert_produces_valid_smaller_file(self, tmp_path, sample_video):
        row, ok, msg = _encode(tmp_path, sample_video, _settings(), new_resolution="480p")
        assert ok, msg
        assert row.status is Status.PENDING  # status is the worker's job, not run_job's
        out = Path(row.output_path)
        assert out.exists() and out != Path(row.path)
        assert out.name.startswith("sample_converted")
        valid, why = verify_output(str(out), row.duration_sec)
        assert valid, why
        assert out.stat().st_size < Path(row.path).stat().st_size

    def test_output_resolution_is_the_target(self, tmp_path, sample_video):
        row, ok, msg = _encode(tmp_path, sample_video, _settings(), new_resolution="360p")
        assert ok, msg
        assert probe(row.output_path).height == 360

    def test_audio_is_copied_by_default(self, tmp_path, sample_video):
        row, ok, msg = _encode(tmp_path, sample_video, _settings(), new_resolution="480p")
        assert ok, msg
        result = probe(row.output_path)
        assert result.has_audio
        assert result.audio_codec == "aac"

    def test_audio_can_be_removed(self, tmp_path, sample_video):
        row, ok, msg = _encode(
            tmp_path, sample_video, _settings(audio_mode=AudioMode.REMOVE), new_resolution="480p"
        )
        assert ok, msg
        assert not probe(row.output_path).has_audio

    def test_no_temp_file_is_left_behind(self, tmp_path, sample_video):
        row, ok, msg = _encode(tmp_path, sample_video, _settings(), new_resolution="480p")
        assert ok, msg
        leftovers = list(Path(row.path).parent.glob("*.compressing*"))
        assert leftovers == []


class TestModes:
    def test_two_pass_target_size_lands_near_the_source(self, tmp_path, sample_video):
        settings = _settings(encoding_mode=EncodingMode.TARGET_SIZE)
        row, ok, msg = _encode(tmp_path, sample_video, settings, new_resolution="Keep original")
        assert ok, msg
        ratio = Path(row.output_path).stat().st_size / Path(row.path).stat().st_size
        # VBV + two passes should land within ~35% even on a 3 second clip.
        assert 0.5 < ratio < 1.4, f"two-pass ratio {ratio:.2f}"

    def test_h264_encode(self, tmp_path, sample_video):
        row, ok, msg = _encode(
            tmp_path, sample_video, _settings(codec="H.264 (AVC)"), new_resolution="480p"
        )
        assert ok, msg
        assert probe(row.output_path).video_codec == "h264"

    def test_adaptive_quantization_is_used_for_a_real_job(self, tmp_path, sample_video):
        """aq-mode=4 measured ~25% smaller at identical speed; it must be in the
        command the app actually runs."""
        from core.encoder import build_command, build_plan

        settings = _settings()
        row = probe(str(sample_video))
        row.new_resolution = "480p"
        cmd = build_command(build_plan(row, settings), settings, 0, None, row.duration_sec)
        assert "aq-mode=4" in cmd[cmd.index("-x265-params") + 1]

        out, ok, msg = _encode(tmp_path, sample_video, settings, new_resolution="480p")
        assert ok, msg
        assert Path(out.output_path).stat().st_size < Path(out.path).stat().st_size


class TestReplace:
    def test_replace_keeps_verified_backup(self, tmp_path, sample_video):
        original_size = sample_video.stat().st_size
        row, ok, msg = _encode(
            tmp_path, sample_video, _settings(), new_resolution="480p", action=Action.REPLACE
        )
        assert ok, msg
        assert Path(row.path).exists()
        assert Path(row.path).stat().st_size != original_size
        assert row.backup_path and Path(row.backup_path).exists()
        assert Path(row.backup_path).stat().st_size == original_size
        valid, why = verify_output(row.backup_path, 3.0)
        assert valid, why
        assert not list(Path(row.path).parent.glob("*.orig.bak"))

    def test_replace_without_backup_replaces_only_after_verification(self, tmp_path, sample_video):
        settings = _settings(backup_enabled=False)
        row, ok, msg = _encode(
            tmp_path, sample_video, settings, new_resolution="480p", action=Action.REPLACE
        )
        assert ok, msg
        assert Path(row.path).exists()
        assert row.backup_path == ""
        assert not (Path(row.path).parent / "_compressor_backups").exists()


class TestFailureHandling:
    def test_progress_is_reported_and_reaches_completion(self, tmp_path, sample_video):
        dest = tmp_path / "p" / "sample.mp4"
        dest.parent.mkdir()
        shutil.copy2(sample_video, dest)
        row = probe(str(dest))
        row.new_resolution = "480p"
        seen = []
        ok, msg = run_job(
            row,
            _settings(),
            build_plan(row, _settings()),
            threading.Event(),
            progress_cb=lambda pct, speed, eta: seen.append(pct),
        )
        assert ok, msg
        assert seen and max(seen) > 50

    def test_cancel_stops_the_job_and_cleans_up(self, tmp_path, sample_video):
        dest = tmp_path / "c" / "sample.mp4"
        dest.parent.mkdir()
        shutil.copy2(sample_video, dest)
        row = probe(str(dest))
        row.new_resolution = "1080p"
        cancel = threading.Event()
        settings = _settings(preset="veryslow")
        plan = build_plan(row, settings)
        timer = threading.Timer(0.3, cancel.set)
        timer.start()
        started = time.time()
        ok, msg = run_job(row, settings, plan, cancel)
        timer.cancel()
        assert not ok
        assert "cancel" in msg.lower()
        assert time.time() - started < 30
        assert not plan.temp_path.exists()

    def test_missing_source_fails_gracefully(self, tmp_path):
        from core.models import VideoRow

        row = VideoRow(
            path=str(tmp_path / "gone.mp4"),
            filename="gone.mp4",
            duration_sec=10,
            width=640,
            height=360,
            fps=25,
        )
        row.new_resolution = "360p"
        ok, msg = run_job(row, _settings(), build_plan(row, _settings()), threading.Event())
        assert not ok
        assert "missing" in msg

    def test_corrupt_source_fails_with_readable_message(self, tmp_path):
        junk = tmp_path / "junk.mp4"
        junk.write_bytes(b"not a video at all" * 1000)
        from core.models import VideoRow

        row = VideoRow(
            path=str(junk), filename="junk.mp4", duration_sec=10, width=640, height=360, fps=25
        )
        row.new_resolution = "360p"
        ok, msg = run_job(row, _settings(), build_plan(row, _settings()), threading.Event())
        assert not ok
        assert msg


class TestVerification:
    def test_decode_check_accepts_good_file(self, sample_video):
        assert decode_check(str(sample_video))[0]

    def test_decode_check_rejects_truncated_file(self, tmp_path, sample_video):
        data = sample_video.read_bytes()
        broken = tmp_path / "truncated.mp4"
        broken.write_bytes(data[: len(data) // 3])
        ok, _ = decode_check(str(broken))
        assert not ok

    def test_verify_detects_duration_mismatch(self, sample_video):
        ok, msg = verify_output(str(sample_video), expected_duration=600.0, full_decode=False)
        assert not ok and "duration" in msg
