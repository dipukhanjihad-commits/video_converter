"""Encoder command-builder tests: the flags are the product here.

These check the concrete argv ffmpeg receives, which is where the original bugs
lived (invalid x265 two-pass in fast mode, missing pixel format, CRF passed to a
hardware encoder, unconditional +faststart, no stream mapping...).
"""

from __future__ import annotations

import pytest

from core.encoder import (
    JobPlan,
    _audio_args,
    _mapping_args,
    _passlog_ok,
    build_command,
    build_plan,
    describe_command,
    friendly_error,
    video_filters,
)
from core.encoders import CODEC_BY_KEY, EncoderChoice
from core.models import (
    Action,
    AppSettings,
    AudioMode,
    EncodingMode,
    QualityLevel,
    VideoRow,
)


def _row(**kw) -> VideoRow:
    base = dict(
        path=_SOURCE,
        filename="clip.mp4",
        size_bytes=50_000_000,
        duration_sec=60.0,
        width=1920,
        height=1080,
        fps=30.0,
        video_codec="h264",
        video_bitrate_kbps=8000,
        has_audio=True,
        audio_codec="aac",
        audio_channels=2,
        audio_bitrate_kbps=128,
    )
    base.update(kw)
    return VideoRow(**base)


def _mkv_row(**kw) -> VideoRow:
    return _row(path="C:/media/clip.mkv", filename="clip.mkv", **kw)


_SOURCE = "C:/media/clip.mp4"


def _plan(row, settings, encoder="libx265", hardware=False, key="h265") -> JobPlan:
    """Build a plan for a *specific* encoder without touching global state."""
    from unittest import mock

    forced = EncoderChoice(CODEC_BY_KEY[key], encoder, hardware)
    with mock.patch("core.encoder.pick_encoder", return_value=forced):
        return build_plan(row, settings)


def _args(
    row, settings, pass_number=0, passlog=None, encoder="libx265", hardware=False, key="h265"
) -> list[str]:
    plan = _plan(row, settings, encoder, hardware, key)
    return build_command(plan, settings, pass_number, passlog, row.duration_sec)


def _default(**kw) -> AppSettings:
    base = dict(use_hardware=False, preset="medium", codec="H.265 (HEVC)")
    base.update(kw)
    return AppSettings(**base)


class TestSoftwareCommands:
    def test_crf_mode_uses_crf_not_bitrate(self):
        args = _args(_row(), _default())
        assert "-crf" in args
        assert "-b:v" not in args
        assert "libx265" in args

    def test_pixel_format_for_compatibility(self):
        args = _args(_row(pix_fmt="yuv420p10le", bit_depth=10), _default())
        assert any("format=yuv420p" in f for f in video_filters(_plan(_row(), _default())))
        assert "yuv420p10le" not in args

    def test_ten_bit_in_max_compression_mode(self):
        row = _row(pix_fmt="yuv420p10le", bit_depth=10)
        plan = _plan(row, _default(max_compression=True))
        assert plan.ten_bit
        assert any("yuv420p10le" in v for v in video_filters(plan))

    def test_ten_bit_skipped_for_hardware(self):
        row = _row(bit_depth=10)
        plan = _plan(row, _default(max_compression=True), "hevc_nvenc", True)
        assert plan.ten_bit is False

    def test_hdr_does_not_force_sdr_conversion(self):
        row = _row(color_transfer="smpte2084", color_primaries="bt2020nc")
        plan = _plan(row, _default())
        assert not any(v == "format=yuv420p" for v in video_filters(plan))

    def test_x265_log_level_is_last_parameter(self):
        """Regression: x265 swallowed everything after stats= and rejected the string."""
        args = _args(_row(), _default())
        params = args[args.index("-x265-params") + 1]
        assert params.split(":")[-1] == "log-level=error"

    def test_single_pass_has_no_pass_option(self):
        """Regression: fast mode used to send x265 pass=2 without pass 1."""
        args = _args(_row(), _default())
        joined = " ".join(args)
        assert "-pass 2" not in joined
        assert "pass=2" not in joined
        assert "pass=1" not in joined

    def test_two_pass_pass1_is_analysis_only(self):
        args = _args(
            _row(),
            _default(encoding_mode=EncodingMode.TARGET_SIZE),
            pass_number=1,
            passlog="C:/tmp/passlog",
        )
        joined = " ".join(args)
        assert "-f null" in joined
        assert "pass=1" in joined
        assert "-an" in args
        assert "-c:a" not in args

    def test_two_pass_pass2_has_vbv(self):
        args = _args(_row(), _default(encoding_mode=EncodingMode.TARGET_SIZE))
        params = args[args.index("-x265-params") + 1]
        assert "vbv-maxrate" in params and "vbv-bufsize" in params

    def test_x264_two_pass_flags(self):
        settings = _default(codec="H.264 (AVC)", encoding_mode=EncodingMode.TARGET_SIZE)
        pass1 = _args(
            _row(), settings, pass_number=1, passlog="C:/tmp/passlog", encoder="libx264", key="h264"
        )
        # Pass 1 declares pass=1 + the stats file and writes to the null sink.
        assert pass1[pass1.index("-pass") + 1] == "1"
        assert pass1[pass1.index("-passlogfile") + 1] == "C:/tmp/passlog"
        assert "null" in pass1

        pass2 = _args(_row(), settings, passlog="C:/tmp/passlog", encoder="libx264", key="h264")
        # Pass 2 must reuse the same stats file, or the size overshoots.
        assert pass2[pass2.index("-pass") + 1] == "2"
        assert pass2[pass2.index("-passlogfile") + 1] == "C:/tmp/passlog"

    def test_two_pass_without_stats_path_degrades_to_single_pass(self):
        args = _args(_row(), _default(encoding_mode=EncodingMode.TARGET_SIZE))
        assert "-pass" not in args  # never emit an unusable pass=2

    def test_x264_profile_is_high(self):
        args = _args(_row(), _default(codec="H.264 (AVC)"), encoder="libx264", key="h264")
        assert args[args.index("-profile:v") + 1] == "high"

    def test_hvc1_tag_for_apple_compatibility(self):
        args = _args(_row(), _default())
        assert args[args.index("-tag:v") + 1] == "hvc1"

    def test_scaling_filter_only_when_smaller(self):
        row = _row(height=1080)
        row.new_resolution = "720p"
        assert any("scale=" in f for f in video_filters(_plan(row, _default())))
        row.new_resolution = "Keep original"
        assert not any("scale=" in f for f in video_filters(_plan(row, _default())))

    def test_preset_is_applied(self):
        args = _args(_row(), _default(preset="slow"))
        assert args[args.index("-preset") + 1] == "slow"

    def test_max_compression_steps_up_one_preset(self):
        """Measured: jumping straight to 'slower' costs ~6x time for ~0% size gain,
        so maximum compression only takes one step."""
        args = _args(_row(), _default(preset="medium", max_compression=True))
        assert args[args.index("-preset") + 1] == "slow"

    def test_max_compression_is_capped_at_veryslow(self):
        args = _args(_row(), _default(preset="veryslow", max_compression=True))
        assert args[args.index("-preset") + 1] == "veryslow"

    def test_always_on_compression_option(self):
        """aq-mode=4 measured ~25% smaller at identical speed."""
        args = _args(_row(), _default())
        assert "aq-mode=4" in args[args.index("-x265-params") + 1]

    def test_thread_limit_is_set(self):
        args = _args(_row(), _default(parallel_jobs=2))
        assert "-threads" in args


class TestHardwareCommands:
    def test_hardware_encoder_never_receives_crf(self):
        args = _args(_row(), _default(use_hardware=True), None, None, "hevc_nvenc", True)
        assert "-crf" not in args
        assert "-rc" in args and "constqp" in args

    def test_qsv_uses_global_quality(self):
        args = _args(_row(), _default(use_hardware=True), None, None, "hevc_qsv", True)
        assert "-global_quality" in args
        assert "-init_hw_device" in args

    def test_amf_uses_qp(self):
        args = _args(_row(), _default(use_hardware=True), None, None, "hevc_amf", True)
        assert "-qp_i" in args

    def test_hardware_is_single_pass_even_for_target_size(self):
        row = _row()
        plan = _plan(
            row,
            _default(encoding_mode=EncodingMode.TARGET_SIZE, use_hardware=True),
            "hevc_nvenc",
            True,
        )
        assert plan.two_pass is False
        assert plan.video_kbps > 0


class TestAudioAndStreams:
    def test_audio_copy_when_allowed(self):
        row = _row(audio_codec="aac")
        plan = _plan(row, _default())
        assert plan.copy_audio_streams is True
        assert _audio_args(plan, _default()) == ["-c:a", "copy"]

    def test_audio_encode_uses_aac_for_mp4(self):
        plan = build_plan(_row(), _default(audio_mode=AudioMode.ENCODE, audio_kbps=96))
        args = _audio_args(plan, _default(audio_mode=AudioMode.ENCODE, audio_kbps=96))
        assert "aac" in args
        assert "96k" in args

    def test_opus_for_mkv(self):
        row = _mkv_row()
        settings = _default(audio_mode=AudioMode.ENCODE)
        plan = build_plan(row, settings)
        assert plan.container == "matroska"
        assert "libopus" in _audio_args(plan, settings)

    def test_audio_removed(self):
        plan = build_plan(_row(), _default(audio_mode=AudioMode.REMOVE))
        assert _audio_args(plan, _default(audio_mode=AudioMode.REMOVE)) == ["-an"]

    def test_surround_downmix(self):
        plan = build_plan(
            _row(audio_channels=6), _default(audio_mode=AudioMode.ENCODE, downmix=True)
        )
        assert (
            _audio_args(plan, _default(audio_mode=AudioMode.ENCODE, downmix=True))[
                (
                    _audio_args(plan, _default(audio_mode=AudioMode.ENCODE, downmix=True)).index(
                        "-ac"
                    )
                    + 1
                )
            ]
            == "2"
        )

    def test_attached_pic_cannot_be_selected_as_video(self):
        args = _args(_row(), _default())
        assert args[args.index("-map") + 1] == "0:V:0"

    def test_metadata_can_be_dropped(self):
        plan = build_plan(_row(), _default(keep_metadata=False))
        args = _mapping_args(plan, _default(keep_metadata=False))
        assert "-map_metadata" in args and "-1" in args


class TestMuxing:
    def test_faststart_only_for_mp4(self):
        mp4 = _args(_row(), _default())
        assert "+faststart" in mp4
        mkv = _args(_mkv_row(), _default())
        assert "+faststart" not in mkv

    def test_container_forced_for_mkv(self):
        args = _args(_mkv_row(), _default())
        assert args[args.index("-f") + 1] == "matroska"

    def test_extension_follows_codec(self):
        row = _row(path="C:/media/clip.avi")
        plan = build_plan(row, _default(codec="H.265 (HEVC)"))
        assert plan.output_path.suffix == ".mp4"

    def test_replace_writes_in_place_but_temp_file_is_separate(self):
        row = _row(action=Action.REPLACE)
        plan = build_plan(row, _default())
        assert str(plan.output_path).replace("\\", "/").endswith("clip.mp4")
        assert ".compressing" in plan.temp_path.name

    def test_convert_writes_a_new_name(self):
        plan = build_plan(_row(), _default(suffix_convert="_small"))
        assert plan.output_path.name == "clip_small.mp4"


class TestPlanDetails:
    def test_plan_is_reproducible(self):
        row = _row()
        a = describe_command(build_command(build_plan(row, _default()), _default()))
        b = describe_command(build_command(build_plan(row, _default()), _default()))
        assert a == b

    def test_quality_override_changes_crf(self):
        row = _row(quality_level=QualityLevel.HIGH)
        base = build_plan(_row(), _default())
        high = build_plan(row, _default())
        assert high.crf < base.crf

    def test_only_first_audio_track_mapped(self):
        plan = build_plan(_row(), _default())
        args = _mapping_args(plan, _default())
        assert args.count("0:a:0?") == 1


class TestErrors:
    @pytest.mark.parametrize(
        "stderr,expected",
        [
            ("[libx265] Unknown encoder 'libx265'", "no 'libx265' encoder"),
            ("av_interleaved_write_frame(): No space left on device", "ran out of space"),
            ("Invalid data found when processing input", "corrupt"),
            ("Permission denied", "permission denied"),
            ("Cannot load nvcuda.dll", "hardware encoder failed"),
        ],
    )
    def test_friendly_errors(self, stderr, expected):
        assert expected in friendly_error(stderr)

    def test_unknown_error_falls_back_to_tail(self):
        assert friendly_error("boom") == "boom"

    def test_passlog_detection(self, tmp_path):
        assert _passlog_ok(str(tmp_path / "nothing")) is False
        (tmp_path / "ffmpeg2pass").write_bytes(b"x" * 10)
        assert _passlog_ok(str(tmp_path / "ffmpeg2pass")) is True
