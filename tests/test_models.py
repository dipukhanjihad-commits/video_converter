"""Model-level tests: defaults, enums, formatting and the resolution ladder."""

from __future__ import annotations

import pytest

from core.models import (
    AUTO_RESOLUTION,
    Action,
    AppSettings,
    AudioMode,
    EncodingMode,
    QualityLevel,
    Status,
    VideoRow,
    auto_parallel_jobs,
    clock_time,
    coerce_action,
    coerce_field_defaults,
    default_resolution_for,
    human_bitrate,
    human_size,
    human_time,
    new_row,
    quality_effective,
    resolve_target_height,
)


class TestDefaults:
    def test_appsettings_defaults_are_valid_objects(self):
        """Regression: the old VideoRow dropped its next field default because of
        a field-dependent default inside __post_init__."""
        row = VideoRow(path="x.mp4")
        assert isinstance(row.action, Action)
        assert isinstance(row.status, Status)
        assert row.new_resolution == "Keep original"

    def test_new_row_steps_down_by_default(self):
        assert new_row(height=1080).new_resolution == "720p"
        assert new_row(height=2160).new_resolution == "1080p"
        assert new_row(height=144).new_resolution == "Keep original"

    def test_settings_defaults_are_sane(self):
        s = AppSettings()
        assert s.encoding_mode is EncodingMode.QUALITY
        assert s.audio_mode is AudioMode.COPY
        assert s.use_hardware is True
        assert s.upgrade_only is True
        assert s.preset == "medium"

    def test_parallel_defaults_positive(self):
        assert auto_parallel_jobs() >= 1
        assert AppSettings(parallel_jobs=3).clamped_parallel_jobs() == 3
        assert AppSettings(parallel_jobs=0).threads_per_job() >= 1


class TestResolutionLadder:
    @pytest.mark.parametrize(
        "height,expected",
        [
            (1080, "720p"),
            (720, "480p"),
            (480, "360p"),
            (360, "240p"),
            (240, "144p"),
            (144, "Keep original"),
            (2160, "1080p"),
            (576, "480p"),
            (0, "Keep original"),
        ],
    )
    def test_default_resolution(self, height, expected):
        assert default_resolution_for(height) == expected

    def test_keep_original_never_changes_height(self):
        assert resolve_target_height("Keep original", 1080) == 1080
        assert resolve_target_height("Keep original", 0) == 0

    def test_auto_resolution_follows_source(self):
        assert resolve_target_height(AUTO_RESOLUTION, 1080) == 720
        assert resolve_target_height(AUTO_RESOLUTION, 720) == 480

    def test_explicit_resolution(self):
        assert resolve_target_height("480p", 1080) == 480


class TestQuality:
    @pytest.mark.parametrize(
        "level,offset",
        [
            (QualityLevel.MAX_COMPRESSION, 6),
            (QualityLevel.SMALL, 3),
            (QualityLevel.BALANCED, 0),
            (QualityLevel.HIGH, -4),
        ],
    )
    def test_levels_shift_crf(self, level, offset):
        assert quality_effective(24, level) == 24 + offset

    def test_crf_is_clamped(self):
        assert quality_effective(60, QualityLevel.MAX_COMPRESSION) <= 51
        assert quality_effective(0, QualityLevel.HIGH) >= 0

    def test_none_level_uses_base(self):
        assert quality_effective(22, None) == 22


class TestFormatting:
    def test_human_size_keeps_sub_kb_precision(self):
        assert human_size(0) == "0 B"
        assert human_size(500) == "500 B"
        assert human_size(1536) == "1.5 KB"
        assert human_size(1024**3) == "1.0 GB"

    def test_human_time_does_not_fake_zero(self):
        assert human_time(0) == "\u2014"
        assert human_time(45) == "45s"
        assert human_time(90) == "1.5 min"

    def test_clock_time(self):
        assert clock_time(65) == "1:05"
        assert clock_time(3725) == "1:02:05"

    def test_human_bitrate(self):
        assert human_bitrate(800) == "800 kbps"
        assert human_bitrate(8000) == "8.0 Mbps"


class TestRowDerived:
    def test_bits_per_pixel(self):
        row = VideoRow(width=1920, height=1080, fps=30, video_bitrate_kbps=8000, duration_sec=10)
        assert row.bits_per_pixel == pytest.approx(8000 * 1000 / (1920 * 1080 * 30))

    def test_bits_per_pixel_unknown(self):
        assert VideoRow().bits_per_pixel == 0.0

    def test_hdr_detection(self):
        assert VideoRow(color_transfer="smpte2084").is_hdr
        assert VideoRow(color_primaries="bt2020nc").is_hdr
        assert not VideoRow(color_transfer="bt709").is_hdr

    def test_resolution_label(self):
        assert VideoRow(width=1920, height=1080).resolution_label == "1920×1080"
        assert VideoRow().resolution_label == "unknown"

    def test_size_ratio(self):
        row = VideoRow(size_bytes=1000, expected_size_bytes=250)
        assert row.size_ratio() == pytest.approx(0.25)
        row.actual_size_bytes = 500
        assert row.size_ratio() == pytest.approx(0.5)


class TestCoercion:
    def test_coerce_action_accepts_enum_and_string(self):
        assert coerce_action(Action.REPLACE) is Action.REPLACE
        assert coerce_action("Replace") is Action.REPLACE
        assert coerce_action("garbage") is Action.CONVERT

    def test_coerce_field_defaults_fixes_unknown_values(self):
        row = VideoRow(content_type="Not a type", new_resolution="999p", height=1080)
        coerce_field_defaults(row)
        assert row.content_type == "Live-action film"
        assert row.new_resolution == "720p"
