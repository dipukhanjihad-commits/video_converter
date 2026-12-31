"""Estimator tests -- the area where the first version lied the most."""

from __future__ import annotations

import pytest

from core.encoders import CODEC_BY_KEY, EncoderChoice
from core.estimator import (
    BPP_TABLE,
    MIN_VIDEO_KBPS,
    _minimum_practical_kbps,
    effective_dimensions,
    estimate,
    estimate_audio_kbps,
    estimate_crf_kbps,
    estimate_time_sec,
    is_upscale,
    skip_reason,
    source_capped_kbps,
    target_size_video_kbps,
)
from core.models import (
    AudioMode,
    EncodingMode,
    QualityLevel,
    VideoRow,
)

X265 = EncoderChoice(CODEC_BY_KEY["h265"], "libx265", False)
X264 = EncoderChoice(CODEC_BY_KEY["h264"], "libx264", False)
NVENC = EncoderChoice(CODEC_BY_KEY["h265"], "hevc_nvenc", True)


def row(**kw) -> VideoRow:
    base = dict(
        path="a.mp4",
        filename="a.mp4",
        size_bytes=100_000_000,
        duration_sec=600.0,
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


class TestGeometry:
    def test_no_upscale_guard(self):
        assert is_upscale(row(height=480), "1080p") is True
        assert is_upscale(row(height=1080), "1080p") is False
        assert is_upscale(row(height=1080), "Keep original") is False

    def test_effective_dimensions_preserve_aspect_and_parity(self):
        w, h = effective_dimensions(row(width=1920, height=1080), "480p")
        assert h == 480 and w % 2 == 0
        assert w / h == pytest.approx(1920 / 1080, rel=1e-2)

    def test_keep_original_keeps_dimensions(self):
        assert effective_dimensions(row(width=1920, height=1080), "Keep original") == (1920, 1080)


class TestBitrateModel:
    def test_all_content_types_have_a_model(self):
        assert set(BPP_TABLE) >= {"Static / slideshow", "Action / sports"}

    def test_lower_crf_means_more_bitrate(self):
        r = row()
        low = estimate_crf_kbps(r, "Live-action film", "720p", 20, X265)
        high = estimate_crf_kbps(r, "Live-action film", "720p", 28, X265)
        assert low > high

    def test_more_complex_content_means_more_bitrate(self):
        r = row()
        still = estimate_crf_kbps(r, "Static / slideshow", "720p", 24, X265)
        action = estimate_crf_kbps(r, "Action / sports", "720p", 24, X265)
        assert action > still

    def test_hardware_costs_more_bitrate_than_software(self):
        r = row()
        soft = estimate_crf_kbps(r, "Live-action film", "720p", 24, X265)
        hard = estimate_crf_kbps(r, "Live-action film", "720p", 24, NVENC)
        assert hard > soft

    def test_practical_floor_prevents_absurd_estimates(self):
        """Regression: the old model predicted ~20 kbps and 120 KB for 720p."""
        r = row(content_type="Static / slideshow")
        kbps = estimate_crf_kbps(r, "Static / slideshow", "720p", 24, X265)
        assert kbps >= 300
        assert _minimum_practical_kbps(0.92, 30, "hevc", 24) >= 300

    def test_unknown_geometry_falls_back_to_source_bitrate(self):
        r = row(width=0, height=0, video_bitrate_kbps=1234)
        assert estimate_crf_kbps(r, "Live-action film", "720p", 24, X265) == 1234

    def test_source_cap_uses_parity_factor(self):
        r = row(video_bitrate_kbps=1000)
        assert source_capped_kbps(r, 5000) == 900  # h264 source -> x265 at 0.9x

    def test_source_cap_ignored_without_source_bitrate(self):
        r = row(video_bitrate_kbps=0)
        assert source_capped_kbps(r, 5000) == 5000

    def test_keep_original_is_source_aware_not_hardcoded_1080p(self):
        """4K 'Keep original' must stay near the source, not drop to the 1080p row."""
        uhd = row(width=3840, height=2160, video_bitrate_kbps=40000)
        est = estimate(uhd, _settings(), X265)
        assert est.video_kbps >= 10000


class TestAudio:
    def test_copy_mode_uses_source_bitrate(self):
        r = row(audio_bitrate_kbps=192)
        assert estimate_audio_kbps(r, _settings(audio_mode=AudioMode.COPY)) == 192

    def test_copy_with_unknown_bitrate_assumes_128(self):
        r = row(audio_bitrate_kbps=0)
        assert estimate_audio_kbps(r, _settings(audio_mode=AudioMode.COPY)) == 128

    def test_remove(self):
        assert estimate_audio_kbps(row(), _settings(audio_mode=AudioMode.REMOVE)) == 0

    def test_no_audio_stream(self):
        assert estimate_audio_kbps(row(has_audio=False), _settings()) == 0


class TestTime:
    def test_longer_and_bigger_takes_more_time(self):
        fast = estimate_time_sec(row(duration_sec=60, height=480), "480p", X265, _settings())
        slow = estimate_time_sec(
            row(duration_sec=600, height=2160, width=3840), "Keep original", X265, _settings()
        )
        assert slow > fast

    def test_slower_preset_takes_longer(self):
        a = estimate_time_sec(row(), "720p", X265, _settings(preset="ultrafast"))
        b = estimate_time_sec(row(), "720p", X265, _settings(preset="veryslow"))
        assert b > a * 2

    def test_two_pass_is_slower(self):
        one = estimate_time_sec(row(), "720p", X265, _settings())
        two = estimate_time_sec(
            row(), "720p", X265, _settings(encoding_mode=EncodingMode.TARGET_SIZE)
        )
        assert two > one

    def test_hardware_is_faster(self):
        soft = estimate_time_sec(row(), "720p", X265, _settings())
        hard = estimate_time_sec(row(), "720p", NVENC, _settings())
        assert hard < soft

    def test_zero_duration_is_zero(self):
        assert estimate_time_sec(row(duration_sec=0), "720p", X265, _settings()) == 0.0


class TestEstimateResults:
    def test_quality_mode_reports_crf(self):
        est = estimate(row(), _settings(), X265)
        assert est.mode == "crf"
        assert est.size_bytes > 0
        assert "CRF" in est.note

    def test_target_size_respects_the_floor(self):
        huge = row(size_bytes=1_000)  # impossible target
        s = _settings(encoding_mode=EncodingMode.TARGET_SIZE)
        est = estimate(huge, s, X265)
        assert est.warning in ("floor", "")
        assert est.video_kbps >= MIN_VIDEO_KBPS

    def test_target_size_computes_video_budget(self):
        kbps = target_size_video_kbps(row(duration_sec=100), 10_000_000, 128)
        assert kbps > 0
        # 10 MB over 100 s ≈ 800 kbps total, minus audio
        assert kbps < 800

    def test_capped_warning(self):
        r = row(video_bitrate_kbps=300)
        est = estimate(r, _settings(), X265)
        assert est.warning == "source-cap"

    def test_probe_error_row_is_marked(self):
        r = row(probe_error="bad file")
        assert estimate(r, _settings(), X265).mode == "error"

    def test_quality_level_changes_output(self):
        s = _settings()
        r = row()
        r.quality_level = QualityLevel.HIGH
        high = estimate(r, s, X265)
        r.quality_level = QualityLevel.MAX_COMPRESSION
        small = estimate(r, s, X265)
        assert high.size_bytes > small.size_bytes


class TestSkipLogic:
    def test_no_gain_is_skipped(self):
        r = row(size_bytes=1_000_000)
        r.expected_size_bytes = 2_000_000
        assert "no size gain" in skip_reason(r, _settings())

    def test_unreadable_is_skipped(self):
        assert "unreadable" in skip_reason(row(probe_error="x"), _settings())

    def test_unknown_duration_is_skipped(self):
        assert "duration" in skip_reason(row(duration_sec=0), _settings())

    def test_upgrade_only_off_never_skips_for_gain(self):
        r = row(size_bytes=1_000_000)
        r.expected_size_bytes = 2_000_000
        assert skip_reason(r, _settings(upgrade_only=False)) == ""

    def test_good_row_is_not_skipped(self):
        r = row()
        r.expected_size_bytes = 10_000_000
        assert skip_reason(r, _settings()) == ""


def _settings(**kw):
    from core.models import AppSettings

    base = dict(use_hardware=False, preset="medium", encoding_mode=EncodingMode.QUALITY)
    base.update(kw)
    return AppSettings(**base)
