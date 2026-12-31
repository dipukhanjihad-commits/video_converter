"""Probe parsing tests using real ffprobe JSON shapes (including the ugly ones)."""

from __future__ import annotations

import json

import pytest

from core import probe as probe_mod
from core.probe import (
    bit_depth_from_pix_fmt,
    display_size,
    estimate_video_bitrate_kbps,
    is_hdr,
    parse_probe_output,
    parse_rate,
    rotation_from_stream,
)

MP4_DATA = {
    "format": {
        "duration": "120.500000",
        "size": "104857600",
        "bit_rate": "7000000",
        "format_name": "mov,mp4,m4a,3gp,3g2,mj2",
        "tags": {"title": "Demo"},
    },
    "streams": [
        {
            "index": 0,
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
            "avg_frame_rate": "30000/1001",
            "r_frame_rate": "30000/1001",
            "pix_fmt": "yuv420p",
            "color_transfer": "bt709",
            "color_primaries": "bt709",
            "bit_rate": "6800000",
            "disposition": {"attached_pic": 0},
        },
        {
            "index": 1,
            "codec_type": "audio",
            "codec_name": "aac",
            "channels": 2,
            "bit_rate": "192000",
        },
        {"index": 2, "codec_type": "subtitle", "codec_name": "subrip"},
    ],
}


class TestRates:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("30000/1001", 29.9700299),
            ("25/1", 25.0),
            ("25", 25.0),
            ("0/0", 0.0),
            ("N/A", 0.0),
            (None, 0.0),
            ("garbage", 0.0),
            (30, 30.0),
        ],
    )
    def test_parse_rate(self, raw, expected):
        assert parse_rate(raw) == pytest.approx(expected, rel=1e-6)


class TestPixelFormats:
    @pytest.mark.parametrize(
        "pix,depth",
        [
            ("yuv420p", 8),
            ("yuv420p10le", 10),
            ("yuv422p12le", 12),
            ("p010le", 10),
            ("yuv444p16le", 16),
            ("nv12", 8),
            ("rgb48le", 16),
            ("", 8),
        ],
    )
    def test_bit_depth(self, pix, depth):
        assert bit_depth_from_pix_fmt(pix) == depth


class TestRotation:
    def test_tag_rotation(self):
        assert rotation_from_stream({"tags": {"rotate": "90"}}) == 90

    def test_side_data_rotation(self):
        stream = {"side_data_list": [{"rotation": -90}]}
        assert rotation_from_stream(stream) == 90

    def test_no_rotation(self):
        assert rotation_from_stream({}) == 0

    def test_display_size_swaps_for_quarter_turns(self):
        assert display_size(1920, 1080, 90) == (1080, 1920)
        assert display_size(1920, 1080, 270) == (1080, 1920)
        assert display_size(1920, 1080, 180) == (1920, 1080)
        assert display_size(1920, 1080, 0) == (1920, 1080)


class TestHdr:
    def test_pq(self):
        assert is_hdr("smpte2084", "bt2020nc")

    def test_hlg(self):
        assert is_hdr("arib-std-b67", "")

    def test_sdr(self):
        assert not is_hdr("bt709", "bt709")


class TestBitrate:
    def test_from_stream(self):
        stream = {"bit_rate": "5000000"}
        assert estimate_video_bitrate_kbps(stream, {}, 10) == 5000

    def test_from_tags_number_of_bytes(self):
        stream = {"tags": {"NUMBER_OF_BYTES": "125000000"}}
        # 125 MB over 100 s = 10 Mbps
        assert estimate_video_bitrate_kbps(stream, {}, 100) == 10000

    def test_from_container_total(self):
        fmt = {"bit_rate": "8000000"}
        assert estimate_video_bitrate_kbps({}, fmt, 10) == 8000

    def test_from_size_and_duration(self):
        fmt = {"size": "12500000"}
        # 12.5 MB / 10 s = 10 Mbps raw, ~92% assumed video
        assert estimate_video_bitrate_kbps({}, fmt, 10) == pytest.approx(9200, abs=5)

    def test_unknown(self):
        assert estimate_video_bitrate_kbps({}, {}, 0) == 0


class TestParseOutput:
    def test_full_mp4(self):
        row = parse_probe_output(MP4_DATA, "C:/v/demo.mp4")
        assert row.filename == "demo.mp4"
        assert row.width == 1920 and row.height == 1080
        assert row.fps == pytest.approx(29.97, rel=1e-3)
        assert row.has_audio and row.audio_channels == 2
        assert row.audio_codec == "aac"
        assert row.subtitle_streams == 1
        assert row.video_codec == "h264"
        assert row.container == "mov"
        assert row.duration_sec == pytest.approx(120.5)
        assert not row.var_frame_rate

    def test_attached_cover_art_is_not_the_movie(self):
        data = {
            "format": {"duration": "60"},
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "width": 600,
                    "height": 600,
                    "disposition": {"attached_pic": 1},
                    "codec_name": "mjpeg",
                },
                {
                    "index": 1,
                    "codec_type": "video",
                    "width": 1280,
                    "height": 720,
                    "codec_name": "h264",
                    "avg_frame_rate": "25/1",
                },
            ],
        }
        row = parse_probe_output(data, "x.mkv")
        assert (row.width, row.height) == (1280, 720)

    def test_variable_frame_rate_flag(self):
        data = {
            "format": {"duration": "10"},
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "width": 640,
                    "height": 360,
                    "avg_frame_rate": "24/1",
                    "r_frame_rate": "60/1",
                },
            ],
        }
        assert parse_probe_output(data, "x.mp4").var_frame_rate

    def test_missing_duration(self, monkeypatch):
        monkeypatch.setattr(probe_mod.os.path, "getsize", lambda p: 12345)
        data = {
            "format": {"size": "12345"},
            "streams": [{"index": 0, "codec_type": "video", "width": 1, "height": 1}],
        }
        row = parse_probe_output(data, "x.mp4")
        assert row.duration_sec == 0.0
        assert row.size_bytes == 12345

    def test_no_video_stream_raises(self):
        with pytest.raises(ValueError):
            parse_probe_output(
                {
                    "format": {},
                    "streams": [{"index": 0, "codec_type": "audio", "codec_name": "mp3"}],
                },
                "a.mp3",
            )

    def test_rotation_is_applied_to_dimensions(self):
        data = {
            "format": {"duration": "10"},
            "streams": [
                {
                    "index": 0,
                    "codec_type": "video",
                    "width": 1920,
                    "height": 1080,
                    "tags": {"rotate": "90"},
                }
            ],
        }
        row = parse_probe_output(data, "phone.mp4")
        assert (row.width, row.height) == (1080, 1920)
        assert row.rotation == 90

    def test_json_roundtrip_is_parseable(self):
        assert json.loads(json.dumps(MP4_DATA))["streams"][0]["codec_name"] == "h264"
