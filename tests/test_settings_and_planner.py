"""Settings persistence, calibration learning, scheduler and analysis tests."""

from __future__ import annotations

import pytest

from core.calibration import Calibration, _clamp, _ewma
from core.models import (
    AppSettings,
    AudioMode,
    EncodingMode,
    QualityLevel,
    Status,
    VideoRow,
)
from core.settings_store import SettingsStore, migrate_preset_names


class TestSettingsStore:
    def test_roundtrip(self, tmp_path):
        store = SettingsStore(tmp_path / "s.json")
        s = AppSettings(
            codec="H.264 (AVC)",
            audio_mode=AudioMode.ENCODE,
            encoding_mode=EncodingMode.TARGET_SIZE,
            crf_base=27,
            quality_level=QualityLevel.HIGH,
            output_dir="D:/out",
        )
        store.save(s, {"last_folder": "C:/videos"})
        loaded = SettingsStore(tmp_path / "s.json").load()
        assert loaded.codec == "H.264 (AVC)"
        assert loaded.audio_mode is AudioMode.ENCODE
        assert loaded.encoding_mode is EncodingMode.TARGET_SIZE
        assert loaded.crf_base == 27
        assert loaded.quality_level is QualityLevel.HIGH
        assert loaded.output_dir == "D:/out"

    def test_state_is_preserved(self, tmp_path):
        path = tmp_path / "s.json"
        SettingsStore(path).save(AppSettings(), {"last_folder": "C:/v"})
        store = SettingsStore(path)
        store.load()
        assert store.state["last_folder"] == "C:/v"

    def test_corrupt_file_falls_back_to_defaults(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text("{not json", encoding="utf-8")
        loaded = SettingsStore(path).load()
        assert loaded.codec == AppSettings().codec
        assert path.with_suffix(".corrupt").exists()

    def test_unknown_enum_value_is_ignored(self, tmp_path):
        path = tmp_path / "s.json"
        path.write_text(
            '{"settings": {"audio_mode": "Nonsense", "crf_base": "x"}}', encoding="utf-8"
        )
        loaded = SettingsStore(path).load()
        assert loaded.audio_mode is AudioMode.COPY
        assert loaded.crf_base == AppSettings().crf_base

    def test_missing_file_returns_defaults(self, tmp_path):
        assert SettingsStore(tmp_path / "none.json").load().preset == "medium"

    def test_preset_aliases(self):
        s = migrate_preset_names(AppSettings(preset="turbo"))
        assert s.preset == "veryfast"


class TestCalibration:
    def test_starts_neutral(self, tmp_path):
        cal = Calibration(tmp_path / "c.json")
        assert cal.bitrate_factor("x265:libx265", "Live-action film") == 1.0
        assert cal.speed_factor("x265:libx265") == 1.0

    def test_learns_and_persists(self, tmp_path):
        path = tmp_path / "c.json"
        cal = Calibration(path)
        row = VideoRow(content_type="Gaming")
        # predicted 1000 kbps, actual 1500 -> factor moves towards 1.5
        cal.record(row, "hevc:libx265", 1000, 100, 1500, 50)
        factor = cal.bitrate_factor("hevc:libx265", "Gaming")
        assert factor > 1.0
        reloaded = Calibration(path)
        assert reloaded.bitrate_factor("hevc:libx265", "Gaming") == pytest.approx(factor)
        assert reloaded.speed_factor("hevc:libx265") > 1.0

    def test_factor_is_clamped(self, tmp_path):
        cal = Calibration(tmp_path / "c.json")
        row = VideoRow(content_type="Gaming")
        for _ in range(50):
            cal.record(row, "hevc:libx265", 10, 100, 100000, 1)
        assert cal.bitrate_factor("hevc:libx265", "Gaming") <= 2.5

    def test_reset(self, tmp_path):
        cal = Calibration(tmp_path / "c.json")
        cal.record(VideoRow(content_type="Gaming"), "k", 1000, 1, 2000, 1)
        cal.reset()
        assert cal.memory()["samples"] == 0

    def test_ewma_and_clamp(self):
        assert _ewma(1.0, 2.0, 0.5) == pytest.approx(1.5)
        assert _clamp(0.01) == 0.35
        assert _clamp(99) == 2.5


class TestPlanner:
    @pytest.fixture
    def rows(self):
        def make(name, **kw):
            base = dict(
                path=f"C:/m/{name}",
                filename=name,
                size_bytes=100_000_000,
                duration_sec=60.0,
                width=1920,
                height=1080,
                fps=30.0,
                video_codec="h264",
                video_bitrate_kbps=9000,
                has_audio=True,
                audio_codec="aac",
                audio_channels=2,
                bit_depth=8,
            )
            base.update(kw)
            return VideoRow(**base)

        return make

    def test_plan_separates_runnable_skipped_failed(self, rows, isolated_calibration):
        from core.encoders import codec_from_label, pick_encoder
        from core.planner import plan_batch

        settings = AppSettings(use_hardware=False, upgrade_only=True)
        choice = pick_encoder(codec_from_label(settings.codec), False)
        good = rows("good.mp4")
        no_gain = rows("n.mp4", size_bytes=10)
        bad = rows("bad.mp4", probe_error="unreadable")
        plan = plan_batch([good, no_gain, bad], settings, choice)
        assert len(plan.runnable) == 1
        assert len(plan.skipped) == 1
        assert len(plan.failed) == 1
        assert plan.stats.selected == 3

    def test_unchecked_rows_are_ignored(self, rows, isolated_calibration):
        from core.encoders import codec_from_label, pick_encoder
        from core.planner import plan_batch

        settings = AppSettings(use_hardware=False)
        choice = pick_encoder(codec_from_label(settings.codec), False)
        row = rows("a.mp4")
        row.selected = False
        assert plan_batch([row], settings, choice).stats.selected == 0

    def test_describe_stats(self):
        from core.models import QueueStats
        from core.planner import describe_stats

        text = describe_stats(QueueStats(total=3, selected=2, est_bytes=1024))
        assert "2/3 selected" in text

    def test_scheduler_runs_jobs(self, rows, isolated_calibration, monkeypatch):
        """The scheduler is exercised with a fake encoder: no ffmpeg needed."""
        from core import planner as planner_mod
        from core.encoders import codec_from_label, pick_encoder

        calls = []

        def fake_run_job(
            row, settings, plan, cancel_event, progress_cb=None, log_cb=None, calibration=None
        ):
            calls.append(row.filename)
            if progress_cb:
                progress_cb(50.0, "2.0x", 1.0)
            row.actual_size_bytes = 1000
            return True, "ok"

        monkeypatch.setattr(planner_mod, "run_job", fake_run_job)
        settings = AppSettings(use_hardware=False, parallel_jobs=2)
        choice = pick_encoder(codec_from_label(settings.codec), False)
        jobs = [rows(f"v{i}.mp4") for i in range(4)]
        plan = planner_mod.plan_batch(jobs, settings, choice)
        done = []
        sched = planner_mod.BatchScheduler(
            settings, planner_mod.SchedulerHooks(on_job_done=lambda r, ok, m: done.append((r, ok)))
        )
        sched.start(plan.runnable)
        assert sched.wait(20)
        assert len(done) == 4
        assert all(ok for _, ok in done)
        assert all(r.status is Status.DONE for r in jobs)

    def test_scheduler_cancel_marks_rows(self, rows, isolated_calibration, monkeypatch):
        import time

        from core import planner as planner_mod
        from core.encoders import codec_from_label, pick_encoder

        def slow_run_job(
            row, settings, plan, cancel_event, progress_cb=None, log_cb=None, calibration=None
        ):
            for _ in range(100):
                if cancel_event.is_set():
                    return False, "cancelled"
                time.sleep(0.01)
            return True, "ok"

        monkeypatch.setattr(planner_mod, "run_job", slow_run_job)
        settings = AppSettings(use_hardware=False, parallel_jobs=1)
        choice = pick_encoder(codec_from_label(settings.codec), False)
        jobs = [rows("a.mp4"), rows("b.mp4")]
        plan = planner_mod.plan_batch(jobs, settings, choice)
        sched = planner_mod.BatchScheduler(settings, planner_mod.SchedulerHooks())
        sched.start(plan.runnable)
        time.sleep(0.1)
        sched.cancel()
        assert sched.wait(10)
        assert all(r.status is Status.CANCELLED for r in jobs)


class TestAnalysis:
    def test_packet_signals(self):
        from core.analysis import signals_from_packets

        sig = signals_from_packets([100] * 50)
        assert sig.frame_std_ratio == pytest.approx(0.0, abs=1e-6)
        assert sig.static_ratio == 0.0

    def test_too_few_packets(self):
        from core.analysis import signals_from_packets

        assert "too few packets" in signals_from_packets([1, 2]).notes

    def test_classify_static(self):
        from core.analysis import AnalysisSignals, classify

        sig = AnalysisSignals(frame_mean_kb=2, static_ratio=0.9)
        assert classify(sig) == "Static / slideshow"

    def test_classify_fast_action(self):
        from core.analysis import AnalysisSignals, classify

        sig = AnalysisSignals(
            frame_mean_kb=400, scene_changes=3.0, motion=0.3, colorfulness=0.8, frame_std_ratio=1.0
        )
        assert classify(sig) == "Action / sports"

    def test_classify_talking_head(self):
        from core.analysis import AnalysisSignals, classify

        sig = AnalysisSignals(
            frame_mean_kb=80,
            scene_changes=0.1,
            motion=0.02,
            colorfulness=0.5,
            frame_std_ratio=0.4,
            static_ratio=0.3,
        )
        assert classify(sig) == "Talking head"

    def test_classifier_always_returns_a_known_type(self):
        from core.analysis import AnalysisSignals, classify
        from core.models import CONTENT_TYPES

        assert classify(AnalysisSignals()) in CONTENT_TYPES

    def test_sample_timestamps_within_file(self):
        from core.analysis import _sample_timestamps

        stamps = _sample_timestamps(600)
        assert len(stamps) >= 2
        assert all(0 <= s <= 600 for s in stamps)

    def test_short_file_samples_once(self):
        from core.analysis import _sample_timestamps

        assert len(_sample_timestamps(2)) == 1


class TestVerify:
    def test_duration_tolerance_short_and_long(self):
        from core.verify import duration_tolerance

        assert duration_tolerance(5, 5) == 2.0
        assert duration_tolerance(3600, 3600) == pytest.approx(30.0)
        assert duration_tolerance(0, 1) == float("inf")

    def test_missing_output_fails(self, tmp_path):
        from core.verify import verify_output

        ok, msg = verify_output(str(tmp_path / "nope.mp4"), 10)
        assert not ok and "missing" in msg

    def test_tiny_output_fails(self, tmp_path):
        from core.verify import verify_output

        tiny = tmp_path / "tiny.mp4"
        tiny.write_bytes(b"x")
        ok, msg = verify_output(str(tiny), 10)
        assert not ok and "too small" in msg


class TestLogging:
    @pytest.fixture(autouse=True)
    def _configured(self):
        from core import applog

        applog.setup()
        applog.clear()

    def test_ring_buffer_records(self):
        from core import applog

        applog.get_logger("test-ring").warning("a warning for the ring buffer")
        entries = applog.recent("WARNING")
        assert any("ring buffer" in e[2] for e in entries)

    def test_listener_receives_records(self):
        from core import applog

        seen = []

        def listener(level, msg):
            seen.append((level, msg))

        applog.add_listener(listener)
        try:
            applog.get_logger("test-listener").error("listener check")
        finally:
            applog.remove_listener(listener)
        assert any("listener check" in m for _l, m in seen)
