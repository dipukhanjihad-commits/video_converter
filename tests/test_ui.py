"""GUI tests driven headless (QT_QPA_PLATFORM=offscreen).

These assert that controls are wired to behaviour -- the original app had
buttons and columns that did nothing at all.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from core.models import Action, Status, VideoRow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from core.settings_store import SettingsStore
    from ui import main_window as mw

    monkeypatch.setattr(
        mw.SettingsStore,
        "load",
        lambda self: __import__("core.models", fromlist=["AppSettings"]).AppSettings(),
    )
    monkeypatch.setattr(mw.MainWindow, "_startup_checks", lambda self: None)
    monkeypatch.setattr(mw.MainWindow, "_probe_hardware", lambda self: None)
    store = SettingsStore(tmp_path / "settings.json")
    win = mw.MainWindow(store=store)
    yield win
    win._closing = True
    win.close()


def _row(name: str, **kw) -> VideoRow:
    base = dict(
        path=f"C:/v/{name}",
        filename=name,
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


class TestQueue:
    def test_add_rows_deduplicates_paths(self, window):
        assert window.model.add_rows([_row("a.mp4"), _row("b.mp4")]) == 2
        assert window.model.add_rows([_row("a.mp4")]) == 0
        assert window.model.rowCount() == 2

    def test_remove_rows(self, window):
        rows = [_row("a.mp4"), _row("b.mp4")]
        window.model.add_rows(rows)
        assert window.model.remove_rows([rows[0]]) == 1
        assert window.model.rowCount() == 1

    def test_move_row_reorders_the_queue(self, window):
        """A manual move must survive the re-sort that happens on the next rebuild.

        The visible order is driven by the sort, so moving a row is expressed by
        moving it within its sorted position and then sorting again -- the row
        must stay where it was put when the model is rebuilt.
        """
        a, b = _row("a.mp4"), _row("b.mp4")
        window.model.add_rows([a, b])
        window.model.sort(window.model.columnCount() - 1, Qt.AscendingOrder)  # status col
        first = window.model.visible_rows()[0]
        second = window.model.visible_rows()[1]
        assert window.model.move_row(first, +1) is True
        before = [r.filename for r in window.model.visible_rows()]
        window.model.set_filter("")  # force a rebuild
        after = [r.filename for r in window.model.visible_rows()]
        assert len(after) == 2
        assert before == after

    def test_unreadable_file_is_shown_not_hidden(self, window):
        window.model.add_rows([_row("broken.mp4", probe_error="ffprobe failed")])
        view = window.model.index(0, 0)
        assert window.model.rowCount() == 1
        assert "Unreadable" in window.model.data(
            window.model.index(0, window.model.columnCount() - 1), Qt.DisplayRole
        )
        assert view.isValid()


class TestSelection:
    def test_check_all_and_invert(self, window):
        window.model.add_rows([_row("a.mp4"), _row("b.mp4")])
        window.model.set_all_selected(True)
        assert all(r.selected for r in window.model.all_rows())
        window.model.invert_selection()
        assert not any(r.selected for r in window.model.all_rows())

    def test_select_by_resolution(self, window):
        window.model.add_rows([_row("hd.mp4"), _row("sd.mp4", width=854, height=480)])
        window.model.select_by_resolution("854×480")
        assert [r.selected for r in window.model.all_rows()] == [False, True]

    def test_select_by_status(self, window):
        a, b = _row("a.mp4"), _row("b.mp4", status=Status.DONE)
        window.model.add_rows([a, b])
        window.model.select_by_status("Done")
        assert [r.selected for r in window.model.all_rows()] == [False, True]

    def test_check_shrinkable_only_checks_real_candidates(self, window):
        small = _row("small.mp4", size_bytes=1_000_000, expected_size_bytes=2_000_000)
        good = _row("good.mp4", size_bytes=100_000_000, expected_size_bytes=10_000_000)
        window.model.add_rows([small, good])
        window._check_shrinkable()
        assert [r.selected for r in window.model.all_rows()] == [False, True]


class TestBulkApply:
    def test_apply_changes_only_checked_rows(self, window):
        a, b = _row("a.mp4"), _row("b.mp4")
        a.selected, b.selected = True, False
        window.model.add_rows([a, b])
        window.combo_res.setCurrentIndex(window.combo_res.findText("720p"))
        window.combo_content.setCurrentIndex(window.combo_content.findText("Gaming"))
        window._apply_globals()
        assert a.new_resolution == "720p" and a.content_type == "Gaming"
        assert b.new_resolution != "720p"

    def test_apply_quality_override(self, window):
        a = _row("a.mp4")
        window.model.add_rows([a])
        window.combo_quality.setCurrentIndex(window.combo_quality.findText("High quality"))
        window._apply_globals()
        assert a.quality_level is not None
        assert a.quality_level.value == "High quality"

    def test_apply_with_nothing_chosen_is_a_no_op(self, window):
        a = _row("a.mp4")
        window.model.add_rows([a])
        before = a.content_type
        window._apply_globals.__wrapped__ if False else None
        # no combo set: the method shows a message box, which we stub out
        import ui.main_window as mw

        called = []
        mw.QMessageBox.information = staticmethod(lambda *a, **k: called.append(1))
        window._apply_globals()
        assert a.content_type == before


class TestSortAndFilter:
    def test_sort_by_name_and_expected(self, window):
        window.model.add_rows([_row("b.mp4"), _row("a.mp4")])
        window.model.sort(2, Qt.AscendingOrder)  # name column
        assert [r.filename for r in window.model.visible_rows()] == ["a.mp4", "b.mp4"]
        window.model.sort(2, Qt.DescendingOrder)
        assert [r.filename for r in window.model.visible_rows()] == ["b.mp4", "a.mp4"]

    def test_sort_by_target_resolution_is_ordinal(self, window):
        low = _row("low.mp4", new_resolution="144p")
        high = _row("high.mp4", new_resolution="1080p")
        window.model.add_rows([high, low])
        from ui.table_model import COL

        window.model.sort(COL["new"], Qt.AscendingOrder)
        assert [r.new_resolution for r in window.model.visible_rows()] == ["144p", "1080p"]

    def test_filter_hides_rows_without_removing_them(self, window):
        window.model.add_rows([_row("holiday.mp4"), _row("work.mp4")])
        window.model.set_filter("holiday")  # model-level (as the window does)
        assert window.model.rowCount() == 1
        assert len(window.model.all_rows()) == 2
        window.model.set_filter("")
        assert window.model.rowCount() == 2

    def test_status_filter(self, window):
        window.model.add_rows([_row("a.mp4"), _row("b.mp4", status=Status.FAILED)])
        window.model.set_filter("", "Failed")
        assert window.model.rowCount() == 1


class TestEditing:
    def test_editing_content_type_updates_estimates(self, window):
        a = _row("a.mp4", content_type="Live-action film")
        window.model.add_rows([a])
        from ui.table_model import COL

        before = a.expected_size_bytes
        assert window.model.setData(
            window.model.index(0, COL["content"]), "Static / slideshow", Qt.EditRole
        )
        assert a.content_type == "Static / slideshow"
        assert a.expected_size_bytes != before

    def test_invalid_choice_is_rejected(self, window):
        a = _row("a.mp4")
        window.model.add_rows([a])
        from ui.table_model import COL

        before = a.content_type
        assert (
            window.model.setData(window.model.index(0, COL["content"]), "Nonsense", Qt.EditRole)
            is False
        )
        assert a.content_type == before

    def test_action_edit(self, window):
        a = _row("a.mp4")
        window.model.add_rows([a])
        from ui.table_model import COL

        window.model.setData(
            window.model.index(0, COL["action"]), Action.REPLACE.value, Qt.EditRole
        )
        assert a.action is Action.REPLACE


class TestDisplay:
    def test_progress_role_feeds_the_delegate(self, window):
        a = _row("a.mp4", status=Status.RUNNING)
        a.progress = 42.0
        a.speed = "2.5x"
        window.model.add_rows([a])
        from ui.table_model import COL, PROGRESS_ROLE

        idx = window.model.index(0, COL["status"])
        assert window.model.data(idx, PROGRESS_ROLE) == 42.0
        text = window.model.data(idx, Qt.DisplayRole)
        assert "42%" in text and "2.5x" in text

    def test_done_row_shows_actual_size(self, window):
        a = _row("a.mp4", status=Status.DONE, actual_size_bytes=1234567, status_message="ok")
        window.model.add_rows([a])
        from ui.table_model import COL

        assert "1.2 MB" in window.model.data(window.model.index(0, COL["expected"]), Qt.DisplayRole)

    def test_saving_column_shows_percentage(self, window):
        from core.encoder import build_plan

        a = _row("a.mp4", size_bytes=100_000_000, new_resolution="480p", content_type="Gaming")
        window.model.add_rows([a])
        from ui.table_model import COL

        expected = build_plan(a, window.settings).row.expected_size_bytes
        assert expected > 0
        pct = 100.0 * (1 - expected / a.size_bytes)
        shown = window.model.data(window.model.index(0, COL["saving"]), Qt.DisplayRole)
        assert shown.startswith("-") and shown.endswith("%")
        assert shown == f"-{pct:.0f}%"


class TestControlsExistAndAreEnabled:
    def test_all_key_controls_exist(self, window):
        for name in (
            "btn_browse",
            "btn_scan",
            "btn_add_files",
            "btn_settings",
            "btn_apply",
            "btn_start",
            "btn_pause",
            "btn_cancel",
            "btn_output_folder",
            "btn_backup_folder",
            "btn_retry_failed",
            "btn_remove_done",
            "btn_clear_all",
            "btn_check_shrink",
            "btn_copy_log",
            "btn_save_log",
            "btn_open_log_file",
        ):
            assert hasattr(window, name), name

    def test_start_disabled_until_rows_exist(self, window):
        window._update_action_states()
        assert window.btn_start.isEnabled() is False
        window.model.add_rows([_row("a.mp4")])
        window._update_action_states()
        assert window.btn_start.isEnabled() is True

    def test_pause_and_cancel_disabled_when_idle(self, window):
        window._update_action_states()
        assert window.btn_pause.isEnabled() is False
        assert window.btn_cancel.isEnabled() is False

    def test_summary_reflects_queue(self, window):
        window.model.add_rows([_row("a.mp4"), _row("b.mp4")])
        window._update_summary()
        assert "2/2 selected" in window.lbl_summary.text()

    def test_log_pane_receives_messages(self, window):
        window._append_log_ui("ERROR", "something broke")
        assert "something broke" in window.log.toPlainText()

    def test_log_level_filtering(self, window):
        window.combo_log_level.setCurrentIndex(0)  # warning only
        window.log.clear()
        window._append_log_ui("INFO", "chatty info")
        window._append_log_ui("ERROR", "important")
        text = window.log.toPlainText()
        assert "chatty info" not in text and "important" in text


class TestRetryAndClear:
    def test_retry_failed_resets_status(self, window):
        a = _row("a.mp4", status=Status.FAILED, status_message="boom")
        window.model.add_rows([a])
        window._retry_failed()
        assert a.status is Status.PENDING
        assert a.selected is True

    def test_remove_finished_keeps_pending(self, window):
        done = _row("done.mp4", status=Status.DONE)
        pending = _row("pending.mp4")
        window.model.add_rows([done, pending])
        window._remove_finished()
        assert [r.filename for r in window.model.all_rows()] == ["pending.mp4"]


class TestStatePersistence:
    def test_save_state_writes_settings(self, qapp, tmp_path, monkeypatch):
        """Settings must survive a restart -- the original app forgot everything."""
        from core.settings_store import SettingsStore
        from ui import main_window as mw

        path = tmp_path / "settings.json"
        monkeypatch.setattr(mw.MainWindow, "_startup_checks", lambda self: None)
        monkeypatch.setattr(mw.MainWindow, "_probe_hardware", lambda self: None)

        window = mw.MainWindow(store=SettingsStore(path))
        try:
            window.current_folder = str(tmp_path)
            window.settings.crf_base = 30
            window.settings.codec = "H.264 (AVC)"
            window._save_state()
        finally:
            window._closing = True
            window.close()

        store = SettingsStore(path)
        reloaded = store.load()
        assert reloaded.crf_base == 30
        assert reloaded.codec == "H.264 (AVC)"
        assert store.state.get("last_folder") == str(tmp_path)

    def test_header_click_toggles_sort(self, window):
        window.model.add_rows([_row("d.mp4"), _row("c.mp4")])
        from ui.table_model import COL

        assert [r.filename for r in window.model.visible_rows()] == ["c.mp4", "d.mp4"]
        window._on_header_clicked(COL["name"])  # first click -> descending
        assert [r.filename for r in window.model.visible_rows()] == ["d.mp4", "c.mp4"]
        window._on_header_clicked(COL["name"])  # second click -> ascending
        assert [r.filename for r in window.model.visible_rows()] == ["c.mp4", "d.mp4"]


class TestDragDrop:
    def test_drop_of_a_folder_scans_it(self, window, tmp_path, monkeypatch):
        (tmp_path / "x.mp4").write_bytes(b"x")
        calls = []
        monkeypatch.setattr(window, "_add_paths", lambda paths: calls.extend(paths))

        class Url:
            def toLocalFile(self):
                return str(tmp_path)

        class Mime:
            def hasUrls(self):
                return True

            def urls(self):
                return [Url()]

        class Event:
            def mimeData(self):
                return Mime()

            def acceptProposedAction(self):
                pass

        window.dropEvent(Event())
        assert calls and calls[0].endswith("x.mp4")
        assert window.current_folder == str(tmp_path)
