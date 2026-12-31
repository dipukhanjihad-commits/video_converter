"""Regenerate ``docs/screenshot.png`` from the real window (placeholder data only).

Usage (from the project root):

    QT_QPA_PLATFORM=offscreen python tools/make_screenshot.py

No files are read or written by the app during this; the rows are synthetic so
the screenshot never leaks a user's video library.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_fonts(app) -> None:
    """The offscreen platform ships no fonts; borrow the system ones."""
    from PySide6.QtGui import QFont, QFontDatabase

    candidates = [
        Path(os.environ.get("WINDIR", r"C:\\Windows")) / "Fonts" / "segoeui.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/System/Library/Fonts/Supplemental/Arial.ttf"),
    ]
    for font in candidates:
        if font.is_file():
            QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont(app.font().family(), 9))


def main() -> int:
    from PySide6.QtWidgets import QApplication

    app = QApplication([])
    _load_fonts(app)

    import tempfile

    from core.applog import setup
    from core.models import Status, VideoRow
    from core.settings_store import SettingsStore
    from ui import main_window as mw

    setup()
    # Never touch the user's real settings or hardware during a screenshot.
    mw.MainWindow._startup_checks = lambda self: None
    mw.MainWindow._probe_hardware = lambda self: None
    store = SettingsStore(Path(tempfile.mkdtemp()) / "settings.json")

    window = mw.MainWindow(store=store)
    window.resize(1500, 820)

    demo = [
        # name, w, h, content, target, status, size, actual, progress
        ("Holiday_2023_beach.mp4", 3840, 2160, "Live-action film", "1080p", Status.DONE),
        ("lecture_week03.mkv", 1920, 1080, "Talking head", "720p", Status.DONE),
        ("gameplay_ranked.mp4", 2560, 1440, "Gaming", "1080p", Status.RUNNING),
        ("slides_talk.mp4", 1920, 1080, "Static / slideshow", "Keep original", Status.SKIPPED),
        ("wedding_ceremony.mov", 1920, 1080, "Live-action film", "720p", Status.PENDING),
        ("drone_flight.MP4", 3840, 2160, "Action / sports", "1080p", Status.PENDING),
    ]
    rows = []
    for index, (name, width, height, content, target, status) in enumerate(demo):
        row = VideoRow(
            path=f"D:/Videos/{name}",
            filename=name,
            size_bytes=1_100_000_000 - index * 90_000_000,
            duration_sec=1800 + index * 300,
            width=width,
            height=height,
            fps=30.0,
            video_codec="h264",
            video_bitrate_kbps=9000,
            has_audio=True,
            audio_codec="aac",
            audio_channels=2,
            audio_bitrate_kbps=128,
            content_type=content,
            new_resolution=target,
        )
        row.status = status
        if status is Status.DONE:
            row.actual_size_bytes = row.size_bytes // 5
            row.actual_time_sec = 240
            row.status_message = "saved"
        rows.append(row)

    window.model.add_rows(rows)
    window.model.recompute_all()
    running = rows[2]
    running.progress = 63.0
    running.speed = "4.2x"
    running.eta_sec = 95
    window.model.refresh_row(running)

    window._append_log_ui("INFO", "Encoder: hevc_nvenc (hardware)")
    window._append_log_ui("INFO", "Hardware available: NVIDIA NVENC, Intel Quick Sync")
    window._append_log_ui("WARNING", "skip slides_talk.mp4: no size gain expected")
    window._update_summary()
    window._update_action_states()
    window.btn_start.setEnabled(True)

    for _ in range(5):
        app.processEvents()

    out = ROOT / "docs" / "screenshot.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    window.grab().save(str(out))
    print(f"wrote {out}")
    window._closing = True
    window.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
