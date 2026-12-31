"""Video Compressor -- application entry point.

Responsibilities are deliberately tiny:
1. set up logging before anything else can fail (so a crash is diagnosable),
2. enforce a single running instance (two copies encoding the same folder would
   corrupt each other's output),
3. verify ffmpeg/ffprobe are present,
4. show the window and always release the instance lock on exit.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Allow running from source or from a PyInstaller build.
if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from core import applog  # noqa: E402
from core.paths import release_instance_lock, single_instance_lock  # noqa: E402

APP_NAME = "Video Compressor"


def _install_excepthook() -> None:
    """Log uncaught exceptions instead of dying silently in a windowed exe."""
    logger = applog.get_logger("crash")

    def hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        logger.critical(
            "unhandled exception\n%s",
            "".join(traceback.format_exception(exc_type, exc_value, exc_tb)),
        )

    sys.excepthook = hook


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else sys.argv)
    applog.setup()
    log = applog.get_logger(__name__)
    _install_excepthook()
    log.info("starting %s", APP_NAME)

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMessageBox

    if os_highdpi_enabled():
        QApplication.setAttribute(Qt.AA_ShareOpenGLContexts, True)  # type: ignore[attr-defined]

    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("VideoCompressor")
    app.setApplicationDisplayName(APP_NAME)

    if not single_instance_lock():
        QMessageBox.information(
            None,
            APP_NAME,
            "Video Compressor is already running.\n\n"
            "Close the other window first -- two copies encoding the same "
            "files at once would overwrite each other's output.",
        )
        log.warning("refused to start: another instance holds the lock")
        return 0

    exit_code = 0
    try:
        from core.ffmpeg_utils import FFmpegNotFound, find_ffmpeg, find_ffprobe

        try:
            ffmpeg = find_ffmpeg()
            find_ffprobe()
            log.info("ffmpeg: %s", ffmpeg)
        except FFmpegNotFound as exc:
            QMessageBox.critical(None, "FFmpeg not found", str(exc))
            return 1

        from ui.main_window import MainWindow

        window = MainWindow()
        window.show()
        exit_code = app.exec()
    except Exception:  # noqa: BLE001 - last-resort guard with a readable dialog
        log.critical("fatal error\n%s", traceback.format_exc())
        try:
            QMessageBox.critical(
                None,
                APP_NAME,
                "An unexpected error occurred.\n\n"
                f"Details were written to:\n{applog.log_file_path()}",
            )
        except Exception:  # pragma: no cover
            pass
        exit_code = 1
    finally:
        release_instance_lock()
        log.info("exit (%s)", exit_code)
    return exit_code


def os_highdpi_enabled() -> bool:
    """Qt 6 enables high-DPI scaling itself; only share GL contexts on Windows."""
    return sys.platform == "win32"


if __name__ == "__main__":
    sys.exit(main())
