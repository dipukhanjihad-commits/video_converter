"""Qt workers that adapt the core engine to the GUI thread.

Two hard rules learned from the original code:

1. **Never hold a raw ``QThread`` that can be garbage collected while running.**
   These workers own their thread, keep an explicit reference until the thread
   has finished, and expose ``stop()``/``join()`` so the window can shut down
   cleanly instead of crashing with "QThread: Destroyed while thread is still
   running".
2. **Heavy work never touches widgets.** Workers only emit signals; all model
   updates happen in the GUI thread.

Scanning is parallel (a pool of ffprobe processes) and cancelable. Encoding uses
:class:`core.planner.BatchScheduler` with N parallel jobs.
"""

from __future__ import annotations

import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from PySide6.QtCore import QThread, Signal

from core.analysis import analyze
from core.applog import get_logger
from core.calibration import Calibration, get_calibration
from core.encoder import JobPlan
from core.models import AppSettings, Status, VideoRow, auto_scan_workers
from core.paths import iter_temp_files, list_video_files, remove_quietly
from core.planner import BatchScheduler, SchedulerHooks
from core.probe import probe_or_error

log = get_logger(__name__)


# --------------------------------------------------------------------------- #
#  Scanning
# --------------------------------------------------------------------------- #


class ScanThread(QThread):
    """Probe a folder (optionally recursive) with a bounded thread pool."""

    progress = Signal(int, int)  # finished, total
    row_ready = Signal(object)  # VideoRow  (emitted as soon as known)
    finished_ok = Signal(list)  # list[VideoRow]
    failed = Signal(str)
    warning = Signal(str)

    def __init__(
        self,
        folder: str,
        settings: AppSettings,
        recursive: bool,
        existing_paths: set | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.folder = folder
        self.settings = settings
        self.recursive = recursive
        self._existing = {p.lower() for p in (existing_paths or set())}
        self._stop = threading.Event()
        self._calibration: Calibration = get_calibration()
        self._choice = None

    def cancel(self) -> None:
        self._stop.set()
        self.requestInterruption()

    def _encoder_choice(self):
        if self._choice is None:
            from core.encoders import codec_from_label, pick_encoder

            codec = codec_from_label(self.settings.codec)
            self._choice = pick_encoder(
                codec, self.settings.use_hardware, self.settings.hardware_encoder
            )
        return self._choice

    # ------------------------------------------------------------------ #
    def run(self) -> None:
        try:
            files = list_video_files(self.folder, self.recursive)
        except (OSError, NotADirectoryError) as exc:
            self.failed.emit(f"Cannot read folder: {exc}")
            return
        files = [f for f in files if f.lower() not in self._existing]
        total = len(files)
        self.progress.emit(0, total)
        if not total:
            self.finished_ok.emit([])
            return

        workers = self.settings.scan_workers or auto_scan_workers()
        rows: list[VideoRow] = []
        done = 0
        cancelled = False
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="probe") as pool:
            futures = {pool.submit(self._probe_one, path): path for path in files}
            pending = set(futures)
            while pending and not self._stop.is_set():
                finished, pending = wait(pending, timeout=0.15, return_when=FIRST_COMPLETED)
                for fut in finished:
                    done += 1
                    try:
                        row = fut.result()
                    except Exception as exc:  # noqa: BLE001
                        self.warning.emit(f"skipped {futures[fut]}: {exc}")
                        row = None
                    if row is not None:
                        rows.append(row)
                        self.row_ready.emit(row)
                    self.progress.emit(done, total)
                if self._stop.is_set():
                    cancelled = True
                    for fut in pending:
                        fut.cancel()
                    break
        if cancelled:
            self.warning.emit("Scan cancelled")
        rows.sort(key=lambda r: r.filename.lower())
        self.finished_ok.emit(rows)

    # ------------------------------------------------------------------ #
    def _probe_one(self, path: str) -> VideoRow:
        row = probe_or_error(path)
        if self._stop.is_set():
            raise RuntimeError("cancelled")
        if row.probe_error:
            return row
        from core.models import coerce_field_defaults, default_resolution_for

        row.new_resolution = default_resolution_for(row.height)
        if self.settings.auto_content_type:
            try:
                content, _signals = analyze(path, row, with_decode=True)
                row.content_type = content
            except Exception as exc:  # noqa: BLE001 - keep the default on failure
                log.debug("content analysis failed for %s: %s", path, exc)
        from core.estimator import update_estimates

        update_estimates(row, self.settings, self._encoder_choice())
        coerce_field_defaults(row)
        return row


# --------------------------------------------------------------------------- #
#  Encoding
# --------------------------------------------------------------------------- #


class EncodeThread(QThread):
    """Runs a :class:`BatchScheduler` and re-emits its hooks as Qt signals."""

    job_started = Signal(object)  # VideoRow
    job_progress = Signal(object, float, str, float)  # row, pct, speed, eta
    job_state = Signal(object)  # VideoRow (status changed)
    job_finished = Signal(object, bool, str)  # row, ok, message
    batch_done = Signal()
    log_line = Signal(str, str)  # level, message

    def __init__(
        self,
        plans: list[JobPlan],
        settings: AppSettings,
        calibration: Calibration | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self._plans = list(plans)
        self._settings = settings
        self._calibration = calibration
        self._scheduler: BatchScheduler | None = None
        self._finished = False

    # ------------------------------------------------------------------ #
    def run(self) -> None:
        hooks = SchedulerHooks(
            on_job_start=self.job_started.emit,
            on_job_progress=lambda row, pct, speed, eta: self.job_progress.emit(
                row, pct, speed, eta
            ),
            on_job_done=self.job_finished.emit,
            on_job_state=self.job_state.emit,
            on_batch_done=self._on_batch_done,
            on_log=self.log_line.emit,
        )
        self._scheduler = BatchScheduler(self._settings, hooks, self._calibration)
        try:
            self._scheduler.start(self._plans)
            self._scheduler.wait()
        except Exception as exc:  # noqa: BLE001
            log.exception("encode thread crashed")
            self.log_line.emit("error", f"encode thread crashed: {exc}")
            if not self._finished:
                self.batch_done.emit()

    def _on_batch_done(self) -> None:
        if not self._finished:
            self._finished = True
            self.batch_done.emit()

    # ------------------------------------------------------------------ #
    def cancel(self) -> None:
        if self._scheduler:
            self._scheduler.cancel()

    def pause(self) -> None:
        if self._scheduler:
            self._scheduler.pause()

    def resume(self) -> None:
        if self._scheduler:
            self._scheduler.resume()

    @property
    def paused(self) -> bool:
        return bool(self._scheduler and self._scheduler.paused)

    def eta_seconds(self) -> float:
        return self._scheduler.eta_seconds() if self._scheduler else 0.0


# --------------------------------------------------------------------------- #
#  Helpers used by the window
# --------------------------------------------------------------------------- #


def cleanup_stale_temp_files(folders: list[str]) -> int:
    """Remove partial files left behind by a previous crash (safe: only ours)."""
    removed = 0
    for folder in folders:
        try:
            for path in iter_temp_files(folder):
                remove_quietly(path)
                removed += 1
        except OSError:
            continue
    return removed


def reset_cancelled_rows(rows: list[VideoRow]) -> None:
    for row in rows:
        if row.status in (Status.CANCELLED, Status.FAILED):
            row.status = Status.PENDING
            row.status_message = ""
            row.progress = 0.0


__all__ = ["ScanThread", "EncodeThread", "cleanup_stale_temp_files", "reset_cancelled_rows"]
