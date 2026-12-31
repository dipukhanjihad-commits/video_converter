"""Batch planning and the parallel encode scheduler.

The original app encoded strictly one file at a time with a single worker thread.
This module provides:

* :func:`plan_batch` -- decides, for every selected row, whether it runs, is
  skipped ("no size gain"), or fails early (unreadable), and returns counters the
  UI shows *before* the user clicks Start.
* :class:`BatchScheduler` -- a small thread pool that runs N encodes at once,
  honours pause/resume/cancel, retries transient failures, reports per-job
  progress and a whole-batch ETA, and always terminates cleanly.

The scheduler has no Qt dependency: the UI adapts it with small workers.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

from .calibration import Calibration, get_calibration
from .encoder import JobPlan, build_plan, run_job
from .encoders import EncoderChoice
from .estimator import Estimate, skip_reason, update_estimates
from .models import (
    AppSettings,
    QueueStats,
    Status,
    VideoRow,
    human_size,
    human_time,
)

log = logging.getLogger(__name__)

JobOutcomeCB = Callable[[VideoRow, bool, str], None]
RowProgressCB = Callable[[VideoRow, float, str, float], None]
RowStatusCB = Callable[[VideoRow], None]
PlainLogCB = Callable[[str, str], None]


# --------------------------------------------------------------------------- #
#  Planning
# --------------------------------------------------------------------------- #


@dataclass
class BatchPlan:
    runnable: list = field(default_factory=list)  # list[JobPlan]
    skipped: list = field(default_factory=list)  # list[(row, reason)]
    failed: list = field(default_factory=list)  # list[(row, reason)]
    stats: QueueStats = field(default_factory=QueueStats)


def plan_batch(rows: list[VideoRow], settings: AppSettings, choice: EncoderChoice) -> BatchPlan:
    """Compute plans + stats for the given rows (no side effects on the queue)."""
    plan = BatchPlan()
    stats = QueueStats(total=len(rows))
    for row in rows:
        if not row.selected:
            continue
        stats.selected += 1
        stats.source_bytes += row.size_bytes
        update_estimates(row, settings, choice)
        if row.probe_error:
            row.status = Status.FAILED
            row.status_message = f"unreadable: {row.probe_error}"
            plan.failed.append((row, row.status_message))
            stats.failed += 1
            continue
        reason = skip_reason(row, settings)
        if reason:
            row.status = Status.SKIPPED
            row.status_message = reason
            plan.skipped.append((row, reason))
            stats.skipped += 1
            continue
        try:
            jp = build_plan(row, settings)
        except Exception as exc:  # noqa: BLE001 - a bad row must not stop planning
            row.status = Status.FAILED
            row.status_message = f"cannot plan: {exc}"
            plan.failed.append((row, row.status_message))
            stats.failed += 1
            continue
        plan.runnable.append(jp)
        stats.est_bytes += row.expected_size_bytes
        stats.est_sec += row.expected_time_sec
    plan.stats = stats
    return plan


def summarize(rows: list[VideoRow], settings: AppSettings, choice: EncoderChoice) -> QueueStats:
    """Live summary for the header (does not mutate statuses)."""
    stats = QueueStats(total=len(rows))
    for row in rows:
        stats.source_bytes += row.size_bytes
        if not row.selected:
            continue
        stats.selected += 1
        est: Estimate = update_estimates(row, settings, choice)
        if row.status in (Status.DONE, Status.FAILED, Status.SKIPPED):
            stats.finished += 1
        if row.status == Status.FAILED:
            stats.failed += 1
        if row.status == Status.DONE:
            stats.done_bytes += row.actual_size_bytes
            stats.est_bytes += row.actual_size_bytes
        else:
            stats.est_bytes += est.size_bytes
            stats.est_sec += est.time_sec
    return stats


def estimate_batch_time(plans: list[JobPlan], settings: AppSettings) -> float:
    """Wall-clock estimate for a batch of plans, accounting for parallelism."""
    total = sum(p.row.expected_time_sec for p in plans)
    jobs = max(1, settings.clamped_parallel_jobs())
    return total / jobs


def format_eta(remaining_sec: float) -> str:
    if remaining_sec <= 0:
        return ""
    return human_time(remaining_sec)


# --------------------------------------------------------------------------- #
#  Scheduler
# --------------------------------------------------------------------------- #


@dataclass
class SchedulerHooks:
    on_job_start: Callable[[VideoRow], None] = lambda row: None
    on_job_progress: Callable[[VideoRow, float, str, float], None] = lambda *a: None
    on_job_done: Callable[[VideoRow, bool, str], None] = lambda *a: None
    on_job_state: Callable[[VideoRow], None] = lambda row: None
    on_batch_done: Callable[[], None] = lambda: None
    on_log: Callable[[str, str], None] = lambda level, msg: None


class BatchScheduler:
    """Run a batch of :class:`JobPlan` with N parallel workers."""

    def __init__(
        self,
        settings: AppSettings,
        hooks: SchedulerHooks,
        calibration: Optional[Calibration] = None,
    ):
        self.settings = settings
        self.hooks = hooks
        self.calibration = calibration or get_calibration()
        self._queue: "queue.Queue[JobPlan | None]" = queue.Queue()
        self._threads: list[threading.Thread] = []
        self._alive = 0
        self._cancel = threading.Event()
        self._paused = threading.Event()
        self._done = threading.Event()
        self._lock = threading.Lock()
        self._plans: list[JobPlan] = []
        self._remaining = 0
        self._finished = 0
        self._failed = 0
        self._batch_started = 0.0
        self._stopped = False

    # ------------------------------------------------------------------ #
    #  Control
    # ------------------------------------------------------------------ #
    def start(self, plans: list[JobPlan]) -> None:
        if self._threads:
            raise RuntimeError("scheduler already running")
        self._plans = list(plans)
        self._remaining = len(self._plans)
        self._batch_started = time.time()
        if not self._plans:
            self._finish_batch()
            return
        workers = min(max(1, self.settings.clamped_parallel_jobs()), max(1, len(self._plans)))
        self._alive = workers
        for p in self._plans:
            self._queue.put(p)
        for _ in range(workers):
            self._queue.put(None)  # sentinel per worker
        for i in range(workers):
            t = threading.Thread(target=self._worker, name=f"encode-{i + 1}", daemon=True)
            self._threads.append(t)
            t.start()

    def pause(self) -> None:
        self._paused.set()
        self.hooks.on_log("info", "Paused -- running jobs will finish before stopping.")

    def resume(self) -> None:
        self._paused.clear()

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    def cancel(self) -> None:
        """Stop immediately: kill running ffmpeg processes and drop the queue."""
        self._cancel.set()
        self._paused.clear()
        dropped: list[JobPlan] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                dropped.append(item)
        for plan in dropped:
            row = plan.row
            if row.status in (Status.PENDING, Status.ANALYZING):
                self._mark_cancelled(row)
                self.hooks.on_job_state(row)
        self.hooks.on_log("info", f"Cancelling — {len(dropped)} queued job(s) dropped.")
        for _ in self._threads:
            self._queue.put(None)  # one sentinel per worker so each one exits

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    @property
    def is_running(self) -> bool:
        return bool(self._threads) and not self._done.is_set()

    def eta_seconds(self) -> float:
        """Remaining wall-clock estimate based on measured throughput so far."""
        with self._lock:
            if self._done.is_set() or not self._plans:
                return 0.0
            finished = self._finished
            remaining_fraction = 1.0 - finished / max(1, len(self._plans))
        expected_total = sum(p.row.expected_time_sec for p in self._plans) / max(
            1, self.settings.clamped_parallel_jobs()
        )
        elapsed = time.time() - self._batch_started
        if finished <= 0 or expected_total <= 0:
            return expected_total
        # Extrapolate from real throughput: more jobs done than predicted time
        # would suggest means the machine is faster than estimated.
        throughput_eta = (
            elapsed
            / max(finished, 1)
            * (len(self._plans) - finished)
            / max(1, self.settings.clamped_parallel_jobs())
        )
        return max(0.0, (throughput_eta + expected_total * remaining_fraction) / 2.0)

    # ------------------------------------------------------------------ #
    #  Worker
    # ------------------------------------------------------------------ #
    def _worker(self) -> None:
        try:
            while True:
                if self._cancel.is_set():
                    break
                while self._paused.is_set() and not self._cancel.is_set():
                    time.sleep(0.2)
                if self._cancel.is_set():
                    break
                plan = self._queue.get()
                if plan is None:
                    break
                self._run_one(plan)
        except Exception:  # noqa: BLE001 - a worker must never die silently
            log.exception("encode worker crashed")
        finally:
            with self._lock:
                self._alive -= 1
                last = self._alive <= 0
            if last:
                self._finish_batch()

    def _run_one(self, plan: JobPlan) -> None:
        row = plan.row
        if self._cancel.is_set():
            self._mark_cancelled(row)
            return
        row.status = Status.RUNNING
        row.progress = 0.0
        row.speed = ""
        row.eta_sec = 0.0
        row.job_started_at = time.time()
        self.hooks.on_job_state(row)
        self.hooks.on_job_start(row)

        def progress_cb(pct: float, speed: str, eta: float) -> None:
            row.progress = pct
            row.speed = speed
            row.eta_sec = eta
            self.hooks.on_job_progress(row, pct, speed, eta)

        def log_cb(level: str, msg: str) -> None:
            self.hooks.on_log(level, f"[{row.filename}] {msg}")

        ok = False
        msg = ""
        attempts = 0
        while attempts < 2:
            attempts += 1
            try:
                ok, msg = run_job(
                    row,
                    self.settings,
                    plan,
                    self._cancel,
                    progress_cb=progress_cb,
                    log_cb=log_cb,
                    calibration=self.calibration,
                )
            except Exception as exc:  # noqa: BLE001 - never kill a worker
                ok, msg = False, f"internal error: {exc}"
                log.exception("job crashed")
            if ok or self._cancel.is_set() or not _is_transient(msg):
                break
            self.hooks.on_log("warning", f"[{row.filename}] transient failure, retrying: {msg}")
            time.sleep(1.5)

        with self._lock:
            self._remaining = max(0, self._remaining - 1)
            self._finished += 1
            if not ok:
                self._failed += 1

        if ok:
            row.status = Status.DONE
            row.status_message = msg
            row.progress = 100.0
            row.eta_sec = 0.0
            self.hooks.on_job_done(row, True, msg)
        elif self._cancel.is_set():
            self._mark_cancelled(row)
        else:
            row.status = Status.FAILED
            row.status_message = msg
            row.progress = 0.0
            self.hooks.on_job_done(row, False, msg)
        self.hooks.on_job_state(row)

    def _mark_cancelled(self, row: VideoRow) -> None:
        row.status = Status.CANCELLED
        row.status_message = "cancelled"
        row.progress = 0.0
        self.hooks.on_job_state(row)

    def _finish_batch(self) -> None:
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
        cancelled = self._cancel.is_set()
        self._done.set()
        elapsed = time.time() - self._batch_started
        self.hooks.on_log(
            "info",
            f"Batch finished in {human_time(elapsed)}" + (" (cancelled)." if cancelled else "."),
        )
        self.hooks.on_batch_done()

    # helpers used by tests / UI ---------------------------------------- #
    def remaining_jobs(self) -> int:
        return self._remaining


def _is_transient(msg: str) -> bool:
    """Errors worth one automatic retry (busy file, sharing violation, lock)."""
    low = (msg or "").lower()
    return any(
        token in low
        for token in (
            "being used by another process",
            "permission denied",
            "sharing violation",
            "resource temporarily unavailable",
            "temporarily unavailable",
        )
    )


def describe_stats(stats: QueueStats) -> str:
    parts = [f"{stats.selected}/{stats.total} selected"]
    if stats.runnable:
        parts.append(f"{stats.runnable} to encode")
    if stats.skipped:
        parts.append(f"{stats.skipped} skipped")
    if stats.failed:
        parts.append(f"{stats.failed} unreadable")
    if stats.est_bytes:
        parts.append(f"~{human_size(stats.est_bytes)} output")
        if stats.save_bytes:
            parts.append(f"~{human_size(stats.save_bytes)} saved")
    if stats.est_sec:
        parts.append(f"~{human_time(stats.est_sec)}")
    return "  ·  ".join(parts)


__all__ = [
    "BatchPlan",
    "plan_batch",
    "summarize",
    "BatchScheduler",
    "SchedulerHooks",
    "describe_stats",
    "estimate_batch_time",
    "format_eta",
]
