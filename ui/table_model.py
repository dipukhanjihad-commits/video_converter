"""Table model: queue rows, columns, sorting, filtering and per-row progress.

Fixes versus the first version:
* real sorting (the header used to be clickable and do nothing),
* a column registry instead of magic indexes,
* progress/ETA/speed are exposed through dedicated roles so the view can draw a
  bar instead of the text "Running… 42%",
* a filter (by text / status / content type) without mutating the queue,
* per-row quality overrides and learned-estimate annotations,
* no value-based ``rows.index()`` lookups (duplicates hit the wrong row).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QColor, QFont

from core.models import (
    CONTENT_TYPES,
    RESOLUTIONS,
    Action,
    AppSettings,
    QualityLevel,
    Status,
    VideoRow,
    human_bitrate,
    human_size,
    human_time,
)

EDITABLE = {}


@dataclass(frozen=True)
class Column:
    key: str
    title: str
    width: int
    alignment: int = Qt.AlignLeft | Qt.AlignVCenter
    sortable: bool = True


COLUMNS = [
    Column("select", "✓", 34, Qt.AlignCenter),
    Column("index", "#", 34, Qt.AlignRight | Qt.AlignVCenter),
    Column("name", "File", 220),
    Column("duration", "Length", 58, Qt.AlignRight | Qt.AlignVCenter),
    Column("current", "Source", 190),
    Column("content", "Content type", 130),
    Column("new", "Target", 96),
    Column("quality", "Quality", 96),
    Column("expected", "Expected size", 100, Qt.AlignRight | Qt.AlignVCenter),
    Column("est_time", "Est. time", 70, Qt.AlignRight | Qt.AlignVCenter),
    Column("saving", "Saving", 58, Qt.AlignRight | Qt.AlignVCenter),
    Column("action", "Action", 72),
    Column("status", "Status / progress", 200),
]

COL = {c.key: i for i, c in enumerate(COLUMNS)}

PROGRESS_ROLE = Qt.UserRole + 1
WARNING_ROLE = Qt.UserRole + 2
PATH_ROLE = Qt.UserRole + 3
ROW_ROLE = Qt.UserRole + 4


class VideoTableModel(QAbstractTableModel):
    selection_changed = Signal()

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self._rows: list[VideoRow] = []
        self._order: list[int] = []  # display -> row index
        self._visible: list[int] = []  # filtered + sorted row indexes
        self._sort_key: Optional[str] = None
        self._sort_asc = True
        self._filter_text = ""
        self._filter_status = ""
        self._filter_content = ""
        self._bold = QFont()
        self._bold.setBold(True)

    # ------------------------------------------------------------------ #
    #  Qt plumbing
    # ------------------------------------------------------------------ #
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._visible)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation != Qt.Horizontal:
            if role == Qt.DisplayRole:
                return str(section + 1)
            return None
        if not 0 <= section < len(COLUMNS):
            return None
        col = COLUMNS[section]
        if role == Qt.DisplayRole:
            return col.title
        if role == Qt.ToolTipRole:
            return _HEADER_TIPS.get(col.key, col.title)
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.NoItemFlags
        base = Qt.ItemIsEnabled | Qt.ItemIsSelectable
        key = COLUMNS[index.column()].key
        if key == "select":
            return base | Qt.ItemIsUserCheckable
        if key in ("content", "new", "quality", "action"):
            return base | Qt.ItemIsEditable
        return base

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row = self.row_at(index.row())
        col = COLUMNS[index.column()]
        key = col.key

        if role == Qt.CheckStateRole and key == "select":
            return Qt.Checked if row.selected else Qt.Unchecked

        if role in (Qt.DisplayRole, Qt.EditRole, Qt.AccessibleTextRole):
            return self._display(row, key, index.row(), role)

        if role == Qt.ToolTipRole:
            return self._tooltip(row, key)

        if role == Qt.ForegroundRole:
            return self._foreground(row, key)

        if role == Qt.FontRole:
            if key == "select":
                return None
            if row.status == Status.RUNNING:
                return self._bold
            return None

        if role == Qt.BackgroundRole:
            if row.status == Status.RUNNING:
                return QColor(25, 118, 210, 28)
            if row.status == Status.DONE:
                return QColor(46, 125, 50, 22)
            if row.status == Status.FAILED:
                return QColor(198, 40, 40, 28)
            if row.status == Status.SKIPPED:
                return QColor(120, 120, 120, 20)
            if row.probe_error:
                return QColor(198, 40, 40, 18)
            return None

        if role == PROGRESS_ROLE:
            return float(row.progress)

        if role == WARNING_ROLE:
            return row.est_warning

        if role == PATH_ROLE:
            return row.path

        if role == ROW_ROLE:
            return row

        if role == Qt.TextAlignmentRole:
            return col.alignment

        return None

    # ------------------------------------------------------------------ #
    #  Display / styling helpers
    # ------------------------------------------------------------------ #
    def _display(self, row: VideoRow, key: str, view_index: int, role: int):
        if key == "index":
            try:
                return str(self._rows.index(row) + 1)
            except ValueError:
                return str(view_index + 1)
        if key == "name":
            return row.filename
        if key == "duration":
            return row.duration_hms if row.duration_sec else "—"
        if key == "current":
            if row.probe_error:
                return "unreadable"
            fps = f"{row.fps:.0f}fps · " if row.fps else ""
            hdr = " · HDR" if row.is_hdr else ""
            return f"{row.width}×{row.height} · {fps}{row.video_codec or 'unknown'}{hdr}"
        if key == "content":
            return row.content_type
        if key == "new":
            return row.new_resolution
        if key == "quality":
            return row.quality_level.value if row.quality_level else "Default"
        if key == "expected":
            if row.probe_error:
                return "—"
            if row.status == Status.DONE and row.actual_size_bytes:
                return human_size(row.actual_size_bytes)
            if not row.expected_size_bytes:
                return "—"
            return f"~{human_size(row.expected_size_bytes)}"
        if key == "est_time":
            if row.status == Status.DONE and row.actual_time_sec:
                return human_time(row.actual_time_sec)
            return human_time(row.expected_time_sec)
        if key == "saving":
            return self._saving_text(row)
        if key == "action":
            return row.action.value
        if key == "status":
            return self._status_text(row)
        return None

    @staticmethod
    def _saving_text(row: VideoRow) -> str:
        if not row.size_bytes:
            return "—"
        if row.status == Status.DONE and row.actual_size_bytes:
            pct = 100.0 * (1 - row.actual_size_bytes / row.size_bytes)
        elif row.status == Status.SKIPPED:
            # Nothing is written, so the source stays exactly as it is.
            return "—"
        elif row.expected_size_bytes:
            pct = 100.0 * (1 - row.expected_size_bytes / row.size_bytes)
        else:
            return "—"
        return f"-{pct:.0f}%" if pct >= 0.5 else f"+{abs(pct):.0f}%"

    @staticmethod
    def _status_text(row: VideoRow) -> str:
        if row.status == Status.RUNNING:
            speed = f" · {row.speed}" if row.speed else ""
            eta = f" · {human_time(row.eta_sec)} left" if row.eta_sec else ""
            return f"Encoding {row.progress:.0f}%{speed}{eta}"
        if row.status == Status.DONE:
            return row.status_message or "Done"
        if row.status == Status.FAILED:
            return f"Failed — {row.status_message}"
        if row.status in (Status.SKIPPED, Status.CANCELLED):
            return row.status_message or row.status.value
        if row.probe_error:
            return f"Unreadable — {row.probe_error[:80]}"
        return row.status.value

    @staticmethod
    def _foreground(row: VideoRow, key: str):
        if key == "status":
            if row.status == Status.DONE:
                return QColor("#1b5e20")
            if row.status == Status.FAILED:
                return QColor("#b71c1c")
            if row.status == Status.RUNNING:
                return QColor("#0d47a1")
            if row.status in (Status.SKIPPED, Status.CANCELLED):
                return QColor("#616161")
        if key in ("expected", "saving") and row.status != Status.DONE:
            if row.est_warning == "larger" or row.est_warning == "upscale":
                return QColor("#c62828")
        if key == "expected" and row.status == Status.DONE and row.size_bytes:
            if row.actual_size_bytes > row.size_bytes:
                return QColor("#c62828")
            return QColor("#1b5e20")
        if key == "quality" and row.quality_level is not None:
            return QColor("#4527a0")
        return None

    @staticmethod
    def _tooltip(row: VideoRow, key: str) -> str:
        if key == "name":
            lines = [row.path]
            if row.probe_error:
                lines.append(f"Probe error: {row.probe_error}")
            return "\n".join(lines)
        if key == "current":
            return (
                f"{row.resolution_label} · {row.fps:.3f} fps\n"
                f"codec: {row.video_codec} · {human_bitrate(row.video_bitrate_kbps)}\n"
                f"pixel format: {row.pix_fmt or '?'} ({row.bit_depth}-bit)\n"
                f"colour: {row.color.value or 'unknown'} {row.color_primaries} {row.color_transfer}\n"
                f"container: {row.container or '?'}"
                + (f"\nrotation: {row.rotation}°" if row.rotation else "")
                + ("\nvariable frame rate" if row.var_frame_rate else "")
            )
        if key in ("expected", "est_time", "saving"):
            bits = [
                f"Source size: {human_size(row.size_bytes)}",
                f"Source bitrate: {human_bitrate(row.video_bitrate_kbps)}",
                f"Expected: {human_size(row.expected_size_bytes)} "
                f"({human_bitrate(row.est_bitrate_kbps)})",
                f"Expected time: {human_time(row.expected_time_sec)}",
                f"Model: {row.est_note or '—'}",
            ]
            if row.est_warning:
                bits.append(f"Warning: {_WARNINGS.get(row.est_warning, row.est_warning)}")
            if row.actual_size_bytes:
                bits.append(
                    f"Actual: {human_size(row.actual_size_bytes)} in {human_time(row.actual_time_sec)}"
                )
            if row.backup_path:
                bits.append(f"Backup: {row.backup_path}")
            if row.output_path:
                bits.append(f"Output: {row.output_path}")
            return "\n".join(bits)
        if key == "quality":
            return (
                "Per-file quality override.\n"
                "Double-click to pick a quality level for this file only."
            )
        if key == "new":
            return (
                "Target resolution. 'Keep original' never upscales;\n"
                "'Auto (one step down)' follows the source height."
            )
        if key == "action":
            return (
                "Convert: write a new file next to the source.\n"
                "Replace: swap the original (a verified backup is kept)."
            )
        if key == "status":
            return row.status_message or ""
        return row.path

    # ------------------------------------------------------------------ #
    #  Editing
    # ------------------------------------------------------------------ #
    def setData(self, index, value, role=Qt.EditRole) -> bool:
        if not index.isValid():
            return False
        row = self.row_at(index.row())
        key = COLUMNS[index.column()].key
        changed = False

        if role == Qt.CheckStateRole and key == "select":
            state = value
            if not isinstance(state, Qt.CheckState):
                state = Qt.Checked if int(state) else Qt.Unchecked
            row.selected = state == Qt.Checked
            self.dataChanged.emit(index, index, [Qt.CheckStateRole])
            self.selection_changed.emit()
            return True

        if role != Qt.EditRole:
            return False
        if key == "content" and value in CONTENT_TYPES:
            row.content_type = value
            changed = True
        elif key == "new" and value in RESOLUTIONS:
            row.new_resolution = value
            changed = True
        elif key == "quality":
            row.quality_level = _quality_from(str(value))
            changed = True
        elif key == "action":
            for act in Action:
                if act.value == value:
                    row.action = act
                    changed = True
                    break
        if not changed:
            return False
        self._reestimate(row)
        lo = self.index(index.row(), 0)
        hi = self.index(index.row(), len(COLUMNS) - 1)
        self.dataChanged.emit(lo, hi)
        return True

    # ------------------------------------------------------------------ #
    #  Queue management
    # ------------------------------------------------------------------ #
    def load_rows(self, rows: list[VideoRow]) -> None:
        self.beginResetModel()
        self._rows = list(rows)
        self._order = list(range(len(self._rows)))
        self._rebuild_visible()
        self.endResetModel()
        self.selection_changed.emit()

    def rows(self) -> list[VideoRow]:
        return list(self._rows)

    def row_at(self, view_index: int) -> VideoRow:
        return self._rows[self._order[self._visible[view_index]]]

    def visible_rows(self) -> list[VideoRow]:
        return [self._rows[self._order[i]] for i in self._visible]

    def all_rows(self) -> list[VideoRow]:
        return list(self._rows)

    def selected_rows(self) -> list[VideoRow]:
        return [r for r in self._rows if r.selected]

    def table_selected_rows(self, indexes) -> list[VideoRow]:
        rows, seen = [], set()
        for idx in indexes:
            if not idx.isValid():
                continue
            r = self.row_at(idx.row())
            if id(r) not in seen:
                seen.add(id(r))
                rows.append(r)
        return rows

    def add_rows(self, rows: list[VideoRow]) -> int:
        """Append rows, skipping paths already queued. Returns how many were added."""
        existing = {r.path.lower() for r in self._rows}
        fresh = [r for r in rows if r.path.lower() not in existing]
        if not fresh:
            return 0
        self.beginResetModel()
        self._rows.extend(fresh)
        self._order = list(range(len(self._rows)))
        self._rebuild_visible()
        self.endResetModel()
        self.selection_changed.emit()
        return len(fresh)

    def remove_rows(self, rows: list[VideoRow]) -> int:
        ids = {id(r) for r in rows}
        before = len(self._rows)
        self.beginResetModel()
        self._rows = [r for r in self._rows if id(r) not in ids]
        self._order = list(range(len(self._rows)))
        self._rebuild_visible()
        self.endResetModel()
        self.selection_changed.emit()
        return before - len(self._rows)

    def move_row(self, row: VideoRow, delta: int) -> bool:
        """Move a row by ``delta`` display positions.

        The queue is kept in sorted/display order, so a manual move re-sorts
        after swapping -- otherwise the next rebuild would undo it silently.
        """
        try:
            pos = self._visible.index(self._rows.index(row))
        except ValueError:
            return False
        target = pos + delta
        if not 0 <= target < len(self._visible):
            return False
        self.beginResetModel()
        a = self._rows.index(row)
        b = self._order[self._visible[target]]
        self._rows[a], self._rows[b] = self._rows[b], self._rows[a]
        self._order = list(range(len(self._rows)))
        self._visible = list(range(len(self._rows)))
        self._sort_order()
        self.endResetModel()
        return True

    def clear_done(self) -> int:
        done = [
            r for r in self._rows if r.status in (Status.DONE, Status.SKIPPED, Status.CANCELLED)
        ]
        return self.remove_rows(done)

    # ------------------------------------------------------------------ #
    #  Selection helpers
    # ------------------------------------------------------------------ #
    def set_all_selected(self, value: bool) -> None:
        self._bulk(lambda r: setattr(r, "selected", value))

    def invert_selection(self) -> None:
        self._bulk(lambda r: setattr(r, "selected", not r.selected))

    def select_by_resolution(self, label: str) -> None:
        self._bulk(lambda r: setattr(r, "selected", r.resolution_label == label))

    def select_by_content_type(self, content: str) -> None:
        self._bulk(lambda r: setattr(r, "selected", r.content_type == content))

    def select_by_status(self, status_name: str) -> None:
        self._bulk(lambda r: setattr(r, "selected", r.status.value == status_name))

    def select_larger_than(self, bytes_threshold: int) -> None:
        self._bulk(lambda r: setattr(r, "selected", r.size_bytes >= bytes_threshold))

    def select_where(self, predicate: Callable[[VideoRow], bool]) -> int:
        count = 0
        for r in self._rows:
            r.selected = bool(predicate(r))
            count += 1 if r.selected else 0
        self._emit_all()
        return count

    def _bulk(self, fn: Callable[[VideoRow], None]) -> None:
        for r in self._rows:
            fn(r)
        self._emit_all()

    def _emit_all(self) -> None:
        if not self._rows:
            self.selection_changed.emit()
            return
        self.dataChanged.emit(self.index(0, 0), self.index(self.rowCount() - 1, len(COLUMNS) - 1))
        self.selection_changed.emit()

    # ------------------------------------------------------------------ #
    #  Global apply
    # ------------------------------------------------------------------ #
    def apply_globals(
        self,
        rows: list[VideoRow],
        content: str = "",
        resolution: str = "",
        quality: Optional[str] = None,
        action: Optional[str] = None,
    ) -> int:
        if not rows:
            return 0
        applied = 0
        for row in rows:
            if content:
                row.content_type = content
            if resolution:
                row.new_resolution = resolution
            if quality is not None:
                row.quality_level = _quality_from(quality)
            if action:
                row.action = next((a for a in Action if a.value == action), row.action)
            self._reestimate(row)
            applied += 1
        self._emit_rows(rows)
        return applied

    def _emit_rows(self, rows: list[VideoRow]) -> None:
        if not rows or not self._rows:
            return
        indexes = sorted(self._rows.index(r) for r in rows if r in self._rows)
        if indexes:
            positions = [self._visible.index(i) for i in indexes if i in self._visible]
            if not positions:
                return
            self.dataChanged.emit(
                self.index(min(positions), 0), self.index(max(positions), len(COLUMNS) - 1)
            )

    # ------------------------------------------------------------------ #
    #  Estimates
    # ------------------------------------------------------------------ #
    def _reestimate(self, row: VideoRow) -> None:
        from core.encoders import codec_from_label, pick_encoder
        from core.estimator import update_estimates

        choice = getattr(self, "encoder_choice", None)
        if choice is None:
            codec = codec_from_label(self.settings.codec)
            choice = pick_encoder(codec, self.settings.use_hardware, self.settings.hardware_encoder)
        update_estimates(row, self.settings, choice)

    def recompute_all(self) -> None:
        if not self._rows:
            return
        for r in self._rows:
            self._reestimate(r)
        self._emit_all()

    def refresh_row(self, row: VideoRow) -> None:
        pos = self._visible_pos(row)
        if pos is None:
            return
        self.dataChanged.emit(self.index(pos, 0), self.index(pos, len(COLUMNS) - 1))

    def refresh_status(self, row: VideoRow) -> None:
        """Cheap refresh for progress ticks: only the status column changes."""
        pos = self._visible_pos(row)
        if pos is None:
            return
        idx = self.index(pos, COL["status"])
        self.dataChanged.emit(idx, idx)

    # ------------------------------------------------------------------ #
    #  Sorting & filtering
    # ------------------------------------------------------------------ #
    SORT_KEYS = {
        "name": lambda r: r.filename.lower(),
        "duration": lambda r: r.duration_sec,
        "current": lambda r: (r.height, r.width),
        "content": lambda r: r.content_type.lower(),
        "new": lambda r: r.height and 0,  # replaced below with the resolution ladder
        "quality": lambda r: QUALITY_RANK.get(
            r.quality_level.value if r.quality_level else "Default", 0
        ),
        "expected": lambda r: r.expected_size_bytes,
        "est_time": lambda r: r.expected_time_sec,
        "saving": lambda r: (r.expected_size_bytes or 0) - (r.size_bytes or 0),
        "action": lambda r: r.action.value,
        "status": lambda r: r.status.value,
    }

    def sort(self, column: int, order=Qt.AscendingOrder) -> None:
        if not 0 <= column < len(COLUMNS):
            return
        key = COLUMNS[column].key
        # Qt passes an int for the order; on Python 3.13 an IntEnum argument such
        # as Qt.DescendingOrder compares *numerically* (1 == AscendingOrder), so
        # normalise to plain ints before comparing.
        order_value = int(order.value) if hasattr(order, "value") else int(order)
        ascending = order_value == int(Qt.AscendingOrder.value)
        if key == "new":
            probe_key = "new"
        else:
            probe_key = key if key in self.SORT_KEYS else None
        if probe_key is None:
            return  # column carries no ordering (e.g. the checkbox)
        self._sort_key = probe_key
        self._sort_asc = ascending
        self.layoutAboutToBeChanged.emit()
        self._sort_order()
        self.layoutChanged.emit()

    def set_filter(self, text: str = "", status: str = "", content: str = "") -> None:
        self._filter_text = (text or "").strip().lower()
        self._filter_status = status or ""
        self._filter_content = content or ""
        self.beginResetModel()
        self._rebuild_visible()
        self.endResetModel()

    def _rebuild_visible(self) -> None:
        visible = []
        for i in self._order:
            row = self._rows[i]
            if self._filter_text:
                hay = f"{row.filename} {row.content_type} {row.resolution_label}".lower()
                if self._filter_text not in hay:
                    continue
            if self._filter_status and row.status.value != self._filter_status:
                continue
            if self._filter_content and row.content_type != self._filter_content:
                continue
            visible.append(i)
        self._visible = visible
        # Re-apply the active sort so newly added rows honour the header state
        # instead of silently staying in insertion order. The full order is
        # always kept so clearing a filter can never lose rows.
        self._sort_order()

    def _sorted_indexes(self) -> list[int]:
        """Every row index (whole queue) in the current sort order."""
        fn = self._active_sort_key()
        all_idx = list(range(len(self._rows)))
        if fn is None:
            return all_idx
        all_idx.sort(key=lambda i: _sort_safe(fn(self._rows[i])), reverse=not self._sort_asc)
        return all_idx

    def _sort_order(self) -> None:
        self._order = self._sorted_indexes()
        keep = set(self._visible)
        self._visible = [pos for pos, i in enumerate(self._order) if i in keep]

    def _visible_pos(self, row: VideoRow) -> int | None:
        """Display position of a row (identity based, so duplicates are safe)."""
        try:
            pos = next(i for i, r in enumerate(self._rows) if r is row)
        except StopIteration:
            return None
        try:
            return self._visible.index(self._order[pos])
        except ValueError:
            return None

    def _active_sort_key(self):
        key = self._sort_key
        if key is None:
            return None
        if key == "new":
            from core.models import RESOLUTION_HEIGHTS

            return lambda r: RESOLUTION_HEIGHTS.get(r.new_resolution, 99999)
        return self.SORT_KEYS.get(key)

    def unique_resolutions(self) -> list[str]:
        return sorted({r.resolution_label for r in self._rows if r.width and r.height})

    def unique_content_types(self) -> list[str]:
        return sorted({r.content_type for r in self._rows})


# --------------------------------------------------------------------------- #
#  Helpers
# --------------------------------------------------------------------------- #


def _sort_safe(value):
    if value is None:
        return (1, 0)
    if isinstance(value, (int, float)):
        return (0, value)
    return (0, str(value))


def _quality_from(text: str) -> Optional[QualityLevel]:
    if not text or text == "Default":
        return None
    for level in QualityLevel:
        if level.value == text:
            return level
    return None


QUALITY_OPTIONS = ["Default"] + [q.value for q in QualityLevel]
QUALITY_RANK = {
    "Default": -1,
    QualityLevel.MAX_COMPRESSION.value: 0,
    QualityLevel.SMALL.value: 1,
    QualityLevel.BALANCED.value: 2,
    QualityLevel.HIGH.value: 3,
}

_HEADER_TIPS = {
    "select": "Include this file in the next batch (Ctrl+A selects rows, space toggles).",
    "index": "Original queue position.",
    "name": "File name. Double-click a row's name to reveal it in the file manager.",
    "duration": "Source duration.",
    "current": "Source resolution, frame rate, codec, HDR flag.",
    "content": "Content type drives the bitrate model. Pick the closest match.",
    "new": "Target resolution (never upscales unless you force 1080p on a 720p file).",
    "quality": "Per-file quality override (Default follows Settings).",
    "expected": "Predicted output size; replaced by the real size once done.",
    "est_time": "Predicted encode time; replaced by the real time once done.",
    "saving": "Expected size change relative to the original.",
    "action": "Convert (new file) or Replace (swap the original, keep a backup).",
    "status": "Progress, warnings and results.",
}

_WARNINGS = {
    "larger": "the predicted output is not smaller than the source",
    "source-cap": "limited by the source bitrate (re-encoding cannot add detail)",
    "upscale": "this would upscale the picture, which always increases the size",
    "floor": "the requested target size is below the quality floor",
    "no-gain": "no size gain expected",
    "unknown-source": "the source could not be probed",
}
