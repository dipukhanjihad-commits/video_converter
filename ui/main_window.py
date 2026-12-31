"""Main window.

Design rules:
* every visible control performs an action (no decorative buttons),
* long operations run in :mod:`ui.workers` and never block the GUI thread,
* state that matters (settings, window geometry, last folder, column sizes) is
  persisted between runs,
* closing during a batch asks first and always leaves a clean state (no orphaned
  ffmpeg processes, no leftover partial files).
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSplitter,
    QStatusBar,
    QTableView,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.applog import add_listener, get_logger, log_file_path, remove_listener
from core.calibration import get_calibration
from core.encoders import codec_from_label, hardware_summary, pick_encoder
from core.estimator import update_estimates
from core.ffmpeg_utils import capabilities, find_ffmpeg, find_ffprobe, reset_encoder_failures
from core.models import (
    CONTENT_TYPES,
    RESOLUTIONS,
    Action,
    AppSettings,
    Status,
    VideoRow,
    human_size,
    human_time,
)
from core.paths import (
    default_backup_dir,
    list_video_files,
    open_in_file_manager,
    settings_path,
)
from core.planner import describe_stats, plan_batch, summarize
from core.probe import probe_or_error
from core.settings_store import SettingsStore
from ui.delegates import ComboDelegate, ProgressDelegate
from ui.settings_dialog import SettingsDialog
from ui.table_model import (
    COL,
    COLUMNS,
    QUALITY_OPTIONS,
    VideoTableModel,
)
from ui.workers import EncodeThread, ScanThread, cleanup_stale_temp_files, reset_cancelled_rows

log = get_logger(__name__)

MAX_LOG_LINES = 4000


class MainWindow(QMainWindow):
    log_signal = Signal(str, str)

    def __init__(self, store: SettingsStore | None = None, parent=None):
        super().__init__(parent)
        self.store = store or SettingsStore()
        self.settings: AppSettings = self.store.load()
        self.qsettings = QSettings("VideoCompressor", "VideoCompressor")
        self._choice = None

        self.setWindowTitle("Video Compressor")
        self.setAcceptDrops(True)
        self.resize(1480, 900)

        self.model = VideoTableModel(self.settings, self)
        self.current_folder: str = ""
        self.scan_thread: ScanThread | None = None
        self.encode_thread: EncodeThread | None = None
        self._closing = False
        self._scan_pending_paths: list[str] = []
        self._sort_column: int | None = None
        self._sort_ascending: bool = True

        self._build_ui()
        self._build_menu()
        self._restore_state()
        self._connect()
        # Start with a predictable order (by file name) unless the user has
        # already chosen one in a previous session.
        self.table.horizontalHeader().setSortIndicator(COL["name"], Qt.AscendingOrder)
        self.model.sort(COL["name"], Qt.AscendingOrder)
        self._sort_column = COL["name"]
        self._sort_ascending = True
        self._refresh_encoder_badge()
        self._update_summary()
        add_listener(self._on_log_record)
        self.log_signal.connect(self._append_log_ui)

        self._eta_timer = QTimer(self)
        self._eta_timer.setInterval(1000)
        self._eta_timer.timeout.connect(self._tick_eta)

        QTimer.singleShot(50, self._startup_checks)

    # ------------------------------------------------------------------ #
    #  Encoder choice
    # ------------------------------------------------------------------ #
    def _encoder_choice(self):
        codec = codec_from_label(self.settings.codec)
        return pick_encoder(codec, self.settings.use_hardware, self.settings.hardware_encoder)

    def _refresh_encoder_badge(self) -> None:
        choice = self._encoder_choice()
        self.model.encoder_choice = choice
        hw = " · hardware" if choice.hardware else ""
        self.lbl_encoder.setText(f"Encoder: {choice.encoder}{hw}")

    # ------------------------------------------------------------------ #
    #  UI construction
    # ------------------------------------------------------------------ #
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        root.addWidget(self._build_source_row())
        root.addWidget(self._build_apply_row())
        root.addWidget(self._build_select_row())
        root.addWidget(self._build_filter_row())

        self.lbl_summary = QLabel("Drop videos or a folder here, or click Browse.")
        self.lbl_summary.setStyleSheet("font-weight: 600; font-size: 13px;")
        self.lbl_summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        root.addWidget(self.lbl_summary)

        splitter = QSplitter(Qt.Vertical)
        splitter.addWidget(self._build_table())
        splitter.addWidget(self._build_log_pane())
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([600, 170])
        self.splitter = splitter
        root.addWidget(splitter, 1)

        root.addWidget(self._build_run_row())

        bar = QStatusBar()
        self.setStatusBar(bar)
        self.progress_total = QProgressBar()
        self.progress_total.setRange(0, 100)
        self.progress_total.setFixedWidth(220)
        self.progress_total.setFormat("%p%  batch")
        self.progress_total.setVisible(False)
        bar.addPermanentWidget(self.progress_total)
        self.lbl_encoder = QLabel("")
        bar.addPermanentWidget(self.lbl_encoder)
        bar.showMessage("Ready.")

        self._update_action_states()

    # ------------------------------------------------ rows ------------ #
    def _build_source_row(self) -> QWidget:
        box = QFrame()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)

        lay.addWidget(QLabel("Folder:"))
        self.edit_folder = QLineEdit()
        self.edit_folder.setReadOnly(True)
        self.edit_folder.setPlaceholderText("(no folder selected)")
        lay.addWidget(self.edit_folder, 1)

        self.btn_browse = QPushButton("Browse…")
        self.btn_browse.setToolTip("Choose a folder to scan (Ctrl+O)")
        lay.addWidget(self.btn_browse)

        self.btn_scan = QPushButton("Scan")
        self.btn_scan.setToolTip("Re-scan the current folder (F5)")
        lay.addWidget(self.btn_scan)

        self.btn_add_files = QPushButton("Add files…")
        self.btn_add_files.setToolTip("Add individual video files from anywhere (Ctrl+Shift+O)")
        lay.addWidget(self.btn_add_files)

        self.chk_recursive = QCheckBox("Include subfolders")
        self.chk_recursive.setChecked(self.settings.recursive)
        lay.addWidget(self.chk_recursive)

        self.btn_settings = QPushButton("Settings…")
        self.btn_settings.setToolTip("Encoding, audio, output and safety options")
        lay.addWidget(self.btn_settings)
        return box

    def _build_apply_row(self) -> QWidget:
        box = QFrame()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        lay.addWidget(QLabel("Apply to checked rows:"))
        self.combo_content = QComboBox()
        self.combo_content.addItems(["", *CONTENT_TYPES])
        self.combo_content.setItemText(0, "Content (unchanged)")
        self.combo_content.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.combo_content.setMaximumWidth(190)
        lay.addWidget(self.combo_content)

        self.combo_res = QComboBox()
        self.combo_res.addItems(["", *RESOLUTIONS])
        self.combo_res.setItemText(0, "Target (unchanged)")
        self.combo_res.setMaximumWidth(170)
        lay.addWidget(self.combo_res)

        self.combo_quality = QComboBox()
        self.combo_quality.addItems(["", *QUALITY_OPTIONS])
        self.combo_quality.setItemText(0, "Quality (unchanged)")
        self.combo_quality.setMaximumWidth(160)
        lay.addWidget(self.combo_quality)

        self.combo_action = QComboBox()
        self.combo_action.addItems(["", *[a.value for a in Action]])
        self.combo_action.setItemText(0, "Action (unchanged)")
        self.combo_action.setMaximumWidth(150)
        lay.addWidget(self.combo_action)

        self.btn_apply = QPushButton("Apply")
        self.btn_apply.setToolTip("Apply the chosen values to every checked row")
        lay.addWidget(self.btn_apply)

        lay.addStretch(1)
        return box

    def _build_select_row(self) -> QWidget:
        box = QFrame()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)

        for text, slot, tip in (
            ("Check all", lambda: self.model.set_all_selected(True), "Check every row"),
            ("Uncheck all", lambda: self.model.set_all_selected(False), "Uncheck every row"),
            ("Invert", self.model.invert_selection, "Toggle every checkbox"),
        ):
            btn = QPushButton(text)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            lay.addWidget(btn)

        lay.addSpacing(10)
        lay.addWidget(QLabel("Source res:"))
        self.combo_sel_res = QComboBox()
        self.combo_sel_res.setMinimumWidth(100)
        lay.addWidget(self.combo_sel_res)
        btn1 = QPushButton("Check")
        btn1.setToolTip("Check every row with this source resolution")
        btn1.clicked.connect(self._select_by_resolution)
        lay.addWidget(btn1)

        lay.addSpacing(10)
        lay.addWidget(QLabel("Content:"))
        self.combo_sel_content = QComboBox()
        self.combo_sel_content.addItems(CONTENT_TYPES)
        self.combo_sel_content.setMaximumWidth(170)
        lay.addWidget(self.combo_sel_content)
        btn2 = QPushButton("Check")
        btn2.setToolTip("Check every row with this content type")
        btn2.clicked.connect(self._select_by_content)
        lay.addWidget(btn2)

        lay.addSpacing(10)
        self.combo_sel_status = QComboBox()
        self.combo_sel_status.addItems([s.value for s in Status])
        self.combo_sel_status.setMaximumWidth(110)
        lay.addWidget(self.combo_sel_status)
        btn3 = QPushButton("Check")
        btn3.setToolTip("Check every row with this status")
        btn3.clicked.connect(self._select_by_status)
        lay.addWidget(btn3)

        lay.addStretch(1)

        self.btn_check_shrink = QPushButton("Check shrinkable only")
        self.btn_check_shrink.setToolTip(
            "Check rows whose predicted output is smaller than the source (the safest batch)"
        )
        lay.addWidget(self.btn_check_shrink)
        return box

    def _build_filter_row(self) -> QWidget:
        box = QFrame()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel("Filter:"))
        self.edit_filter = QLineEdit()
        self.edit_filter.setPlaceholderText("file name, resolution or content type…")
        self.edit_filter.setClearButtonEnabled(True)
        lay.addWidget(self.edit_filter, 1)
        self.combo_filter_status = QComboBox()
        self.combo_filter_status.addItems(["", *[s.value for s in Status]])
        self.combo_filter_status.setItemText(0, "any status")
        lay.addWidget(self.combo_filter_status)
        lay.addStretch(1)
        return box

    def _build_table(self) -> QWidget:
        self.table = QTableView()
        self.table.setModel(self.model)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        # The model owns sorting (it must survive filters and new rows). The view
        # only shows the indicator and forwards clicks; with setSortingEnabled(True)
        # QTableView re-applies its own stale order after every model sort.
        self.table.setSortingEnabled(False)
        self.table.horizontalHeader().setSortIndicatorShown(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(32)
        self.table.setWordWrap(False)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.setEditTriggers(
            QAbstractItemView.DoubleClicked
            | QAbstractItemView.EditKeyPressed
            | QAbstractItemView.SelectedClicked
        )

        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setStretchLastSection(True)
        header.setSectionsClickable(True)
        header.sectionClicked.connect(self._on_header_clicked)
        for col in COLUMNS:
            idx = COL[col.key]
            header.resizeSection(idx, col.width)

        d_content = ComboDelegate(CONTENT_TYPES, self.table)
        d_res = ComboDelegate(RESOLUTIONS, self.table)
        d_quality = ComboDelegate(QUALITY_OPTIONS, self.table)
        d_action = ComboDelegate([a.value for a in Action], self.table)
        self.table.setItemDelegateForColumn(COL["content"], d_content)
        self.table.setItemDelegateForColumn(COL["new"], d_res)
        self.table.setItemDelegateForColumn(COL["quality"], d_quality)
        self.table.setItemDelegateForColumn(COL["action"], d_action)
        self.table.setItemDelegateForColumn(
            COL["status"], ProgressDelegate(COL["status"], self.table)
        )
        return self.table

    def _build_log_pane(self) -> QWidget:
        box = QFrame()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        head = QHBoxLayout()
        head.addWidget(QLabel("Log"))
        self.combo_log_level = QComboBox()
        self.combo_log_level.addItems(["Warning only", "Info", "Debug (ffmpeg output)"])
        self.combo_log_level.setCurrentIndex(1)
        head.addWidget(self.combo_log_level)
        head.addStretch(1)
        self.btn_copy_log = QPushButton("Copy")
        self.btn_copy_log.setToolTip("Copy the visible log to the clipboard")
        head.addWidget(self.btn_copy_log)
        self.btn_save_log = QPushButton("Save…")
        self.btn_save_log.setToolTip("Save the log to a text file")
        head.addWidget(self.btn_save_log)
        self.btn_open_log_file = QPushButton("Log file")
        self.btn_open_log_file.setToolTip(str(log_file_path()))
        head.addWidget(self.btn_open_log_file)
        self.btn_clear_log = QPushButton("Clear")
        head.addWidget(self.btn_clear_log)
        lay.addLayout(head)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        self.log.setLineWrapMode(QTextEdit.NoWrap)
        self.log.setPlaceholderText("Encoding commands and results will appear here.")
        self.log.setStyleSheet(
            "font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11px;"
        )
        lay.addWidget(self.log, 1)
        return box

    def _build_run_row(self) -> QWidget:
        box = QFrame()
        lay = QHBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)

        self.btn_start = QPushButton("▶  Start")
        self.btn_start.setDefault(True)
        self.btn_start.setMinimumWidth(110)
        self.btn_start.setToolTip("Encode every checked row (Ctrl+Enter)")
        lay.addWidget(self.btn_start)

        self.btn_pause = QPushButton("Pause")
        self.btn_pause.setCheckable(True)
        self.btn_pause.setToolTip("Let running jobs finish, then hold the queue")
        lay.addWidget(self.btn_pause)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setToolTip("Stop immediately (terminates ffmpeg)")
        lay.addWidget(self.btn_cancel)

        lay.addSpacing(12)
        self.btn_output_folder = QPushButton("Output folder")
        self.btn_output_folder.setToolTip("Open the folder where results are written")
        lay.addWidget(self.btn_output_folder)
        self.btn_backup_folder = QPushButton("Backups")
        self.btn_backup_folder.setToolTip("Open the folder holding replaced originals")
        lay.addWidget(self.btn_backup_folder)

        lay.addSpacing(12)
        self.btn_retry_failed = QPushButton("Retry failed")
        self.btn_retry_failed.setToolTip("Reset failed rows back to Pending and check them")
        lay.addWidget(self.btn_retry_failed)
        self.btn_remove_done = QPushButton("Remove finished")
        self.btn_remove_done.setToolTip("Take completed, skipped and cancelled rows off the list")
        lay.addWidget(self.btn_remove_done)
        self.btn_clear_all = QPushButton("Clear all")
        self.btn_clear_all.setToolTip("Empty the queue (nothing on disk is touched)")
        lay.addWidget(self.btn_clear_all)

        lay.addStretch(1)
        self.lbl_eta = QLabel("")
        self.lbl_eta.setStyleSheet("font-weight: 600;")
        lay.addWidget(self.lbl_eta)
        return box

    def _on_header_clicked(self, column: int) -> None:
        """Toggle sort order for the clicked column (model-owned sorting).

        Qt derives the order from the indicator, which is only correct if the
        indicator already matches what the model is showing -- keep a private
        "clicked" state instead so the first click is always deterministic.
        """
        header = self.table.horizontalHeader()
        if getattr(self, "_sort_column", None) == column:
            self._sort_ascending = not getattr(self, "_sort_ascending", True)
        else:
            self._sort_column = column
            self._sort_ascending = True
        order = Qt.AscendingOrder if self._sort_ascending else Qt.DescendingOrder
        header.setSortIndicator(column, order)
        self.model.sort(column, order)

    # ------------------------------------------------------------------ #
    #  Menu / shortcuts
    # ------------------------------------------------------------------ #
    def _build_menu(self) -> None:
        menu = self.menuBar()
        file_menu = menu.addMenu("&File")
        self._act(file_menu, "Open folder…", QKeySequence.Open, self._browse_folder)
        self._act(file_menu, "Add files…", "Ctrl+Shift+O", self._add_files)
        self._act(file_menu, "Re-scan", QKeySequence.Refresh, self._scan_folder)
        file_menu.addSeparator()
        self._act(file_menu, "Settings…", "Ctrl+,", self._open_settings)
        file_menu.addSeparator()
        self._act(file_menu, "Quit", QKeySequence.Quit, self.close)

        run_menu = menu.addMenu("&Run")
        self._act(run_menu, "Start", "Ctrl+Return", self._start_encoding)
        self._act(run_menu, "Pause / Resume", "Ctrl+P", self._toggle_pause)
        self._act(run_menu, "Cancel", "Esc", self._cancel_encoding)

        help_menu = menu.addMenu("&Help")
        self._act(help_menu, "Open log file", None, lambda: open_in_file_manager(log_file_path()))
        self._act(
            help_menu, "Data folder", None, lambda: open_in_file_manager(settings_path().parent)
        )
        self._act(help_menu, "About", None, self._about)

    def _act(self, menu: QMenu, text: str, shortcut, slot) -> QAction:
        action = QAction(text, self)
        if shortcut:
            action.setShortcut(shortcut)
        action.triggered.connect(slot)
        menu.addAction(action)
        return action

    # ------------------------------------------------------------------ #
    #  Signals
    # ------------------------------------------------------------------ #
    def _connect(self) -> None:
        self.btn_browse.clicked.connect(self._browse_folder)
        self.btn_scan.clicked.connect(self._scan_folder)
        self.btn_add_files.clicked.connect(self._add_files)
        self.btn_settings.clicked.connect(self._open_settings)
        self.chk_recursive.toggled.connect(self._on_recursive_toggled)
        self.btn_apply.clicked.connect(self._apply_globals)
        self.btn_check_shrink.clicked.connect(self._check_shrinkable)
        self.btn_start.clicked.connect(self._start_encoding)
        self.btn_pause.clicked.connect(self._toggle_pause)
        self.btn_cancel.clicked.connect(self._cancel_encoding)
        self.btn_output_folder.clicked.connect(self._open_output_folder)
        self.btn_backup_folder.clicked.connect(self._open_backup_folder)
        self.btn_retry_failed.clicked.connect(self._retry_failed)
        self.btn_remove_done.clicked.connect(self._remove_finished)
        self.btn_clear_all.clicked.connect(self._clear_all)
        self.btn_copy_log.clicked.connect(self._copy_log)
        self.btn_save_log.clicked.connect(self._save_log)
        self.btn_open_log_file.clicked.connect(lambda: open_in_file_manager(log_file_path()))
        self.btn_clear_log.clicked.connect(self.log.clear)
        self.combo_log_level.currentIndexChanged.connect(self._reload_log)
        self.edit_filter.textChanged.connect(self._apply_filter)
        self.combo_filter_status.currentIndexChanged.connect(self._apply_filter)

        self.model.dataChanged.connect(lambda *_: self._update_summary())
        self.model.selection_changed.connect(self._update_summary)
        self.model.modelReset.connect(self._update_summary)

        self.table.customContextMenuRequested.connect(self._show_context_menu)
        self.table.doubleClicked.connect(self._on_double_click)

    # ------------------------------------------------------------------ #
    #  Startup / shutdown
    # ------------------------------------------------------------------ #
    def _startup_checks(self) -> None:
        try:
            find_ffmpeg()
            find_ffprobe()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "FFmpeg not found", str(exc))
            self.statusBar().showMessage("FFmpeg missing — encoding is unavailable.")
            self.btn_start.setEnabled(False)
            return
        caps = capabilities()
        log.info("ffmpeg: %s", find_ffmpeg())
        log.info("encoders available: %d", len(caps.get("encoders", {})))
        log.info(hardware_summary())
        self._append_log_ui("INFO", f"Encoder: {self._encoder_choice().label}")
        self._append_log_ui("INFO", hardware_summary())

        folders = [self.current_folder] if self.current_folder else []
        removed = cleanup_stale_temp_files(folders)
        if removed:
            log.info("removed %d leftover partial file(s)", removed)

        # Verify hardware encoders once, in the background, so the first batch
        # does not waste time failing over.
        if self.settings.use_hardware:
            self._probe_hardware()

        last = self.store.state.get("last_folder", "")
        if (
            self.settings.remember_last_folder
            and last
            and Path(last).is_dir()
            and not self.current_folder
        ):
            self.current_folder = last
            self.edit_folder.setText(last)
            self.statusBar().showMessage(f"Ready — last folder: {last}")

    def _probe_hardware(self) -> None:
        import threading

        from core.ffmpeg_utils import probe_hw_encoders

        def work():
            try:
                results = probe_hw_encoders()
            except Exception as exc:  # noqa: BLE001
                log.debug("hardware probe failed: %s", exc)
                return
            failing = [n for n, (ok, _reason) in results.items() if not ok]
            if failing:
                self.log_signal.emit(
                    "WARNING",
                    "Hardware encoders unusable here: "
                    + ", ".join(failing)
                    + " — falling back to software",
                )
            self._refresh_encoder_badge()

        threading.Thread(target=work, name="hw-probe", daemon=True).start()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        if self._closing:
            event.accept()
            return
        if self.encode_thread and self.encode_thread.isRunning():
            resp = QMessageBox.question(
                self,
                "Encoding in progress",
                "A batch is still running. Stop it and quit?\n\n"
                "Partial files are removed; originals are not touched.",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if resp != QMessageBox.Yes:
                event.ignore()
                return
            self.encode_thread.cancel()
            if not self.encode_thread.wait(15000):
                log.warning("encode thread did not stop in time")
        if self.scan_thread and self.scan_thread.isRunning():
            self.scan_thread.cancel()
            self.scan_thread.wait(5000)

        self._closing = True
        self._save_state()
        remove_listener(self._on_log_record)
        super().closeEvent(event)

    # ------------------------------------------------------------------ #
    #  State persistence
    # ------------------------------------------------------------------ #
    def _restore_state(self) -> None:
        geo = self.qsettings.value("window/geometry")
        if geo:
            self.restoreGeometry(geo)
        split = self.qsettings.value("window/splitter")
        if split:
            self.splitter.restoreState(split)
        header = self.table.horizontalHeader()
        sizes = self.qsettings.value("window/columns")
        if isinstance(sizes, str) and sizes:
            for i, part in enumerate(sizes.split(",")):
                try:
                    header.resizeSection(i, int(part))
                except ValueError:
                    continue
        self.chk_recursive.setChecked(self.settings.recursive)

    def _save_state(self) -> None:
        self.qsettings.setValue("window/geometry", self.saveGeometry())
        self.qsettings.setValue("window/splitter", self.splitter.saveState())
        header = self.table.horizontalHeader()
        sizes = ",".join(str(header.sectionSize(i)) for i in range(self.model.columnCount()))
        self.qsettings.setValue("window/columns", sizes)
        self.settings.recursive = self.chk_recursive.isChecked()
        state = self.store.state
        if self.settings.remember_last_folder and self.current_folder:
            state["last_folder"] = self.current_folder
        self.store.save(self.settings, state)

    # ------------------------------------------------------------------ #
    #  Folder / file input
    # ------------------------------------------------------------------ #
    def _browse_folder(self) -> None:
        start = self.current_folder or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Choose folder with videos", start)
        if not folder:
            return
        self.current_folder = folder
        self.edit_folder.setText(folder)
        self.settings.recursive = self.chk_recursive.isChecked()
        self._scan_folder()

    def _scan_folder(self) -> None:
        if not self.current_folder:
            QMessageBox.information(self, "No folder", "Choose a folder first.")
            return
        if self.encode_thread and self.encode_thread.isRunning():
            QMessageBox.information(self, "Busy", "Wait for the current batch to finish.")
            return
        if self.scan_thread and self.scan_thread.isRunning():
            self.scan_thread.cancel()
            self.scan_thread.wait(3000)

        existing = {r.path for r in self.model.all_rows()}
        thread = ScanThread(
            self.current_folder, self.settings, self.chk_recursive.isChecked(), existing, self
        )
        self.scan_thread = thread
        thread.progress.connect(self._on_scan_progress)
        thread.row_ready.connect(self._on_row_ready)
        thread.finished_ok.connect(self._on_scan_done)
        thread.failed.connect(self._on_scan_failed)
        thread.warning.connect(lambda msg: self._append_log_ui("WARNING", msg))
        thread.start()
        self.btn_scan.setEnabled(False)
        self.statusBar().showMessage("Scanning…")
        self._update_action_states()

    def _add_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add video files",
            self.current_folder or str(Path.home()),
            "Videos (*.mp4 *.mkv *.mov *.avi *.webm *.flv *.wmv *.m4v *.mpg *.mpeg "
            "*.ts *.mts *.m2ts *.3gp *.ogv *.vob);;All files (*)",
        )
        if files:
            self._add_paths(files)

    def _add_paths(self, paths: list[str]) -> None:
        from core.estimator import update_estimates
        from core.models import coerce_field_defaults, default_resolution_for

        rows = []
        choice = self._encoder_choice()
        for path in paths:
            row = probe_or_error(path)
            if not row.probe_error:
                row.new_resolution = default_resolution_for(row.height)
                update_estimates(row, self.settings, choice)
                coerce_field_defaults(row)
            rows.append(row)
        added = self.model.add_rows(rows)
        bad = sum(1 for r in rows if r.probe_error)
        msg = f"Added {added} file(s)."
        if bad:
            msg += f" {bad} could not be read."
        self.statusBar().showMessage(msg)
        self._append_log_ui("INFO", msg)
        self._refresh_selection_combos()

    def _on_row_ready(self, row: VideoRow) -> None:
        self.model.add_rows([row])

    def _on_scan_progress(self, done: int, total: int) -> None:
        self.statusBar().showMessage(f"Scanning {done}/{total}… {self.model.rowCount()} loaded")

    def _on_scan_done(self, rows: list[VideoRow]) -> None:
        self.btn_scan.setEnabled(True)
        added = self.model.add_rows(rows)
        self._refresh_selection_combos()
        self._update_summary()
        self._update_action_states()
        self.statusBar().showMessage(
            f"Scan finished — {added} new file(s), {self.model.rowCount()} in the list."
        )
        self._append_log_ui("INFO", f"Scan finished: {added} new file(s).")

    def _on_scan_failed(self, msg: str) -> None:
        self.btn_scan.setEnabled(True)
        self.statusBar().showMessage("Scan failed.")
        self._append_log_ui("ERROR", msg)
        QMessageBox.warning(self, "Scan failed", msg)
        self._update_action_states()

    def _on_recursive_toggled(self, checked: bool) -> None:
        self.settings.recursive = checked
        if self.current_folder:
            self._scan_folder()

    def _refresh_selection_combos(self) -> None:
        current = self.combo_sel_res.currentText()
        self.combo_sel_res.blockSignals(True)
        self.combo_sel_res.clear()
        self.combo_sel_res.addItems(self.model.unique_resolutions())
        pos = self.combo_sel_res.findText(current)
        if pos >= 0:
            self.combo_sel_res.setCurrentIndex(pos)
        self.combo_sel_res.blockSignals(False)

    # ------------------------------------------------------------------ #
    #  Selection / bulk edits
    # ------------------------------------------------------------------ #
    def _select_by_resolution(self) -> None:
        text = self.combo_sel_res.currentText()
        if not text:
            QMessageBox.information(self, "No resolutions", "Scan some videos first.")
            return
        self.model.select_by_resolution(text)
        self._after_bulk()

    def _select_by_content(self) -> None:
        self.model.select_by_content_type(self.combo_sel_content.currentText())
        self._after_bulk()

    def _select_by_status(self) -> None:
        self.model.select_by_status(self.combo_sel_status.currentText())
        self._after_bulk()

    def _check_shrinkable(self) -> None:
        count = self.model.select_where(
            lambda r: (
                not r.probe_error
                and r.expected_size_bytes > 0
                and r.expected_size_bytes < r.size_bytes * 0.97
            )
        )
        self._after_bulk()
        self.statusBar().showMessage(f"Checked {count} row(s) that should shrink.")

    def _after_bulk(self) -> None:
        self._update_summary()
        self._update_action_states()

    def _apply_globals(self) -> None:
        rows = self.model.selected_rows()
        if not rows:
            QMessageBox.information(
                self, "Nothing checked", "Check the rows you want to change first."
            )
            return
        content = self.combo_content.currentText() if self.combo_content.currentIndex() else ""
        res = self.combo_res.currentText() if self.combo_res.currentIndex() else ""
        quality = self.combo_quality.currentText() if self.combo_quality.currentIndex() else None
        action = self.combo_action.currentText() if self.combo_action.currentIndex() else None
        if not any((content, res, quality, action)):
            QMessageBox.information(
                self, "Nothing selected", "Choose at least one value on the left."
            )
            return
        applied = self.model.apply_globals(rows, content, res, quality, action)
        self._append_log_ui("INFO", f"Applied settings to {applied} row(s).")
        self._update_summary()

    def _apply_filter(self) -> None:
        status = (
            self.combo_filter_status.currentText()
            if self.combo_filter_status.currentIndex()
            else ""
        )
        self.model.set_filter(self.edit_filter.text(), status)
        shown = self.model.rowCount()
        total = len(self.model.all_rows())
        if shown != total:
            self.statusBar().showMessage(f"Filter: showing {shown} of {total} row(s).")

    def _update_summary(self) -> None:
        rows = self.model.all_rows()
        if not rows:
            self.lbl_summary.setText("Drop videos or a folder here, or click Browse.")
            return
        stats = summarize(rows, self.settings, self._encoder_choice())
        self.lbl_summary.setText(describe_stats(stats))

    def _update_action_states(self) -> None:
        running = bool(self.encode_thread and self.encode_thread.isRunning())
        scanning = bool(self.scan_thread and self.scan_thread.isRunning())
        has_rows = bool(self.model.all_rows())
        self.btn_start.setEnabled(not running and not scanning and has_rows)
        self.btn_cancel.setEnabled(running)
        self.btn_pause.setEnabled(running)
        self.btn_scan.setEnabled(not scanning)
        self.btn_remove_done.setEnabled(not running and has_rows)
        self.btn_clear_all.setEnabled(not running and has_rows)
        self.btn_retry_failed.setEnabled(not running and has_rows)
        self.progress_total.setVisible(running)
        if not running:
            self.lbl_eta.setText("")

    # ------------------------------------------------------------------ #
    #  Encoding
    # ------------------------------------------------------------------ #
    def _start_encoding(self) -> None:
        if self.encode_thread and self.encode_thread.isRunning():
            return
        rows = self.model.selected_rows()
        if not rows:
            QMessageBox.information(
                self, "Nothing to do", "Check at least one row before starting."
            )
            return
        reset_cancelled_rows(rows)
        plan = plan_batch(rows, self.settings, self._encoder_choice())
        if not plan.runnable:
            reasons = plan.skipped + plan.failed
            detail = "\n".join(f"• {r.filename}: {why}" for r, why in reasons[:12])
            QMessageBox.information(
                self,
                "Nothing to encode",
                "No checked row can be encoded.\n\n" + (detail or "Check some rows first."),
            )
            self.model.recompute_all()
            return

        if self.settings.confirm_replace:
            replace_count = sum(1 for p in plan.runnable if p.row.action == Action.REPLACE)
            if replace_count:
                backup = (
                    "verified backups will be kept"
                    if self.settings.backup_enabled
                    else "NO backup will be kept"
                )
                resp = QMessageBox.question(
                    self,
                    "Confirm replace",
                    f"{replace_count} original file(s) will be REPLACED ({backup}).\n"
                    f"Continue with {len(plan.runnable)} job(s)?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.No,
                )
                if resp != QMessageBox.Yes:
                    return

        for row, why in plan.skipped:
            self._append_log_ui("INFO", f"skip {row.filename}: {why}")
        self.model.recompute_all()
        self._append_log_ui(
            "INFO",
            f"Starting {len(plan.runnable)} job(s) with "
            f"{min(self.settings.clamped_parallel_jobs(), len(plan.runnable))} worker(s).",
        )

        thread = EncodeThread(plan.runnable, self.settings, get_calibration(), self)
        self.encode_thread = thread
        thread.job_started.connect(self._on_job_started)
        thread.job_progress.connect(self._on_job_progress)
        thread.job_state.connect(self.model.refresh_row)
        thread.job_finished.connect(self._on_job_finished)
        thread.batch_done.connect(self._on_batch_done)
        thread.log_line.connect(self._on_engine_log)
        thread.start()

        self.progress_total.setValue(0)
        self.progress_total.setMaximum(len(plan.runnable))
        self._jobs_total = len(plan.runnable)
        self._jobs_done = 0
        self._eta_timer.start()
        self._update_action_states()

    def _toggle_pause(self) -> None:
        thread = self.encode_thread
        if not thread or not thread.isRunning():
            return
        if thread.paused:
            thread.resume()
            self.btn_pause.setChecked(False)
            self.btn_pause.setText("Pause")
            self._append_log_ui("INFO", "Resumed.")
            self.statusBar().showMessage("Resumed.")
        else:
            thread.pause()
            self.btn_pause.setChecked(True)
            self.btn_pause.setText("Resume")
            self.statusBar().showMessage("Pausing after the running job(s) finish…")

    def _cancel_encoding(self) -> None:
        thread = self.encode_thread
        if not thread or not thread.isRunning():
            return
        thread.cancel()
        self._append_log_ui("INFO", "Cancelling…")
        self.statusBar().showMessage("Cancelling…")

    def _on_job_started(self, row: VideoRow) -> None:
        self.statusBar().showMessage(f"Encoding {row.filename}…")
        self._append_log_ui(
            "INFO",
            f"start {row.filename} "
            f"({row.resolution_label} → {row.new_resolution}, "
            f"{row.content_type})",
        )
        self.model.refresh_row(row)

    def _on_job_progress(self, row: VideoRow, pct: float, speed: str, eta: float) -> None:
        self.model.refresh_status(row)
        self.statusBar().showMessage(
            f"{row.filename}: {pct:.0f}%  {speed}" + (f"  ·  {human_time(eta)} left" if eta else "")
        )

    def _on_job_finished(self, row: VideoRow, ok: bool, msg: str) -> None:
        self._jobs_done = getattr(self, "_jobs_done", 0) + 1
        self.progress_total.setValue(self._jobs_done)
        self.model.refresh_row(row)
        self._append_log_ui(
            "INFO" if ok else "ERROR", f"{'done' if ok else 'FAILED'} {row.filename}: {msg}"
        )
        if self._jobs_done >= getattr(self, "_jobs_total", 1):
            self.progress_total.setFormat("%p%  batch")

    def _on_engine_log(self, level: str, message: str) -> None:
        self.log_signal.emit(level.upper(), message)

    def _on_batch_done(self) -> None:
        if self.encode_thread:
            self.encode_thread = None
        self._eta_timer.stop()
        self.model.recompute_all()
        self._update_summary()
        self._update_action_states()
        self.btn_pause.setChecked(False)
        self.btn_pause.setText("Pause")
        self.statusBar().showMessage("Batch finished.")
        self._append_log_ui("INFO", "Batch finished.")

        done = [r for r in self.model.all_rows() if r.status == Status.DONE]
        failed = [r for r in self.model.all_rows() if r.status == Status.FAILED]
        spent = sum(r.actual_size_bytes for r in done)
        src = sum(r.size_bytes for r in done if r.actual_size_bytes)
        summary = f"{len(done)} done ({human_size(spent)}"
        if src:
            summary += f", {100 * (1 - spent / src):.0f}% smaller"
        summary += f"), {len(failed)} failed."
        self._append_log_ui("INFO", summary)
        if self.settings.notify_on_done:
            self._notify("Batch finished", summary)

    def _tick_eta(self) -> None:
        thread = self.encode_thread
        if not thread or not thread.isRunning():
            return
        eta = thread.eta_seconds()
        self.lbl_eta.setText(f"≈ {human_time(eta)} remaining" if eta else "")

    @staticmethod
    def _notify(title: str, body: str) -> None:
        """Non-blocking completion notice (tray balloon, else a log entry)."""
        try:
            from PySide6.QtWidgets import QSystemTrayIcon

            if QSystemTrayIcon.isSystemTrayAvailable():
                _show_tray_notice(title, body)
                return
        except Exception:  # noqa: BLE001 - tray is optional
            pass
        log.info("%s: %s", title, body)

    # ------------------------------------------------------------------ #
    #  Row actions
    # ------------------------------------------------------------------ #
    def _selected_view_rows(self) -> list[VideoRow]:
        return (
            self.model.table_selected_rows(self.table.selectionModel().selectedIndexes())
            if self.table.selectionModel()
            else []
        )

    def _show_context_menu(self, pos) -> None:
        index = self.table.indexAt(pos)
        if not index.isValid():
            return
        row = self.model.row_at(index.row())
        checked = self._selected_view_rows() or [row]
        menu = QMenu(self)

        menu.addAction("Reveal in file manager", lambda: open_in_file_manager(row.path))
        if row.output_path and Path(row.output_path).exists():
            menu.addAction("Reveal output file", lambda: open_in_file_manager(row.output_path))
        if row.backup_path and Path(row.backup_path).exists():
            menu.addAction("Reveal backup", lambda: open_in_file_manager(row.backup_path))
        menu.addSeparator()

        act_check = menu.addAction("Check selected rows", lambda: self._set_checked(checked, True))
        act_uncheck = menu.addAction(
            "Uncheck selected rows", lambda: self._set_checked(checked, False)
        )
        _ = (act_check, act_uncheck)

        menu.addSeparator()
        menu.addAction(
            "Set target from source height (one step down)", lambda: self._auto_resolution(checked)
        )
        if any(r.status in (Status.FAILED, Status.CANCELLED) for r in checked):
            menu.addAction("Retry these rows", lambda: self._retry_rows(checked))
        menu.addAction("Re-analyse content type", lambda: self._reanalyse(checked))
        menu.addAction("Show the ffmpeg command", lambda: self._show_command(row))
        menu.addSeparator()
        menu.addAction("Move up", lambda: self._move_row(row, -1))
        menu.addAction("Move down", lambda: self._move_row(row, +1))
        menu.addSeparator()
        menu.addAction(
            f"Remove {len(checked)} row(s) from the list", lambda: self._remove_rows(checked)
        )
        menu.exec(self.table.viewport().mapToGlobal(pos))

    def _on_double_click(self, index) -> None:
        if not index.isValid():
            return
        key = COLUMNS[index.column()].key
        row = self.model.row_at(index.row())
        if key == "name":
            open_in_file_manager(row.path)
        elif key == "status" and row.status_message:
            QMessageBox.information(self, row.filename, row.status_message)

    def _set_checked(self, rows: list[VideoRow], value: bool) -> None:
        for row in rows:
            row.selected = value
        self.model._emit_all()

    def _auto_resolution(self, rows: list[VideoRow]) -> None:
        from core.models import default_resolution_for

        for row in rows:
            if not row.probe_error:
                row.new_resolution = (
                    default_resolution_for(row.height)
                    if row.new_resolution == "Keep original"
                    else "Keep original"
                )
                update_estimates(row, self.settings, self._encoder_choice())
        self.model.recompute_all()

    def _retry_rows(self, rows: list[VideoRow]) -> None:
        for row in rows:
            if row.status in (Status.FAILED, Status.CANCELLED):
                row.status = Status.PENDING
                row.status_message = ""
                row.selected = True
        self.model.recompute_all()

    def _reanalyse(self, rows: list[VideoRow]) -> None:
        from core.analysis import analyze

        self.statusBar().showMessage("Analysing…")
        for row in rows:
            if row.probe_error:
                continue
            try:
                content, _ = analyze(row.path, row, with_decode=True)
                row.content_type = content
            except Exception as exc:  # noqa: BLE001
                self._append_log_ui("WARNING", f"analysis failed for {row.filename}: {exc}")
        self.model.recompute_all()
        self.statusBar().showMessage("Analysis done.")

    def _show_command(self, row: VideoRow) -> None:
        from core.encoder import preview_command

        try:
            cmd = preview_command(row, self.settings)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "Cannot build command", str(exc))
            return
        QMessageBox.information(
            self,
            "ffmpeg command",
            "This is what will be run for this file:\n\n" + cmd,
        )

    def _move_row(self, row: VideoRow, delta: int) -> None:
        if self.model.move_row(row, delta):
            self._refresh_selection_combos()

    def _remove_rows(self, rows: list[VideoRow]) -> None:
        removed = self.model.remove_rows(rows)
        self._refresh_selection_combos()
        self.statusBar().showMessage(f"Removed {removed} row(s).")
        self._update_action_states()

    def _retry_failed(self) -> None:
        rows = [r for r in self.model.all_rows() if r.status in (Status.FAILED, Status.CANCELLED)]
        if not rows:
            self.statusBar().showMessage("No failed rows to retry.")
            return
        self._retry_rows(rows)
        self._update_summary()

    def _remove_finished(self) -> None:
        removed = self.model.clear_done()
        self._refresh_selection_combos()
        self.statusBar().showMessage(f"Removed {removed} finished row(s).")
        self._update_action_states()

    def _clear_all(self) -> None:
        if self.encode_thread and self.encode_thread.isRunning():
            return
        if (
            self.model.rowCount()
            and QMessageBox.question(
                self,
                "Clear list",
                "Remove every file from the list?\n(Nothing on disk is touched.)",
            )
            != QMessageBox.Yes
        ):
            return
        self.model.load_rows([])
        self.model.set_filter("", "")
        self.edit_filter.clear()
        self._update_action_states()

    # ------------------------------------------------------------------ #
    #  Folders
    # ------------------------------------------------------------------ #
    def _output_folder(self) -> Path:
        if self.settings.output_dir:
            return Path(self.settings.output_dir)
        rows = self.model.all_rows()
        if rows:
            return Path(rows[0].path).parent
        return Path(self.current_folder or Path.home())

    def _open_output_folder(self) -> None:
        folder = self._output_folder()
        if not open_in_file_manager(folder):
            self.statusBar().showMessage(f"Folder not found: {folder}")

    def _open_backup_folder(self) -> None:
        if self.settings.backup_dir:
            folder = Path(self.settings.backup_dir)
        else:
            folder = default_backup_dir(self._output_folder())
        if not open_in_file_manager(folder):
            QMessageBox.information(
                self, "No backups yet", f"No backup folder exists yet.\n\nExpected: {folder}"
            )

    # ------------------------------------------------------------------ #
    #  Settings
    # ------------------------------------------------------------------ #
    def _open_settings(self) -> None:
        dialog = SettingsDialog(self.settings, self)
        accepted = dialog.exec() == QDialog.Accepted
        if getattr(dialog, "_calibration_reset", False):
            self._append_log_ui("INFO", "Calibration reset.")
        if not accepted:
            return
        self.settings = dialog.result_settings
        self.store.save(self.settings, self.store.state)
        self.model.settings = self.settings
        reset_encoder_failures()
        self.chk_recursive.setChecked(self.settings.recursive)
        self._refresh_encoder_badge()
        self.model.recompute_all()
        self._update_summary()
        self._append_log_ui("INFO", "Settings saved.")
        self._append_log_ui("INFO", f"Encoder: {self._encoder_choice().label}")

    def _about(self) -> None:
        from core.ffmpeg_utils import ffmpeg_version

        QMessageBox.about(
            self,
            "About Video Compressor",
            "<h3>Video Compressor</h3>"
            "<p>Batch video compression with FFmpeg and a quality-first model.</p>"
            f"<p><b>FFmpeg:</b> {ffmpeg_version()}</p>"
            f"<p><b>Hardware:</b> {hardware_summary()}</p>"
            f"<p><b>Log file:</b><br>{log_file_path()}</p>",
        )

    # ------------------------------------------------------------------ #
    #  Logging
    # ------------------------------------------------------------------ #
    def _on_log_record(self, level: str, message: str) -> None:
        self.log_signal.emit(level, message)

    def _level_passes(self, level: str) -> bool:
        wanted = self.combo_log_level.currentIndex()
        rank = {"DEBUG": 0, "INFO": 1, "WARNING": 2, "ERROR": 2, "CRITICAL": 2}
        return rank.get(level.upper(), 1) >= (0 if wanted == 2 else (1 if wanted == 1 else 2))

    def _append_log_ui(self, level: str, message: str) -> None:
        if not self._level_passes(level):
            return
        color = {"ERROR": "#c62828", "WARNING": "#ef6c00", "DEBUG": "#616161"}.get(
            level.upper(), "#263238"
        )
        from html import escape

        self.log.append(f'<span style="color:{color}">{escape(message)}</span>')
        doc = self.log.document()
        if doc.blockCount() > MAX_LOG_LINES:
            cursor = self.log.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            cursor.movePosition(
                cursor.MoveOperation.Down,
                cursor.MoveMode.KeepAnchor,
                doc.blockCount() - MAX_LOG_LINES,
            )
            cursor.removeSelectedText()
        bar = self.log.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _reload_log(self) -> None:
        self.log.clear()
        from core.applog import recent

        level = {0: "WARNING", 1: "INFO", 2: "DEBUG"}[self.combo_log_level.currentIndex()]
        for lvl, _thread, msg in recent(level):
            self._append_log_ui(lvl, msg)

    def _copy_log(self) -> None:
        from PySide6.QtWidgets import QApplication

        QApplication.clipboard().setText(self.log.toPlainText())
        self.statusBar().showMessage("Log copied to clipboard.")

    def _save_log(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save log", "video-compressor-log.txt", "Text files (*.txt);;All files (*)"
        )
        if not path:
            return
        try:
            Path(path).write_text(self.log.toPlainText(), encoding="utf-8")
            self.statusBar().showMessage(f"Log saved to {path}")
        except OSError as exc:
            QMessageBox.warning(self, "Cannot save log", str(exc))

    # ------------------------------------------------------------------ #
    #  Drag & drop
    # ------------------------------------------------------------------ #
    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:  # noqa: N802
        paths: list[str] = []
        folder = ""
        for url in event.mimeData().urls():
            local = url.toLocalFile()
            if not local:
                continue
            p = Path(local)
            if p.is_dir():
                folder = folder or local
                try:
                    paths.extend(list_video_files(p, self.chk_recursive.isChecked()))
                except OSError:
                    continue
            elif p.is_file():
                paths.append(local)
        if folder:
            self.current_folder = folder
            self.edit_folder.setText(folder)
        if paths:
            self._add_paths(sorted(set(paths)))
        event.acceptProposedAction()


def _show_tray_notice(title: str, body: str) -> None:
    """Create a short-lived tray balloon that does not block the GUI thread."""
    from PySide6.QtWidgets import QApplication, QSystemTrayIcon

    icon = QApplication.instance().windowIcon()
    tray = QSystemTrayIcon(icon)
    tray.setToolTip(title)
    tray.show()
    tray.showMessage(title, body, QSystemTrayIcon.Information, 5000)
    # Keep a reference so it is not garbage collected before the balloon shows.
    app = QApplication.instance()
    if not hasattr(app, "_tray_notices"):
        app._tray_notices = []
    app._tray_notices.append(tray)
    QTimer.singleShot(8000, lambda: _drop_tray(app, tray))


def _drop_tray(app, tray) -> None:
    tray.hide()
    try:
        app._tray_notices.remove(tray)
    except (AttributeError, ValueError):
        pass
