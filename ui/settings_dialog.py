"""Settings dialog.

Every option here is actually honoured by the encoder; the previous dialog
exposed knobs (preset, audio bitrate, backup toggle) that parts of the pipeline
ignored. Options are grouped by what they affect and each one has a plain-language
explanation, including the cost/benefit.
"""

from __future__ import annotations

from copy import deepcopy

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from core.calibration import get_calibration
from core.encoders import (
    CODECS,
    PRESETS,
    available_encoder_choices,
    hardware_summary,
)
from core.ffmpeg_utils import ffmpeg_version
from core.models import (
    AppSettings,
    AudioMode,
    EncodingMode,
    QualityLevel,
)


def _wrap(layout) -> QWidget:
    """Put a layout inside a plain widget so it can go into a QFormLayout row."""
    w = QWidget()
    layout.setContentsMargins(0, 0, 0, 0)
    w.setLayout(layout)
    return w


def _hint(text: str) -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet("color: palette(mid); font-size: 11px;")
    return label


class SettingsDialog(QDialog):
    """Modal settings editor. Works on a copy: Cancel changes nothing."""

    def __init__(self, settings: AppSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(620)
        self._original = settings
        self.result_settings = deepcopy(settings)

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.addTab(self._video_tab(), "Video")
        tabs.addTab(self._audio_tab(), "Audio")
        tabs.addTab(self._output_tab(), "Output & safety")
        tabs.addTab(self._about_tab(), "System")
        root.addWidget(tabs, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(self._reset)
        root.addWidget(buttons)

    # ------------------------------------------------------------------ #
    #  Tabs
    # ------------------------------------------------------------------ #
    def _video_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        s = self.result_settings

        self.combo_codec = QComboBox()
        self.combo_codec.addItems([c.label for c in CODECS])
        self.combo_codec.setCurrentText(s.codec)
        form.addRow("Codec:", self.combo_codec)
        form.addRow(
            "",
            _hint(
                "H.265 is ~40% smaller than H.264 at the same quality. "
                "H.264 plays everywhere. AV1 is smallest but slowest."
            ),
        )

        self.chk_hw = QCheckBox("Use hardware encoding when available (much faster)")
        self.chk_hw.setChecked(s.use_hardware)
        form.addRow(self.chk_hw)
        hw_label = _hint(hardware_summary())
        form.addRow("", hw_label)

        self.combo_encoder = QComboBox()
        self.combo_encoder.addItem("Automatic (best available)", "auto")
        for choice in available_encoder_choices(True):
            label = f"{choice.encoder} — {choice.codec.label}" + (
                " [hardware]" if choice.hardware else " [software]"
            )
            self.combo_encoder.addItem(label, choice.encoder)
        idx = max(0, self.combo_encoder.findData(s.hardware_encoder))
        self.combo_encoder.setCurrentIndex(idx)
        form.addRow("Encoder override:", self.combo_encoder)
        form.addRow(
            "",
            _hint(
                "Leave on Automatic unless you need a specific encoder "
                "(e.g. NVENC for a laptop GPU)."
            ),
        )

        self.combo_mode = QComboBox()
        for mode in EncodingMode:
            self.combo_mode.addItem(mode.value, mode)
        self.combo_mode.setCurrentIndex(self.combo_mode.findData(s.encoding_mode))
        form.addRow("Mode:", self.combo_mode)
        form.addRow(
            "",
            _hint(
                "Quality (CRF): constant quality, one pass -- fastest and "
                "usually smallest at a given look.\n"
                "Target size: aims at the original's size using two passes."
            ),
        )

        self.combo_quality = QComboBox()
        for level in QualityLevel:
            self.combo_quality.addItem(level.value, level)
        self.combo_quality.setCurrentIndex(self.combo_quality.findData(s.quality_level))
        form.addRow("Quality level:", self.combo_quality)

        self.slider_crf = QSlider(Qt.Horizontal)
        self.slider_crf.setRange(14, 36)
        self.slider_crf.setValue(s.crf_base)
        self.label_crf = QLabel(f"{s.crf_base}")
        crf_row = QHBoxLayout()
        crf_row.addWidget(self.slider_crf, 1)
        crf_row.addWidget(self.label_crf)
        self.slider_crf.valueChanged.connect(lambda v: self.label_crf.setText(str(v)))
        form.addRow("Base CRF:", _wrap(crf_row))
        form.addRow(
            "",
            _hint(
                "Lower = better quality and bigger files. 20–26 is a good "
                "range for HEVC; each +1 is ~10% less bitrate."
            ),
        )

        self.combo_preset = QComboBox()
        self.combo_preset.addItems(PRESETS)
        self.combo_preset.setCurrentText(s.preset)
        form.addRow("Preset:", self.combo_preset)
        form.addRow(
            "",
            _hint(
                "Slower presets give smaller files for the same quality.\n"
                "veryfast → medium is barely different in size; "
                "veryslow can be 5–15x slower."
            ),
        )

        self.chk_max = QCheckBox(
            "Maximum compression (one slower preset + 10-bit when the source is 10-bit)"
        )
        self.chk_max.setChecked(s.max_compression)
        form.addRow(self.chk_max)
        form.addRow(
            "",
            _hint(
                "Measured on this build: a slower preset buys only a few "
                "percent for up to 6x the time, so use this only for "
                "archival jobs. Adaptive quantization (aq-mode 4) is "
                "already always on -- it is worth ~25% for free."
            ),
        )

        self.spin_jobs = QSpinBox()
        self.spin_jobs.setRange(0, 16)
        self.spin_jobs.setSpecialValueText("Automatic")
        self.spin_jobs.setValue(s.parallel_jobs)
        form.addRow("Parallel jobs:", self.spin_jobs)
        form.addRow(
            "",
            _hint(
                "0 = automatic. Hardware encoders can usually run 2–4 "
                "files at once; software encoding is often fastest at 1."
            ),
        )

        self.edit_extra = QLineEdit(s.extra_args)
        self.edit_extra.setPlaceholderText("e.g. -x264-params keyint=300 (power users)")
        form.addRow("Extra ffmpeg args:", self.edit_extra)
        return self._wrap_page(page)

    def _audio_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        s = self.result_settings

        self.combo_audio = QComboBox()
        for mode in AudioMode:
            self.combo_audio.addItem(mode.value, mode)
        self.combo_audio.setCurrentIndex(self.combo_audio.findData(s.audio_mode))
        form.addRow("Audio:", self.combo_audio)
        form.addRow(
            "",
            _hint(
                "Keeping the original audio is lossless, instant and free; re-encode to save space."
            ),
        )

        self.spin_audio = QSpinBox()
        self.spin_audio.setRange(16, 320)
        self.spin_audio.setSuffix(" kbps")
        self.spin_audio.setValue(s.audio_kbps)
        form.addRow("Audio bitrate:", self.spin_audio)

        self.chk_downmix = QCheckBox("Downmix surround (5.1/7.1) to stereo")
        self.chk_downmix.setChecked(s.downmix)
        form.addRow(self.chk_downmix)

        self.chk_loudnorm = QCheckBox("Normalise loudness to -16 LUFS (podcast/phone friendly)")
        self.chk_loudnorm.setChecked(s.loudnorm)
        form.addRow(self.chk_loudnorm)
        form.addRow(
            "", _hint("Normalising re-encodes audio and changes the volume balance of the file.")
        )
        return self._wrap_page(page)

    def _output_tab(self) -> QWidget:
        page = QWidget()
        form = QFormLayout(page)
        s = self.result_settings

        out_row = QHBoxLayout()
        self.edit_out = QLineEdit(s.output_dir)
        self.edit_out.setPlaceholderText("(next to each source file)")
        btn = QPushButton("Browse…")
        btn.clicked.connect(lambda: self._pick_dir(self.edit_out))
        out_row.addWidget(self.edit_out, 1)
        out_row.addWidget(btn)
        form.addRow("Output folder:", _wrap(out_row))

        self.edit_suffix = QLineEdit(s.suffix_convert)
        form.addRow("Convert suffix:", self.edit_suffix)

        self.chk_backup = QCheckBox("Keep a verified backup when replacing originals")
        self.chk_backup.setChecked(s.backup_enabled)
        form.addRow(self.chk_backup)

        bak_row = QHBoxLayout()
        self.edit_backup = QLineEdit(s.backup_dir)
        self.edit_backup.setPlaceholderText("(a _compressor_backups folder next to the videos)")
        btn2 = QPushButton("Browse…")
        btn2.clicked.connect(lambda: self._pick_dir(self.edit_backup))
        bak_row.addWidget(self.edit_backup, 1)
        bak_row.addWidget(btn2)
        form.addRow("Backup folder:", _wrap(bak_row))
        form.addRow(
            "",
            _hint(
                "Backups are copied and verified before the original is "
                "removed. They are NOT stored in %TEMP%, so Disk Cleanup "
                "cannot delete them."
            ),
        )

        self.chk_confirm = QCheckBox("Ask for confirmation before replacing files")
        self.chk_confirm.setChecked(s.confirm_replace)
        form.addRow(self.chk_confirm)

        self.chk_upgrade = QCheckBox("Skip files that would not get smaller")
        self.chk_upgrade.setChecked(s.upgrade_only)
        form.addRow(self.chk_upgrade)
        form.addRow(
            "",
            _hint(
                "Prevents the classic 'compressor made my file bigger' "
                "result. Turn off if you need a format change anyway."
            ),
        )

        self.chk_metadata = QCheckBox("Keep metadata and chapters")
        self.chk_metadata.setChecked(s.keep_metadata)
        form.addRow(self.chk_metadata)

        self.chk_subs = QCheckBox("Keep subtitle tracks (when the container allows)")
        self.chk_subs.setChecked(s.keep_subtitles)
        form.addRow(self.chk_subs)

        self.chk_auto_content = QCheckBox("Detect content type automatically while scanning")
        self.chk_auto_content.setChecked(s.auto_content_type)
        form.addRow(self.chk_auto_content)
        form.addRow(
            "",
            _hint(
                "Analyses a sample of the video to pick the right bitrate "
                "model (static slides vs fast action). Adds a few seconds "
                "per file while scanning."
            ),
        )

        self.chk_recursive = QCheckBox("Scan subfolders too")
        self.chk_recursive.setChecked(s.recursive)
        form.addRow(self.chk_recursive)

        self.chk_notify = QCheckBox("Notify when a batch finishes")
        self.chk_notify.setChecked(s.notify_on_done)
        form.addRow(self.chk_notify)
        return self._wrap_page(page)

    def _about_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        info = QGroupBox("FFmpeg")
        info_layout = QVBoxLayout(info)
        version = QLabel(ffmpeg_version())
        version.setWordWrap(True)
        version.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info_layout.addWidget(version)
        info_layout.addWidget(_hint(hardware_summary()))
        layout.addWidget(info)

        cal = get_calibration()
        mem = cal.memory()
        cal_box = QGroupBox("Estimate calibration")
        cal_layout = QVBoxLayout(cal_box)
        cal_layout.addWidget(
            QLabel(
                f"Learned from {mem.get('samples', 0)} previous encode(s) "
                f"across {mem.get('encoders', 0)} encoder(s)."
            )
        )
        cal_layout.addWidget(
            _hint(
                "Expected size/time are corrected automatically from real results, "
                "per encoder and per content type."
            )
        )
        btn_reset = QPushButton("Reset learned calibration")
        btn_reset.clicked.connect(self._reset_calibration)
        cal_layout.addWidget(btn_reset)
        layout.addWidget(cal_box)
        layout.addStretch(1)
        return page

    # ------------------------------------------------------------------ #
    #  Actions
    # ------------------------------------------------------------------ #
    def _pick_dir(self, edit: QLineEdit) -> None:
        path = QFileDialog.getExistingDirectory(self, "Choose folder", edit.text())
        if path:
            edit.setText(path)

    def _reset_calibration(self) -> None:
        get_calibration().reset()
        self._calibration_reset = True

    def _reset(self) -> None:
        self.result_settings = AppSettings()
        self._load_into_widgets()
        self.combo_codec.setCurrentText(self.result_settings.codec)

    def _load_into_widgets(self) -> None:
        s = self.result_settings
        self.combo_codec.setCurrentText(s.codec)
        self.chk_hw.setChecked(s.use_hardware)
        self.combo_encoder.setCurrentIndex(max(0, self.combo_encoder.findData(s.hardware_encoder)))
        self.combo_mode.setCurrentIndex(max(0, self.combo_mode.findData(s.encoding_mode)))
        self.combo_quality.setCurrentIndex(max(0, self.combo_quality.findData(s.quality_level)))
        self.slider_crf.setValue(s.crf_base)
        self.combo_preset.setCurrentText(s.preset)
        self.chk_max.setChecked(s.max_compression)
        self.spin_jobs.setValue(s.parallel_jobs)
        self.edit_extra.setText(s.extra_args)
        self.combo_audio.setCurrentIndex(max(0, self.combo_audio.findData(s.audio_mode)))
        self.spin_audio.setValue(s.audio_kbps)
        self.chk_downmix.setChecked(s.downmix)
        self.chk_loudnorm.setChecked(s.loudnorm)
        self.edit_out.setText(s.output_dir)
        self.edit_suffix.setText(s.suffix_convert)
        self.chk_backup.setChecked(s.backup_enabled)
        self.edit_backup.setText(s.backup_dir)
        self.chk_confirm.setChecked(s.confirm_replace)
        self.chk_upgrade.setChecked(s.upgrade_only)
        self.chk_metadata.setChecked(s.keep_metadata)
        self.chk_subs.setChecked(s.keep_subtitles)
        self.chk_auto_content.setChecked(s.auto_content_type)
        self.chk_recursive.setChecked(s.recursive)
        self.chk_notify.setChecked(s.notify_on_done)

    def collect(self) -> AppSettings:
        s = self.result_settings
        s.codec = self.combo_codec.currentText()
        s.use_hardware = self.chk_hw.isChecked()
        s.hardware_encoder = self.combo_encoder.currentData() or "auto"
        s.encoding_mode = self.combo_mode.currentData() or EncodingMode.QUALITY
        s.quality_level = self.combo_quality.currentData() or QualityLevel.BALANCED
        s.crf_base = int(self.slider_crf.value())
        s.preset = self.combo_preset.currentText()
        s.max_compression = self.chk_max.isChecked()
        s.parallel_jobs = int(self.spin_jobs.value())
        s.extra_args = self.edit_extra.text().strip()
        s.audio_mode = self.combo_audio.currentData() or AudioMode.COPY
        s.audio_kbps = int(self.spin_audio.value())
        s.downmix = self.chk_downmix.isChecked()
        s.loudnorm = self.chk_loudnorm.isChecked()
        s.output_dir = self.edit_out.text().strip()
        s.suffix_convert = self.edit_suffix.text().strip() or "_converted"
        s.backup_enabled = self.chk_backup.isChecked()
        s.backup_dir = self.edit_backup.text().strip()
        s.confirm_replace = self.chk_confirm.isChecked()
        s.upgrade_only = self.chk_upgrade.isChecked()
        s.keep_metadata = self.chk_metadata.isChecked()
        s.keep_subtitles = self.chk_subs.isChecked()
        s.auto_content_type = self.chk_auto_content.isChecked()
        s.recursive = self.chk_recursive.isChecked()
        s.notify_on_done = self.chk_notify.isChecked()
        return s

    def accept(self) -> None:
        self.result_settings = self.collect()
        super().accept()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _wrap_page(page: QWidget) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        scroll.setFrameShape(QScrollArea.NoFrame)
        page.setMinimumWidth(560)
        return scroll
