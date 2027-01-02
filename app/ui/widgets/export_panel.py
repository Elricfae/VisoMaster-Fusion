"""Detachable Export & SQLite Jobs Queue dock panel."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from PySide6 import QtCore, QtGui, QtWidgets

from app.core.models import ExportProfile, JobRecord, ThemeTokens
from app.core.paths import get_recordings_dir
from app.ui.widgets.responsive_layout import FlowLayout, fit_spinbox_to_text
from app.ui.widgets.setting_controls import (
    ResetDefaultButton,
    configure_compact_spinbox,
    wrap_with_reset_button,
)

_DEFAULT_CONTAINER = "mp4"
_DEFAULT_CODEC = "h264"
_DEFAULT_CRF = 18
_DEFAULT_FPS_KEY = "cfr:auto"
_DEFAULT_RESAMPLING = "nearest"
_DEFAULT_INCLUDE_AUDIO = True
_DEFAULT_PREVIEW_EXPORT = True


class ExportPanel(QtWidgets.QWidget):
    """Configures multi-codec video exports and manages the persistent SQLite Jobs queue."""

    export_now_requested = QtCore.Signal(object)
    export_cancel_requested = QtCore.Signal()
    enqueue_job_requested = QtCore.Signal(str, object)
    run_queue_requested = QtCore.Signal()
    cancel_queue_requested = QtCore.Signal()
    clear_finished_jobs_requested = QtCore.Signal()

    def __init__(
        self,
        parent: QtWidgets.QWidget | None = None,
        *,
        default_output_dir: Path | None = None,
        theme_tokens: ThemeTokens | None = None,
    ) -> None:
        super().__init__(parent)
        self._export_running = False
        self._tokens = theme_tokens or ThemeTokens()
        self._default_output_dir = (
            Path(default_output_dir)
            if default_output_dir is not None
            else get_recordings_dir()
        )
        self._reset_buttons: list[ResetDefaultButton] = []
        self._sync_reset_callbacks: list[Callable[[], None]] = []
        self._output_reset_btn: ResetDefaultButton | None = None
        self._build_ui()

    @property
    def default_output_dir(self) -> Path:
        """Return the active default output directory for recordings."""
        return self._default_output_dir

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Re-tint reset icons and refit compact spinboxes on theme changes."""
        self._tokens = tokens
        for reset_btn in self._reset_buttons:
            reset_btn.apply_theme_tokens(tokens)
        fit_spinbox_to_text(self._crf_spin, "51", min_sample="000")

    def _default_output_file_path(self) -> str:
        ext = self._container_combo.currentText() or _DEFAULT_CONTAINER
        return str(self._default_output_dir / f"visomaster_export.{ext}")

    def set_default_output_dir(self, output_dir: Path) -> None:
        """Update the default output folder, re-pointing untouched default paths live."""
        new_dir = Path(output_dir)
        old_dir = self._default_output_dir
        current_text = self._output_path_edit.text().strip()
        ext = self._container_combo.currentText() or _DEFAULT_CONTAINER

        if not current_text:
            self._output_path_edit.setText(str(new_dir / f"visomaster_export.{ext}"))
        else:
            current_path = Path(current_text)
            try:
                same_parent = current_path.parent.resolve() == old_dir.resolve()
            except OSError:
                same_parent = str(current_path.parent) == str(old_dir)
            if same_parent:
                self._output_path_edit.setText(str(new_dir / current_path.name))

        self._default_output_dir = new_dir
        self._sync_all_reset_buttons()

    def _add_resettable_row(
        self,
        form: QtWidgets.QFormLayout,
        label: str,
        control: QtWidgets.QWidget,
        *,
        default_label: str,
        is_modified_fn: Callable[[], bool],
        reset_fn: Callable[[], None],
        stretch_control: bool = True,
        extra_widgets: Sequence[QtWidgets.QWidget] = (),
    ) -> tuple[ResetDefaultButton, Callable[[], None]]:
        reset_btn = ResetDefaultButton(default_label, self._tokens, self)

        def sync_state(*_ignored: object) -> None:
            reset_btn.set_modified(is_modified_fn())

        def on_reset(_checked: bool = False) -> None:
            reset_fn()
            self._sync_all_reset_buttons()

        reset_btn.clicked.connect(on_reset)
        self._reset_buttons.append(reset_btn)
        self._sync_reset_callbacks.append(sync_state)

        row_widget = wrap_with_reset_button(
            control,
            reset_btn,
            stretch_control=stretch_control,
            extra_widgets=extra_widgets,
            parent=self,
        )
        form.addRow(label, row_widget)
        return reset_btn, sync_state

    def _sync_all_reset_buttons(self) -> None:
        if self._output_reset_btn is not None:
            ext = self._container_combo.currentText() or _DEFAULT_CONTAINER
            self._output_reset_btn.set_default_label(f"visomaster_export.{ext}")
        for sync_fn in self._sync_reset_callbacks:
            sync_fn()

    @staticmethod
    def _select_combo_data(combo: QtWidgets.QComboBox, target_value: object) -> None:
        for idx in range(combo.count()):
            if combo.itemData(idx) == target_value:
                combo.setCurrentIndex(idx)
                return
        if combo.count() > 0:
            combo.setCurrentIndex(0)

    def _build_ui(self) -> None:
        """Build scrollable encoding profile form, progress bar, and SQLite Jobs list."""
        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        scroll_area = QtWidgets.QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        content = QtWidgets.QWidget(scroll_area)

        root_layout = QtWidgets.QVBoxLayout(content)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(6)

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

        self._output_path_edit = QtWidgets.QLineEdit(
            str(self._default_output_dir / f"visomaster_export.{_DEFAULT_CONTAINER}")
        )
        browse_btn = QtWidgets.QPushButton("...")
        browse_btn.setFixedWidth(28)
        browse_btn.setToolTip("Choose export output file")
        browse_btn.clicked.connect(self._on_browse_output)
        open_folder_btn = QtWidgets.QPushButton("Open")
        open_folder_btn.setToolTip("Open output folder in file explorer")
        open_folder_btn.clicked.connect(self._on_open_output_folder)

        self._container_combo = QtWidgets.QComboBox()
        self._container_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._container_combo.setMinimumContentsLength(6)
        self._container_combo.addItems(["mp4", "mkv", "mov"])

        self._output_reset_btn, sync_output = self._add_resettable_row(
            form,
            "Output:",
            self._output_path_edit,
            default_label=f"visomaster_export.{_DEFAULT_CONTAINER}",
            is_modified_fn=lambda: self._output_path_edit.text().strip()
            != self._default_output_file_path(),
            reset_fn=lambda: self._output_path_edit.setText(
                self._default_output_file_path()
            ),
            stretch_control=True,
            extra_widgets=(browse_btn, open_folder_btn),
        )
        self._output_path_edit.textChanged.connect(sync_output)

        self._container_combo.currentTextChanged.connect(self._sync_output_extension)
        _btn, sync_container = self._add_resettable_row(
            form,
            "Container:",
            self._container_combo,
            default_label=_DEFAULT_CONTAINER,
            is_modified_fn=lambda: self._container_combo.currentText()
            != _DEFAULT_CONTAINER,
            reset_fn=lambda: self._container_combo.setCurrentText(_DEFAULT_CONTAINER),
        )
        self._container_combo.currentTextChanged.connect(sync_container)

        self._codec_combo = QtWidgets.QComboBox()
        self._codec_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._codec_combo.setMinimumContentsLength(8)
        self._codec_combo.addItem("H.264 (NVENC / x264)", "h264")
        self._codec_combo.addItem("H.265 / HEVC", "h265")
        self._codec_combo.addItem("Apple ProRes 422 HQ", "prores")
        self._codec_combo.addItem("Lossless FFV1", "ffv1_lossless")
        _btn, sync_codec = self._add_resettable_row(
            form,
            "Codec:",
            self._codec_combo,
            default_label="H.264",
            is_modified_fn=lambda: self._codec_combo.currentData() != _DEFAULT_CODEC,
            reset_fn=lambda: self._select_combo_data(self._codec_combo, _DEFAULT_CODEC),
        )
        self._codec_combo.currentIndexChanged.connect(sync_codec)

        self._crf_spin = QtWidgets.QSpinBox()
        self._crf_spin.setRange(0, 51)
        self._crf_spin.setValue(_DEFAULT_CRF)
        self._crf_spin.setToolTip(
            "Lower values = higher quality (18 is visually lossless)"
        )
        configure_compact_spinbox(self._crf_spin, "51", min_sample="000")
        _btn, sync_crf = self._add_resettable_row(
            form,
            "Quality (CRF/CQ):",
            self._crf_spin,
            default_label=str(_DEFAULT_CRF),
            is_modified_fn=lambda: self._crf_spin.value() != _DEFAULT_CRF,
            reset_fn=lambda: self._crf_spin.setValue(_DEFAULT_CRF),
            stretch_control=False,
        )
        self._crf_spin.valueChanged.connect(sync_crf)

        self._fps_combo = QtWidgets.QComboBox()
        self._fps_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._fps_combo.setMinimumContentsLength(8)
        self._fps_combo.addItem("Auto (Highest Clip FPS — CFR)", "cfr:auto")
        self._fps_combo.addItem("Variable FPS (Keep Native — VFR)", "vfr")
        self._fps_combo.addItem("60 fps (CFR)", "cfr:60")
        self._fps_combo.addItem("50 fps (CFR)", "cfr:50")
        self._fps_combo.addItem("30 fps (CFR)", "cfr:30")
        self._fps_combo.addItem("25 fps (CFR)", "cfr:25")
        self._fps_combo.addItem("24 fps (CFR)", "cfr:24")
        self._fps_combo.currentIndexChanged.connect(self._sync_fps_mode_ui)
        _btn, sync_fps = self._add_resettable_row(
            form,
            "Output FPS:",
            self._fps_combo,
            default_label="Auto CFR",
            is_modified_fn=lambda: self._fps_combo.currentData() != _DEFAULT_FPS_KEY,
            reset_fn=lambda: self._select_combo_data(self._fps_combo, _DEFAULT_FPS_KEY),
        )
        self._fps_combo.currentIndexChanged.connect(sync_fps)

        self._resampling_combo = QtWidgets.QComboBox()
        self._resampling_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._resampling_combo.setMinimumContentsLength(8)
        self._resampling_combo.addItem("Nearest Frame (Crisp / Fast)", "nearest")
        self._resampling_combo.addItem("Frame Blend (Smooth)", "frame_blend")
        _btn, sync_resampling = self._add_resettable_row(
            form,
            "FPS Resampling:",
            self._resampling_combo,
            default_label="Nearest Frame",
            is_modified_fn=lambda: self._resampling_combo.currentData()
            != _DEFAULT_RESAMPLING,
            reset_fn=lambda: self._select_combo_data(
                self._resampling_combo, _DEFAULT_RESAMPLING
            ),
        )
        self._resampling_combo.currentIndexChanged.connect(sync_resampling)

        self._vfr_warning_label = QtWidgets.QLabel(
            "⚠ Variable FPS keeps native clip rates with zero resampling, but may "
            "cause seeking issues, stutter, or A/V desync in some players and editors."
        )
        self._vfr_warning_label.setProperty("role", "warning")
        self._vfr_warning_label.setWordWrap(True)
        self._vfr_warning_label.hide()
        form.addRow("", self._vfr_warning_label)

        self._audio_checkbox = QtWidgets.QCheckBox("Include Audio")
        self._audio_checkbox.setChecked(_DEFAULT_INCLUDE_AUDIO)
        _btn, sync_audio = self._add_resettable_row(
            form,
            "",
            self._audio_checkbox,
            default_label="On",
            is_modified_fn=lambda: self._audio_checkbox.isChecked()
            != _DEFAULT_INCLUDE_AUDIO,
            reset_fn=lambda: self._audio_checkbox.setChecked(_DEFAULT_INCLUDE_AUDIO),
            stretch_control=False,
        )
        self._audio_checkbox.toggled.connect(sync_audio)

        self._preview_export_checkbox = QtWidgets.QCheckBox(
            "Preview Render in Viewport"
        )
        self._preview_export_checkbox.setChecked(_DEFAULT_PREVIEW_EXPORT)
        self._preview_export_checkbox.setToolTip(
            "Display rendered frames live in the central Viewport during direct export"
        )
        _btn, sync_preview_export = self._add_resettable_row(
            form,
            "",
            self._preview_export_checkbox,
            default_label="On",
            is_modified_fn=lambda: self._preview_export_checkbox.isChecked()
            != _DEFAULT_PREVIEW_EXPORT,
            reset_fn=lambda: self._preview_export_checkbox.setChecked(
                _DEFAULT_PREVIEW_EXPORT
            ),
            stretch_control=False,
        )
        self._preview_export_checkbox.toggled.connect(sync_preview_export)
        root_layout.addLayout(form)
        self._sync_fps_mode_ui()
        self._sync_all_reset_buttons()

        action_row = QtWidgets.QHBoxLayout()
        self._export_btn = QtWidgets.QPushButton("Export Now")
        self._export_btn.clicked.connect(self._on_export_clicked)
        action_row.addWidget(self._export_btn)

        queue_btn = QtWidgets.QPushButton("+ Add to Jobs")
        queue_btn.clicked.connect(self._on_enqueue_clicked)
        action_row.addWidget(queue_btn)
        root_layout.addLayout(action_row)

        self._progress_bar = QtWidgets.QProgressBar()
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        root_layout.addWidget(self._progress_bar)

        self._status_label = QtWidgets.QLabel("Idle")
        self._status_label.setProperty("role", "muted")
        root_layout.addWidget(self._status_label)

        root_layout.addWidget(QtWidgets.QLabel("Jobs Queue (SQLite):"))
        self._jobs_actions_container = QtWidgets.QWidget(self)
        jobs_actions = FlowLayout(
            self._jobs_actions_container, margin=0, h_spacing=4, v_spacing=4
        )

        run_queue_btn = QtWidgets.QPushButton("Run Queue")
        run_queue_btn.clicked.connect(lambda _c=False: self.run_queue_requested.emit())
        jobs_actions.addWidget(run_queue_btn)

        cancel_queue_btn = QtWidgets.QPushButton("Stop")
        cancel_queue_btn.clicked.connect(
            lambda _c=False: self.cancel_queue_requested.emit()
        )
        jobs_actions.addWidget(cancel_queue_btn)

        clear_btn = QtWidgets.QPushButton("Clear Done")
        clear_btn.clicked.connect(
            lambda _c=False: self.clear_finished_jobs_requested.emit()
        )
        jobs_actions.addWidget(clear_btn)
        root_layout.addWidget(self._jobs_actions_container)

        self._jobs_list = QtWidgets.QListWidget()
        self._jobs_list.setMinimumHeight(90)
        root_layout.addWidget(self._jobs_list, stretch=1)

        scroll_area.setWidget(content)
        outer_layout.addWidget(scroll_area)

    def _sync_fps_mode_ui(self) -> None:
        fps_key = str(self._fps_combo.currentData() or _DEFAULT_FPS_KEY)
        is_vfr = fps_key == "vfr"
        self._vfr_warning_label.setVisible(is_vfr)
        self._resampling_combo.setEnabled(not is_vfr)
        self._resampling_combo.setToolTip(
            "Not used in Variable FPS mode — clips keep their exact native frames"
            if is_vfr
            else "How mixed-FPS clips are resampled into the constant target FPS"
        )

    def build_export_profile(self) -> ExportProfile:
        """Build an ``ExportProfile`` snapshot from the current form controls."""
        fps_key = str(self._fps_combo.currentData() or _DEFAULT_FPS_KEY)
        fps_mode: Literal["cfr", "vfr"]
        if fps_key == "vfr":
            fps_mode = "vfr"
            output_fps: float | None = None
        else:
            fps_mode = "cfr"
            suffix = fps_key.split(":", 1)[1] if ":" in fps_key else "auto"
            output_fps = None if suffix == "auto" else float(suffix)
        conv_raw = str(self._resampling_combo.currentData() or _DEFAULT_RESAMPLING)
        conv_mode: Literal["nearest", "frame_blend"] = (
            "frame_blend" if conv_raw == "frame_blend" else "nearest"
        )
        return ExportProfile(
            output_path=self._output_path_edit.text().strip(),
            container=self._container_combo.currentText(),
            video_codec=str(self._codec_combo.currentData()),
            quality_crf=int(self._crf_spin.value()),
            include_audio=self._audio_checkbox.isChecked(),
            fps_mode=fps_mode,
            output_fps=output_fps,
            fps_conversion_mode=conv_mode,
            preview_during_export=self._preview_export_checkbox.isChecked(),
        )

    def set_export_running(self, running: bool, status_text: str = "") -> None:
        """Toggle Export Now button into Cancel mode while exporting."""
        self._export_running = running
        self._export_btn.setText("Cancel Export" if running else "Export Now")
        if status_text:
            self._status_label.setText(status_text)

    def set_export_progress(
        self, current_frame: int, total_frames: int, fps: float
    ) -> None:
        """Update progress bar and live FPS indicator during active export."""
        percent = int(round((current_frame / float(max(1, total_frames))) * 100.0))
        self._progress_bar.setValue(max(0, min(100, percent)))
        self._status_label.setText(
            f"Exporting frame {current_frame}/{total_frames} ({fps:.1f} fps)"
        )

    def set_jobs(self, jobs: Sequence[JobRecord]) -> None:
        """Render persisted ``JobRecord`` entries from ``app_data.db``."""
        self._jobs_list.clear()
        for job in jobs:
            pct = int(round(job.progress * 100.0))
            suffix = f" ({pct}%)" if job.status == "running" else ""
            err = f" — {job.error_text}" if job.error_text else ""
            label = f"[{job.status.upper()}{suffix}] {job.name} -> {Path(job.export_profile.output_path).name}{err}"
            self._jobs_list.addItem(label)

    def _on_browse_output(self) -> None:
        ext = self._container_combo.currentText()
        current_text = self._output_path_edit.text().strip()
        start_path = (
            current_text
            if current_text
            else str(self._default_output_dir / f"visomaster_export.{ext}")
        )
        self._default_output_dir.mkdir(parents=True, exist_ok=True)
        selected, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Export Output Video",
            start_path,
            f"Video (*.{ext})",
        )
        if selected:
            self._output_path_edit.setText(selected)

    def _on_open_output_folder(self) -> None:
        current_text = self._output_path_edit.text().strip()
        target_dir = (
            Path(current_text).parent if current_text else self._default_output_dir
        )
        if not target_dir.exists():
            target_dir = self._default_output_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(target_dir)))

    def _sync_output_extension(self, container: str) -> None:
        raw_text = self._output_path_edit.text().strip()
        current = (
            Path(raw_text)
            if raw_text
            else self._default_output_dir / f"visomaster_export.{container}"
        )
        self._output_path_edit.setText(str(current.with_suffix(f".{container}")))
        self._sync_all_reset_buttons()

    def _on_export_clicked(self) -> None:
        if self._export_running:
            self.export_cancel_requested.emit()
        else:
            self.export_now_requested.emit(self.build_export_profile())

    def _on_enqueue_clicked(self) -> None:
        profile = self.build_export_profile()
        job_name = Path(profile.output_path).stem or "Render Job"
        self.enqueue_job_requested.emit(job_name, profile)
