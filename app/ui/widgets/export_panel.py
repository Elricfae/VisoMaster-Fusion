"""Detachable Export & SQLite Jobs Queue dock panel."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from PySide6 import QtCore, QtGui, QtWidgets

from app.core.models import ExportProfile, JobRecord
from app.core.paths import get_recordings_dir
from app.ui.widgets.responsive_layout import FlowLayout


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
    ) -> None:
        super().__init__(parent)
        self._export_running = False
        self._default_output_dir = (
            Path(default_output_dir)
            if default_output_dir is not None
            else get_recordings_dir()
        )
        self._build_ui()

    @property
    def default_output_dir(self) -> Path:
        """Return the active default output directory for recordings."""
        return self._default_output_dir

    def set_default_output_dir(self, output_dir: Path) -> None:
        """Update the default output folder, re-pointing untouched default paths live."""
        new_dir = Path(output_dir)
        old_dir = self._default_output_dir
        current_text = self._output_path_edit.text().strip()
        ext = self._container_combo.currentText() or "mp4"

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
        path_row = QtWidgets.QHBoxLayout()
        self._output_path_edit = QtWidgets.QLineEdit(
            str(self._default_output_dir / "visomaster_export.mp4")
        )
        browse_btn = QtWidgets.QPushButton("...")
        browse_btn.setFixedWidth(28)
        browse_btn.setToolTip("Choose export output file")
        browse_btn.clicked.connect(self._on_browse_output)
        open_folder_btn = QtWidgets.QPushButton("Open")
        open_folder_btn.setToolTip("Open output folder in file explorer")
        open_folder_btn.clicked.connect(self._on_open_output_folder)
        path_row.addWidget(self._output_path_edit, stretch=1)
        path_row.addWidget(browse_btn)
        path_row.addWidget(open_folder_btn)
        form.addRow("Output:", path_row)

        self._container_combo = QtWidgets.QComboBox()
        self._container_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._container_combo.setMinimumContentsLength(6)
        self._container_combo.addItems(["mp4", "mkv", "mov"])
        self._container_combo.currentTextChanged.connect(self._sync_output_extension)
        form.addRow("Container:", self._container_combo)

        self._codec_combo = QtWidgets.QComboBox()
        self._codec_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._codec_combo.setMinimumContentsLength(8)
        self._codec_combo.addItem("H.264 (NVENC / x264)", "h264")
        self._codec_combo.addItem("H.265 / HEVC", "h265")
        self._codec_combo.addItem("Apple ProRes 422 HQ", "prores")
        self._codec_combo.addItem("Lossless FFV1", "ffv1_lossless")
        form.addRow("Codec:", self._codec_combo)

        self._crf_spin = QtWidgets.QSpinBox()
        self._crf_spin.setRange(0, 51)
        self._crf_spin.setValue(18)
        self._crf_spin.setToolTip(
            "Lower values = higher quality (18 is visually lossless)"
        )
        form.addRow("Quality (CRF/CQ):", self._crf_spin)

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
        form.addRow("Output FPS:", self._fps_combo)

        self._resampling_combo = QtWidgets.QComboBox()
        self._resampling_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._resampling_combo.setMinimumContentsLength(8)
        self._resampling_combo.addItem("Nearest Frame (Crisp / Fast)", "nearest")
        self._resampling_combo.addItem("Frame Blend (Smooth)", "frame_blend")
        form.addRow("FPS Resampling:", self._resampling_combo)

        self._vfr_warning_label = QtWidgets.QLabel(
            "⚠ Variable FPS keeps native clip rates with zero resampling, but may "
            "cause seeking issues, stutter, or A/V desync in some players and editors."
        )
        self._vfr_warning_label.setProperty("role", "warning")
        self._vfr_warning_label.setWordWrap(True)
        self._vfr_warning_label.hide()
        form.addRow("", self._vfr_warning_label)

        self._audio_checkbox = QtWidgets.QCheckBox("Include Audio")
        self._audio_checkbox.setChecked(True)
        form.addRow("", self._audio_checkbox)

        self._preview_export_checkbox = QtWidgets.QCheckBox(
            "Preview Render in Viewport"
        )
        self._preview_export_checkbox.setChecked(True)
        self._preview_export_checkbox.setToolTip(
            "Display rendered frames live in the central Viewport during direct export"
        )
        form.addRow("", self._preview_export_checkbox)
        root_layout.addLayout(form)
        self._sync_fps_mode_ui()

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
        fps_key = str(self._fps_combo.currentData() or "cfr:auto")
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
        fps_key = str(self._fps_combo.currentData() or "cfr:auto")
        fps_mode: Literal["cfr", "vfr"]
        if fps_key == "vfr":
            fps_mode = "vfr"
            output_fps: float | None = None
        else:
            fps_mode = "cfr"
            suffix = fps_key.split(":", 1)[1] if ":" in fps_key else "auto"
            output_fps = None if suffix == "auto" else float(suffix)
        conv_raw = str(self._resampling_combo.currentData() or "nearest")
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

    def _on_export_clicked(self) -> None:
        if self._export_running:
            self.export_cancel_requested.emit()
        else:
            self.export_now_requested.emit(self.build_export_profile())

    def _on_enqueue_clicked(self) -> None:
        profile = self.build_export_profile()
        job_name = Path(profile.output_path).stem or "Render Job"
        self.enqueue_job_requested.emit(job_name, profile)
