"""Global Settings dock panel backed by ``AppSettings`` in ``app_data.db``."""

from __future__ import annotations

import sys

from PySide6 import QtCore, QtWidgets

from app.core.models import AppSettings
from app.core.paths import get_recordings_dir

_PROVIDER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("CUDA (Default)", "cuda"),
    ("Auto (Fastest Available)", "auto"),
    ("TensorRT-RTX", "trt_rtx"),
    ("TensorRT", "tensorrt"),
    ("CoreML (macOS)", "coreml"),
    ("CPU Only", "cpu"),
)

_DECODER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Auto (NVDEC GPU -> OpenCV)", "auto"),
    ("NVDEC GPU (PyNvVideoCodec)", "nvdec"),
    ("OpenCV CPU", "opencv"),
)


class SettingsPanel(QtWidgets.QWidget):
    """Configures providers, threads, hardware video decoding, thumbnails, and UI prefs."""

    settings_applied = QtCore.Signal(object)

    def __init__(
        self,
        initial_settings: AppSettings | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._build_ui()
        self.set_settings(initial_settings or AppSettings())

    def _build_ui(self) -> None:
        """Build scrollable grouped settings forms and Apply/Reset buttons."""
        outer_layout = QtWidgets.QVBoxLayout(self)
        outer_layout.setContentsMargins(6, 6, 6, 6)
        outer_layout.setSpacing(6)

        scroll_area = QtWidgets.QScrollArea()
        scroll_area.setWidgetResizable(True)
        content = QtWidgets.QWidget()
        content_layout = QtWidgets.QVBoxLayout(content)
        content_layout.setContentsMargins(2, 2, 2, 2)
        content_layout.setSpacing(8)

        # Group 1: Inference & Execution Providers
        infer_box = QtWidgets.QGroupBox("Inference & Providers")
        infer_form = QtWidgets.QFormLayout(infer_box)
        infer_form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

        self._provider_combo = QtWidgets.QComboBox()
        self._provider_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._provider_combo.setMinimumContentsLength(8)
        for label, key in _PROVIDER_OPTIONS:
            self._provider_combo.addItem(label, key)
        infer_form.addRow("Execution Provider:", self._provider_combo)

        self._gpu_id_spin = QtWidgets.QSpinBox()
        self._gpu_id_spin.setRange(0, 7)
        infer_form.addRow("GPU Device ID:", self._gpu_id_spin)

        self._intra_threads_spin = QtWidgets.QSpinBox()
        self._intra_threads_spin.setRange(0, 32)
        self._intra_threads_spin.setSpecialValueText("Auto")
        infer_form.addRow("ONNX Intra-Op Threads:", self._intra_threads_spin)

        self._inter_threads_spin = QtWidgets.QSpinBox()
        self._inter_threads_spin.setRange(0, 16)
        self._inter_threads_spin.setSpecialValueText("Auto")
        infer_form.addRow("ONNX Inter-Op Threads:", self._inter_threads_spin)
        content_layout.addWidget(infer_box)

        # Group 2: Video Decoding & Playback
        decode_box = QtWidgets.QGroupBox("Video Decoding & Playback")
        decode_form = QtWidgets.QFormLayout(decode_box)
        decode_form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

        self._decoder_combo = QtWidgets.QComboBox()
        self._decoder_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._decoder_combo.setMinimumContentsLength(8)
        for label, key in _DECODER_OPTIONS:
            self._decoder_combo.addItem(label, key)
        decode_form.addRow("Video Decoder:", self._decoder_combo)

        self._cv_threads_spin = QtWidgets.QSpinBox()
        self._cv_threads_spin.setRange(0, 16)
        self._cv_threads_spin.setSpecialValueText("Auto")
        decode_form.addRow("OpenCV Decode Threads:", self._cv_threads_spin)

        self._max_handles_spin = QtWidgets.QSpinBox()
        self._max_handles_spin.setRange(2, 16)
        decode_form.addRow("Max Open Video Decoders:", self._max_handles_spin)

        self._audio_default_cb = QtWidgets.QCheckBox("Enable audio by default")
        decode_form.addRow("", self._audio_default_cb)
        content_layout.addWidget(decode_box)

        # Group 3: Thumbnails & Media Bin
        media_box = QtWidgets.QGroupBox("Thumbnails & Media Bin")
        media_form = QtWidgets.QFormLayout(media_box)
        media_form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

        self._thumb_quality_spin = QtWidgets.QSpinBox()
        self._thumb_quality_spin.setRange(50, 95)
        self._thumb_quality_spin.setSuffix("%")
        media_form.addRow("Thumbnail JPEG Quality:", self._thumb_quality_spin)

        self._thumb_queue_spin = QtWidgets.QSpinBox()
        self._thumb_queue_spin.setRange(8, 256)
        media_form.addRow("Max Thumbnail Queue:", self._thumb_queue_spin)

        self._max_zoom_frames_spin = QtWidgets.QSpinBox()
        self._max_zoom_frames_spin.setRange(5, 300)
        self._max_zoom_frames_spin.setSuffix(" f")
        self._max_zoom_frames_spin.setToolTip(
            "Target number of frames visible across the timeline at maximum zoom"
        )
        media_form.addRow("Max Zoom Visible Frames:", self._max_zoom_frames_spin)

        self._image_dur_spin = QtWidgets.QDoubleSpinBox()
        self._image_dur_spin.setRange(0.1, 60.0)
        self._image_dur_spin.setSingleStep(0.5)
        self._image_dur_spin.setDecimals(1)
        self._image_dur_spin.setSuffix(" s")
        media_form.addRow("Default Image Duration:", self._image_dur_spin)

        self._show_labels_cb = QtWidgets.QCheckBox("Show filenames under media cards")
        media_form.addRow("", self._show_labels_cb)

        self._confirm_trash_cb = QtWidgets.QCheckBox(
            "Confirm before deleting to recycle bin"
        )
        media_form.addRow("", self._confirm_trash_cb)
        content_layout.addWidget(media_box)

        # Group 4: Output & Storage
        output_box = QtWidgets.QGroupBox("Output & Storage")
        output_form = QtWidgets.QFormLayout(output_box)
        output_form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

        output_dir_row = QtWidgets.QHBoxLayout()
        self._output_dir_edit = QtWidgets.QLineEdit()
        self._output_dir_edit.setPlaceholderText(str(get_recordings_dir()))
        self._output_dir_edit.setToolTip(
            "Default folder for exported videos and saved frame screenshots. "
            "Leave blank to use the project-root recordings/ folder."
        )
        browse_out_btn = QtWidgets.QPushButton("...")
        browse_out_btn.setFixedWidth(28)
        browse_out_btn.setToolTip("Choose default output folder")
        browse_out_btn.clicked.connect(self._on_browse_output_dir)

        reset_out_btn = QtWidgets.QPushButton("Reset")
        reset_out_btn.setToolTip("Reset to project-root recordings/ folder")
        reset_out_btn.clicked.connect(self._output_dir_edit.clear)

        output_dir_row.addWidget(self._output_dir_edit, stretch=1)
        output_dir_row.addWidget(browse_out_btn)
        output_dir_row.addWidget(reset_out_btn)
        output_form.addRow("Default Output Folder:", output_dir_row)
        content_layout.addWidget(output_box)
        content_layout.addStretch(1)

        scroll_area.setWidget(content)
        outer_layout.addWidget(scroll_area, stretch=1)

        # Footer action bar
        footer_row = QtWidgets.QHBoxLayout()
        reset_btn = QtWidgets.QPushButton("Reset Defaults")
        reset_btn.clicked.connect(self._on_reset_defaults)
        footer_row.addWidget(reset_btn)
        footer_row.addStretch(1)

        apply_btn = QtWidgets.QPushButton("Apply Settings")
        apply_btn.clicked.connect(self._on_apply_clicked)
        footer_row.addWidget(apply_btn)
        outer_layout.addLayout(footer_row)

    def set_settings(self, app_settings: AppSettings) -> None:
        """Populate every control from ``app_settings``."""
        self._select_combo_data(self._provider_combo, app_settings.execution_provider)
        self._gpu_id_spin.setValue(app_settings.gpu_id)
        self._intra_threads_spin.setValue(app_settings.ort_intra_op_threads)
        self._inter_threads_spin.setValue(app_settings.ort_inter_op_threads)

        self._select_combo_data(self._decoder_combo, app_settings.video_decoder_backend)
        self._cv_threads_spin.setValue(app_settings.opencv_decode_threads)
        self._max_handles_spin.setValue(app_settings.max_open_video_handles)
        self._audio_default_cb.setChecked(app_settings.audio_enabled_by_default)

        self._thumb_quality_spin.setValue(app_settings.thumbnail_jpeg_quality)
        self._thumb_queue_spin.setValue(app_settings.thumbnail_max_queue)
        self._max_zoom_frames_spin.setValue(
            app_settings.timeline_max_zoom_visible_frames
        )
        self._image_dur_spin.setValue(app_settings.default_image_duration_sec)
        self._show_labels_cb.setChecked(app_settings.show_media_card_labels)
        self._confirm_trash_cb.setChecked(app_settings.confirm_delete_to_trash)
        self._output_dir_edit.setText(app_settings.default_output_dir)

    def current_settings(self) -> AppSettings:
        """Collect current form values into a validated ``AppSettings`` model."""
        return AppSettings(
            execution_provider=self._provider_combo.currentData(),
            gpu_id=int(self._gpu_id_spin.value()),
            ort_intra_op_threads=int(self._intra_threads_spin.value()),
            ort_inter_op_threads=int(self._inter_threads_spin.value()),
            video_decoder_backend=self._decoder_combo.currentData(),
            opencv_decode_threads=int(self._cv_threads_spin.value()),
            max_open_video_handles=int(self._max_handles_spin.value()),
            thumbnail_jpeg_quality=int(self._thumb_quality_spin.value()),
            thumbnail_max_queue=int(self._thumb_queue_spin.value()),
            timeline_max_zoom_visible_frames=int(self._max_zoom_frames_spin.value()),
            default_image_duration_sec=float(self._image_dur_spin.value()),
            audio_enabled_by_default=self._audio_default_cb.isChecked(),
            confirm_delete_to_trash=self._confirm_trash_cb.isChecked(),
            show_media_card_labels=self._show_labels_cb.isChecked(),
            default_output_dir=self._output_dir_edit.text().strip(),
        )

    def _on_browse_output_dir(self) -> None:
        start_dir = self._output_dir_edit.text().strip() or str(get_recordings_dir())
        chosen = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Select Default Output Folder", start_dir
        )
        if chosen:
            self._output_dir_edit.setText(chosen)

    def _on_apply_clicked(self) -> None:
        self.settings_applied.emit(self.current_settings())

    def _on_reset_defaults(self) -> None:
        defaults = AppSettings(
            execution_provider="auto" if sys.platform == "darwin" else "cuda"
        )
        self.set_settings(defaults)
        self.settings_applied.emit(defaults)

    @staticmethod
    def _select_combo_data(combo: QtWidgets.QComboBox, target_value: str) -> None:
        for idx in range(combo.count()):
            if combo.itemData(idx) == target_value:
                combo.setCurrentIndex(idx)
                return
