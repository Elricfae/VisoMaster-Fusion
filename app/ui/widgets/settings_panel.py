"""Global Settings dock panel backed by ``AppSettings`` in ``app_data.db``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from PySide6 import QtCore, QtWidgets

from app.core.models import AppSettings, ThemeTokens
from app.core.paths import get_recordings_dir
from app.engine.backends.devices import GpuDeviceInfo, list_available_gpus
from app.ui.widgets.responsive_layout import fit_spinbox_to_text
from app.ui.widgets.setting_controls import (
    ResetDefaultButton,
    configure_compact_spinbox,
    wrap_with_reset_button,
)

_PROVIDER_OPTIONS: tuple[tuple[str, str], ...] = (
    ("Auto (Fastest Available)", "auto"),
    ("TensorRT-RTX", "trt_rtx"),
    ("TensorRT", "tensorrt"),
    ("CUDA", "cuda"),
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
        available_providers: Sequence[tuple[str, str]] | None = None,
        available_gpus: Sequence[GpuDeviceInfo] | None = None,
        theme_tokens: ThemeTokens | None = None,
        parent: QtWidgets.QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._defaults = AppSettings()
        self._tokens = theme_tokens or ThemeTokens()
        self._provider_options: tuple[tuple[str, str], ...] = (
            tuple(available_providers)
            if available_providers
            else _PROVIDER_OPTIONS
        )
        self._gpu_devices: tuple[GpuDeviceInfo, ...] = (
            tuple(available_gpus)
            if available_gpus
            else tuple(list_available_gpus())
        )
        self._reset_buttons: list[ResetDefaultButton] = []
        self._sync_reset_callbacks: list[Callable[[], None]] = []
        self._spinbox_specs: list[tuple[QtWidgets.QAbstractSpinBox, str, str]] = []
        self._build_ui()
        self.set_settings(initial_settings or AppSettings())

    def apply_theme_tokens(self, tokens: ThemeTokens) -> None:
        """Re-tint reset icons and refit compact spinboxes on theme changes."""
        self._tokens = tokens
        for reset_btn in self._reset_buttons:
            reset_btn.apply_theme_tokens(tokens)
        for spinbox, sample_text, min_sample in self._spinbox_specs:
            fit_spinbox_to_text(spinbox, sample_text, min_sample=min_sample)

    def _register_spinbox(
        self,
        spinbox: QtWidgets.QAbstractSpinBox,
        sample_text: str,
        *,
        min_sample: str = "000",
    ) -> None:
        configure_compact_spinbox(spinbox, sample_text, min_sample=min_sample)
        self._spinbox_specs.append((spinbox, sample_text, min_sample))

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
    ) -> Callable[[], None]:
        """Add a form row with a right-aligned ``ResetDefaultButton`` and return its sync hook."""
        reset_btn = ResetDefaultButton(default_label, self._tokens, self)

        def sync_state(*_ignored: object) -> None:
            reset_btn.set_modified(is_modified_fn())

        def on_reset(_checked: bool = False) -> None:
            reset_fn()
            sync_state()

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
        return sync_state

    def _sync_all_reset_buttons(self) -> None:
        for sync_fn in self._sync_reset_callbacks:
            sync_fn()

    def _build_ui(self) -> None:
        """Build scrollable grouped settings forms and Apply/Reset buttons."""
        defaults = self._defaults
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
        for label, key in self._provider_options:
            self._provider_combo.addItem(label, key)
        provider_default_label = next(
            (lbl for lbl, key in self._provider_options if key == defaults.execution_provider),
            defaults.execution_provider,
        )
        sync_provider = self._add_resettable_row(
            infer_form,
            "Execution Provider:",
            self._provider_combo,
            default_label=provider_default_label,
            is_modified_fn=lambda: self._provider_combo.currentData()
            != defaults.execution_provider,
            reset_fn=lambda: self._select_combo_data(
                self._provider_combo, defaults.execution_provider
            ),
        )
        self._provider_combo.currentIndexChanged.connect(sync_provider)

        self._gpu_combo = QtWidgets.QComboBox()
        self._gpu_combo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._gpu_combo.setMinimumContentsLength(10)
        for gpu in self._gpu_devices:
            self._gpu_combo.addItem(gpu.label, gpu.device_id)
        gpu_default_label = next(
            (gpu.label for gpu in self._gpu_devices if gpu.device_id == defaults.gpu_id),
            f"GPU {defaults.gpu_id}",
        )
        sync_gpu = self._add_resettable_row(
            infer_form,
            "GPU Device:",
            self._gpu_combo,
            default_label=gpu_default_label,
            is_modified_fn=lambda: (
                int(self._gpu_combo.currentData())
                if self._gpu_combo.currentData() is not None
                else 0
            )
            != defaults.gpu_id,
            reset_fn=lambda: self._select_combo_data(self._gpu_combo, defaults.gpu_id),
        )
        self._gpu_combo.currentIndexChanged.connect(sync_gpu)

        self._intra_threads_spin = QtWidgets.QSpinBox()
        self._intra_threads_spin.setRange(0, 32)
        self._intra_threads_spin.setSpecialValueText("Auto")
        self._register_spinbox(self._intra_threads_spin, "Auto", min_sample="Auto")
        sync_intra = self._add_resettable_row(
            infer_form,
            "ONNX Intra-Op Threads:",
            self._intra_threads_spin,
            default_label="Auto",
            is_modified_fn=lambda: self._intra_threads_spin.value()
            != defaults.ort_intra_op_threads,
            reset_fn=lambda: self._intra_threads_spin.setValue(
                defaults.ort_intra_op_threads
            ),
            stretch_control=False,
        )
        self._intra_threads_spin.valueChanged.connect(sync_intra)

        self._inter_threads_spin = QtWidgets.QSpinBox()
        self._inter_threads_spin.setRange(0, 16)
        self._inter_threads_spin.setSpecialValueText("Auto")
        self._register_spinbox(self._inter_threads_spin, "Auto", min_sample="Auto")
        sync_inter = self._add_resettable_row(
            infer_form,
            "ONNX Inter-Op Threads:",
            self._inter_threads_spin,
            default_label="Auto",
            is_modified_fn=lambda: self._inter_threads_spin.value()
            != defaults.ort_inter_op_threads,
            reset_fn=lambda: self._inter_threads_spin.setValue(
                defaults.ort_inter_op_threads
            ),
            stretch_control=False,
        )
        self._inter_threads_spin.valueChanged.connect(sync_inter)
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
        decoder_default_label = next(
            (lbl for lbl, key in _DECODER_OPTIONS if key == defaults.video_decoder_backend),
            defaults.video_decoder_backend,
        )
        sync_decoder = self._add_resettable_row(
            decode_form,
            "Video Decoder:",
            self._decoder_combo,
            default_label=decoder_default_label,
            is_modified_fn=lambda: self._decoder_combo.currentData()
            != defaults.video_decoder_backend,
            reset_fn=lambda: self._select_combo_data(
                self._decoder_combo, defaults.video_decoder_backend
            ),
        )
        self._decoder_combo.currentIndexChanged.connect(sync_decoder)

        self._cv_threads_spin = QtWidgets.QSpinBox()
        self._cv_threads_spin.setRange(0, 16)
        self._cv_threads_spin.setSpecialValueText("Auto")
        self._register_spinbox(self._cv_threads_spin, "Auto", min_sample="Auto")
        sync_cv = self._add_resettable_row(
            decode_form,
            "OpenCV Decode Threads:",
            self._cv_threads_spin,
            default_label="Auto",
            is_modified_fn=lambda: self._cv_threads_spin.value()
            != defaults.opencv_decode_threads,
            reset_fn=lambda: self._cv_threads_spin.setValue(
                defaults.opencv_decode_threads
            ),
            stretch_control=False,
        )
        self._cv_threads_spin.valueChanged.connect(sync_cv)

        self._max_handles_spin = QtWidgets.QSpinBox()
        self._max_handles_spin.setRange(2, 16)
        self._register_spinbox(self._max_handles_spin, "16", min_sample="000")
        sync_handles = self._add_resettable_row(
            decode_form,
            "Max Open Video Decoders:",
            self._max_handles_spin,
            default_label=str(defaults.max_open_video_handles),
            is_modified_fn=lambda: self._max_handles_spin.value()
            != defaults.max_open_video_handles,
            reset_fn=lambda: self._max_handles_spin.setValue(
                defaults.max_open_video_handles
            ),
            stretch_control=False,
        )
        self._max_handles_spin.valueChanged.connect(sync_handles)

        self._audio_default_cb = QtWidgets.QCheckBox("Enable audio by default")
        sync_audio = self._add_resettable_row(
            decode_form,
            "",
            self._audio_default_cb,
            default_label="On" if defaults.audio_enabled_by_default else "Off",
            is_modified_fn=lambda: self._audio_default_cb.isChecked()
            != defaults.audio_enabled_by_default,
            reset_fn=lambda: self._audio_default_cb.setChecked(
                defaults.audio_enabled_by_default
            ),
            stretch_control=False,
        )
        self._audio_default_cb.toggled.connect(sync_audio)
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
        self._register_spinbox(self._thumb_quality_spin, "95%", min_sample="100%")
        sync_quality = self._add_resettable_row(
            media_form,
            "Thumbnail JPEG Quality:",
            self._thumb_quality_spin,
            default_label=f"{defaults.thumbnail_jpeg_quality}%",
            is_modified_fn=lambda: self._thumb_quality_spin.value()
            != defaults.thumbnail_jpeg_quality,
            reset_fn=lambda: self._thumb_quality_spin.setValue(
                defaults.thumbnail_jpeg_quality
            ),
            stretch_control=False,
        )
        self._thumb_quality_spin.valueChanged.connect(sync_quality)

        self._thumb_queue_spin = QtWidgets.QSpinBox()
        self._thumb_queue_spin.setRange(8, 256)
        self._register_spinbox(self._thumb_queue_spin, "256", min_sample="000")
        sync_queue = self._add_resettable_row(
            media_form,
            "Max Thumbnail Queue:",
            self._thumb_queue_spin,
            default_label=str(defaults.thumbnail_max_queue),
            is_modified_fn=lambda: self._thumb_queue_spin.value()
            != defaults.thumbnail_max_queue,
            reset_fn=lambda: self._thumb_queue_spin.setValue(
                defaults.thumbnail_max_queue
            ),
            stretch_control=False,
        )
        self._thumb_queue_spin.valueChanged.connect(sync_queue)

        self._max_zoom_frames_spin = QtWidgets.QSpinBox()
        self._max_zoom_frames_spin.setRange(5, 300)
        self._max_zoom_frames_spin.setSuffix(" f")
        self._max_zoom_frames_spin.setToolTip(
            "Target number of frames visible across the timeline at maximum zoom"
        )
        self._register_spinbox(
            self._max_zoom_frames_spin, "300 f", min_sample="300 f"
        )
        sync_zoom_frames = self._add_resettable_row(
            media_form,
            "Max Zoom Visible Frames:",
            self._max_zoom_frames_spin,
            default_label=f"{defaults.timeline_max_zoom_visible_frames} f",
            is_modified_fn=lambda: self._max_zoom_frames_spin.value()
            != defaults.timeline_max_zoom_visible_frames,
            reset_fn=lambda: self._max_zoom_frames_spin.setValue(
                defaults.timeline_max_zoom_visible_frames
            ),
            stretch_control=False,
        )
        self._max_zoom_frames_spin.valueChanged.connect(sync_zoom_frames)

        self._image_dur_spin = QtWidgets.QDoubleSpinBox()
        self._image_dur_spin.setRange(0.1, 60.0)
        self._image_dur_spin.setSingleStep(0.5)
        self._image_dur_spin.setDecimals(1)
        self._image_dur_spin.setSuffix(" s")
        self._register_spinbox(self._image_dur_spin, "60.0 s", min_sample="60.0 s")
        sync_img_dur = self._add_resettable_row(
            media_form,
            "Default Image Duration:",
            self._image_dur_spin,
            default_label=f"{defaults.default_image_duration_sec:.1f} s",
            is_modified_fn=lambda: abs(
                float(self._image_dur_spin.value())
                - float(defaults.default_image_duration_sec)
            )
            > 1e-6,
            reset_fn=lambda: self._image_dur_spin.setValue(
                defaults.default_image_duration_sec
            ),
            stretch_control=False,
        )
        self._image_dur_spin.valueChanged.connect(sync_img_dur)

        self._show_labels_cb = QtWidgets.QCheckBox("Show filenames under media cards")
        sync_labels = self._add_resettable_row(
            media_form,
            "",
            self._show_labels_cb,
            default_label="On" if defaults.show_media_card_labels else "Off",
            is_modified_fn=lambda: self._show_labels_cb.isChecked()
            != defaults.show_media_card_labels,
            reset_fn=lambda: self._show_labels_cb.setChecked(
                defaults.show_media_card_labels
            ),
            stretch_control=False,
        )
        self._show_labels_cb.toggled.connect(sync_labels)

        self._confirm_trash_cb = QtWidgets.QCheckBox(
            "Confirm before deleting to recycle bin"
        )
        sync_trash = self._add_resettable_row(
            media_form,
            "",
            self._confirm_trash_cb,
            default_label="On" if defaults.confirm_delete_to_trash else "Off",
            is_modified_fn=lambda: self._confirm_trash_cb.isChecked()
            != defaults.confirm_delete_to_trash,
            reset_fn=lambda: self._confirm_trash_cb.setChecked(
                defaults.confirm_delete_to_trash
            ),
            stretch_control=False,
        )
        self._confirm_trash_cb.toggled.connect(sync_trash)
        content_layout.addWidget(media_box)

        # Group 4: Output & Storage
        output_box = QtWidgets.QGroupBox("Output & Storage")
        output_form = QtWidgets.QFormLayout(output_box)
        output_form.setFieldGrowthPolicy(
            QtWidgets.QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow
        )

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

        sync_output_dir = self._add_resettable_row(
            output_form,
            "Default Output Folder:",
            self._output_dir_edit,
            default_label="recordings/",
            is_modified_fn=lambda: self._output_dir_edit.text().strip()
            != defaults.default_output_dir,
            reset_fn=self._output_dir_edit.clear,
            stretch_control=True,
            extra_widgets=(browse_out_btn,),
        )
        self._output_dir_edit.textChanged.connect(sync_output_dir)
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
        self._select_combo_data(self._gpu_combo, app_settings.gpu_id)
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
        self._sync_all_reset_buttons()

    def current_settings(self) -> AppSettings:
        """Collect current form values into a validated ``AppSettings`` model."""
        selected_gpu = self._gpu_combo.currentData()
        return AppSettings(
            execution_provider=self._provider_combo.currentData(),
            gpu_id=int(selected_gpu) if selected_gpu is not None else 0,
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
        defaults = AppSettings()
        self.set_settings(defaults)
        self.settings_applied.emit(defaults)

    @staticmethod
    def _select_combo_data(combo: QtWidgets.QComboBox, target_value: object) -> None:
        for idx in range(combo.count()):
            if combo.itemData(idx) == target_value:
                combo.setCurrentIndex(idx)
                return
        if combo.count() > 0:
            combo.setCurrentIndex(0)
