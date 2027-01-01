"""RetinaFace (det_10g.onnx) face and 5-point landmark detector module."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from app.engine.backends import BackendRuntime
from app.engine.contracts import (
    BaseModule,
    ChoiceParam,
    DetectedFaceData,
    FloatParam,
    IntParam,
    ModelAsset,
    ModuleSpec,
    ParamSpec,
    PipelineContext,
)

logger = logging.getLogger(__name__)

# Explicit ONNX output tensor order for det_10g.onnx across strides (8, 16, 32).
_RETINAFACE_OUTPUT_NAMES: list[str] = [
    "448",
    "471",
    "494",
    "451",
    "474",
    "497",
    "454",
    "477",
    "500",
]
_FEATURE_STRIDES: tuple[int, int, int] = (8, 16, 32)
_ANCHORS_PER_CELL = 2


def _letterbox_preprocess(
    frame_rgb: np.ndarray, target_size: int
) -> tuple[np.ndarray, float, float]:
    """Resize RGB frame preserving aspect ratio, zero-pad bottom/right, and normalize."""
    import cv2

    frame_height, frame_width = frame_rgb.shape[:2]
    aspect_ratio = frame_height / float(max(1, frame_width))
    if aspect_ratio > 1.0:
        resized_height = target_size
        resized_width = max(1, min(target_size, int(round(target_size / aspect_ratio))))
    else:
        resized_width = target_size
        resized_height = max(
            1, min(target_size, int(round(target_size * aspect_ratio)))
        )

    scale_x = resized_width / float(max(1, frame_width))
    scale_y = resized_height / float(max(1, frame_height))

    resized_rgb = cv2.resize(
        frame_rgb, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    canvas: np.ndarray = np.zeros((target_size, target_size, 3), dtype=np.float32)
    canvas[:resized_height, :resized_width, :] = resized_rgb.astype(np.float32)

    # RetinaFace det_10g expects RGB normalized to [-1.0, 1.0] in NCHW layout.
    normalized_hwc = (canvas - 127.5) / 128.0
    input_batch = np.ascontiguousarray(
        np.transpose(normalized_hwc, (2, 0, 1))[np.newaxis, ...]
    )
    return input_batch, scale_x, scale_y


def _greedy_nms_xyxy(
    boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float
) -> list[int]:
    """Pure NumPy greedy Non-Maximum Suppression returning kept indices."""
    if boxes_xyxy.shape[0] == 0:
        return []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    box_areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)

    order = np.argsort(scores)[::-1]
    kept_indices: list[int] = []

    while order.size > 0:
        best_idx = int(order[0])
        kept_indices.append(best_idx)
        if order.size == 1:
            break

        rest_indices = order[1:]
        inter_x1 = np.maximum(x1[best_idx], x1[rest_indices])
        inter_y1 = np.maximum(y1[best_idx], y1[rest_indices])
        inter_x2 = np.minimum(x2[best_idx], x2[rest_indices])
        inter_y2 = np.minimum(y2[best_idx], y2[rest_indices])

        inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(
            0.0, inter_y2 - inter_y1
        )
        union_area = box_areas[best_idx] + box_areas[rest_indices] - inter_area
        iou_values = inter_area / np.maximum(union_area, 1e-6)
        order = rest_indices[iou_values <= iou_threshold]

    return kept_indices


class RetinaFaceModule(BaseModule):
    """Detects faces and 5-point keypoints using ``model_assets/det_10g.onnx``."""

    spec: ClassVar[ModuleSpec] = ModuleSpec(
        id="retinaface",
        name="RetinaFace (det_10g)",
        category="Detection",
        scope="global",
        requires=("frame",),
        provides=("faces", "landmarks_5"),
        supported_backends=(
            "trt_rtx",
            "tensorrt",
            "onnx_cuda",
            "onnx_coreml",
            "onnx_cpu",
        ),
        assets=(
            ModelAsset(
                relative_path="det_10g.onnx",
                download_url=(
                    "https://github.com/visomaster/visomaster-assets/releases/"
                    "download/v0.1.0/det_10g.onnx"
                ),
                sha256="5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
            ),
        ),
        version="1.0.0",
    )

    params: ClassVar[tuple[ParamSpec, ...]] = (
        FloatParam(
            key="score_threshold",
            label="Confidence Threshold",
            default=0.5,
            min_value=0.1,
            max_value=0.95,
            step=0.05,
            tooltip="Minimum detection confidence score required to keep a face.",
        ),
        ChoiceParam(
            key="input_size",
            label="Detector Size",
            default="640",
            choices=("512", "640"),
            tooltip="Square inference resolution (640 is more accurate on small faces).",
        ),
        IntParam(
            key="max_faces",
            label="Max Faces",
            default=5,
            min_value=1,
            max_value=20,
            step=1,
            tooltip="Maximum number of top-scoring faces returned per frame.",
        ),
        FloatParam(
            key="nms_iou_threshold",
            label="NMS IoU Threshold",
            default=0.4,
            min_value=0.1,
            max_value=0.9,
            step=0.05,
            tooltip="Overlap threshold for suppressing duplicate face boxes.",
        ),
    )

    def __init__(self) -> None:
        self._ort_session: Any = None
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}

    def load(self, runtime: BackendRuntime) -> None:
        """Create the ONNX Runtime session if ``det_10g.onnx`` is present."""
        model_path = runtime.resolve_asset_path(self.spec.assets[0].relative_path)
        if not model_path.is_file():
            logger.warning(
                "RetinaFace weight file missing at %s; detector will pass frames through.",
                model_path,
            )
            self._ort_session = None
            return

        try:
            self._ort_session = runtime.create_onnx_session(
                model_path, self.spec.supported_backends
            )
        except Exception as exc:
            logger.warning("Failed to initialize RetinaFace session: %s", exc)
            self._ort_session = None

    def unload(self) -> None:
        """Release the ONNX session and cached anchor grids."""
        self._ort_session = None
        self._anchor_cache.clear()

    def _get_anchor_centers(
        self, grid_height: int, grid_width: int, stride: int
    ) -> np.ndarray:
        """Return cached ``(N, 2)`` anchor center coordinates for one feature stride."""
        cache_key = (grid_height, grid_width, stride)
        cached = self._anchor_cache.get(cache_key)
        if cached is not None:
            return cached

        row_grid, col_grid = np.mgrid[:grid_height, :grid_width]
        grid_coords = np.stack((col_grid, row_grid), axis=-1).astype(np.float32)
        centers = (grid_coords * float(stride)).reshape(-1, 2)
        tiled_centers = np.stack([centers] * _ANCHORS_PER_CELL, axis=1).reshape(-1, 2)
        self._anchor_cache[cache_key] = tiled_centers
        return tiled_centers

    def process(
        self, context: PipelineContext, param_values: Mapping[str, Any]
    ) -> PipelineContext:
        """Run RetinaFace inference and populate ``context.faces``."""
        if self._ort_session is None:
            context.faces = []
            return context

        target_size = int(param_values["input_size"])
        score_threshold = float(param_values["score_threshold"])
        max_faces = int(param_values["max_faces"])
        nms_iou_threshold = float(param_values["nms_iou_threshold"])

        input_batch, scale_x, scale_y = _letterbox_preprocess(
            context.frame_rgb, target_size
        )
        raw_outputs = self._ort_session.run(
            _RETINAFACE_OUTPUT_NAMES, {"input.1": input_batch}
        )

        collected_boxes: list[np.ndarray] = []
        collected_kps: list[np.ndarray] = []
        collected_scores: list[np.ndarray] = []
        stride_count = len(_FEATURE_STRIDES)

        for stride_idx, stride in enumerate(_FEATURE_STRIDES):
            stride_scores = np.asarray(
                raw_outputs[stride_idx], dtype=np.float32
            ).reshape(-1)
            keep_indices = np.where(stride_scores >= score_threshold)[0]
            if keep_indices.size == 0:
                continue

            # Filter BEFORE decoding anchors to avoid unnecessary math on ~16k candidates.
            grid_dim = target_size // stride
            anchor_centers = self._get_anchor_centers(grid_dim, grid_dim, stride)[
                keep_indices
            ]
            bbox_deltas = np.asarray(
                raw_outputs[stride_idx + stride_count], dtype=np.float32
            ).reshape(-1, 4)[keep_indices] * float(stride)
            kps_deltas = np.asarray(
                raw_outputs[stride_idx + stride_count * 2], dtype=np.float32
            ).reshape(-1, 5, 2)[keep_indices] * float(stride)

            decoded_boxes = np.stack(
                [
                    anchor_centers[:, 0] - bbox_deltas[:, 0],
                    anchor_centers[:, 1] - bbox_deltas[:, 1],
                    anchor_centers[:, 0] + bbox_deltas[:, 2],
                    anchor_centers[:, 1] + bbox_deltas[:, 3],
                ],
                axis=-1,
            )
            decoded_kps = anchor_centers[:, np.newaxis, :] + kps_deltas

            collected_boxes.append(decoded_boxes)
            collected_kps.append(decoded_kps)
            collected_scores.append(stride_scores[keep_indices])

        if not collected_boxes:
            context.faces = []
            return context

        all_boxes = np.concatenate(collected_boxes, axis=0)
        all_kps = np.concatenate(collected_kps, axis=0)
        all_scores = np.concatenate(collected_scores, axis=0)

        kept_indices = _greedy_nms_xyxy(all_boxes, all_scores, nms_iou_threshold)[
            :max_faces
        ]

        frame_height, frame_width = context.frame_rgb.shape[:2]
        detected_faces: list[DetectedFaceData] = []
        for idx in kept_indices:
            scaled_box = all_boxes[idx].copy()
            scaled_box[[0, 2]] = np.clip(scaled_box[[0, 2]] / scale_x, 0.0, frame_width)
            scaled_box[[1, 3]] = np.clip(
                scaled_box[[1, 3]] / scale_y, 0.0, frame_height
            )

            scaled_kps = all_kps[idx].copy()
            scaled_kps[:, 0] /= scale_x
            scaled_kps[:, 1] /= scale_y

            detected_faces.append(
                DetectedFaceData(
                    bbox_xyxy=scaled_box.astype(np.float32),
                    score=float(all_scores[idx]),
                    landmarks_5=scaled_kps.astype(np.float32),
                )
            )

        context.faces = detected_faces
        return context
