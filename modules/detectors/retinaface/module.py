"""RetinaFace (det_10g.onnx) face and 5-point landmark detector module."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, ClassVar

import numpy as np

from app.engine.backends import (
    BackendRuntime,
    OnnxSessionHandle,
    dispose_session_handle,
    run_onnx_gpu_inputs_to_cpu,
    run_onnx_numpy,
)
from app.engine.contracts import (
    BaseModule,
    LoadedModelStats,
    ModuleSpec,
    ParamSpec,
    PipelineContext,
)
from app.engine.helpers.alignment import get_rotation_matrix_2d
from app.engine.helpers.alignment_gpu import rotate_tensor_gpu

from .helpers import (
    RETINAFACE_OUTPUT_NAMES,
    decode_retinaface_raw_candidates,
    filter_and_build_faces,
    letterbox_preprocess,
    pad_replicate_25pct,
    rotate_image_cpu,
)
from .models import DET_10G_ASSET
from .settings import MODULE_PARAMS, MODULE_SPEC

logger = logging.getLogger(__name__)


class RetinaFaceModule(BaseModule):
    """Detects faces and 5-point keypoints using ``model_assets/det_10g.onnx``."""

    spec: ClassVar[ModuleSpec] = MODULE_SPEC
    params: ClassVar[tuple[ParamSpec, ...]] = MODULE_PARAMS

    def __init__(self) -> None:
        self._handle: OnnxSessionHandle | None = None
        self._anchor_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._gpu_canvas_cache: dict[tuple[int, str], Any] = {}

    def load(self, runtime: BackendRuntime) -> None:
        """Load ``det_10g.onnx`` through ``BackendRuntime``."""
        try:
            self._handle = runtime.load_onnx_model(
                DET_10G_ASSET, self.spec.supported_backends
            )
        except FileNotFoundError as exc:
            logger.warning("%s; RetinaFace will pass frames through.", exc)
            self._handle = None
        except Exception as exc:
            logger.warning("Failed to initialize RetinaFace session: %s", exc)
            self._handle = None

    def unload(self) -> None:
        """Release the ONNX session handle, cached anchor grids, and GPU canvas."""
        handle = self._handle
        self._handle = None
        dispose_session_handle(handle)
        self._anchor_cache.clear()
        self._gpu_canvas_cache.clear()

    def get_runtime_stats(self) -> list[LoadedModelStats]:
        """Report RetinaFace residency and VRAM usage to the VRAM monitor popup."""
        handle = self._handle
        if handle is None:
            return []
        return [
            LoadedModelStats(
                module_id=self.spec.id,
                module_name=self.spec.name,
                model_name=DET_10G_ASSET.cache_key,
                provider=handle.active_provider,
                precision=handle.active_precision,
                uses_cuda_graph=handle.uses_cuda_graph,
                estimated_vram_mb=handle.estimated_vram_mb,
                load_seconds=handle.load_seconds,
            )
        ]

    def _get_gpu_canvas(self, target_size: int, device: Any) -> Any:
        import torch

        key = (int(target_size), str(device))
        canvas = self._gpu_canvas_cache.get(key)
        if canvas is None:
            canvas = torch.empty(
                (1, 3, target_size, target_size), dtype=torch.float32, device=device
            )
            self._gpu_canvas_cache[key] = canvas
        return canvas

    def _run_pass_gpu(
        self,
        handle: OnnxSessionHandle,
        frame_gpu_chw: Any,
        *,
        target_size: int,
        score_threshold: float,
        orig_height: int,
        orig_width: int,
        pad_x: int = 0,
        pad_y: int = 0,
        rotation_angle: int = 0,
        inv_rot_matrix: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        import torch
        import torch.nn.functional as F

        frame_height = int(frame_gpu_chw.shape[-2])
        frame_width = int(frame_gpu_chw.shape[-1])
        aspect_ratio = frame_height / float(max(1, frame_width))
        if aspect_ratio > 1.0:
            resized_height = target_size
            resized_width = max(
                1, min(target_size, int(round(target_size / aspect_ratio)))
            )
        else:
            resized_width = target_size
            resized_height = max(
                1, min(target_size, int(round(target_size * aspect_ratio)))
            )

        scale_x = resized_width / float(max(1, frame_width))
        scale_y = resized_height / float(max(1, frame_height))

        with torch.no_grad():
            if resized_height == frame_height and resized_width == frame_width:
                resized_f = frame_gpu_chw.unsqueeze(0).float()
            else:
                try:
                    from torchvision.transforms import v2

                    resized_u8 = v2.functional.resize(
                        frame_gpu_chw,
                        [resized_height, resized_width],
                        interpolation=v2.InterpolationMode.BILINEAR,
                        antialias=True,
                    )
                    resized_f = resized_u8.unsqueeze(0).float()
                except Exception:
                    resized_f = F.interpolate(
                        frame_gpu_chw.unsqueeze(0).float(),
                        size=(resized_height, resized_width),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )

            # Cast resized region before copying into reusable zero-padded canvas.
            canvas = self._get_gpu_canvas(target_size, frame_gpu_chw.device)
            canvas.zero_()
            canvas[:, :, :resized_height, :resized_width].copy_(resized_f)
            canvas.sub_(127.5).div_(128.0)

        input_name = handle.input_names[0] if handle.input_names else "input.1"
        raw_outputs = run_onnx_gpu_inputs_to_cpu(
            handle, {input_name: canvas}, RETINAFACE_OUTPUT_NAMES
        )
        boxes, kps, scores = decode_retinaface_raw_candidates(
            raw_outputs,
            target_size=target_size,
            scale_x=scale_x,
            scale_y=scale_y,
            score_threshold=score_threshold,
            anchor_cache=self._anchor_cache,
            pad_x=pad_x,
            pad_y=pad_y,
            rotation_angle=rotation_angle,
            inv_rot_matrix=inv_rot_matrix,
            orig_width=orig_width,
            orig_height=orig_height,
        )
        return boxes, kps, scores, resized_height

    def _run_pass_cpu(
        self,
        handle: OnnxSessionHandle,
        image_rgb: np.ndarray,
        *,
        target_size: int,
        score_threshold: float,
        orig_height: int,
        orig_width: int,
        pad_x: int = 0,
        pad_y: int = 0,
        rotation_angle: int = 0,
        inv_rot_matrix: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        input_name = handle.input_names[0] if handle.input_names else "input.1"
        input_batch, scale_x, scale_y, resized_h = letterbox_preprocess(
            image_rgb, target_size
        )
        raw_outputs = run_onnx_numpy(
            handle, {input_name: input_batch}, RETINAFACE_OUTPUT_NAMES
        )
        boxes, kps, scores = decode_retinaface_raw_candidates(
            raw_outputs,
            target_size=target_size,
            scale_x=scale_x,
            scale_y=scale_y,
            score_threshold=score_threshold,
            anchor_cache=self._anchor_cache,
            pad_x=pad_x,
            pad_y=pad_y,
            rotation_angle=rotation_angle,
            inv_rot_matrix=inv_rot_matrix,
            orig_width=orig_width,
            orig_height=orig_height,
        )
        return boxes, kps, scores, resized_h

    def process(
        self, context: PipelineContext, param_values: Mapping[str, Any]
    ) -> PipelineContext:
        """Run RetinaFace inference and populate ``context.faces``."""
        handle = self._handle
        if handle is None:
            context.faces = []
            return context

        target_size = int(param_values["input_size"])
        score_threshold = float(param_values["score_threshold"])
        max_faces = int(param_values["max_faces"])
        nms_iou_threshold = float(param_values["nms_iou_threshold"])
        use_keypoint_nms = bool(param_values["keypoint_aware_nms"])
        auto_rotation = bool(param_values["auto_rotation"])
        min_face_pixels = int(param_values["min_face_pixels"])
        pad_retry = bool(param_values["large_face_pad_retry"])

        orig_h, orig_w = context.frame_rgb.shape[:2]
        angles = (0, 90, 180, 270) if auto_rotation else (0,)
        use_gpu = context.frame_gpu_chw is not None and handle.device_type == "cuda"

        all_boxes_list: list[np.ndarray] = []
        all_kps_list: list[np.ndarray] = []
        all_scores_list: list[np.ndarray] = []
        base_resized_h = 0

        for angle in angles:
            inv_rot_m: np.ndarray | None = None
            if angle != 0:
                inv_rot_m, _rw, _rh = get_rotation_matrix_2d(orig_w, orig_h, angle)

            if use_gpu:
                rot_tensor = (
                    rotate_tensor_gpu(context.frame_gpu_chw, angle)
                    if angle != 0
                    else context.frame_gpu_chw
                )
                boxes, kps, scores, resized_h = self._run_pass_gpu(
                    handle,
                    rot_tensor,
                    target_size=target_size,
                    score_threshold=score_threshold,
                    orig_height=orig_h,
                    orig_width=orig_w,
                    rotation_angle=angle,
                    inv_rot_matrix=inv_rot_m,
                )
            else:
                rot_img = (
                    rotate_image_cpu(context.frame_rgb, angle)
                    if angle != 0
                    else context.frame_rgb
                )
                boxes, kps, scores, resized_h = self._run_pass_cpu(
                    handle,
                    rot_img,
                    target_size=target_size,
                    score_threshold=score_threshold,
                    orig_height=orig_h,
                    orig_width=orig_w,
                    rotation_angle=angle,
                    inv_rot_matrix=inv_rot_m,
                )

            if angle == 0:
                base_resized_h = resized_h
            if boxes.shape[0] > 0:
                all_boxes_list.append(boxes)
                all_kps_list.append(kps)
                all_scores_list.append(scores)

        # Retry with 25% replicate border padding for tight close-up portraits.
        if not all_boxes_list and pad_retry and base_resized_h >= 400:
            if use_gpu:
                import torch.nn.functional as F

                pad_y = max(1, int(round(orig_h * 0.25)))
                pad_x = max(1, int(round(orig_w * 0.25)))
                padded_gpu = F.pad(
                    context.frame_gpu_chw.unsqueeze(0),
                    (pad_x, pad_x, pad_y, pad_y),
                    mode="replicate",
                ).squeeze(0)
                boxes, kps, scores, _ = self._run_pass_gpu(
                    handle,
                    padded_gpu,
                    target_size=target_size,
                    score_threshold=score_threshold,
                    orig_height=orig_h,
                    orig_width=orig_w,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
            else:
                padded_rgb, pad_x, pad_y = pad_replicate_25pct(context.frame_rgb)
                boxes, kps, scores, _ = self._run_pass_cpu(
                    handle,
                    padded_rgb,
                    target_size=target_size,
                    score_threshold=score_threshold,
                    orig_height=orig_h,
                    orig_width=orig_w,
                    pad_x=pad_x,
                    pad_y=pad_y,
                )
            if boxes.shape[0] > 0:
                all_boxes_list.append(boxes)
                all_kps_list.append(kps)
                all_scores_list.append(scores)

        if not all_boxes_list:
            context.faces = []
            return context

        merged_boxes = np.concatenate(all_boxes_list, axis=0)
        merged_kps = np.concatenate(all_kps_list, axis=0)
        merged_scores = np.concatenate(all_scores_list, axis=0)

        context.faces = filter_and_build_faces(
            merged_boxes,
            merged_kps,
            merged_scores,
            frame_height=orig_h,
            frame_width=orig_w,
            nms_iou_threshold=nms_iou_threshold,
            max_faces=max_faces,
            use_keypoint_nms=use_keypoint_nms,
            min_face_pixels=min_face_pixels,
        )
        return context
