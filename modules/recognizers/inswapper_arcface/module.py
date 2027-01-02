"""Inswapper ArcFace (w600k_r50.onnx) 512-D face embedding extractor module."""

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
from app.engine.helpers.alignment import calc_face_yaw_pitch
from app.engine.helpers.alignment_gpu import warp_face_by_landmark_5_gpu
from app.engine.helpers.embedding import l2_normalize

from .helpers import prepare_arcface_batch
from .models import W600K_R50_ASSET
from .settings import MODULE_PARAMS, MODULE_SPEC

logger = logging.getLogger(__name__)


class InswapperArcFaceModule(BaseModule):
    """Computes L2-normalized 512-D ArcFace identity embeddings per detected face."""

    spec: ClassVar[ModuleSpec] = MODULE_SPEC
    params: ClassVar[tuple[ParamSpec, ...]] = MODULE_PARAMS

    def __init__(self) -> None:
        self._handle: OnnxSessionHandle | None = None

    def load(self, runtime: BackendRuntime) -> None:
        """Load ``w600k_r50.onnx`` via ``BackendRuntime``."""
        try:
            self._handle = runtime.load_onnx_model(
                W600K_R50_ASSET, self.spec.supported_backends
            )
        except FileNotFoundError as exc:
            logger.warning("%s; ArcFace recognizer will pass frames through.", exc)
            self._handle = None
        except Exception as exc:
            logger.warning("Failed to initialize InswapperArcFace session: %s", exc)
            self._handle = None

    def unload(self) -> None:
        """Release the ONNX session handle safely."""
        handle = self._handle
        self._handle = None
        dispose_session_handle(handle)

    def get_runtime_stats(self) -> list[LoadedModelStats]:
        """Report ArcFace residency and VRAM usage to the VRAM monitor popup."""
        handle = self._handle
        if handle is None:
            return []
        return [
            LoadedModelStats(
                module_id=self.spec.id,
                module_name=self.spec.name,
                model_name=W600K_R50_ASSET.cache_key,
                provider=handle.active_provider,
                precision=handle.active_precision,
                uses_cuda_graph=handle.uses_cuda_graph,
                estimated_vram_mb=handle.estimated_vram_mb,
                load_seconds=handle.load_seconds,
            )
        ]

    @staticmethod
    def _resolve_template_mode(landmarks_5: np.ndarray, alignment_mode: str) -> str:
        if alignment_mode == "Opal":
            return "arcface112"
        if alignment_mode == "Optimal":
            return "arcfacemap"
        yaw_deg, _ = calc_face_yaw_pitch(landmarks_5)
        return "arcfacemap" if abs(yaw_deg) > 45.0 else "arcface112"

    def extract_embedding(
        self,
        frame_rgb: np.ndarray,
        landmarks_5: np.ndarray,
        alignment_mode: str = "Auto",
    ) -> np.ndarray | None:
        """Extract one L2-normalized 512-D float32 embedding from ``frame_rgb``."""
        handle = self._handle
        if handle is None:
            return None
        try:
            batch = prepare_arcface_batch(frame_rgb, landmarks_5, alignment_mode)
        except ValueError as exc:
            logger.debug("Skipping ArcFace embedding due to alignment error: %s", exc)
            return None

        input_name = handle.input_names[0] if handle.input_names else "input.1"
        outputs = run_onnx_numpy(handle, {input_name: batch})
        if not outputs:
            return None
        return l2_normalize(np.asarray(outputs[0], dtype=np.float32).reshape(-1))

    def _extract_embedding_gpu(
        self,
        handle: OnnxSessionHandle,
        frame_gpu_chw: Any,
        landmarks_5: np.ndarray,
        alignment_mode: str,
    ) -> np.ndarray | None:
        import torch

        template_mode = self._resolve_template_mode(landmarks_5, alignment_mode)
        try:
            warped_f, _ = warp_face_by_landmark_5_gpu(
                frame_gpu_chw,
                landmarks_5,
                image_size=112,
                mode=template_mode,
                padding_mode="zeros",
                return_float=True,
            )
        except ValueError as exc:
            logger.debug("Skipping GPU ArcFace embedding due to alignment error: %s", exc)
            return None

        with torch.no_grad():
            batch_gpu = warped_f.sub_(127.5).div_(127.5).unsqueeze(0).contiguous()

        input_name = handle.input_names[0] if handle.input_names else "input.1"
        outputs = run_onnx_gpu_inputs_to_cpu(handle, {input_name: batch_gpu})
        if not outputs:
            return None
        return l2_normalize(np.asarray(outputs[0], dtype=np.float32).reshape(-1))

    def process(
        self, context: PipelineContext, param_values: Mapping[str, Any]
    ) -> PipelineContext:
        """Populate ``face.embedding`` for every detected face with 5-pt landmarks."""
        handle = self._handle
        if handle is None or not context.faces:
            return context

        alignment_mode = str(param_values["alignment_mode"])
        use_gpu = context.frame_gpu_chw is not None and handle.device_type == "cuda"

        for face in context.faces:
            if face.landmarks_5 is None:
                continue
            if use_gpu:
                face.embedding = self._extract_embedding_gpu(
                    handle, context.frame_gpu_chw, face.landmarks_5, alignment_mode
                )
            else:
                face.embedding = self.extract_embedding(
                    context.frame_rgb, face.landmarks_5, alignment_mode=alignment_mode
                )
        return context
