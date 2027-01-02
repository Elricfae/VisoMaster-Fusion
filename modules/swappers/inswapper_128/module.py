"""Inswapper 128 (inswapper_128.fp16.onnx) per-Person face swapper module."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any, ClassVar

import cv2
import numpy as np

from app.engine.backends import (
    BackendRuntime,
    OnnxSessionHandle,
    dispose_session_handle,
    run_onnx_batched_slices_gpu,
    run_onnx_numpy,
)
from app.engine.contracts import (
    BaseModule,
    LoadedModelStats,
    ModuleSpec,
    ParamSpec,
    PipelineContext,
)
from app.engine.helpers.alignment import (
    build_feathered_border_mask,
    estimate_norm,
)
from app.engine.helpers.alignment_gpu import (
    build_border_mask_gpu,
    build_feathered_border_mask_gpu,
    warp_face_by_landmark_5_gpu,
)
from app.engine.helpers.embedding import extract_onnx_emap, project_inswapper_latent

from .helpers import (
    apply_likeness_latent,
    fix_drift_and_texture_gpu,
    merge_128_tiles,
    resolve_swapper_dim,
    split_into_128_tiles,
)
from .models import INSWAPPER_128_ASSET
from .settings import MODULE_PARAMS, MODULE_SPEC

logger = logging.getLogger(__name__)

_CANONICAL_CROP_SIZE = 512


class Inswapper128Module(BaseModule):
    """Swaps the active Person's target face using ``inswapper_128.fp16.onnx``."""

    spec: ClassVar[ModuleSpec] = MODULE_SPEC
    params: ClassVar[tuple[ParamSpec, ...]] = MODULE_PARAMS

    def __init__(self) -> None:
        self._handle: OnnxSessionHandle | None = None
        self._emap: np.ndarray | None = None
        self._cached_latent_key: tuple[bytes, str] | None = None
        self._cached_latent_gpu: Any = None
        self._gpu_tile_out_cache: dict[tuple[int, str], Any] = {}
        self._drift_cache: dict[tuple[int, int, str], dict[str, Any]] = {}

    def load(self, runtime: BackendRuntime) -> None:
        """Extract ``emap`` and load ``inswapper_128.fp16.onnx`` via ``BackendRuntime``."""
        try:
            model_path = runtime.resolve_asset_path(INSWAPPER_128_ASSET.relative_path)
            self._emap = extract_onnx_emap(model_path)
            self._handle = runtime.load_onnx_model(
                INSWAPPER_128_ASSET, self.spec.supported_backends
            )
        except FileNotFoundError as exc:
            logger.warning("%s; Inswapper 128 will pass frames through.", exc)
            self._handle = None
            self._emap = None
        except Exception as exc:
            logger.warning("Failed to initialize Inswapper 128 session: %s", exc)
            self._handle = None
            self._emap = None

    def unload(self) -> None:
        """Release ONNX session handle, cached ``emap``, and GPU scratch tensors."""
        handle = self._handle
        self._handle = None
        dispose_session_handle(handle)
        self._emap = None
        self._cached_latent_key = None
        self._cached_latent_gpu = None
        self._gpu_tile_out_cache.clear()
        self._drift_cache.clear()

    def get_runtime_stats(self) -> list[LoadedModelStats]:
        """Report Inswapper 128 residency and VRAM usage to the VRAM monitor popup."""
        handle = self._handle
        if handle is None:
            return []
        return [
            LoadedModelStats(
                module_id=self.spec.id,
                module_name=self.spec.name,
                model_name=INSWAPPER_128_ASSET.cache_key,
                provider=handle.active_provider,
                precision=handle.active_precision,
                uses_cuda_graph=handle.uses_cuda_graph,
                estimated_vram_mb=handle.estimated_vram_mb,
                load_seconds=handle.load_seconds,
            )
        ]

    def _get_tile_out_buffer(self, dim: int, device: Any) -> Any:
        import torch

        key = (int(dim), str(device))
        buf = self._gpu_tile_out_cache.get(key)
        if buf is None:
            buf = torch.empty(
                (dim * dim, 3, 128, 128), dtype=torch.float32, device=device
            )
            self._gpu_tile_out_cache[key] = buf
        return buf

    def _get_latent_gpu(
        self,
        source_emb: np.ndarray,
        emap: np.ndarray,
        device: Any,
        *,
        likeness_enabled: bool,
        likeness_factor: float,
        likeness_strength: float,
        target_emb: np.ndarray | None,
    ) -> Any:
        import torch

        use_likeness = likeness_enabled and (
            (target_emb is not None and abs(likeness_factor) > 1e-4)
            or abs(likeness_strength - 1.0) > 1e-4
        )
        if not use_likeness:
            cache_key = (source_emb.tobytes(), str(device))
            if self._cached_latent_key == cache_key and self._cached_latent_gpu is not None:
                return self._cached_latent_gpu
            latent_np = project_inswapper_latent(source_emb, emap)
            latent_gpu = torch.from_numpy(latent_np).to(
                device=device, dtype=torch.float32
            )
            self._cached_latent_key = cache_key
            self._cached_latent_gpu = latent_gpu
            return latent_gpu

        latent_np = project_inswapper_latent(source_emb, emap)
        target_latent = (
            project_inswapper_latent(target_emb, emap)
            if target_emb is not None
            else None
        )
        blended_np = apply_likeness_latent(
            latent_np,
            target_latent,
            likeness_factor,
            strength_multiplier=likeness_strength,
        )
        return torch.from_numpy(blended_np).to(device=device, dtype=torch.float32)

    @staticmethod
    def _build_mask_gpu(param_values: Mapping[str, Any], device: Any) -> Any:
        if bool(param_values.get("border_mask_advanced", False)):
            return build_border_mask_gpu(
                _CANONICAL_CROP_SIZE,
                top_pct=float(param_values["border_top"]),
                bottom_pct=float(param_values["border_bottom"]),
                left_pct=float(param_values["border_left"]),
                right_pct=float(param_values["border_right"]),
                blur_pct=float(param_values["border_blur"]),
                device=device,
            )
        return build_feathered_border_mask_gpu(
            _CANONICAL_CROP_SIZE,
            border_fraction=0.10,
            feather_fraction=float(param_values["border_feather"]),
            device=device,
        )

    def _process_gpu(
        self,
        handle: OnnxSessionHandle,
        emap: np.ndarray,
        context: PipelineContext,
        param_values: Mapping[str, Any],
    ) -> PipelineContext:
        import torch
        import torch.nn.functional as F

        face = context.active_face
        source_emb = context.active_source_embedding
        if face is None or source_emb is None or face.landmarks_5 is None:
            return context

        swap_strength = float(param_values["swap_strength"])
        if swap_strength <= 1e-4:
            return context

        interp_mode = str(param_values["alignment_interpolation"])
        source_gpu = context.extras.get("source_frame_gpu_chw", context.frame_gpu_chw)
        try:
            aligned_512_gpu, affine_matrix = warp_face_by_landmark_5_gpu(
                source_gpu,
                face.landmarks_5,
                image_size=_CANONICAL_CROP_SIZE,
                mode="inswapper128",
                interp_mode=interp_mode,
                padding_mode="zeros",
            )
        except ValueError as exc:
            logger.debug("Skipping GPU Inswapper 128 alignment: %s", exc)
            return context

        face.affine_matrix = affine_matrix
        face.crop_size = _CANONICAL_CROP_SIZE

        device = aligned_512_gpu.device
        latent_gpu = self._get_latent_gpu(
            source_emb,
            emap,
            device,
            likeness_enabled=bool(param_values["likeness_enabled"]),
            likeness_factor=float(param_values["likeness_factor"]),
            likeness_strength=float(param_values["likeness_strength"]),
            target_emb=face.embedding,
        )

        dim = resolve_swapper_dim(str(param_values["swap_resolution"]), affine_matrix)
        working_size = 128 * dim
        itex = max(1, int(math.ceil(swap_strength)))
        use_mode_2 = bool(param_values["strength_mode_2"])
        pre_sharpness = float(param_values["pre_swap_sharpness"])

        with torch.no_grad():
            if working_size == _CANONICAL_CROP_SIZE:
                working_chw = aligned_512_gpu.float().div_(255.0)
            else:
                working_chw = (
                    F.interpolate(
                        aligned_512_gpu.unsqueeze(0).float(),
                        size=(working_size, working_size),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )
                    .squeeze(0)
                    .div_(255.0)
                )

            if abs(pre_sharpness - 1.0) > 1e-3:
                try:
                    from torchvision.transforms import v2

                    working_chw = v2.functional.adjust_sharpness(
                        working_chw, pre_sharpness
                    ).clamp_(0.0, 1.0)
                except Exception:
                    pass

            batch_out = self._get_tile_out_buffer(dim, device)
            prev_chw = working_chw
            curr_chw = working_chw
            first_pass_chw: Any = None

            for k in range(itex):
                prev_chw = curr_chw
                # Vectorized GPU space-to-depth pixel-unshuffle matching face[r::dim, c::dim].
                batch_in = (
                    curr_chw.view(3, 128, dim, 128, dim)
                    .permute(2, 4, 0, 1, 3)
                    .reshape(dim * dim, 3, 128, 128)
                    .contiguous()
                )

                run_onnx_batched_slices_gpu(
                    handle,
                    {"source": latent_gpu},
                    "target",
                    batch_in,
                    "output",
                    batch_out,
                    immutable_inputs=("source",),
                )

                # Zero-sync GPU validity guard against empty/corrupt tile outputs.
                tile_sums = batch_out.abs().sum(dim=(1, 2, 3), keepdim=True)
                valid_out = torch.where(tile_sums < 1.0, batch_in, batch_out)

                # Vectorized GPU depth-to-space pixel-shuffle back to [3, working_size, working_size].
                curr_chw = (
                    valid_out.view(dim, dim, 3, 128, 128)
                    .permute(2, 3, 0, 4, 1)
                    .reshape(3, working_size, working_size)
                    .contiguous()
                )

                if use_mode_2:
                    if k == 0:
                        first_pass_chw = curr_chw.clone()
                    elif first_pass_chw is not None:
                        curr_chw = fix_drift_and_texture_gpu(
                            curr_chw, first_pass_chw, self._drift_cache
                        )

            # Blend fractional strength between (itex - 1)th pass and final pass.
            frac = swap_strength - float(itex - 1)
            if frac < 0.999:
                curr_chw = torch.lerp(prev_chw, curr_chw, frac)

            if working_size != _CANONICAL_CROP_SIZE:
                swapped_f = F.interpolate(
                    curr_chw.unsqueeze(0),
                    size=(_CANONICAL_CROP_SIZE, _CANONICAL_CROP_SIZE),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                swapped_f = curr_chw

            swapped_512_gpu = (
                swapped_f.mul_(255.0).round_().clamp_(0.0, 255.0).to(torch.uint8).contiguous()
            )

        face.swapped_crop_gpu = swapped_512_gpu
        face.face_mask_gpu = self._build_mask_gpu(param_values, device)
        face.composited = False
        return context

    def process(
        self, context: PipelineContext, param_values: Mapping[str, Any]
    ) -> PipelineContext:
        """Align active target face, run Inswapper 128, and populate swapped crop."""
        handle = self._handle
        emap = self._emap
        if handle is None or emap is None:
            return context

        if context.frame_gpu_chw is not None and handle.device_type == "cuda":
            return self._process_gpu(handle, emap, context, param_values)

        face = context.active_face
        source_emb = context.active_source_embedding
        if face is None or source_emb is None or face.landmarks_5 is None:
            return context

        swap_strength = float(param_values["swap_strength"])
        if swap_strength <= 1e-4:
            return context

        source_frame = context.extras.get("source_frame_rgb", context.frame_rgb)
        interp_flag = (
            cv2.INTER_CUBIC
            if str(param_values["alignment_interpolation"]) == "bicubic"
            else cv2.INTER_LINEAR
        )
        try:
            affine_matrix, _ = estimate_norm(
                face.landmarks_5, image_size=_CANONICAL_CROP_SIZE, mode="inswapper128"
            )
            aligned_512 = np.ascontiguousarray(
                cv2.warpAffine(
                    source_frame,
                    affine_matrix,
                    (_CANONICAL_CROP_SIZE, _CANONICAL_CROP_SIZE),
                    flags=interp_flag,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=(0, 0, 0),
                ),
                dtype=np.uint8,
            )
        except ValueError as exc:
            logger.debug("Skipping Inswapper 128 alignment: %s", exc)
            return context

        face.aligned_face = aligned_512
        face.affine_matrix = affine_matrix
        face.crop_size = _CANONICAL_CROP_SIZE

        latent = project_inswapper_latent(source_emb, emap)
        if bool(param_values["likeness_enabled"]):
            factor = float(param_values["likeness_factor"])
            strength_mul = float(param_values["likeness_strength"])
            target_latent = (
                project_inswapper_latent(face.embedding, emap)
                if face.embedding is not None
                else None
            )
            latent = apply_likeness_latent(
                latent, target_latent, factor, strength_multiplier=strength_mul
            )

        dim = resolve_swapper_dim(str(param_values["swap_resolution"]), affine_matrix)
        working_size = 128 * dim

        if working_size == _CANONICAL_CROP_SIZE:
            working_rgb = aligned_512
        else:
            working_rgb = cv2.resize(
                aligned_512,
                (working_size, working_size),
                interpolation=cv2.INTER_AREA,
            )

        curr_f01 = working_rgb.astype(np.float32) / 255.0
        prev_f01 = curr_f01
        itex = max(1, int(math.ceil(swap_strength)))

        for _k in range(itex):
            prev_f01 = curr_f01
            tile_inputs = split_into_128_tiles(curr_f01, dim)
            tile_outputs: list[np.ndarray] = []
            for tile_in in tile_inputs:
                outputs = run_onnx_numpy(
                    handle,
                    {"target": tile_in, "source": latent},
                    ("output",),
                )
                tile_outputs.append(outputs[0] if outputs else tile_in)
            curr_f01 = merge_128_tiles(tile_inputs, tile_outputs, dim)

        frac = swap_strength - float(itex - 1)
        if frac < 0.999:
            curr_f01 = prev_f01 * (1.0 - frac) + curr_f01 * frac

        swapped_working = np.clip(np.rint(curr_f01 * 255.0), 0.0, 255.0).astype(
            np.uint8
        )
        if working_size != _CANONICAL_CROP_SIZE:
            swapped_512 = cv2.resize(
                swapped_working,
                (_CANONICAL_CROP_SIZE, _CANONICAL_CROP_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            swapped_512 = swapped_working

        feather = float(param_values["border_feather"])
        face.swapped_crop = np.ascontiguousarray(swapped_512, dtype=np.uint8)
        face.face_mask = np.array(
            build_feathered_border_mask(
                _CANONICAL_CROP_SIZE, border_fraction=0.10, feather_fraction=feather
            ),
            dtype=np.float32,
        )
        face.composited = False
        return context
