"""Pure PyTorch GPU face alignment, border masks, Gaussian blur, and packed 4-channel paste-back.

Matches the CPU OpenCV math in ``alignment.py`` using closed-form float64 affine
thetas + ``torch.nn.functional.grid_sample(..., align_corners=True)`` with zero
Kornia or Qt dependencies.
"""

from __future__ import annotations

import math
import threading
from collections import OrderedDict
from typing import Any

import cv2
import numpy as np

from app.engine.helpers.alignment import build_feathered_border_mask, estimate_norm

_GPU_MASK_CACHE_MAX = 48
_GPU_MASK_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
_GAUSS_KERNEL_CACHE: OrderedDict[tuple[int, float, str, str], Any] = OrderedDict()
_GPU_CACHE_LOCK = threading.Lock()


def clear_gpu_alignment_caches() -> None:
    """Release cached GPU border masks and Gaussian kernels from VRAM."""
    with _GPU_CACHE_LOCK:
        _GPU_MASK_CACHE.clear()
        _GAUSS_KERNEL_CACHE.clear()


def get_gpu_alignment_cache_count() -> int:
    """Return the number of cached GPU tensors held by alignment helpers."""
    with _GPU_CACHE_LOCK:
        return len(_GPU_MASK_CACHE) + len(_GAUSS_KERNEL_CACHE)


def rotate_tensor_gpu(frame_chw: Any, angle_deg: int) -> Any:
    """Rotate a ``[C, H, W]`` tensor clockwise by ``0``, ``90``, ``180``, or ``270`` degrees."""
    import torch

    angle = int(angle_deg) % 360
    if angle == 90:
        return torch.rot90(frame_chw, k=3, dims=(-2, -1)).contiguous()
    if angle == 180:
        return torch.rot90(frame_chw, k=2, dims=(-2, -1)).contiguous()
    if angle == 270:
        return torch.rot90(frame_chw, k=1, dims=(-2, -1)).contiguous()
    return frame_chw


def _get_gaussian_kernel_1d(
    kernel_size: int, sigma: float, device: Any, dtype: Any
) -> Any:
    import torch

    k = max(3, int(kernel_size) | 1)
    s = float(sigma) if sigma > 0.0 else 0.3 * ((k - 1) * 0.5 - 1.0) + 0.8
    key = (k, round(s, 4), str(device), str(dtype))
    with _GPU_CACHE_LOCK:
        cached = _GAUSS_KERNEL_CACHE.get(key)
        if cached is not None:
            _GAUSS_KERNEL_CACHE.move_to_end(key)
            return cached

    coords = torch.arange(k, device=device, dtype=dtype) - (k - 1) * 0.5
    kernel = torch.exp(-0.5 * (coords / max(1e-6, s)) ** 2)
    kernel = kernel / kernel.sum()

    with _GPU_CACHE_LOCK:
        _GAUSS_KERNEL_CACHE[key] = kernel
        _GAUSS_KERNEL_CACHE.move_to_end(key)
        while len(_GAUSS_KERNEL_CACHE) > 32:
            _GAUSS_KERNEL_CACHE.popitem(last=False)
    return kernel


def gaussian_blur_fast_gpu(
    tensor: Any, kernel_size: int, sigma: float = 0.0
) -> Any:
    """Separable 2D Gaussian blur on GPU for ``[C, H, W]`` or ``[B, C, H, W]`` float tensors."""
    import torch
    import torch.nn.functional as F

    k = int(kernel_size)
    if k <= 1:
        return tensor
    k = k | 1
    squeezed = False
    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
        squeezed = True

    channels = int(tensor.shape[1])
    pad = k // 2
    k1d = _get_gaussian_kernel_1d(k, sigma, tensor.device, tensor.dtype)
    kx = k1d.view(1, 1, 1, k).expand(channels, 1, 1, k)
    ky = k1d.view(1, 1, k, 1).expand(channels, 1, k, 1)

    with torch.no_grad():
        padded = F.pad(tensor, (pad, pad, pad, pad), mode="replicate")
        blurred = F.conv2d(padded, kx, groups=channels)
        blurred = F.conv2d(blurred, ky, groups=channels)
    return blurred.squeeze(0) if squeezed else blurred


def _affine_grid_gpu(
    theta: np.ndarray,
    height: int,
    width: int,
    device: Any,
    dtype: Any,
) -> Any:
    """Build a ``[1, H, W, 2]`` sampling grid directly without per-pixel matmuls."""
    import torch

    (a, b, tx), (c, d, ty) = theta.tolist()
    x = torch.linspace(-1.0, 1.0, width, device=device, dtype=dtype)
    y = torch.linspace(-1.0, 1.0, height, device=device, dtype=dtype).unsqueeze(1)
    return torch.stack((x * a + (y * b + tx), x * c + (y * d + ty)), dim=-1).unsqueeze(0)


def warp_affine_fast_gpu(
    src: Any,
    m_2x3: np.ndarray,
    dsize: tuple[int, int],
    *,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
) -> Any:
    """Warp a ``[C, H, W]`` or ``[B, C, H, W]`` float tensor via closed-form ``grid_sample``."""
    import torch
    import torch.nn.functional as F

    dst_h, dst_w = int(dsize[0]), int(dsize[1])
    squeezed = False
    if src.ndim == 3:
        src = src.unsqueeze(0)
        squeezed = True

    src_h, src_w = int(src.shape[-2]), int(src.shape[-1])
    m_64 = np.asarray(m_2x3[:2, :3], dtype=np.float64)
    a, b, tx = float(m_64[0, 0]), float(m_64[0, 1]), float(m_64[0, 2])
    c, d, ty = float(m_64[1, 0]), float(m_64[1, 1]), float(m_64[1, 2])
    det = a * d - b * c

    if (
        src_w <= 1
        or src_h <= 1
        or dst_w <= 1
        or dst_h <= 1
        or not np.all(np.isfinite(m_64))
        or abs(det) <= 1e-12
        or not np.isfinite(det)
    ):
        empty = torch.zeros(
            (src.shape[0], src.shape[1], dst_h, dst_w),
            dtype=src.dtype,
            device=src.device,
        )
        return empty.squeeze(0) if squeezed else empty

    inv_det = 1.0 / det
    m_inv_3x3 = np.array(
        [
            [d * inv_det, -b * inv_det, (b * ty - d * tx) * inv_det],
            [-c * inv_det, a * inv_det, (c * tx - a * ty) * inv_det],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    n_src = np.array(
        [
            [2.0 / float(src_w - 1), 0.0, -1.0],
            [0.0, 2.0 / float(src_h - 1), -1.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    n_dst_inv = np.array(
        [
            [float(dst_w - 1) * 0.5, 0.0, float(dst_w - 1) * 0.5],
            [0.0, float(dst_h - 1) * 0.5, float(dst_h - 1) * 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    theta = (n_src @ m_inv_3x3 @ n_dst_inv)[:2, :]
    grid = _affine_grid_gpu(theta, dst_h, dst_w, src.device, src.dtype)
    if src.shape[0] > 1:
        grid = grid.expand(src.shape[0], -1, -1, -1)

    sample_mode = mode if mode in ("bilinear", "bicubic", "nearest") else "bilinear"
    with torch.no_grad():
        out = F.grid_sample(
            src,
            grid,
            mode=sample_mode,
            padding_mode=padding_mode,
            align_corners=True,
        )
    return out.squeeze(0) if squeezed else out


def _compute_forward_roi(
    m_2x3: np.ndarray,
    src_h: int,
    src_w: int,
    dst_h: int,
    dst_w: int,
    pad: int = 4,
) -> tuple[int, int, int, int, np.ndarray] | None:
    """Compute a tight source ROI ``(x1, y1, x2, y2, M_roi)`` avoiding full-frame float casts."""
    if src_h < 2 or src_w < 2 or dst_h < 1 or dst_w < 1:
        return None
    m_arr = np.asarray(m_2x3[:2, :3], dtype=np.float64)
    if not np.all(np.isfinite(m_arr)):
        return None
    m_inv = cv2.invertAffineTransform(m_arr)
    if not np.all(np.isfinite(m_inv)):
        return None

    corners = np.array(
        [
            [0.0, 0.0],
            [float(dst_w - 1), 0.0],
            [0.0, float(dst_h - 1)],
            [float(dst_w - 1), float(dst_h - 1)],
        ],
        dtype=np.float64,
    )
    xs = m_inv[0, 0] * corners[:, 0] + m_inv[0, 1] * corners[:, 1] + m_inv[0, 2]
    ys = m_inv[1, 0] * corners[:, 0] + m_inv[1, 1] * corners[:, 1] + m_inv[1, 2]

    x1 = max(0, int(math.floor(float(np.min(xs)))) - pad)
    y1 = max(0, int(math.floor(float(np.min(ys)))) - pad)
    x2 = min(src_w, int(math.ceil(float(np.max(xs)))) + 1 + pad)
    y2 = min(src_h, int(math.ceil(float(np.max(ys)))) + 1 + pad)
    if (x2 - x1) < 2 or (y2 - y1) < 2:
        return None

    m_roi = m_arr.copy()
    m_roi[0, 2] += m_roi[0, 0] * float(x1) + m_roi[0, 1] * float(y1)
    m_roi[1, 2] += m_roi[1, 0] * float(x1) + m_roi[1, 1] * float(y1)
    return x1, y1, x2, y2, m_roi


def warp_face_by_landmark_5_gpu(
    frame_chw_uint8: Any,
    landmarks_5: np.ndarray,
    image_size: int = 112,
    mode: str = "arcface112",
    *,
    interp_mode: str = "bilinear",
    padding_mode: str = "zeros",
    return_float: bool = False,
) -> tuple[Any, np.ndarray]:
    """Align and crop a face directly on GPU into ``[3, image_size, image_size]``.

    Uses zero-padding by default (matching legacy ``warp_face_by_face_landmark_5``)
    and supports returning unquantized float32 directly for ArcFace or rounded
    uint8 for downstream compositing.
    """
    import torch

    affine_matrix, _ = estimate_norm(landmarks_5, image_size=image_size, mode=mode)
    src_h, src_w = int(frame_chw_uint8.shape[-2]), int(frame_chw_uint8.shape[-1])
    pad = 6 if interp_mode == "bicubic" else 4
    roi = _compute_forward_roi(
        affine_matrix, src_h, src_w, image_size, image_size, pad=pad
    )

    with torch.no_grad():
        if roi is not None:
            rx1, ry1, rx2, ry2, m_roi = roi
            src_slice = frame_chw_uint8[:, ry1:ry2, rx1:rx2].float()
            warped_f = warp_affine_fast_gpu(
                src_slice,
                m_roi,
                (image_size, image_size),
                mode=interp_mode,
                padding_mode=padding_mode,
            )
        else:
            warped_f = warp_affine_fast_gpu(
                frame_chw_uint8.float(),
                affine_matrix,
                (image_size, image_size),
                mode=interp_mode,
                padding_mode=padding_mode,
            )
        warped_f.clamp_(0.0, 255.0)
        if return_float:
            return warped_f.contiguous(), affine_matrix
        warped_u8 = warped_f.round_().to(torch.uint8).contiguous()

    return warped_u8, affine_matrix


def build_feathered_border_mask_gpu(
    size: int,
    border_fraction: float = 0.10,
    feather_fraction: float = 0.15,
    device: Any = "cuda:0",
) -> Any:
    """Return a cached ``[1, size, size]`` float32 feathered border mask on ``device``."""
    import torch

    key = (
        "smooth",
        int(size),
        round(float(border_fraction), 4),
        round(float(feather_fraction), 4),
        str(device),
    )
    with _GPU_CACHE_LOCK:
        cached = _GPU_MASK_CACHE.get(key)
        if cached is not None:
            _GPU_MASK_CACHE.move_to_end(key)
            return cached

    cpu_mask = np.array(
        build_feathered_border_mask(size, border_fraction, feather_fraction),
        dtype=np.float32,
    )
    gpu_mask = (
        torch.from_numpy(cpu_mask)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )

    with _GPU_CACHE_LOCK:
        _GPU_MASK_CACHE[key] = gpu_mask
        _GPU_MASK_CACHE.move_to_end(key)
        while len(_GPU_MASK_CACHE) > _GPU_MASK_CACHE_MAX:
            _GPU_MASK_CACHE.popitem(last=False)
    return gpu_mask


def build_border_mask_gpu(
    size: int,
    top_pct: float = 10.0,
    bottom_pct: float = 10.0,
    left_pct: float = 10.0,
    right_pct: float = 10.0,
    blur_pct: float = 10.0,
    device: Any = "cuda:0",
) -> Any:
    """Build and cache a legacy 4-edge rectangular border mask ``[1, size, size]`` on GPU."""
    import torch

    dim = max(8, int(size))
    t_px = max(2, int(round(dim * max(0.0, min(45.0, float(top_pct))) / 100.0)))
    b_px = max(2, int(round(dim * max(0.0, min(45.0, float(bottom_pct))) / 100.0)))
    l_px = max(2, int(round(dim * max(0.0, min(45.0, float(left_pct))) / 100.0)))
    r_px = max(2, int(round(dim * max(0.0, min(45.0, float(right_pct))) / 100.0)))
    blur_k = max(0, int(round(dim * max(0.0, min(50.0, float(blur_pct))) / 100.0)))
    if blur_k > 0:
        blur_k = (blur_k * 2) + 1

    key = ("rect4", dim, t_px, b_px, l_px, r_px, blur_k, str(device))
    with _GPU_CACHE_LOCK:
        cached = _GPU_MASK_CACHE.get(key)
        if cached is not None:
            _GPU_MASK_CACHE.move_to_end(key)
            return cached

    with torch.no_grad():
        mask = torch.zeros((1, dim, dim), dtype=torch.float32, device=device)
        y2 = max(t_px + 1, dim - b_px)
        x2 = max(l_px + 1, dim - r_px)
        mask[:, t_px:y2, l_px:x2] = 1.0
        if blur_k >= 3:
            mask = gaussian_blur_fast_gpu(mask, blur_k)
        # Keep outermost 2px strictly zero so grid_sample padding never bleeds.
        mask[:, :2, :] = 0.0
        mask[:, -2:, :] = 0.0
        mask[:, :, :2] = 0.0
        mask[:, :, -2:] = 0.0
        mask.clamp_(0.0, 1.0)

    with _GPU_CACHE_LOCK:
        _GPU_MASK_CACHE[key] = mask
        _GPU_MASK_CACHE.move_to_end(key)
        while len(_GPU_MASK_CACHE) > _GPU_MASK_CACHE_MAX:
            _GPU_MASK_CACHE.popitem(last=False)
    return mask


def paste_face_back_gpu(
    frame_chw_uint8: Any,
    swapped_chw_uint8: Any,
    affine_matrix: np.ndarray,
    face_mask_1hw: Any | None = None,
    crop_size: int | None = None,
) -> Any:
    """Inverse-warp ``swapped_chw_uint8`` + mask in ONE packed 4-channel GPU warp."""
    import torch
    import torch.nn.functional as F

    frame_h, frame_w = int(frame_chw_uint8.shape[-2]), int(frame_chw_uint8.shape[-1])
    target_dim = (
        int(crop_size)
        if crop_size is not None
        else int(swapped_chw_uint8.shape[-2])
    )

    with torch.no_grad():
        crop_gpu = swapped_chw_uint8
        if (
            int(crop_gpu.shape[-2]) != target_dim
            or int(crop_gpu.shape[-1]) != target_dim
        ):
            crop_gpu = F.interpolate(
                crop_gpu.unsqueeze(0).float(),
                size=(target_dim, target_dim),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        else:
            crop_gpu = crop_gpu.float()

        crop_h, crop_w = int(crop_gpu.shape[-2]), int(crop_gpu.shape[-1])
        m_2x3 = np.asarray(affine_matrix[:2, :3], dtype=np.float64)
        if not np.all(np.isfinite(m_2x3)):
            return frame_chw_uint8

        m_inv = cv2.invertAffineTransform(m_2x3)
        if not np.all(np.isfinite(m_inv)):
            return frame_chw_uint8

        corners = np.array(
            [
                [0.0, 0.0],
                [float(crop_w - 1), 0.0],
                [0.0, float(crop_h - 1)],
                [float(crop_w - 1), float(crop_h - 1)],
            ],
            dtype=np.float64,
        )
        xs = m_inv[0, 0] * corners[:, 0] + m_inv[0, 1] * corners[:, 1] + m_inv[0, 2]
        ys = m_inv[1, 0] * corners[:, 0] + m_inv[1, 1] * corners[:, 1] + m_inv[1, 2]

        pad = 2
        x1 = max(0, int(math.floor(float(np.min(xs)))) - pad)
        y1 = max(0, int(math.floor(float(np.min(ys)))) - pad)
        x2 = min(frame_w, int(math.ceil(float(np.max(xs)))) + 1 + pad)
        y2 = min(frame_h, int(math.ceil(float(np.max(ys)))) + 1 + pad)
        roi_w = x2 - x1
        roi_h = y2 - y1
        if roi_w < 2 or roi_h < 2:
            return frame_chw_uint8

        m_local = m_inv.copy()
        m_local[0, 2] -= float(x1)
        m_local[1, 2] -= float(y1)

        if face_mask_1hw is None:
            mask_gpu = build_feathered_border_mask_gpu(
                crop_h, device=frame_chw_uint8.device
            )
        else:
            mask_gpu = face_mask_1hw
            if not isinstance(mask_gpu, torch.Tensor):
                mask_np = np.asarray(mask_gpu, dtype=np.float32)
                mask_gpu = torch.from_numpy(mask_np).to(
                    device=frame_chw_uint8.device, dtype=torch.float32
                )
            else:
                mask_gpu = mask_gpu.to(
                    device=frame_chw_uint8.device, dtype=torch.float32
                )
            if mask_gpu.ndim == 2:
                mask_gpu = mask_gpu.unsqueeze(0)
            if int(mask_gpu.shape[-2]) != crop_h or int(mask_gpu.shape[-1]) != crop_w:
                mask_gpu = F.interpolate(
                    mask_gpu.unsqueeze(0),
                    size=(crop_h, crop_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            mask_gpu = mask_gpu.clamp(0.0, 1.0)

        valid_inset = build_feathered_border_mask_gpu(
            crop_h,
            border_fraction=2.0 / float(max(4, crop_h)),
            feather_fraction=0.02,
            device=frame_chw_uint8.device,
        )
        effective_mask = mask_gpu * valid_inset

        # Pack RGB + alpha into a single 4-channel tensor so grid_sample runs ONCE.
        packed = torch.cat((crop_gpu, effective_mask), dim=0)
        warped_packed = warp_affine_fast_gpu(
            packed,
            m_local,
            (roi_h, roi_w),
            mode="bilinear",
            padding_mode="zeros",
        )
        warped_crop = warped_packed[:3]
        warped_alpha = warped_packed[3:4].clamp_(0.0, 1.0)

        roi_bg = frame_chw_uint8[:, y1:y2, x1:x2].float()
        blended = torch.lerp(roi_bg, warped_crop, warped_alpha)
        frame_chw_uint8[:, y1:y2, x1:x2] = (
            blended.round_().clamp_(0.0, 255.0).to(torch.uint8)
        )

    return frame_chw_uint8
