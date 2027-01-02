"""Sub-pixel tiling, Auto resolution, identity likeness, and Strength Mode 2 helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def resolve_swapper_dim(swap_resolution: str, affine_matrix: np.ndarray) -> int:
    """Resolve Inswapper tiling factor ``dim`` (1=128, 2=256, 3=384, 4=512).

    In ``"Auto"`` mode, matches legacy scale thresholds derived from the 512x512
    similarity alignment transform (smaller scale = larger face in source frame).
    """
    choice = str(swap_resolution).strip()
    if choice == "Auto":
        scale = float(math.hypot(float(affine_matrix[0, 0]), float(affine_matrix[1, 0])))
        if scale <= 1.00:
            return 4
        if scale <= 1.75:
            return 3
        if scale <= 2.00:
            return 2
        return 1
    try:
        return max(1, min(4, int(choice) // 128))
    except ValueError:
        return 1


def split_into_128_tiles(face_hwc_float01: np.ndarray, dim: int) -> list[np.ndarray]:
    """Space-to-depth unshuffle ``(128*dim, 128*dim, 3)`` RGB [0,1] into 128x128 tiles."""
    tiles: list[np.ndarray] = []
    for row_off in range(dim):
        for col_off in range(dim):
            tile_hwc = face_hwc_float01[row_off::dim, col_off::dim, :]
            tile_nchw = np.ascontiguousarray(
                np.transpose(tile_hwc, (2, 0, 1))[np.newaxis, ...], dtype=np.float32
            )
            tiles.append(tile_nchw)
    return tiles


def merge_128_tiles(
    tile_inputs: Sequence[np.ndarray],
    tile_outputs: Sequence[np.ndarray],
    dim: int,
) -> np.ndarray:
    """Depth-to-space shuffle 128x128 NCHW RGB [0,1] tiles back to float32 HWC [0,1]."""
    out_size = 128 * dim
    canvas: np.ndarray = np.empty((out_size, out_size, 3), dtype=np.float32)
    idx = 0
    for row_off in range(dim):
        for col_off in range(dim):
            raw_out = np.asarray(tile_outputs[idx], dtype=np.float32)
            if not np.all(np.isfinite(raw_out)) or float(np.abs(raw_out).sum()) < 1.0:
                tile_nchw = tile_inputs[idx]
            else:
                tile_nchw = raw_out
            tile_hwc = np.transpose(tile_nchw[0], (1, 2, 0))
            canvas[row_off::dim, col_off::dim, :] = tile_hwc
            idx += 1
    return np.ascontiguousarray(np.clip(canvas, 0.0, 1.0), dtype=np.float32)


def apply_likeness_latent(
    source_latent: np.ndarray,
    target_latent: np.ndarray | None,
    factor: float,
    strength_multiplier: float = 1.0,
) -> np.ndarray:
    """SLERP (factor < 0), LERP (factor > 0), and norm overdrive matching legacy."""
    if abs(factor) <= 1e-6 and abs(strength_multiplier - 1.0) <= 1e-4:
        return source_latent

    s_vec = np.asarray(source_latent, dtype=np.float32).reshape(-1)
    s_norm = float(np.linalg.norm(s_vec))
    if s_norm < 1e-6:
        return source_latent
    s_dir = s_vec / s_norm

    if abs(factor) <= 1e-6 or target_latent is None:
        blended_dir = s_dir
    else:
        t_vec = np.asarray(target_latent, dtype=np.float32).reshape(-1)
        t_norm = float(np.linalg.norm(t_vec))
        if t_norm < 1e-6:
            blended_dir = s_dir
        else:
            t_dir = t_vec / t_norm
            if factor < 0.0:
                blend_t = 1.0 + factor
                cos_theta = max(-0.9999, min(0.9999, float(np.dot(s_dir, t_dir))))
                theta = math.acos(cos_theta)
                sin_theta = math.sin(theta)
                if sin_theta < 1e-3:
                    blended_dir = (1.0 - blend_t) * t_dir + blend_t * s_dir
                else:
                    w_t = math.sin((1.0 - blend_t) * theta) / sin_theta
                    w_s = math.sin(blend_t * theta) / sin_theta
                    blended_dir = w_t * t_dir + w_s * s_dir
            else:
                blended_dir = s_dir + factor * (s_dir - t_dir)

    dir_norm = float(np.linalg.norm(blended_dir))
    if dir_norm < 1e-8:
        return source_latent
    final_vec = (blended_dir / dir_norm) * (s_norm * float(strength_multiplier))
    return np.ascontiguousarray(final_vec.reshape(1, -1), dtype=np.float32)


def _rgb_to_lab_torch(rgb_bchw: Any) -> Any:
    """Pure-PyTorch sRGB ``[0..1]`` to CIE-LAB conversion (zero Kornia dependency)."""
    import torch

    rgb = rgb_bchw.clamp(0.0, 1.0)
    linear = torch.where(
        rgb > 0.04045, ((rgb + 0.055) / 1.055).clamp(min=1e-7) ** 2.4, rgb / 12.92
    )
    r, g, b = linear[:, 0:1], linear[:, 1:2], linear[:, 2:3]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = (0.2126729 * r + 0.7151522 * g + 0.0721750 * b) / 1.00000
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3
    fx = torch.where(x > eps, x.clamp(min=1e-7) ** (1.0 / 3.0), (kappa * x + 16.0) / 116.0)
    fy = torch.where(y > eps, y.clamp(min=1e-7) ** (1.0 / 3.0), (kappa * y + 16.0) / 116.0)
    fz = torch.where(z > eps, z.clamp(min=1e-7) ** (1.0 / 3.0), (kappa * z + 16.0) / 116.0)

    l_ch = 116.0 * fy - 16.0
    a_ch = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return torch.cat((l_ch, a_ch, b_ch), dim=1)


def _lab_to_rgb_torch(lab_bchw: Any) -> Any:
    """Pure-PyTorch CIE-LAB to sRGB ``[0..1]`` conversion (zero Kornia dependency)."""
    import torch

    l_ch, a_ch, b_ch = lab_bchw[:, 0:1], lab_bchw[:, 1:2], lab_bchw[:, 2:3]
    fy = (l_ch + 16.0) / 116.0
    fx = a_ch / 500.0 + fy
    fz = fy - b_ch / 200.0

    eps = 0.008856
    kappa = 903.3
    x = torch.where(fx**3 > eps, fx**3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = torch.where(l_ch > kappa * eps, ((l_ch + 16.0) / 116.0) ** 3, l_ch / kappa)
    z = torch.where(fz**3 > eps, fz**3, (116.0 * fz - 16.0) / kappa) * 1.08883

    r_lin = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    g_lin = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    b_lin = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    linear = torch.cat((r_lin, g_lin, b_lin), dim=1).clamp(min=0.0)

    srgb = torch.where(
        linear > 0.0031308,
        1.055 * (linear.clamp(min=1e-7) ** (1.0 / 2.4)) - 0.055,
        12.92 * linear,
    )
    return srgb.clamp(0.0, 1.0)


def fix_drift_and_texture_gpu(
    current_chw: Any,
    first_chw: Any,
    drift_cache: dict[tuple[int, int, str], dict[str, Any]],
) -> Any:
    """Port of legacy Strength Mode 2 sub-pixel drift lock + masked LAB AdaIN on GPU.

    ``current_chw`` and ``first_chw`` are ``[3, H, W]`` float32 tensors in ``[0, 1]``.
    """
    import torch
    import torch.nn.functional as F

    device = current_chw.device
    height, width = int(current_chw.shape[-2]), int(current_chw.shape[-1])
    cache_key = (height, width, str(device))

    with torch.no_grad():
        entry = drift_cache.get(cache_key)
        if entry is None:
            y_coords = torch.arange(height, dtype=torch.float32, device=device)
            x_coords = torch.arange(width, dtype=torch.float32, device=device)
            y_pix, x_pix = torch.meshgrid(y_coords, x_coords, indexing="ij")
            y_norm = (y_pix - height / 2.0) / (height / 2.0)
            x_norm = (x_pix - width / 2.0) / (width / 2.0)

            dist_core = torch.sqrt(x_norm**2 + (y_norm / 1.2) ** 2)
            core_mask = torch.exp(-0.5 * (dist_core / 0.4) ** 2).view(1, 1, height, width)

            dist_spatial = torch.sqrt(x_norm**2 + (y_norm / 0.5) ** 2)
            spatial_mask = torch.exp(-0.5 * (dist_spatial / 0.5) ** 2).clamp(0.0, 1.0).unsqueeze(0)

            weights = torch.tensor(
                [0.299, 0.587, 0.114], dtype=torch.float32, device=device
            ).view(1, 3, 1, 1)

            k_size = 51
            sigma = 15.0
            k_coords = torch.arange(k_size, dtype=torch.float32, device=device) - (k_size - 1) / 2.0
            gauss = torch.exp(-(k_coords**2) / (2.0 * sigma**2))
            gauss = gauss / gauss.sum()
            blob_h = gauss.view(1, 1, 1, k_size).contiguous()
            blob_v = gauss.view(1, 1, k_size, 1).contiguous()

            # Base sampling grid in [-1, 1] for pure-GPU sub-pixel shift without D2H sync.
            gx = torch.linspace(-1.0, 1.0, width, device=device, dtype=torch.float32)
            gy = torch.linspace(-1.0, 1.0, height, device=device, dtype=torch.float32)
            grid_y, grid_x = torch.meshgrid(gy, gx, indexing="ij")
            base_grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(0)

            entry = {
                "Y_pix": y_pix,
                "X_pix": x_pix,
                "core_mask": core_mask,
                "spatial_mask": spatial_mask,
                "weights": weights,
                "blob_h": blob_h,
                "blob_v": blob_v,
                "base_grid": base_grid,
            }
            drift_cache[cache_key] = entry

        curr_bchw = current_chw.unsqueeze(0)
        first_bchw = first_chw.unsqueeze(0)

        # 1. Separable Gaussian center-of-mass sub-pixel drift tracking.
        both_gray = (torch.cat((curr_bchw, first_bchw), dim=0) * entry["weights"]).sum(
            dim=1, keepdim=True
        )
        pad = entry["blob_h"].shape[-1] // 2
        both_blob = F.conv2d(
            F.conv2d(both_gray, entry["blob_h"], padding=(0, pad)),
            entry["blob_v"],
            padding=(pad, 0),
        )
        curr_masked = both_blob[0:1] * entry["core_mask"]
        first_masked = both_blob[1:2] * entry["core_mask"]

        curr_mass = curr_masked.sum() + 1e-8
        first_mass = first_masked.sum() + 1e-8
        curr_cx = (curr_masked * entry["X_pix"]).sum() / curr_mass
        curr_cy = (curr_masked * entry["Y_pix"]).sum() / curr_mass
        first_cx = (first_masked * entry["X_pix"]).sum() / first_mass
        first_cy = (first_masked * entry["Y_pix"]).sum() / first_mass

        max_drift = 5.0 * (float(height) / 512.0)
        dx = torch.clamp(first_cx - curr_cx, -max_drift, max_drift)
        dy = torch.clamp(first_cy - curr_cy, -max_drift, max_drift)

        # Pure-GPU translation via normalized grid shift (zero CPU sync).
        shift_x = -dx * (2.0 / float(max(1, width - 1)))
        shift_y = -dy * (2.0 / float(max(1, height - 1)))
        shift = torch.stack((shift_x, shift_y)).view(1, 1, 1, 2)
        shifted = F.grid_sample(
            curr_bchw,
            entry["base_grid"] + shift,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).squeeze(0)

        # 2. Peripheral anchoring + jitter damping.
        spatial_mask = entry["spatial_mask"]
        anchored = shifted * spatial_mask + first_chw * (1.0 - spatial_mask)
        damped = anchored * 0.85 + first_chw * 0.15

        # 3. Masked LAB AdaIN color/luminance lock.
        curr_lab = _rgb_to_lab_torch(damped.unsqueeze(0))
        first_lab = _rgb_to_lab_torch(first_bchw)
        stat_mask = entry["core_mask"].expand_as(curr_lab)
        mask_sum = stat_mask.sum(dim=(2, 3), keepdim=True) + 1e-8

        mean_curr = (curr_lab * stat_mask).sum(dim=(2, 3), keepdim=True) / mask_sum
        mean_first = (first_lab * stat_mask).sum(dim=(2, 3), keepdim=True) / mask_sum
        var_curr = (((curr_lab - mean_curr) ** 2) * stat_mask).sum(
            dim=(2, 3), keepdim=True
        ) / mask_sum
        var_first = (((first_lab - mean_first) ** 2) * stat_mask).sum(
            dim=(2, 3), keepdim=True
        ) / mask_sum

        std_curr = torch.sqrt(var_curr.clamp(min=0.0)) + 1e-6
        std_first = torch.sqrt(var_first.clamp(min=0.0)) + 1e-6
        matched_lab = (curr_lab - mean_curr) * (std_first / std_curr) + mean_first
        return _lab_to_rgb_torch(matched_lab).squeeze(0).clamp(0.0, 1.0)
