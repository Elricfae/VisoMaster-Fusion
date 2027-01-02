"""Shared face alignment, pose estimation, border mask, and inverse paste-back math."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

# Canonical 5-point ArcFace 112x112 destination template (LE, RE, Nose, LM, RM).
ARCFACE_DST: np.ndarray = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)

# Canonical 5-point FFHQ 512x512 destination template.
FFHQ_KPS: np.ndarray = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.1936],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)

# Canonical 5-template yaw set (left profile, left, frontal, right, right profile).
ARCFACE_5_TEMPLATES: np.ndarray = np.array(
    [
        [
            [51.642, 50.115],
            [57.617, 49.990],
            [35.740, 69.007],
            [51.157, 89.050],
            [57.025, 89.702],
        ],
        [
            [45.031, 50.118],
            [65.568, 50.872],
            [39.677, 68.111],
            [45.177, 86.190],
            [64.246, 86.758],
        ],
        [
            [39.730, 51.138],
            [72.270, 51.138],
            [56.000, 68.493],
            [42.463, 87.010],
            [69.537, 87.010],
        ],
        [
            [46.845, 50.872],
            [67.382, 50.118],
            [72.737, 68.111],
            [48.167, 86.758],
            [67.236, 86.190],
        ],
        [
            [54.796, 49.990],
            [60.771, 50.115],
            [76.673, 69.007],
            [55.388, 89.702],
            [61.257, 89.050],
        ],
    ],
    dtype=np.float32,
)


def get_arcface_template(image_size: int = 112, mode: str = "arcface112") -> np.ndarray:
    """Return ``(K, 5, 2)`` destination landmarks for ``mode`` scaled to ``image_size``."""
    size_f = float(image_size)
    if mode == "arcface112":
        return (size_f / 112.0) * ARCFACE_DST[np.newaxis, :, :]
    if mode == "arcface128":
        factor = size_f / 128.0
        template = ARCFACE_DST[np.newaxis, :, :].copy() * factor
        template[:, :, 0] += factor * 8.0
        return template
    if mode == "inswapper128":
        # Centered symmetric Inswapper crop scale (0.8877x, center [64.0, 73.5]).
        factor = size_f / 128.0
        mean = ARCFACE_DST.mean(axis=0, keepdims=True)
        center = np.array([[64.0, 73.5]], dtype=np.float32)
        centered = (ARCFACE_DST - mean) * np.float32(0.8877) + center
        return (centered * factor)[np.newaxis, :, :]
    if mode == "ffhq512":
        return ((size_f / 512.0) * FFHQ_KPS)[np.newaxis, :, :]
    return (size_f / 112.0) * ARCFACE_5_TEMPLATES


def estimate_norm(
    landmarks_5: np.ndarray,
    image_size: int = 112,
    mode: str = "arcface112",
) -> tuple[np.ndarray, int]:
    """Estimate exact closed-form 2D non-reflecting Umeyama similarity matrix.

    Returns ``(M_2x3_float64, best_template_index)``.
    """
    lmk = np.asarray(landmarks_5, dtype=np.float64)
    if lmk.shape != (5, 2) or not np.all(np.isfinite(lmk)):
        raise ValueError("Expected finite (5, 2) facial landmarks for alignment.")

    templates = np.asarray(
        get_arcface_template(image_size=image_size, mode=mode), dtype=np.float64
    )
    src_mean = lmk.mean(axis=0)
    centered_src = lmk - src_mean
    denom = float(np.sum(centered_src * centered_src))
    if not np.isfinite(denom) or denom <= 1e-12:
        raise ValueError("Degenerate landmarks: zero spatial variance.")

    dst_mean = templates.mean(axis=1)
    centered_dst = templates - dst_mean[:, None, :]

    a = np.sum(
        centered_dst[..., 0] * centered_src[:, 0]
        + centered_dst[..., 1] * centered_src[:, 1],
        axis=1,
    ) / denom
    b = np.sum(
        centered_dst[..., 1] * centered_src[:, 0]
        - centered_dst[..., 0] * centered_src[:, 1],
        axis=1,
    ) / denom
    tx = dst_mean[:, 0] - (a * src_mean[0] - b * src_mean[1])
    ty = dst_mean[:, 1] - (b * src_mean[0] + a * src_mean[1])

    px = lmk[None, :, 0]
    py = lmk[None, :, 1]
    pred_x = a[:, None] * px - b[:, None] * py + tx[:, None]
    pred_y = b[:, None] * px + a[:, None] * py + ty[:, None]
    errors = np.sum(
        np.hypot(pred_x - templates[..., 0], pred_y - templates[..., 1]), axis=1
    )

    valid = (
        np.isfinite(a)
        & np.isfinite(b)
        & np.isfinite(tx)
        & np.isfinite(ty)
        & np.isfinite(errors)
        & (np.hypot(a, b) > 1e-12)
    )
    if not np.any(valid):
        raise ValueError("Could not estimate a valid 2D similarity transform.")

    best_idx = int(np.argmin(np.where(valid, errors, np.inf)))
    matrix = np.array(
        [
            [a[best_idx], -b[best_idx], tx[best_idx]],
            [b[best_idx], a[best_idx], ty[best_idx]],
        ],
        dtype=np.float64,
    )
    return matrix, best_idx


def calc_face_yaw_pitch(landmarks_5: np.ndarray) -> tuple[float, float]:
    """Estimate de-rolled pseudo-degree ``(yaw, pitch)`` from 5 facial landmarks."""
    kps = np.asarray(landmarks_5, dtype=np.float64)
    le, re, nose, lm, rm = kps[0], kps[1], kps[2], kps[3], kps[4]

    eye_center = 0.5 * (le + re)
    mouth_center = 0.5 * (lm + rm)
    vertical_vec = mouth_center - eye_center
    vertical_len = float(np.hypot(vertical_vec[0], vertical_vec[1]))

    eye_vec = re - le
    eye_dist = float(np.hypot(eye_vec[0], eye_vec[1]))

    use_vertical_basis = (
        np.isfinite(vertical_len)
        and vertical_len > 1e-6
        and (not np.isfinite(eye_dist) or eye_dist < 0.25 * vertical_len)
    )

    if use_vertical_basis:
        v = vertical_vec / vertical_len
        u = np.array([v[1], -v[0]], dtype=np.float64)
        nose_offset_x = float(np.dot(nose - eye_center, u))
        yaw_scale = 0.25 * vertical_len + 1e-6
        yaw = float(np.clip((2.0 * nose_offset_x / yaw_scale) * 90.0, -90.0, 90.0))
    else:
        if not np.isfinite(eye_dist) or eye_dist < 1e-6:
            return 0.0, 0.0
        u = eye_vec / eye_dist
        v = np.array([-u[1], u[0]], dtype=np.float64)
        dist_n_le = float(np.dot(nose - le, u))
        dist_re_n = eye_dist - dist_n_le
        yaw = float(
            np.clip(((dist_n_le - dist_re_n) / (eye_dist + 1e-6)) * 90.0, -90.0, 90.0)
        )

    dist_eye_nose = float(np.dot(nose - eye_center, v))
    dist_nose_mouth = float(np.dot(mouth_center - nose, v))
    denom = (
        dist_nose_mouth + 1e-6 if dist_nose_mouth >= 0.0 else dist_nose_mouth - 1e-6
    )
    pitch = float(np.clip((1.0 - (dist_eye_nose / denom)) * 90.0, -90.0, 90.0))
    return yaw, pitch


def estimate_face_roll_angle_deg(landmarks_5: np.ndarray) -> float:
    """Estimate in-plane head roll angle in degrees from eye-to-eye vector.

    Returns ``0.0`` for an upright face, ``+90.0`` for a face tilted 90° clockwise,
    and ``+/-180.0`` for an upside-down face.
    """
    kps = np.asarray(landmarks_5, dtype=np.float64)
    if kps.shape[0] < 2 or not np.all(np.isfinite(kps[:2])):
        return 0.0
    dx = float(kps[1, 0] - kps[0, 0])
    dy = float(kps[1, 1] - kps[0, 1])
    if abs(dx) <= 1e-6 and abs(dy) <= 1e-6:
        return 0.0
    return float(math.degrees(math.atan2(dy, dx)))


def get_rotation_matrix_2d(
    width: int, height: int, angle_deg: int
) -> tuple[np.ndarray, int, int]:
    """Return ``(inv_matrix_2x3, rotated_w, rotated_h)`` for clockwise 0/90/180/270° rotation.

    ``inv_matrix_2x3`` maps points in the rotated image back to original image
    coordinates.
    """
    angle = int(angle_deg) % 360
    w = float(width)
    h = float(height)
    if angle == 90:
        # Clockwise 90°: (x_orig, y_orig) -> (h - 1 - y_orig, x_orig)
        # Inverse: x_orig = y_rot, y_orig = h - 1 - x_rot
        inv_m = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, h - 1.0]], dtype=np.float64)
        return inv_m, int(height), int(width)
    if angle == 180:
        # 180°: x_orig = w - 1 - x_rot, y_orig = h - 1 - y_rot
        inv_m = np.array(
            [[-1.0, 0.0, w - 1.0], [0.0, -1.0, h - 1.0]], dtype=np.float64
        )
        return inv_m, int(width), int(height)
    if angle == 270:
        # Clockwise 270° (CCW 90°): (x_orig, y_orig) -> (y_orig, w - 1 - x_orig)
        # Inverse: x_orig = w - 1 - y_rot, y_orig = x_rot
        inv_m = np.array([[0.0, -1.0, w - 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
        return inv_m, int(height), int(width)
    inv_m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    return inv_m, int(width), int(height)


def trans_points2d(pts: np.ndarray, matrix_2x3: np.ndarray) -> np.ndarray:
    """Apply a 2x3 affine matrix to an ``(..., 2)`` point array."""
    arr = np.asarray(pts, dtype=np.float64)
    m = np.asarray(matrix_2x3[:2, :3], dtype=np.float64)
    orig_shape = arr.shape
    flat = arr.reshape(-1, 2)
    out = np.empty_like(flat)
    out[:, 0] = flat[:, 0] * m[0, 0] + flat[:, 1] * m[0, 1] + m[0, 2]
    out[:, 1] = flat[:, 0] * m[1, 0] + flat[:, 1] * m[1, 1] + m[1, 2]
    return out.reshape(orig_shape).astype(np.float32)


def unrotate_bboxes(
    bboxes: np.ndarray,
    inv_matrix_2x3: np.ndarray,
    orig_w: int,
    orig_h: int,
) -> np.ndarray:
    """Transform ``(N, 5)`` ``[x1, y1, x2, y2, score]`` boxes back via all 4 corners."""
    boxes = np.asarray(bboxes, dtype=np.float32)
    if boxes.size == 0:
        return boxes
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    corners = np.stack(
        [
            np.stack([x1, y1], axis=-1),
            np.stack([x2, y1], axis=-1),
            np.stack([x2, y2], axis=-1),
            np.stack([x1, y2], axis=-1),
        ],
        axis=1,
    )
    mapped = trans_points2d(corners, inv_matrix_2x3)
    out = boxes.copy()
    out[:, 0] = np.clip(np.min(mapped[:, :, 0], axis=1), 0.0, float(orig_w))
    out[:, 1] = np.clip(np.min(mapped[:, :, 1], axis=1), 0.0, float(orig_h))
    out[:, 2] = np.clip(np.max(mapped[:, :, 0], axis=1), 0.0, float(orig_w))
    out[:, 3] = np.clip(np.max(mapped[:, :, 1], axis=1), 0.0, float(orig_h))
    return out


def warp_face_by_landmark_5(
    image_rgb: np.ndarray,
    landmarks_5: np.ndarray,
    image_size: int = 112,
    mode: str = "arcface112",
) -> tuple[np.ndarray, np.ndarray]:
    """Align and crop a face into an ``(image_size, image_size, 3)`` RGB uint8 tile."""
    affine_matrix, _ = estimate_norm(landmarks_5, image_size=image_size, mode=mode)
    warped = cv2.warpAffine(
        image_rgb,
        affine_matrix,
        (image_size, image_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(warped, dtype=np.uint8), affine_matrix


@lru_cache(maxsize=32)
def build_feathered_border_mask(
    size: int,
    border_fraction: float = 0.10,
    feather_fraction: float = 0.15,
) -> np.ndarray:
    """Build a cached ``(size, size)`` float32 mask with smoothstep inward falloff."""
    size_i = max(4, int(size))
    inset = max(1.0, float(size_i) * max(0.0, min(0.4, float(border_fraction))))
    feather = max(1.0, float(size_i) * max(0.01, min(0.45, float(feather_fraction))))

    coords: np.ndarray = np.arange(size_i, dtype=np.float32)
    dist_edge = np.minimum(coords, float(size_i - 1) - coords)
    ramp = np.clip((dist_edge - inset) / feather, 0.0, 1.0)
    smooth = ramp * ramp * (3.0 - 2.0 * ramp)
    mask: np.ndarray = np.outer(smooth, smooth).astype(np.float32)
    mask.setflags(write=False)
    return mask


def paste_face_back(
    frame_rgb: np.ndarray,
    swapped_crop: np.ndarray,
    affine_matrix: np.ndarray,
    face_mask: np.ndarray | None = None,
    crop_size: int | None = None,
) -> np.ndarray:
    """Inverse-warp ``swapped_crop`` onto ``frame_rgb`` inside a tight ROI."""
    frame_h, frame_w = frame_rgb.shape[:2]
    target_dim = int(crop_size) if crop_size is not None else int(swapped_crop.shape[0])

    crop_img = swapped_crop
    if crop_img.shape[0] != target_dim or crop_img.shape[1] != target_dim:
        crop_img = cv2.resize(
            crop_img, (target_dim, target_dim), interpolation=cv2.INTER_LINEAR
        )

    crop_h, crop_w = crop_img.shape[:2]
    m_2x3 = np.asarray(affine_matrix[:2, :3], dtype=np.float64)
    if not np.all(np.isfinite(m_2x3)):
        return frame_rgb

    m_inv = cv2.invertAffineTransform(m_2x3)
    if not np.all(np.isfinite(m_inv)):
        return frame_rgb

    # Compute tight destination ROI from the 4 corners of the aligned crop.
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
        return frame_rgb

    m_local = m_inv.copy()
    m_local[0, 2] -= float(x1)
    m_local[1, 2] -= float(y1)

    if face_mask is None:
        mask_2d = np.array(build_feathered_border_mask(crop_h), dtype=np.float32)
    else:
        mask_2d = np.asarray(face_mask, dtype=np.float32)
        if mask_2d.ndim == 3:
            mask_2d = mask_2d[..., 0] if mask_2d.shape[-1] == 1 else mask_2d[0]
        if mask_2d.shape != (crop_h, crop_w):
            mask_2d = cv2.resize(
                mask_2d, (crop_w, crop_h), interpolation=cv2.INTER_LINEAR
            )
        mask_2d = np.clip(mask_2d, 0.0, 1.0)

    # Zero out a 2px outer border so border-replicated warp pixels never bleed.
    valid_inset = build_feathered_border_mask(
        crop_h, border_fraction=2.0 / float(max(4, crop_h)), feather_fraction=0.02
    )
    effective_mask = mask_2d * valid_inset

    warped_crop = cv2.warpAffine(
        crop_img,
        m_local,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    warped_alpha = cv2.warpAffine(
        effective_mask,
        m_local,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0.0,),
    )
    alpha_3ch = np.clip(warped_alpha, 0.0, 1.0)[..., np.newaxis]

    roi_bg: np.ndarray = frame_rgb[y1:y2, x1:x2].astype(np.float32)
    blended = warped_crop.astype(np.float32) * alpha_3ch + roi_bg * (1.0 - alpha_3ch)
    frame_rgb[y1:y2, x1:x2] = np.clip(np.rint(blended), 0.0, 255.0).astype(np.uint8)
    return frame_rgb
