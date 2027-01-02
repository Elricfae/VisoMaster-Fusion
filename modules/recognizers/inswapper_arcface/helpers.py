"""Preprocessing helpers for Inswapper ArcFace (w600k_r50.onnx)."""

from __future__ import annotations

import cv2
import numpy as np

from app.engine.helpers.alignment import calc_face_yaw_pitch, estimate_norm


def prepare_arcface_batch(
    frame_rgb: np.ndarray, landmarks_5: np.ndarray, alignment_mode: str = "Auto"
) -> np.ndarray:
    """Align a detected face to 112x112 RGB (zero-padded) and normalize to ``[-1.0, 1.0]``."""
    if alignment_mode == "Opal":
        template_mode = "arcface112"
    elif alignment_mode == "Optimal":
        template_mode = "arcfacemap"
    else:
        yaw_deg, _ = calc_face_yaw_pitch(landmarks_5)
        template_mode = "arcfacemap" if abs(yaw_deg) > 45.0 else "arcface112"

    affine_matrix, _ = estimate_norm(landmarks_5, image_size=112, mode=template_mode)
    warped_rgb = cv2.warpAffine(
        frame_rgb,
        affine_matrix,
        (112, 112),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    normalized = (warped_rgb.astype(np.float32) - 127.5) / 127.5
    return np.ascontiguousarray(
        np.transpose(normalized, (2, 0, 1))[np.newaxis, ...], dtype=np.float32
    )
