"""RetinaFace (det_10g) preprocessing, anchor decoding, keypoint-aware NMS, and filtering."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from app.engine.contracts import DetectedFaceData
from app.engine.helpers.alignment import (
    estimate_face_roll_angle_deg,
    trans_points2d,
    unrotate_bboxes,
)

# Explicit ONNX output tensor order for det_10g.onnx across strides (8, 16, 32).
RETINAFACE_OUTPUT_NAMES: tuple[str, ...] = (
    "448",
    "471",
    "494",
    "451",
    "474",
    "497",
    "454",
    "477",
    "500",
)
FEATURE_STRIDES: tuple[int, int, int] = (8, 16, 32)
ANCHORS_PER_CELL = 2
_HARD_DUPLICATE_IOU = 0.70
_MIN_KPS_SEPARATION_RATIO = 0.30


def letterbox_preprocess(
    frame_rgb: np.ndarray, target_size: int
) -> tuple[np.ndarray, float, float, int]:
    """Resize RGB frame preserving aspect ratio, zero-pad bottom/right, and normalize."""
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

    interp = cv2.INTER_AREA if scale_x < 1.0 or scale_y < 1.0 else cv2.INTER_LINEAR
    resized_rgb = cv2.resize(
        frame_rgb, (resized_width, resized_height), interpolation=interp
    )
    canvas: np.ndarray = np.zeros((target_size, target_size, 3), dtype=np.float32)
    canvas[:resized_height, :resized_width, :] = resized_rgb.astype(np.float32)

    # RetinaFace det_10g expects RGB normalized to [-1.0, 1.0] in NCHW layout.
    normalized_hwc = (canvas - 127.5) / 128.0
    input_batch = np.ascontiguousarray(
        np.transpose(normalized_hwc, (2, 0, 1))[np.newaxis, ...], dtype=np.float32
    )
    return input_batch, scale_x, scale_y, resized_height


def pad_replicate_25pct(frame_rgb: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Pad an RGB frame symmetrically by 25% with edge replication for close-up portraits."""
    frame_h, frame_w = frame_rgb.shape[:2]
    pad_y = max(1, int(round(frame_h * 0.25)))
    pad_x = max(1, int(round(frame_w * 0.25)))
    padded = cv2.copyMakeBorder(
        frame_rgb,
        pad_y,
        pad_y,
        pad_x,
        pad_x,
        borderType=cv2.BORDER_REPLICATE,
    )
    return np.ascontiguousarray(padded, dtype=np.uint8), pad_x, pad_y


def rotate_image_cpu(frame_rgb: np.ndarray, angle_deg: int) -> np.ndarray:
    """Rotate an HWC numpy frame clockwise by ``0``, ``90``, ``180``, or ``270`` degrees."""
    angle = int(angle_deg) % 360
    if angle == 90:
        return np.ascontiguousarray(cv2.rotate(frame_rgb, cv2.ROTATE_90_CLOCKWISE))
    if angle == 180:
        return np.ascontiguousarray(cv2.rotate(frame_rgb, cv2.ROTATE_180))
    if angle == 270:
        return np.ascontiguousarray(
            cv2.rotate(frame_rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
        )
    return frame_rgb


def greedy_nms_xyxy(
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


def keypoint_aware_nms_xyxy(
    boxes_xyxy: np.ndarray,
    scores: np.ndarray,
    kps_5: np.ndarray,
    base_iou_threshold: float = 0.40,
    hard_duplicate_iou: float = _HARD_DUPLICATE_IOU,
    min_kps_separation_ratio: float = _MIN_KPS_SEPARATION_RATIO,
) -> list[int]:
    """Suppress duplicate face boxes while preserving closely overlapping faces.

    Matches legacy ``FaceDetectors.apply_keypoint_aware_nms``:
    - Pairs with IoU >= ``hard_duplicate_iou`` (0.70) are always suppressed.
    - Pairs with ``base_iou_threshold <= IoU < hard_duplicate_iou`` are kept
      when both detections have valid 5-point keypoints whose centroids are
      separated by at least ``min_kps_separation_ratio * min_side``.
    """
    num_boxes = int(boxes_xyxy.shape[0])
    if num_boxes <= 1:
        return list(range(num_boxes))

    hard_thr = max(float(base_iou_threshold), float(hard_duplicate_iou))
    pre_keep = greedy_nms_xyxy(boxes_xyxy, scores, hard_thr)[:512]
    if len(pre_keep) <= 1:
        return pre_keep

    sub_boxes = boxes_xyxy[pre_keep]
    sub_kps = kps_5[pre_keep]
    x1 = sub_boxes[:, 0]
    y1 = sub_boxes[:, 1]
    x2 = sub_boxes[:, 2]
    y2 = sub_boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    box_sides = np.minimum(np.maximum(1.0, x2 - x1), np.maximum(1.0, y2 - y1))

    kps_centroids = sub_kps.mean(axis=1)
    kps_span = (sub_kps.max(axis=1) - sub_kps.min(axis=1)).max(axis=1)
    kps_valid = np.all(np.isfinite(kps_centroids), axis=1) & (kps_span > 1.0)

    count = len(pre_keep)
    suppressed: np.ndarray = np.zeros(count, dtype=bool)
    kept_local: list[int] = []

    for idx in range(count):
        if suppressed[idx]:
            continue
        kept_local.append(idx)
        if idx + 1 >= count:
            break

        rest = slice(idx + 1, count)
        inter_x1 = np.maximum(x1[idx], x1[rest])
        inter_y1 = np.maximum(y1[idx], y1[rest])
        inter_x2 = np.minimum(x2[idx], x2[rest])
        inter_y2 = np.minimum(y2[idx], y2[rest])
        inter_area = np.maximum(0.0, inter_x2 - inter_x1) * np.maximum(
            0.0, inter_y2 - inter_y1
        )
        union_area = areas[idx] + areas[rest] - inter_area
        ious = inter_area / np.maximum(union_area, 1e-6)

        hard_dup = ious >= hard_thr
        soft_overlap = (ious >= base_iou_threshold) & (~hard_dup)
        if np.any(soft_overlap):
            if bool(kps_valid[idx]):
                centroid_dist = np.linalg.norm(
                    kps_centroids[rest] - kps_centroids[idx], axis=1
                )
                min_pair_side = np.minimum(box_sides[idx], box_sides[rest])
                same_face = (~kps_valid[rest]) | (
                    centroid_dist < (min_kps_separation_ratio * min_pair_side)
                )
                soft_dup = soft_overlap & same_face
            else:
                soft_dup = soft_overlap
            suppressed[rest] |= hard_dup | soft_dup
        else:
            suppressed[rest] |= hard_dup

    return [pre_keep[pos] for pos in kept_local]


def get_anchor_centers(
    anchor_cache: dict[tuple[int, int, int], np.ndarray],
    grid_height: int,
    grid_width: int,
    stride: int,
) -> np.ndarray:
    """Return cached ``(N, 2)`` anchor center coordinates for one feature stride."""
    cache_key = (grid_height, grid_width, stride)
    cached = anchor_cache.get(cache_key)
    if cached is not None:
        return cached

    row_grid, col_grid = np.mgrid[:grid_height, :grid_width]
    grid_coords = np.stack((col_grid, row_grid), axis=-1).astype(np.float32)
    centers = (grid_coords * float(stride)).reshape(-1, 2)
    tiled_centers = np.stack([centers] * ANCHORS_PER_CELL, axis=1).reshape(-1, 2)
    anchor_cache[cache_key] = tiled_centers
    return tiled_centers


def decode_retinaface_raw_candidates(
    raw_outputs: Sequence[np.ndarray],
    *,
    target_size: int,
    scale_x: float,
    scale_y: float,
    score_threshold: float,
    anchor_cache: dict[tuple[int, int, int], np.ndarray],
    pad_x: int = 0,
    pad_y: int = 0,
    rotation_angle: int = 0,
    inv_rot_matrix: np.ndarray | None = None,
    orig_width: int = 0,
    orig_height: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode raw stride outputs into unscaled original-frame ``(boxes, kps, scores)``."""
    collected_boxes: list[np.ndarray] = []
    collected_kps: list[np.ndarray] = []
    collected_scores: list[np.ndarray] = []
    stride_count = len(FEATURE_STRIDES)

    for stride_idx, stride in enumerate(FEATURE_STRIDES):
        stride_scores = np.asarray(raw_outputs[stride_idx], dtype=np.float32).reshape(-1)
        keep_indices = np.where(stride_scores >= score_threshold)[0]
        if keep_indices.size == 0:
            continue

        grid_dim = target_size // stride
        anchor_centers = get_anchor_centers(anchor_cache, grid_dim, grid_dim, stride)[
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
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0, 5, 2), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    boxes = np.concatenate(collected_boxes, axis=0)
    kps = np.concatenate(collected_kps, axis=0)
    scores = np.concatenate(collected_scores, axis=0)

    # Undo letterbox scale and optional close-up replicate padding.
    boxes[:, [0, 2]] = boxes[:, [0, 2]] / scale_x - float(pad_x)
    boxes[:, [1, 3]] = boxes[:, [1, 3]] / scale_y - float(pad_y)
    kps[:, :, 0] = kps[:, :, 0] / scale_x - float(pad_x)
    kps[:, :, 1] = kps[:, :, 1] / scale_y - float(pad_y)

    # On rotated passes (90/180/270°), keep only faces that appear roughly upright
    # in the rotated frame (|roll| <= 60°) to eliminate false rotated echoes.
    if rotation_angle % 360 != 0 and boxes.shape[0] > 0:
        keep_rot = [
            idx
            for idx in range(boxes.shape[0])
            if abs(estimate_face_roll_angle_deg(kps[idx])) <= 60.0
        ]
        if not keep_rot:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0, 5, 2), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        boxes = boxes[keep_rot]
        kps = kps[keep_rot]
        scores = scores[keep_rot]
        if inv_rot_matrix is not None:
            boxes = unrotate_bboxes(boxes, inv_rot_matrix, orig_width, orig_height)
            kps = trans_points2d(kps, inv_rot_matrix)

    return boxes, kps, scores


def filter_and_build_faces(
    all_boxes: np.ndarray,
    all_kps: np.ndarray,
    all_scores: np.ndarray,
    *,
    frame_height: int,
    frame_width: int,
    nms_iou_threshold: float,
    max_faces: int,
    use_keypoint_nms: bool = True,
    min_face_pixels: int = 16,
) -> list[DetectedFaceData]:
    """Run NMS, pose-tolerant sanity check, non-linear sorting, and min-size filter."""
    if all_boxes.shape[0] == 0:
        return []

    if use_keypoint_nms:
        kept_indices = keypoint_aware_nms_xyxy(
            all_boxes, all_scores, all_kps, base_iou_threshold=nms_iou_threshold
        )
    else:
        kept_indices = greedy_nms_xyxy(all_boxes, all_scores, nms_iou_threshold)

    if not kept_indices:
        return []

    boxes = all_boxes[kept_indices]
    kps = all_kps[kept_indices]
    scores = all_scores[kept_indices]

    # Pose-tolerant geometric sanity check: require >= 2 of 5 keypoints within
    # generously padded bounding box (40% margin, min 10px).
    box_w = np.maximum(1.0, boxes[:, 2] - boxes[:, 0])
    box_h = np.maximum(1.0, boxes[:, 3] - boxes[:, 1])
    margin_x = np.maximum(box_w * 0.40, 10.0)
    margin_y = np.maximum(box_h * 0.40, 10.0)

    in_bounds = (
        (kps[:, :, 0] >= (boxes[:, 0] - margin_x)[:, None])
        & (kps[:, :, 0] <= (boxes[:, 2] + margin_x)[:, None])
        & (kps[:, :, 1] >= (boxes[:, 1] - margin_y)[:, None])
        & (kps[:, :, 1] <= (boxes[:, 3] + margin_y)[:, None])
    )
    valid_mask = in_bounds.sum(axis=1) >= 2
    if min_face_pixels > 0:
        valid_mask &= np.minimum(box_w, box_h) >= float(min_face_pixels)

    boxes = boxes[valid_mask]
    kps = kps[valid_mask]
    scores = scores[valid_mask]
    if boxes.shape[0] == 0:
        return []

    # Legacy non-linear score/area sorting when candidates exceed max_faces.
    if max_faces > 0 and boxes.shape[0] > max_faces:
        areas = np.maximum(1.0, (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
        norm_scores = scores / (float(np.max(scores)) + 1e-6)
        norm_areas = areas / (float(np.max(areas)) + 1e-6)
        combined = (norm_scores**2) * 0.8 + norm_areas * 0.2
        order = np.argsort(combined)[::-1][:max_faces]
    else:
        order = np.argsort(scores)[::-1]

    boxes = boxes[order]
    kps = kps[order]
    scores = scores[order]

    detected_faces: list[DetectedFaceData] = []
    for idx in range(boxes.shape[0]):
        clipped_box = boxes[idx].copy()
        clipped_box[[0, 2]] = np.clip(clipped_box[[0, 2]], 0.0, float(frame_width))
        clipped_box[[1, 3]] = np.clip(clipped_box[[1, 3]], 0.0, float(frame_height))
        detected_faces.append(
            DetectedFaceData(
                bbox_xyxy=clipped_box.astype(np.float32),
                score=float(scores[idx]),
                landmarks_5=kps[idx].astype(np.float32),
            )
        )
    return detected_faces


def decode_retinaface_outputs(
    raw_outputs: Sequence[np.ndarray],
    *,
    target_size: int,
    scale_x: float,
    scale_y: float,
    frame_height: int,
    frame_width: int,
    score_threshold: float,
    nms_iou_threshold: float,
    max_faces: int,
    anchor_cache: dict[tuple[int, int, int], np.ndarray],
    pad_x: int = 0,
    pad_y: int = 0,
    use_keypoint_nms: bool = True,
    min_face_pixels: int = 16,
) -> list[DetectedFaceData]:
    """Single-orientation convenience wrapper decoding and filtering RetinaFace outputs."""
    boxes, kps, scores = decode_retinaface_raw_candidates(
        raw_outputs,
        target_size=target_size,
        scale_x=scale_x,
        scale_y=scale_y,
        score_threshold=score_threshold,
        anchor_cache=anchor_cache,
        pad_x=pad_x,
        pad_y=pad_y,
    )
    return filter_and_build_faces(
        boxes,
        kps,
        scores,
        frame_height=frame_height,
        frame_width=frame_width,
        nms_iou_threshold=nms_iou_threshold,
        max_faces=max_faces,
        use_keypoint_nms=use_keypoint_nms,
        min_face_pixels=min_face_pixels,
    )
