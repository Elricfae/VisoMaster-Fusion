"""Headless face enrollment, frame capture, and multi-clip Quick Scan clustering.

Reuses the shared ``PipelineExecutor`` (``retinaface`` + ``inswapper-arcface``)
so model weights are never double-loaded into VRAM. Contains zero Qt imports.
"""

from __future__ import annotations

import io
import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from app.core.models import (
    DetectedFaceRecord,
    PipelineStageConfig,
    encode_embedding_blob,
)
from app.engine.contracts import DetectedFaceData
from app.engine.helpers.embedding import cosine_similarity, l2_normalize
from app.engine.pipeline import PipelineExecutor

ScanProgressCallback = Callable[[int, int], None]


def _crop_square_face_jpeg(
    frame_rgb: np.ndarray,
    bbox_xyxy: np.ndarray,
    output_size: int = 180,
    pad_ratio: float = 0.25,
) -> bytes:
    """Crop a padded 1:1 square around ``bbox_xyxy`` and JPEG-encode it."""
    frame_h, frame_w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy[:4])
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    half_side = 0.5 * max(8.0, x2 - x1, y2 - y1) * (1.0 + pad_ratio)

    left = max(0, int(round(cx - half_side)))
    top = max(0, int(round(cy - half_side)))
    right = min(frame_w, int(round(cx + half_side)))
    bottom = min(frame_h, int(round(cy + half_side)))
    if right <= left or bottom <= top:
        crop = frame_rgb
    else:
        crop = frame_rgb[top:bottom, left:right]

    pil_img = Image.fromarray(crop, mode="RGB")
    side = min(pil_img.width, pil_img.height)
    if side > 0:
        crop_left = (pil_img.width - side) // 2
        crop_top = (pil_img.height - side) // 2
        pil_img = pil_img.crop((crop_left, crop_top, crop_left + side, crop_top + side))
    pil_img = pil_img.resize(
        (output_size, output_size), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=88)
    return buf.getvalue()


def _bbox_area(face: DetectedFaceData) -> float:
    x1, y1, x2, y2 = (float(v) for v in face.bbox_xyxy[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


class FaceEnrollmentService:
    """Extracts source/target face embeddings and clusters scanned timeline faces."""

    def __init__(
        self,
        executor: PipelineExecutor,
        detector_module_id: str = "retinaface",
        recognizer_module_id: str = "inswapper-arcface",
    ) -> None:
        self._executor = executor
        self._detector_module_id = detector_module_id
        self._recognizer_module_id = recognizer_module_id

    def _detect_and_embed_frame(self, frame_rgb: np.ndarray) -> list[DetectedFaceData]:
        """Run detector + recognizer stages through the shared ``PipelineExecutor``."""
        det_cls = self._executor.registry.get_module_class(self._detector_module_id)
        rec_cls = self._executor.registry.get_module_class(self._recognizer_module_id)
        if det_cls is None or rec_cls is None:
            raise RuntimeError(
                f"Required enrollment modules '{self._detector_module_id}' and "
                f"'{self._recognizer_module_id}' are not installed."
            )

        det_params = det_cls.get_default_params()
        det_params["large_face_pad_retry"] = True
        stages = (
            PipelineStageConfig(
                scope="global_pre",
                module_id=self._detector_module_id,
                position=0,
                params=det_params,
            ),
            PipelineStageConfig(
                scope="global_pre",
                module_id=self._recognizer_module_id,
                position=1,
                params=rec_cls.get_default_params(),
            ),
        )
        ctx = self._executor.execute_frame(
            frame_rgb=frame_rgb, frame_index=0, stages=stages
        )
        return [
            face
            for face in ctx.faces
            if face.embedding is not None and face.embedding.size > 0
        ]

    def extract_source_identity(
        self, image_path: Path
    ) -> tuple[np.ndarray, bytes, tuple[float, float, float, float]]:
        """Detect the primary face in ``image_path`` and return ``(embedding, thumb_jpg, bbox)``."""
        with Image.open(Path(image_path)) as pil_img:
            transposed = ImageOps.exif_transpose(pil_img) or pil_img
            frame_rgb = np.asarray(transposed.convert("RGB"), dtype=np.uint8)

        faces = self._detect_and_embed_frame(frame_rgb)
        if not faces:
            raise ValueError(
                f"No face detected in reference image '{Path(image_path).name}'."
            )

        primary = max(faces, key=_bbox_area)
        assert primary.embedding is not None
        unit_embedding = l2_normalize(primary.embedding)
        thumb_jpeg = _crop_square_face_jpeg(frame_rgb, primary.bbox_xyxy)
        bbox_tuple = (
            float(primary.bbox_xyxy[0]),
            float(primary.bbox_xyxy[1]),
            float(primary.bbox_xyxy[2]),
            float(primary.bbox_xyxy[3]),
        )
        return unit_embedding, thumb_jpeg, bbox_tuple

    def capture_faces_from_frame(
        self, frame_rgb: np.ndarray, clip_id: str, frame_index: int
    ) -> list[DetectedFaceRecord]:
        """Extract all detected faces from one RGB frame as ``DetectedFaceRecord``s."""
        faces = self._detect_and_embed_frame(frame_rgb)
        records: list[DetectedFaceRecord] = []
        for face in sorted(faces, key=_bbox_area, reverse=True):
            assert face.embedding is not None
            unit_embedding = l2_normalize(face.embedding)
            thumb_jpeg = _crop_square_face_jpeg(frame_rgb, face.bbox_xyxy)
            records.append(
                DetectedFaceRecord(
                    clip_id=clip_id,
                    frame_index=int(frame_index),
                    bbox_xyxy=(
                        float(face.bbox_xyxy[0]),
                        float(face.bbox_xyxy[1]),
                        float(face.bbox_xyxy[2]),
                        float(face.bbox_xyxy[3]),
                    ),
                    score=float(face.score),
                    embedding_blob=encode_embedding_blob(unit_embedding),
                    thumbnail_blob=thumb_jpeg,
                )
            )
        return records

    def scan_frames_and_cluster(
        self,
        sampled_frames: Iterable[tuple[str, int, np.ndarray]],
        *,
        total_samples: int = 0,
        similarity_threshold: float = 0.55,
        max_samples_per_cluster: int = 5,
        on_progress: ScanProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[list[DetectedFaceRecord]]:
        """Scan sampled frames and group faces into identity clusters by cosine similarity."""
        clusters: list[tuple[np.ndarray, list[DetectedFaceRecord]]] = []

        for idx, (clip_id, frame_index, frame_rgb) in enumerate(sampled_frames):
            if cancel_event is not None and cancel_event.is_set():
                break

            frame_records = self.capture_faces_from_frame(
                frame_rgb, clip_id=clip_id, frame_index=frame_index
            )
            for record in frame_records:
                if not record.embedding_blob:
                    continue
                emb: np.ndarray = np.frombuffer(
                    record.embedding_blob, dtype="<f4"
                ).copy()
                best_cluster_idx = -1
                best_sim = -1.0
                for c_idx, (centroid, _members) in enumerate(clusters):
                    sim = cosine_similarity(emb, centroid)
                    if sim >= similarity_threshold and sim > best_sim:
                        best_sim = sim
                        best_cluster_idx = c_idx

                if best_cluster_idx >= 0:
                    centroid, members = clusters[best_cluster_idx]
                    if len(members) < max_samples_per_cluster:
                        members.append(record)
                        # Update running L2-normalized centroid for stable matching.
                        n = float(len(members))
                        updated_centroid = l2_normalize(
                            centroid * ((n - 1.0) / n) + emb * (1.0 / n)
                        )
                        clusters[best_cluster_idx] = (updated_centroid, members)
                else:
                    clusters.append((l2_normalize(emb), [record]))

            if on_progress is not None:
                on_progress(idx + 1, max(idx + 1, total_samples))

        clusters.sort(key=lambda pair: len(pair[1]), reverse=True)
        return [members for _centroid, members in clusters]
