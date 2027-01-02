"""Shared pure vision/face utilities reused across pipeline modules."""

from __future__ import annotations

from app.engine.helpers.alignment import (
    ARCFACE_5_TEMPLATES,
    ARCFACE_DST,
    FFHQ_KPS,
    build_feathered_border_mask,
    calc_face_yaw_pitch,
    estimate_norm,
    get_arcface_template,
    paste_face_back,
    warp_face_by_landmark_5,
)
from app.engine.helpers.alignment_gpu import (
    build_feathered_border_mask_gpu,
    clear_gpu_alignment_caches,
    paste_face_back_gpu,
    warp_affine_fast_gpu,
    warp_face_by_landmark_5_gpu,
)
from app.engine.helpers.embedding import (
    average_embeddings,
    cosine_similarity,
    decode_embedding_b64,
    encode_embedding_b64,
    extract_onnx_emap,
    l2_normalize,
    project_inswapper_latent,
)
from app.engine.helpers.person_matcher import match_faces_to_persons

__all__ = [
    "ARCFACE_5_TEMPLATES",
    "ARCFACE_DST",
    "FFHQ_KPS",
    "average_embeddings",
    "build_feathered_border_mask",
    "build_feathered_border_mask_gpu",
    "calc_face_yaw_pitch",
    "clear_gpu_alignment_caches",
    "cosine_similarity",
    "decode_embedding_b64",
    "encode_embedding_b64",
    "estimate_norm",
    "extract_onnx_emap",
    "get_arcface_template",
    "l2_normalize",
    "match_faces_to_persons",
    "paste_face_back",
    "paste_face_back_gpu",
    "project_inswapper_latent",
    "warp_affine_fast_gpu",
    "warp_face_by_landmark_5",
    "warp_face_by_landmark_5_gpu",
]
