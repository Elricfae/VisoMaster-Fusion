"""Shared face embedding normalization, cosine similarity, and ONNX emap helpers."""

from __future__ import annotations

import base64
import gc
import threading
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.core.models import decode_embedding_blob, encode_embedding_blob

_EMAP_CACHE: dict[Path, np.ndarray] = {}
_EMAP_LOCK = threading.Lock()


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    """Return a contiguous 1-D L2-normalized float32 vector (or zeros if degenerate)."""
    arr = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm_val = float(np.linalg.norm(arr))
    if not np.isfinite(norm_val) or norm_val <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return np.ascontiguousarray(arr / norm_val, dtype=np.float32)


def cosine_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Compute cosine similarity in ``[-1.0, 1.0]`` between two embedding vectors."""
    unit_a = l2_normalize(emb_a)
    unit_b = l2_normalize(emb_b)
    if unit_a.shape != unit_b.shape or unit_a.size == 0:
        return 0.0
    score = float(np.dot(unit_a, unit_b))
    if not np.isfinite(score):
        return 0.0
    return max(-1.0, min(1.0, score))


def average_embeddings(embeddings: Sequence[np.ndarray]) -> np.ndarray | None:
    """Compute the L2-normalized mean of one or more embedding vectors."""
    valid = [l2_normalize(emb) for emb in embeddings if emb is not None and emb.size > 0]
    if not valid:
        return None
    mean_vec = np.mean(np.stack(valid, axis=0), axis=0)
    return l2_normalize(mean_vec)


def extract_onnx_emap(onnx_path: Path) -> np.ndarray:
    """Read and cache the ``(512, 512)`` ``emap`` projection matrix from an ONNX graph."""
    resolved = Path(onnx_path).resolve()
    with _EMAP_LOCK:
        cached = _EMAP_CACHE.get(resolved)
        if cached is not None:
            return cached

    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(resolved))
    graph = model.graph
    emap_init = None
    for initializer in graph.initializer:
        if initializer.name == "emap":
            emap_init = initializer
            break
    if emap_init is None and graph.initializer:
        last_init = graph.initializer[-1]
        if tuple(last_init.dims) == (512, 512):
            emap_init = last_init

    if emap_init is None:
        del graph, model
        gc.collect()
        raise ValueError(f"Could not locate (512, 512) emap initializer in {resolved.name}.")

    emap_arr = np.ascontiguousarray(numpy_helper.to_array(emap_init), dtype=np.float32)
    del emap_init, graph, model
    gc.collect()
    if emap_arr.shape != (512, 512):
        raise ValueError(f"Expected emap shape (512, 512), got {emap_arr.shape}.")

    with _EMAP_LOCK:
        _EMAP_CACHE[resolved] = emap_arr
    return emap_arr


def project_inswapper_latent(
    source_embedding: np.ndarray, emap: np.ndarray
) -> np.ndarray:
    """Project a 512-D ArcFace embedding through ``emap`` into Inswapper latent space."""
    unit_src = l2_normalize(source_embedding).reshape(1, -1)
    latent = np.dot(unit_src, emap).astype(np.float32, copy=False)
    norm_val = float(np.linalg.norm(latent))
    if np.isfinite(norm_val) and norm_val > 1e-12:
        latent = latent / norm_val
    return np.ascontiguousarray(latent, dtype=np.float32)


def encode_embedding_b64(embedding: np.ndarray) -> str:
    """Encode a 1-D embedding array as base64 little-endian float32 bytes for JSON storage."""
    return base64.b64encode(encode_embedding_blob(embedding)).decode("ascii")


def decode_embedding_b64(b64_text: str | None) -> np.ndarray | None:
    """Decode a base64 float32 embedding string back into a 1-D float32 array."""
    if not isinstance(b64_text, str) or not b64_text:
        return None
    try:
        raw_bytes = base64.b64decode(b64_text)
        arr = decode_embedding_blob(raw_bytes)
        return arr if arr.size > 0 else None
    except Exception:
        return None
