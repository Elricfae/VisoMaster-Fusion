"""Classic TensorRT precision whitelisting, cache validation, and isolated build probe."""

from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from app.core.console import log_error, log_info, log_warn
from app.core.events import EventBus
from app.core.paths import (
    get_project_root,
    get_trt_engine_dir,
    get_trt_engines_root,
)
from app.engine.backends.gpu_memory import supports_trt_bf16
from app.engine.contracts import ModelAsset

_MIN_WORKSPACE_BYTES = 1073741824  # 1 GiB
_FALLBACK_WORKSPACE_BYTES = 2147483648  # 2 GiB
_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*]')
_ENGINE_NAME_RE = re.compile(rb"[A-Za-z0-9_. -]+\.engine")


def _safe_key(cache_key: str) -> str:
    return _UNSAFE_CHARS.sub("_", cache_key.strip()) or "model"


def resolve_whitelisted_trt_precision(asset: ModelAsset, gpu_id: int) -> str:
    """Resolve the exact TensorRT precision strictly within ``asset.trt_allowed_precisions``.

    Models are NEVER permitted to run in an unwhitelisted precision. When a
    BF16-whitelisted model is loaded on a pre-Ampere GPU (``sm_<80``), it falls
    back strictly to ``FP32`` (if whitelisted) or the next whitelisted
    non-BF16 precision.
    """
    allowed = tuple(
        p.strip().upper()
        for p in asset.trt_allowed_precisions
        if p.strip().upper() in ("FP16", "BF16", "FP32")
    )
    if not allowed:
        allowed = ("FP32",)

    preferred = asset.trt_default_precision.strip().upper()
    if preferred not in allowed:
        preferred = allowed[0]

    if preferred == "BF16" and not supports_trt_bf16(gpu_id):
        if "FP32" in allowed:
            log_info(
                "TRT",
                f"{asset.cache_key}: GPU {gpu_id} lacks native BF16 (sm_80+); "
                "using whitelisted FP32 fallback.",
            )
            return "FP32"
        non_bf16 = [p for p in allowed if p != "BF16"]
        if non_bf16:
            return non_bf16[0]
        raise RuntimeError(
            f"Model {asset.cache_key} only allows BF16 which GPU {gpu_id} does not support."
        )

    return preferred


def get_trt_runtime_tag(gpu_id: int) -> str:
    """Return a stable runtime compatibility tag ``ortX_Y_trtA_B_smCC``."""
    ort_ver = "0_0"
    trt_ver = "0_0"
    sm_tag = "sm00"

    try:
        import onnxruntime as ort

        parts = str(getattr(ort, "__version__", "0.0")).split(".")
        ort_ver = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]
    except Exception:
        pass

    try:
        import tensorrt as trt

        parts = str(getattr(trt, "__version__", "0.0")).split(".")
        trt_ver = f"{parts[0]}_{parts[1]}" if len(parts) >= 2 else parts[0]
    except Exception:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(gpu_id)
            sm_tag = f"sm{int(major)}{int(minor)}"
    except Exception:
        pass

    return f"ort{ort_ver}_trt{trt_ver}_{sm_tag}"


def build_trt_cache_prefix(asset: ModelAsset, gpu_id: int) -> str:
    """Return the version-tagged TensorRT engine cache prefix for ``asset``."""
    return f"{_safe_key(asset.cache_key)}_{get_trt_runtime_tag(gpu_id)}"


def compute_trt_workspace_bytes(gpu_id: int) -> int:
    """Allocate 20% of GPU VRAM for TensorRT workspace (minimum 1 GiB)."""
    try:
        import torch

        if torch.cuda.is_available():
            total_vram = int(torch.cuda.get_device_properties(gpu_id).total_memory)
            return max(int(total_vram * 0.20), _MIN_WORKSPACE_BYTES)
    except Exception:
        pass
    return _FALLBACK_WORKSPACE_BYTES


def build_trt_ep_options(
    asset: ModelAsset,
    gpu_id: int,
    precision: str,
    cache_dir: Path,
    *,
    for_build: bool,
    matched_prefix: str | None = None,
    stream_handle: str | None = None,
    cuda_graph_enable: bool = False,
) -> dict[str, Any]:
    """Construct tuned classic ``TensorrtExecutionProvider`` options."""
    safe = _safe_key(asset.cache_key)
    prefix = matched_prefix or build_trt_cache_prefix(asset, gpu_id)
    precision_upper = precision.strip().upper()

    options: dict[str, Any] = {
        "device_id": int(gpu_id),
        "trt_engine_cache_enable": True,
        "trt_timing_cache_enable": True,
        "trt_timing_cache_path": str(get_trt_engines_root()),
        "trt_layer_norm_fp32_fallback": True,
        "trt_max_workspace_size": compute_trt_workspace_bytes(gpu_id),
        "trt_builder_optimization_level": int(asset.trt_default_opt_level),
        "trt_auxiliary_streams": 0,
        "trt_context_memory_sharing_enable": bool(asset.trt_context_memory_sharing),
    }

    if precision_upper == "FP16":
        options["trt_fp16_enable"] = True
    elif precision_upper == "BF16":
        options["trt_fp16_enable"] = False
        options["trt_bf16_enable"] = True
    else:
        options["trt_fp16_enable"] = False

    if for_build:
        options["trt_dump_ep_context_model"] = True
        options["trt_ep_context_file_path"] = str(cache_dir / f"{safe}_ctx.onnx")
        options["trt_engine_cache_path"] = "."
        options["trt_engine_cache_prefix"] = prefix
        if asset.trt_profile_min_shapes:
            options["trt_profile_min_shapes"] = asset.trt_profile_min_shapes
        if asset.trt_profile_opt_shapes:
            options["trt_profile_opt_shapes"] = asset.trt_profile_opt_shapes
        if asset.trt_profile_max_shapes:
            options["trt_profile_max_shapes"] = asset.trt_profile_max_shapes
    else:
        options["trt_dump_ep_context_model"] = False
        options["trt_engine_cache_path"] = str(cache_dir)
        options["trt_engine_cache_prefix"] = prefix
        if stream_handle is not None:
            options["user_compute_stream"] = stream_handle
        if cuda_graph_enable:
            options["trt_cuda_graph_enable"] = True

    return options


def _extract_engine_names_from_ctx(ctx_path: Path) -> list[str]:
    engine_names: list[str] = []
    try:
        import onnx

        model = onnx.load(str(ctx_path), load_external_data=False)
        for node in model.graph.node:
            if node.op_type != "EPContext":
                continue
            for attr in node.attribute:
                if attr.name == "ep_cache_context" and attr.s:
                    val = (
                        attr.s.decode("utf-8", errors="ignore")
                        .strip()
                        .replace("\\", "/")
                    )
                    if val.lower().endswith(".engine"):
                        base = os.path.basename(val)
                        if base:
                            engine_names.append(base)
        if engine_names:
            return list(dict.fromkeys(engine_names))
    except Exception:
        pass

    try:
        content = ctx_path.read_bytes()
        matches = _ENGINE_NAME_RE.findall(content)
        return list(
            dict.fromkeys(m.decode("utf-8", errors="ignore").strip() for m in matches)
        )
    except OSError:
        return []


def _engine_matches_precision(engine_name: str, precision: str) -> bool:
    lower = engine_name.lower()
    target = precision.strip().upper()
    if re.search(r"_bf16_sm\d+(?:_[a-z0-9]+)*\.engine$", lower):
        return target == "BF16"
    if re.search(r"_fp16_sm\d+(?:_[a-z0-9]+)*\.engine$", lower):
        return target == "FP16"
    if re.search(r"_sm\d+(?:_[a-z0-9]+)*\.engine$", lower):
        return target == "FP32"
    if "_bf16_" in lower:
        return target == "BF16"
    if "_fp16_" in lower:
        return target == "FP16"
    return target != "BF16"


def find_valid_trt_cache(
    asset: ModelAsset,
    gpu_id: int,
    precision: str,
) -> tuple[Path | None, Path | None, str | None]:
    """Check ``RT-Engines/TRT/<PRECISION>/`` for a runtime-compatible cached engine.

    Returns ``(ctx_path, engine_dir, matched_prefix)`` or ``(None, None, None)``.
    """
    cache_dir = get_trt_engine_dir(precision)
    safe = _safe_key(asset.cache_key)
    expected_prefix = build_trt_cache_prefix(asset, gpu_id)
    ctx_path = cache_dir / f"{safe}_ctx.onnx"
    if not ctx_path.is_file():
        return None, None, None

    engine_names = _extract_engine_names_from_ctx(ctx_path)
    if not engine_names:
        return None, None, None

    for eng_name in engine_names:
        if not eng_name.startswith(f"{expected_prefix}_"):
            return None, None, None
        if not _engine_matches_precision(eng_name, precision):
            return None, None, None
        if not (cache_dir / eng_name).is_file():
            return None, None, None

    return ctx_path, cache_dir, expected_prefix


def _read_onnx_io_names(onnx_path: Path) -> tuple[list[str], list[str]] | None:
    try:
        import onnx

        model = onnx.load(str(onnx_path), load_external_data=False)
        initializers = {init.name for init in model.graph.initializer}
        inputs = [inp.name for inp in model.graph.input if inp.name not in initializers]
        outputs = [out.name for out in model.graph.output]
        return inputs, outputs
    except Exception:
        return None


def is_ep_context_safe_for_direct_load(
    ctx_path: Path,
    onnx_path: Path,
    engine_dir: Path,
) -> bool:
    """Return ``True`` only when ``ctx_path`` is a single-subgraph IO-identical match."""
    engine_names = _extract_engine_names_from_ctx(ctx_path)
    if len(engine_names) != 1:
        return False

    # Reject multi-subgraph TRT models (e.g. *_0_... alongside *_1_...).
    match = re.match(r"^(.+_\d+)_(\d+)(_.+\.engine)$", engine_names[0])
    if match and engine_dir.is_dir():
        stem, sub_idx = match.group(1), match.group(2)
        for entry in engine_dir.iterdir():
            if not entry.name.endswith(".engine") or not entry.name.startswith(
                f"{stem}_"
            ):
                continue
            other = re.match(r"^(.+_\d+)_(\d+)(_.+\.engine)$", entry.name)
            if other and other.group(1) == stem and other.group(2) != sub_idx:
                return False

    onnx_io = _read_onnx_io_names(onnx_path)
    ctx_io = _read_onnx_io_names(ctx_path)
    if onnx_io is None or ctx_io is None:
        return False
    return bool(onnx_io[0]) and onnx_io == ctx_io


def clean_model_trt_cache(asset: ModelAsset, precision: str) -> None:
    """Remove partial or stale TensorRT cache files for ``asset`` in ``precision``."""
    cache_dir = get_trt_engine_dir(precision)
    safe = _safe_key(asset.cache_key)
    ctx_path = cache_dir / f"{safe}_ctx.onnx"
    if ctx_path.is_file():
        for eng_name in _extract_engine_names_from_ctx(ctx_path):
            eng_file = cache_dir / eng_name
            if eng_file.is_file():
                with contextlib.suppress(OSError):
                    eng_file.unlink()
        with contextlib.suppress(OSError):
            ctx_path.unlink()

    if cache_dir.is_dir():
        for entry in cache_dir.iterdir():
            if not entry.is_file():
                continue
            if entry.name.startswith(f"{safe}_") and entry.suffix in (
                ".engine",
                ".profile",
                ".cache",
            ):
                with contextlib.suppress(OSError):
                    entry.unlink()


def run_isolated_trt_build_probe(
    model_path: Path,
    asset: ModelAsset,
    gpu_id: int,
    precision: str,
    trt_options: dict[str, Any],
    cuda_options: dict[str, Any],
    *,
    event_bus: EventBus | None = None,
    timeout_seconds: int = 900,
) -> bool:
    """Build a classic TensorRT engine inside an isolated child Python process."""
    config = {
        "model_path": str(model_path),
        "providers": [
            ["TensorrtExecutionProvider", trt_options],
            ["CUDAExecutionProvider", cuda_options],
            "CPUExecutionProvider",
        ],
        "trt_options": trt_options,
        "session_options": {"intra_op_num_threads": 1},
        "fixed_dims": [[name, int(val)] for name, val in asset.trt_rtx_fixed_dims],
    }

    log_info(
        "TRT Build",
        f"Building {asset.cache_key} ({precision}, opt_level={asset.trt_default_opt_level}) "
        f"on GPU {gpu_id} in isolated subprocess...",
    )
    if event_bus is not None:
        event_bus.emit(
            "engine.trt_build_started",
            {
                "model_id": asset.cache_key,
                "model_name": model_path.name,
                "precision": precision,
            },
        )

    config_path: str | None = None
    proc: subprocess.Popen[str] | None = None
    t0 = time.monotonic()
    success = False
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".json",
            prefix="viso_trt_probe_",
            delete=False,
            encoding="utf-8",
        ) as handle:
            json.dump(config, handle)
            config_path = handle.name

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "app.engine.backends.trt_probe_runner",
            config_path,
        ]
        creation_flags = 0x08000000 if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd,
            cwd=str(get_project_root()),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=creation_flags,
        )

        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            if "[TRT Probe]" in line:
                log_info("TRT Build", line.replace("[TRT Probe]", "").strip())
            elif "[E:" in line or "[F:" in line or "ERROR" in line:
                log_error("TRT Build", line)
            elif "Building" in line or "Finished" in line or "Serialized" in line:
                log_info("TRT Build", line)

        rc = proc.wait(timeout=timeout_seconds)
        elapsed = time.monotonic() - t0
        if rc == 0:
            log_info(
                "TRT Build",
                f"Finished building {asset.cache_key} ({precision}) in {elapsed:.1f}s.",
            )
            success = True
            return True

        log_warn(
            "TRT Build",
            f"Probe exited with code {rc} for {asset.cache_key} ({precision}); cleaning partial cache.",
        )
        clean_model_trt_cache(asset, precision)
        return False
    except subprocess.TimeoutExpired:
        log_error(
            "TRT Build",
            f"Timed out after {timeout_seconds}s building {asset.cache_key}; terminating probe.",
        )
        if proc is not None:
            proc.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                proc.wait(timeout=10)
            if proc.poll() is None:
                proc.kill()
        clean_model_trt_cache(asset, precision)
        return False
    except Exception as exc:
        log_error("TRT Build", f"Isolated build failed for {asset.cache_key}: {exc}")
        clean_model_trt_cache(asset, precision)
        return False
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
        if config_path:
            with contextlib.suppress(OSError):
                os.remove(config_path)
        if event_bus is not None:
            event_bus.emit(
                "engine.trt_build_finished",
                {
                    "model_id": asset.cache_key,
                    "model_name": model_path.name,
                    "precision": precision,
                    "success": success,
                },
            )
