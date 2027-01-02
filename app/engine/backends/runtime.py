"""Cross-platform inference backend runtime with hybrid routing, strict TRT whitelisting, and VRAM telemetry."""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

from app.core.console import log_info, log_warn
from app.core.events import EventBus
from app.core.models import AppSettings
from app.core.paths import get_model_assets_dir, get_trt_engine_dir
from app.engine.backends import grouped_launch, trt_builder, trt_rtx
from app.engine.backends.devices import (
    GpuDeviceInfo,
    clamp_gpu_id,
    list_available_gpus,
    list_selectable_providers,
)
from app.engine.backends.dll_bootstrap import register_windows_nvidia_dll_dirs
from app.engine.backends.gpu_memory import query_gpu_memory_mb, supports_trt_bf16
from app.engine.backends.iobinding import (
    OnnxSessionHandle,
    get_session_io_names,
    ort_inference_gate,
    safe_empty_cuda_cache,
)
from app.engine.contracts import ModelAsset

logger = logging.getLogger(__name__)

# Ordered from fastest hardware-accelerated provider down to universal CPU fallback.
PROVIDER_PRIORITY: tuple[str, ...] = (
    "trt_rtx",
    "tensorrt",
    "onnx_cuda",
    "torch_cuda",
    "onnx_coreml",
    "torch_mps",
    "onnx_cpu",
    "torch_cpu",
)

# Maps normalized backend keys onto ONNX Runtime provider identifiers.
_ONNX_PROVIDER_MAP: dict[str, str] = {
    "trt_rtx": trt_rtx.EP_NAME,
    "tensorrt": "TensorrtExecutionProvider",
    "onnx_cuda": "CUDAExecutionProvider",
    "onnx_coreml": "CoreMLExecutionProvider",
    "onnx_cpu": "CPUExecutionProvider",
}

_ORT_TO_BACKEND_KEY: dict[str, str] = {
    ort_name: backend_key for backend_key, ort_name in _ONNX_PROVIDER_MAP.items()
}

_STATIC_BATCH_DIM_NAMES: tuple[str, ...] = ("batch", "batch_size", "N", "None", "unk__358")


class BackendRuntime:
    """Selects execution providers, enforces TRT precision whitelists, and manages VRAM."""

    VALID_PREFERENCES: tuple[str, ...] = (
        "auto",
        "trt_rtx",
        "tensorrt",
        "cuda",
        "coreml",
        "cpu",
    )

    def __init__(
        self,
        gpu_id: int = 0,
        model_assets_dir: Path | None = None,
        preferred_provider: str = "auto",
        intra_op_threads: int = 0,
        inter_op_threads: int = 0,
        event_bus: EventBus | None = None,
    ) -> None:
        self.gpu_id = clamp_gpu_id(gpu_id)
        self.intra_op_threads = max(0, int(intra_op_threads))
        self.inter_op_threads = max(0, int(inter_op_threads))
        self.event_bus = event_bus
        self.model_assets_dir = (
            Path(model_assets_dir)
            if model_assets_dir is not None
            else get_model_assets_dir()
        )
        self._preferred_provider = (
            preferred_provider
            if preferred_provider in self.VALID_PREFERENCES
            else "auto"
        )
        self._available_backends: tuple[str, ...] | None = None
        self._trt_build_lock = threading.Lock()

    def apply_settings(self, app_settings: AppSettings) -> None:
        """Apply updated provider, GPU ID, and ONNX Runtime thread limits live."""
        self.gpu_id = clamp_gpu_id(app_settings.gpu_id)
        self.intra_op_threads = max(0, int(app_settings.ort_intra_op_threads))
        self.inter_op_threads = max(0, int(app_settings.ort_inter_op_threads))
        self.set_preferred_provider(app_settings.execution_provider)
        log_info(
            "Backend",
            f"Applied settings | provider={self._preferred_provider} | gpu={self.gpu_id}",
        )

    def list_available_gpus(self) -> list[GpuDeviceInfo]:
        """Return all compute devices selectable on this host."""
        return list_available_gpus()

    def list_selectable_providers(self) -> list[tuple[str, str]]:
        """Return ``(label, key)`` execution providers available on this host."""
        return list_selectable_providers(self.detect_available_backends())

    @property
    def preferred_provider(self) -> str:
        """Return the active execution provider preference name."""
        return self._preferred_provider

    def set_preferred_provider(self, provider_name: str) -> None:
        """Update execution provider preference and reset cached provider probe."""
        if provider_name not in self.VALID_PREFERENCES:
            raise ValueError(f"Unsupported execution provider: {provider_name!r}")
        self._preferred_provider = provider_name
        self._available_backends = None

    def detect_available_backends(self) -> tuple[str, ...]:
        """Probe installed runtimes once and return available backends in priority order."""
        if self._available_backends is not None:
            return self._available_backends

        register_windows_nvidia_dll_dirs()
        detected: set[str] = set()

        cuda_available = False
        try:
            import torch

            detected.add("torch_cpu")
            if torch.cuda.is_available():
                cuda_available = True
                detected.add("torch_cuda")
            elif (
                getattr(torch.backends, "mps", None)
                and torch.backends.mps.is_available()
            ):
                detected.add("torch_mps")
        except ImportError:
            log_warn("Backend", "PyTorch is not installed; torch backends unavailable.")
        except Exception as exc:
            log_warn("Backend", f"Failed to probe PyTorch backends: {exc}")

        tensorrt_python_ok = False
        if cuda_available:
            try:
                import tensorrt  # noqa: F401

                tensorrt_python_ok = True
            except (ImportError, OSError):
                tensorrt_python_ok = False

        try:
            import onnxruntime as ort

            set_sev = getattr(ort, "set_default_logger_severity", None)
            if callable(set_sev):
                set_sev(3)
            ort_providers = set(ort.get_available_providers())
            if "CPUExecutionProvider" in ort_providers:
                detected.add("onnx_cpu")
            if "CoreMLExecutionProvider" in ort_providers:
                detected.add("onnx_coreml")
            if cuda_available and "CUDAExecutionProvider" in ort_providers:
                detected.add("onnx_cuda")
            if (
                cuda_available
                and tensorrt_python_ok
                and "TensorrtExecutionProvider" in ort_providers
            ):
                detected.add("tensorrt")
            if (
                cuda_available
                and trt_rtx.is_installed()
                and supports_trt_bf16(self.gpu_id)
                and trt_rtx.can_use(self.gpu_id)
            ):
                detected.add("trt_rtx")
        except ImportError:
            log_warn("Backend", "onnxruntime is not installed; ONNX backends unavailable.")
        except Exception as exc:
            log_warn("Backend", f"Failed to probe onnxruntime providers: {exc}")

        self._available_backends = tuple(
            backend for backend in PROVIDER_PRIORITY if backend in detected
        )
        log_info(
            "Backend",
            f"Detected backends (gpu={self.gpu_id}, pref={self._preferred_provider}): "
            f"{', '.join(self._available_backends) or 'none'}",
        )
        return self._available_backends

    def resolve_torch_device(self) -> str:
        """Return the preferred PyTorch device string (``cuda:<id>``, ``mps``, or ``cpu``)."""
        available = self.detect_available_backends()
        if self._preferred_provider == "cpu":
            return "cpu"
        if self._preferred_provider == "coreml":
            return "mps" if "torch_mps" in available else "cpu"
        if "torch_cuda" in available:
            return f"cuda:{self.gpu_id}"
        if "torch_mps" in available:
            return "mps"
        return "cpu"

    def select_backend(self, supported_backends: Sequence[str]) -> str | None:
        """Pick the highest-priority available backend allowed by preference and module."""
        available = self.detect_available_backends()
        ordered_candidates = self._ordered_backends_for_preference(available)
        supported_set = set(supported_backends)
        for candidate in ordered_candidates:
            if candidate in supported_set:
                return candidate
        return None

    def _ordered_backends_for_preference(
        self, available: tuple[str, ...]
    ) -> list[str]:
        """Order detected backends using the hybrid legacy routing chain."""
        pref = self._preferred_provider
        priority: tuple[str, ...]
        if pref == "cpu":
            return [b for b in ("onnx_cpu", "torch_cpu") if b in available]
        if pref == "cuda":
            priority = (
                "onnx_cuda",
                "torch_cuda",
                "onnx_coreml",
                "torch_mps",
                "onnx_cpu",
                "torch_cpu",
            )
            return [b for b in priority if b in available]
        if pref == "tensorrt":
            priority = ("tensorrt", "onnx_cuda", "torch_cuda", "onnx_cpu", "torch_cpu")
            return [b for b in priority if b in available]
        if pref == "coreml":
            priority = ("onnx_coreml", "torch_mps", "onnx_cpu", "torch_cpu")
            return [b for b in priority if b in available]
        # Both "auto" and "trt_rtx" use hybrid routing:
        # TRT-RTX (for whitelisted models) -> Classic TRT -> CUDA -> CoreML -> CPU.
        return list(available)

    def resolve_asset_path(self, relative_path: str) -> Path:
        """Resolve a weight file path relative to ``model_assets/`` (or absolute path)."""
        candidate = Path(relative_path)
        if candidate.is_absolute():
            return candidate
        return self.model_assets_dir / candidate

    def build_cuda_ep_options(
        self, *, stream_handle: str | None = None
    ) -> dict[str, Any]:
        """Return tuned ``CUDAExecutionProvider`` options matching legacy performance."""
        opts: dict[str, Any] = {
            "device_id": int(self.gpu_id),
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "do_copy_in_default_stream": 0,
        }
        if stream_handle is not None:
            opts["user_compute_stream"] = stream_handle
        return opts

    def configure_session_options(
        self,
        session_options: Any,
        *,
        is_gpu: bool,
        is_cuda_like: bool,
        has_custom_stream: bool,
    ) -> None:
        """Configure ORT threads, spinning, initializer allocator, and async EP mode."""
        import onnxruntime as ort

        session_options.log_severity_level = 3
        try:
            session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        except Exception:
            pass

        if is_gpu:
            session_options.intra_op_num_threads = (
                self.intra_op_threads if self.intra_op_threads > 0 else 1
            )
            session_options.inter_op_num_threads = (
                self.inter_op_threads if self.inter_op_threads > 0 else 1
            )
            if hasattr(session_options, "add_session_config_entry"):
                for key in (
                    "session.intra_op.allow_spinning",
                    "session.inter_op.allow_spinning",
                ):
                    try:
                        session_options.add_session_config_entry(key, "0")
                    except Exception:
                        pass
        else:
            session_options.intra_op_num_threads = (
                self.intra_op_threads
                if self.intra_op_threads > 0
                else max(1, (os.cpu_count() or 4) // 2)
            )
            session_options.inter_op_num_threads = (
                self.inter_op_threads if self.inter_op_threads > 0 else 1
            )

        if is_cuda_like and hasattr(session_options, "add_session_config_entry"):
            try:
                session_options.add_session_config_entry(
                    "session.use_device_allocator_for_initializers", "1"
                )
            except Exception:
                pass

        if has_custom_stream and hasattr(session_options, "add_session_config_entry"):
            try:
                session_options.add_session_config_entry(
                    "session.disable_synchronize_execution_providers", "1"
                )
            except Exception:
                pass

    def load_onnx_model(
        self,
        asset: ModelAsset,
        supported_backends: Sequence[str],
    ) -> OnnxSessionHandle:
        """Load an ONNX ``ModelAsset`` using hybrid routing and strict TRT precision rules."""
        register_windows_nvidia_dll_dirs()
        model_path = self.resolve_asset_path(asset.relative_path)
        if not model_path.is_file():
            log_warn("Backend", f"Model asset missing: {model_path}")
            if self.event_bus is not None:
                self.event_bus.emit(
                    "engine.asset_missing",
                    {
                        "model_id": asset.cache_key,
                        "relative_path": asset.relative_path,
                        "download_url": asset.download_url,
                    },
                )
            raise FileNotFoundError(f"Model weight file not found: {model_path}")

        t0 = time.perf_counter()
        vram_before_mb, _ = query_gpu_memory_mb(self.gpu_id)

        available = self.detect_available_backends()
        ordered_backends = [
            b
            for b in self._ordered_backends_for_preference(available)
            if b in supported_backends
        ]

        handle: OnnxSessionHandle | None = None

        # Path 1: TensorRT-RTX (only for models explicitly enabled for TRT-RTX).
        if (
            "trt_rtx" in ordered_backends
            and asset.trt_rtx_enabled
            and trt_rtx.can_use(self.gpu_id)
        ):
            handle = self._try_load_trt_rtx(model_path, asset)

        # Path 2: Classic TensorRT (whitelisted precisions + isolated probe + CUDA Graph).
        if handle is None and "tensorrt" in ordered_backends:
            handle = self._try_load_classic_trt(model_path, asset)

        # Path 3: Tuned CUDA / CoreML / CPU fallback.
        if handle is None:
            handle = self._load_standard_onnx(model_path, asset, ordered_backends)

        elapsed = time.perf_counter() - t0
        vram_after_mb, _ = query_gpu_memory_mb(self.gpu_id)
        vram_delta_mb = (
            max(0, vram_after_mb - vram_before_mb)
            if handle.device_type == "cuda"
            else 0
        )

        final_handle = OnnxSessionHandle(
            session=handle.session,
            asset=handle.asset,
            active_provider=handle.active_provider,
            device_type=handle.device_type,
            gpu_id=handle.gpu_id,
            input_names=handle.input_names,
            output_names=handle.output_names,
            ort_stream=handle.ort_stream,
            active_precision=handle.active_precision,
            uses_cuda_graph=handle.uses_cuda_graph,
            estimated_vram_mb=vram_delta_mb,
            load_seconds=elapsed,
        )

        log_info(
            "Backend",
            f"Loaded {asset.cache_key} | provider={final_handle.active_provider} "
            f"| precision={final_handle.active_precision or 'FP32'} "
            f"| cuda_graph={'on' if final_handle.uses_cuda_graph else 'off'} "
            f"| vram=+{final_handle.estimated_vram_mb} MiB "
            f"| time={final_handle.load_seconds:.2f}s",
        )
        if self.event_bus is not None:
            self.event_bus.emit(
                "engine.model_loaded",
                {
                    "model_id": asset.cache_key,
                    "provider": final_handle.active_provider,
                    "precision": final_handle.active_precision,
                    "uses_cuda_graph": final_handle.uses_cuda_graph,
                    "estimated_vram_mb": final_handle.estimated_vram_mb,
                },
            )
        return final_handle

    def _try_load_trt_rtx(
        self, model_path: Path, asset: ModelAsset
    ) -> OnnxSessionHandle | None:
        try:
            cuda_opts = self.build_cuda_ep_options()
            rtx_session, ort_stream, uses_graph = trt_rtx.create_trt_rtx_session(
                model_path=model_path,
                asset=asset,
                gpu_id=self.gpu_id,
                configure_options=lambda opts, has_stream: self.configure_session_options(
                    opts,
                    is_gpu=True,
                    is_cuda_like=True,
                    has_custom_stream=has_stream,
                ),
                cuda_options=cuda_opts,
                event_bus=self.event_bus,
            )
            in_names, out_names = get_session_io_names(rtx_session)
            return OnnxSessionHandle(
                session=rtx_session,
                asset=asset,
                active_provider="trt_rtx",
                device_type="cuda",
                gpu_id=self.gpu_id,
                input_names=in_names,
                output_names=out_names,
                ort_stream=ort_stream,
                active_precision=asset.trt_rtx_precision.strip().upper(),
                uses_cuda_graph=uses_graph,
            )
        except Exception as exc:
            log_warn(
                "Backend",
                f"TensorRT-RTX failed for {asset.cache_key} ({exc}); falling back to next provider.",
            )
            return None

    def _try_load_classic_trt(
        self, model_path: Path, asset: ModelAsset
    ) -> OnnxSessionHandle | None:
        import onnxruntime as ort
        import torch

        try:
            precision = trt_builder.resolve_whitelisted_trt_precision(asset, self.gpu_id)
            cache_dir = get_trt_engine_dir(precision)
            ctx_path, engine_dir, matched_prefix = trt_builder.find_valid_trt_cache(
                asset, self.gpu_id, precision
            )

            if ctx_path is None:
                with self._trt_build_lock:
                    ctx_path, engine_dir, matched_prefix = (
                        trt_builder.find_valid_trt_cache(asset, self.gpu_id, precision)
                    )
                    if ctx_path is None:
                        build_trt_opts = trt_builder.build_trt_ep_options(
                            asset,
                            self.gpu_id,
                            precision,
                            cache_dir,
                            for_build=True,
                        )
                        build_ok = trt_builder.run_isolated_trt_build_probe(
                            model_path=model_path,
                            asset=asset,
                            gpu_id=self.gpu_id,
                            precision=precision,
                            trt_options=build_trt_opts,
                            cuda_options=self.build_cuda_ep_options(),
                            event_bus=self.event_bus,
                        )
                        if not build_ok:
                            return None
                        ctx_path, engine_dir, matched_prefix = (
                            trt_builder.find_valid_trt_cache(
                                asset, self.gpu_id, precision
                            )
                        )
                        if ctx_path is None:
                            log_warn(
                                "TRT",
                                f"Engine cache missing after probe for {asset.cache_key}; falling back to CUDA.",
                            )
                            return None
            else:
                log_info(
                    "TRT",
                    f"Cache hit for {asset.cache_key} ({precision}) in {cache_dir.name}/",
                )

            assert engine_dir is not None
            direct_ctx_safe = (
                not asset.trt_is_dynamic
                and not asset.trt_context_memory_sharing
                and trt_builder.is_ep_context_safe_for_direct_load(
                    ctx_path, model_path, engine_dir
                )
            )
            load_path = ctx_path if direct_ctx_safe else model_path

            want_graph = (
                bool(asset.trt_grouped_launch)
                and not asset.trt_is_dynamic
                and not asset.trt_context_memory_sharing
            )

            ort_stream: Any = None
            stream_handle: str | None = None
            try:
                ort_stream = (
                    grouped_launch.own_stream(self.gpu_id)
                    if want_graph
                    else torch.cuda.Stream(device=self.gpu_id)
                )
                stream_handle = str(int(ort_stream.cuda_stream))
            except Exception as exc:
                log_warn(
                    "TRT",
                    f"Dedicated CUDA stream unavailable for {asset.cache_key}: {exc}",
                )
                ort_stream = None
                stream_handle = None

            def _open_trt_session(with_graph: bool) -> Any:
                trt_opts = trt_builder.build_trt_ep_options(
                    asset,
                    self.gpu_id,
                    precision,
                    engine_dir,
                    for_build=False,
                    matched_prefix=matched_prefix,
                    stream_handle=stream_handle,
                    cuda_graph_enable=with_graph,
                )
                cuda_opts = self.build_cuda_ep_options(stream_handle=stream_handle)
                sess_opts = ort.SessionOptions()
                self.configure_session_options(
                    sess_opts,
                    is_gpu=True,
                    is_cuda_like=True,
                    has_custom_stream=stream_handle is not None,
                )
                for dim_name, dim_value in asset.trt_rtx_fixed_dims:
                    sess_opts.add_free_dimension_override_by_name(
                        dim_name, int(dim_value)
                    )
                sess = ort.InferenceSession(
                    str(load_path),
                    sess_options=sess_opts,
                    providers=[
                        ("TensorrtExecutionProvider", trt_opts),
                        ("CUDAExecutionProvider", cuda_opts),
                        "CPUExecutionProvider",
                    ],
                )
                if "TensorrtExecutionProvider" not in sess.get_providers():
                    raise RuntimeError(
                        f"TensorrtExecutionProvider did not activate; got {sess.get_providers()}"
                    )
                return sess

            uses_graph = False
            if want_graph and stream_handle is not None:
                try:
                    sizes = dict.fromkeys(_STATIC_BATCH_DIM_NAMES, 1)
                    session = grouped_launch.group_launches(
                        _open_trt_session(with_graph=True),
                        self.gpu_id,
                        int(stream_handle),
                        alone=partial(ort_inference_gate, exclusive=True),
                        sizes=sizes,
                        open_plain=lambda: _open_trt_session(with_graph=False),
                    )
                    uses_graph = True
                except Exception as exc:
                    log_warn(
                        "TRT",
                        f"{asset.cache_key} CUDA Graph capture failed ({exc}); "
                        "using plain TensorRT session.",
                    )
                    session = _open_trt_session(with_graph=False)
            else:
                try:
                    session = _open_trt_session(with_graph=False)
                except Exception as exc:
                    if load_path != model_path:
                        log_warn(
                            "TRT",
                            f"Direct ctx load failed for {asset.cache_key} ({exc}); "
                            "retrying with original ONNX.",
                        )
                        load_path = model_path
                        session = _open_trt_session(with_graph=False)
                    else:
                        raise

            in_names, out_names = get_session_io_names(session)
            return OnnxSessionHandle(
                session=session,
                asset=asset,
                active_provider="tensorrt",
                device_type="cuda",
                gpu_id=self.gpu_id,
                input_names=in_names,
                output_names=out_names,
                ort_stream=ort_stream,
                active_precision=precision,
                uses_cuda_graph=uses_graph,
            )
        except Exception as exc:
            log_warn(
                "TRT",
                f"Classic TensorRT failed for {asset.cache_key} ({exc}); falling back to CUDA.",
            )
            return None

    def _load_standard_onnx(
        self,
        model_path: Path,
        asset: ModelAsset,
        ordered_backends: Sequence[str],
    ) -> OnnxSessionHandle:
        """Load an ONNX session via tuned CUDA, CoreML, or CPU with stream isolation."""
        import onnxruntime as ort

        want_cuda = "onnx_cuda" in ordered_backends
        want_coreml = "onnx_coreml" in ordered_backends and not want_cuda

        ort_stream: Any = None
        stream_handle: str | None = None
        if want_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    ort_stream = torch.cuda.Stream(device=self.gpu_id)
                    stream_handle = str(int(ort_stream.cuda_stream))
            except Exception as exc:
                log_warn(
                    "Backend",
                    f"Dedicated CUDA stream unavailable for {asset.cache_key}: {exc}",
                )
                ort_stream = None
                stream_handle = None

        provider_chain: list[str | tuple[str, dict[str, Any]]] = []
        for backend_key in ordered_backends:
            if backend_key in ("trt_rtx", "tensorrt"):
                continue
            ort_name = _ONNX_PROVIDER_MAP.get(backend_key)
            if ort_name is None:
                continue
            if ort_name == "CUDAExecutionProvider":
                provider_chain.append(
                    (ort_name, self.build_cuda_ep_options(stream_handle=stream_handle))
                )
            else:
                provider_chain.append(ort_name)

        if "CPUExecutionProvider" not in [
            item if isinstance(item, str) else item[0] for item in provider_chain
        ]:
            provider_chain.append("CPUExecutionProvider")

        sess_opts = ort.SessionOptions()
        self.configure_session_options(
            sess_opts,
            is_gpu=want_cuda or want_coreml,
            is_cuda_like=want_cuda,
            has_custom_stream=stream_handle is not None,
        )

        try:
            session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=provider_chain,
            )
        except Exception as exc:
            if stream_handle is not None:
                log_warn(
                    "Backend",
                    f"Custom CUDA stream load failed for {asset.cache_key} ({exc}); "
                    "retrying CUDA with default sync.",
                )
                ort_stream = None
                fallback_opts = ort.SessionOptions()
                self.configure_session_options(
                    fallback_opts,
                    is_gpu=True,
                    is_cuda_like=True,
                    has_custom_stream=False,
                )
                try:
                    session = ort.InferenceSession(
                        str(model_path),
                        sess_options=fallback_opts,
                        providers=[
                            ("CUDAExecutionProvider", self.build_cuda_ep_options()),
                            "CPUExecutionProvider",
                        ],
                    )
                except Exception as cuda_exc:
                    log_warn(
                        "Backend",
                        f"CUDA load failed for {asset.cache_key} ({cuda_exc}); falling back to CPU.",
                    )
                    cpu_opts = ort.SessionOptions()
                    self.configure_session_options(
                        cpu_opts,
                        is_gpu=False,
                        is_cuda_like=False,
                        has_custom_stream=False,
                    )
                    session = ort.InferenceSession(
                        str(model_path),
                        sess_options=cpu_opts,
                        providers=["CPUExecutionProvider"],
                    )
            else:
                log_warn(
                    "Backend",
                    f"Accelerated ONNX load failed for {asset.cache_key} ({exc}); falling back to CPU.",
                )
                ort_stream = None
                cpu_opts = ort.SessionOptions()
                self.configure_session_options(
                    cpu_opts,
                    is_gpu=False,
                    is_cuda_like=False,
                    has_custom_stream=False,
                )
                session = ort.InferenceSession(
                    str(model_path),
                    sess_options=cpu_opts,
                    providers=["CPUExecutionProvider"],
                )

        active_providers = list(session.get_providers())
        primary_ort = active_providers[0] if active_providers else "CPUExecutionProvider"
        if want_cuda and primary_ort == "CPUExecutionProvider":
            log_warn(
                "Backend",
                f"{asset.cache_key} silently fell back to CPUExecutionProvider instead of CUDA!",
            )
            ort_stream = None

        active_key = _ORT_TO_BACKEND_KEY.get(primary_ort, "onnx_cpu")
        device_type: Literal["cuda", "cpu"] = (
            "cuda"
            if primary_ort
            in (trt_rtx.EP_NAME, "TensorrtExecutionProvider", "CUDAExecutionProvider")
            else "cpu"
        )
        in_names, out_names = get_session_io_names(session)
        return OnnxSessionHandle(
            session=session,
            asset=asset,
            active_provider=active_key,
            device_type=device_type,
            gpu_id=self.gpu_id,
            input_names=in_names,
            output_names=out_names,
            ort_stream=ort_stream if device_type == "cuda" else None,
            active_precision="FP32",
            uses_cuda_graph=False,
        )

    def create_onnx_session(
        self, model_path: Path, supported_backends: Sequence[str]
    ) -> Any:
        """Backward-compatible wrapper returning a raw ONNX Runtime ``InferenceSession``."""
        temp_asset = ModelAsset(relative_path=str(model_path))
        return self.load_onnx_model(temp_asset, supported_backends).session

    def clear_gpu_cache(self) -> tuple[int, int]:
        """Release cached GPU blocks, staging buffers, and ORT arena memory.

        Returns ``(before_used_MiB, after_used_MiB)``.
        """
        before_mb, total_mb = query_gpu_memory_mb(self.gpu_id)
        gc.collect()
        safe_empty_cuda_cache(self.gpu_id)
        gc.collect()
        after_mb, _ = query_gpu_memory_mb(self.gpu_id)
        log_info(
            "VRAM",
            f"GPU cache cleared (GPU {self.gpu_id}): {before_mb} MiB -> {after_mb} MiB / {total_mb} MiB",
        )
        if self.event_bus is not None:
            self.event_bus.emit(
                "engine.vram_cleared",
                {
                    "gpu_id": self.gpu_id,
                    "before_mb": before_mb,
                    "after_mb": after_mb,
                    "total_mb": total_mb,
                },
            )
        return before_mb, after_mb
