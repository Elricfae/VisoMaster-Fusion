"""ONNX Runtime session handle, inference gate, arena shrinkage, and async GPU IOBinding."""

from __future__ import annotations

import gc
import logging
import threading
import weakref
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from app.engine.backends import cuda_sync, grouped_launch
from app.engine.contracts import ModelAsset

logger = logging.getLogger(__name__)

# Weak-keyed by InferenceSession object (never id()) so freed session addresses
# reused by CPython can never hand stale IO names or locks to a new model.
_SESSION_IO_CACHE: weakref.WeakKeyDictionary[
    Any, tuple[tuple[str, ...], tuple[str, ...]]
] = weakref.WeakKeyDictionary()
_SESSION_LOCKS: weakref.WeakKeyDictionary[Any, threading.RLock] = (
    weakref.WeakKeyDictionary()
)
_CACHE_META_LOCK = threading.Lock()


class _ReadersWriterGate:
    """Allows concurrent inference calls while serializing exclusive GPU maintenance."""

    def __init__(self) -> None:
        self._cond = threading.Condition(threading.Lock())
        self._readers = 0
        self._writers_waiting = 0
        self._writer_active = False
        self._writer_thread: int | None = None
        self._writer_depth = 0

    @contextmanager
    def acquire(self, *, exclusive: bool = False) -> Iterator[None]:
        tid = threading.get_ident()
        if exclusive:
            with self._cond:
                if self._writer_active and self._writer_thread == tid:
                    self._writer_depth += 1
                else:
                    self._writers_waiting += 1
                    try:
                        while self._writer_active or self._readers > 0:
                            self._cond.wait()
                        self._writer_active = True
                        self._writer_thread = tid
                        self._writer_depth = 1
                    finally:
                        self._writers_waiting -= 1
            try:
                yield
            finally:
                with self._cond:
                    self._writer_depth -= 1
                    if self._writer_depth == 0:
                        self._writer_active = False
                        self._writer_thread = None
                        self._cond.notify_all()
        else:
            with self._cond:
                if self._writer_active and self._writer_thread == tid:
                    # Re-entrant read on the thread that already holds the exclusive lock.
                    pass
                else:
                    while self._writer_active or self._writers_waiting > 0:
                        self._cond.wait()
                    self._readers += 1
            is_owner = self._writer_active and self._writer_thread == tid
            try:
                yield
            finally:
                if not is_owner:
                    with self._cond:
                        self._readers -= 1
                        if self._readers == 0:
                            self._cond.notify_all()


_INFERENCE_GATE = _ReadersWriterGate()
_ARENA_SHRINK_LOCK = threading.Lock()
_PENDING_ARENA_SHRINK_GPUS: set[int] = set()


@contextmanager
def ort_inference_gate(*, exclusive: bool = False) -> Iterator[None]:
    """Coordinate concurrent ONNX/TRT inference against exclusive teardown or capture."""
    with _INFERENCE_GATE.acquire(exclusive=exclusive):
        yield


def request_ort_arena_shrink(gpu_id: int) -> None:
    """Schedule ORT CUDA arena shrinkage on the next inference run for ``gpu_id``."""
    with _ARENA_SHRINK_LOCK:
        _PENDING_ARENA_SHRINK_GPUS.add(int(gpu_id))


def _consume_arena_shrink_run_options(gpu_id: int) -> Any | None:
    """Return an ``ort.RunOptions`` configured to shrink the GPU arena once, or ``None``."""
    with _ARENA_SHRINK_LOCK:
        if int(gpu_id) not in _PENDING_ARENA_SHRINK_GPUS:
            return None
        _PENDING_ARENA_SHRINK_GPUS.discard(int(gpu_id))
    try:
        import onnxruntime as ort

        run_opts = ort.RunOptions()
        run_opts.add_run_config_entry(
            "memory.enable_memory_arena_shrinkage", f"gpu:{int(gpu_id)}"
        )
        return run_opts
    except Exception:
        return None


def safe_empty_cuda_cache(gpu_id: int = 0) -> None:
    """Drain GPU work, release staging buffers, empty Torch cache, and arm ORT shrink."""
    with ort_inference_gate(exclusive=True):
        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.is_initialized():
                grouped_launch.wait_for_card(gpu_id)
                cuda_sync.clear_pinned_staging_buffers()
                torch.cuda.empty_cache()
                request_ort_arena_shrink(gpu_id)
            else:
                cuda_sync.clear_pinned_staging_buffers()
        except Exception:
            cuda_sync.clear_pinned_staging_buffers()


def _get_session_lock(session: Any) -> threading.RLock:
    with _CACHE_META_LOCK:
        lock = _SESSION_LOCKS.get(session)
        if lock is None:
            lock = threading.RLock()
            try:
                _SESSION_LOCKS[session] = lock
            except TypeError:
                pass
        return lock


def get_session_io_names(session: Any) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return cached ``(input_names, output_names)`` for an ONNX Runtime session."""
    with _CACHE_META_LOCK:
        cached = _SESSION_IO_CACHE.get(session)
        if cached is not None:
            return cached
        input_names = tuple(inp.name for inp in session.get_inputs())
        output_names = tuple(out.name for out in session.get_outputs())
        result = (input_names, output_names)
        try:
            _SESSION_IO_CACHE[session] = result
        except TypeError:
            pass
        return result


@dataclass(frozen=True)
class OnnxSessionHandle:
    """Thin wrapper bundling an ONNX Runtime session with its active runtime metadata."""

    session: Any
    asset: ModelAsset | None
    active_provider: str
    device_type: Literal["cuda", "cpu"]
    gpu_id: int
    input_names: tuple[str, ...]
    output_names: tuple[str, ...]
    ort_stream: Any = None
    active_precision: str = ""
    uses_cuda_graph: bool = False
    estimated_vram_mb: int = 0
    load_seconds: float = 0.0


def dispose_session_handle(handle: OnnxSessionHandle | None) -> None:
    """Safely synchronize, delete an ONNX session, and release its dedicated CUDA stream.

    Always drains and syncs the session's ``user_compute_stream`` and releases
    the native ORT/TRT session BEFORE dropping the stream object so CUDA never
    destroys a stream still referenced by native teardown code.
    """
    if handle is None:
        return
    stream = handle.ort_stream
    gpu_id = handle.gpu_id
    with ort_inference_gate(exclusive=True):
        try:
            if stream is not None:
                cuda_sync.blocking_stream_sync(stream=stream)
            elif handle.device_type == "cuda":
                grouped_launch.wait_for_card(gpu_id)
        except Exception:
            pass

        # Detach the session from the handle so GC frees it immediately even if
        # the caller still holds a local reference to ``handle`` on the stack.
        sess = handle.session
        object.__setattr__(handle, "session", None)
        if sess is not None:
            for attr in ("io_binding", "run_with_iobinding"):
                if attr in getattr(sess, "__dict__", {}):
                    try:
                        delattr(sess, attr)
                    except Exception:
                        pass
            del sess
        gc.collect()

        if stream is not None:
            try:
                cuda_sync.blocking_stream_sync(stream=stream)
            except Exception:
                pass
        object.__setattr__(handle, "ort_stream", None)
        del stream


def _numpy_dtype_for_torch(tensor: Any) -> Any:
    """Map a PyTorch tensor dtype onto its matching NumPy element dtype."""
    dtype_name = str(tensor.dtype).replace("torch.", "")
    mapping: dict[str, Any] = {
        "float32": np.float32,
        "float16": np.float16,
        "int64": np.int64,
        "int32": np.int32,
        "uint8": np.uint8,
    }
    return mapping.get(dtype_name, np.float32)


def _execute_bound_cuda_session(
    handle: OnnxSessionHandle,
    io_binding: Any,
    *,
    sync_outputs: bool = False,
) -> None:
    """Run ``io_binding`` using async GPU-to-GPU Event handoff on ``handle.ort_stream``."""
    import torch

    run_opts = _consume_arena_shrink_run_options(handle.gpu_id)
    ort_stream = handle.ort_stream
    if ort_stream is not None and torch.cuda.is_available():
        caller_stream = torch.cuda.current_stream(handle.gpu_id)
        in_event = torch.cuda.Event()
        in_event.record(caller_stream)
        ort_stream.wait_event(in_event)

        if run_opts is not None:
            handle.session.run_with_iobinding(io_binding, run_opts)
        else:
            handle.session.run_with_iobinding(io_binding)

        out_event = torch.cuda.Event()
        out_event.record(ort_stream)
        caller_stream.wait_event(out_event)
        if sync_outputs:
            cuda_sync.blocking_stream_sync(stream=caller_stream)
        return

    cuda_sync.blocking_stream_sync(device=handle.gpu_id)
    io_binding.synchronize_inputs()
    if run_opts is not None:
        handle.session.run_with_iobinding(io_binding, run_opts)
    else:
        handle.session.run_with_iobinding(io_binding)
    io_binding.synchronize_outputs()


def run_onnx_torch_cuda(
    handle: OnnxSessionHandle,
    inputs: Mapping[str, Any],
    outputs: Mapping[str, Any],
    *,
    sync_outputs: bool = False,
) -> None:
    """Execute an ONNX session zero-copy with pre-allocated CUDA PyTorch tensors."""
    with ort_inference_gate(exclusive=False), _get_session_lock(handle.session):
        io_binding = handle.session.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        kept_tensors: list[Any] = []
        for input_name, tensor in inputs.items():
            contiguous = tensor.contiguous()
            kept_tensors.append(contiguous)
            io_binding.bind_input(
                name=input_name,
                device_type="cuda",
                device_id=handle.gpu_id,
                element_type=_numpy_dtype_for_torch(contiguous),
                shape=tuple(contiguous.shape),
                buffer_ptr=int(contiguous.data_ptr()),
            )

        output_copies: list[tuple[Any, Any]] = []
        for output_name, out_tensor in outputs.items():
            out_buf = (
                out_tensor if out_tensor.is_contiguous() else out_tensor.contiguous()
            )
            if out_buf is not out_tensor:
                output_copies.append((out_buf, out_tensor))
            kept_tensors.append(out_buf)
            io_binding.bind_output(
                name=output_name,
                device_type="cuda",
                device_id=handle.gpu_id,
                element_type=_numpy_dtype_for_torch(out_buf),
                shape=tuple(out_buf.shape),
                buffer_ptr=int(out_buf.data_ptr()),
            )

        _execute_bound_cuda_session(handle, io_binding, sync_outputs=sync_outputs)

        for src_buf, dst_tensor in output_copies:
            dst_tensor.copy_(src_buf)


def run_onnx_gpu_inputs_to_cpu(
    handle: OnnxSessionHandle,
    gpu_inputs: Mapping[str, Any],
    output_names: Sequence[str] | None = None,
) -> list[np.ndarray]:
    """Run an ONNX session on resident CUDA PyTorch tensors and copy outputs to CPU."""
    requested_outputs = (
        list(output_names) if output_names is not None else list(handle.output_names)
    )
    with ort_inference_gate(exclusive=False), _get_session_lock(handle.session):
        io_binding = handle.session.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        kept_tensors: list[Any] = []
        for input_name, tensor in gpu_inputs.items():
            contiguous = tensor.contiguous()
            kept_tensors.append(contiguous)
            io_binding.bind_input(
                name=input_name,
                device_type="cuda",
                device_id=handle.gpu_id,
                element_type=_numpy_dtype_for_torch(contiguous),
                shape=tuple(contiguous.shape),
                buffer_ptr=int(contiguous.data_ptr()),
            )

        for out_name in requested_outputs:
            io_binding.bind_output(out_name, "cuda", handle.gpu_id)

        _execute_bound_cuda_session(handle, io_binding, sync_outputs=True)
        return [np.asarray(val) for val in io_binding.copy_outputs_to_cpu()]


def run_onnx_batched_slices_gpu(
    handle: OnnxSessionHandle,
    static_inputs: Mapping[str, Any],
    slice_input_name: str,
    slice_input_tensor: Any,
    slice_output_name: str,
    slice_output_tensor: Any,
    *,
    immutable_inputs: Sequence[str] = (),
    sync_outputs: bool = False,
) -> None:
    """Execute ``N`` contiguous GPU slices with ONE reused ``IOBinding`` and async handoff."""
    batch_size = int(slice_input_tensor.shape[0])
    if batch_size <= 0:
        return

    src_in = slice_input_tensor.contiguous()
    dst_out = (
        slice_output_tensor
        if slice_output_tensor.is_contiguous()
        else slice_output_tensor.contiguous()
    )
    immutable_set = set(immutable_inputs)

    with ort_inference_gate(exclusive=False), _get_session_lock(handle.session):
        import torch

        io_binding = handle.session.io_binding()
        io_binding.clear_binding_inputs()
        io_binding.clear_binding_outputs()

        kept_static: list[Any] = []
        mark_imm = getattr(io_binding, "mark_immutable", None)
        for input_name, tensor in static_inputs.items():
            contig = tensor.contiguous()
            kept_static.append(contig)
            io_binding.bind_input(
                name=input_name,
                device_type="cuda",
                device_id=handle.gpu_id,
                element_type=_numpy_dtype_for_torch(contig),
                shape=tuple(contig.shape),
                buffer_ptr=int(contig.data_ptr()),
            )
            if input_name in immutable_set and callable(mark_imm):
                mark_imm(input_name, contig)

        in_dtype = _numpy_dtype_for_torch(src_in)
        out_dtype = _numpy_dtype_for_torch(dst_out)
        in_slice_shape = (1, *tuple(int(d) for d in src_in.shape[1:]))
        out_slice_shape = (1, *tuple(int(d) for d in dst_out.shape[1:]))

        run_opts = _consume_arena_shrink_run_options(handle.gpu_id)
        ort_stream = handle.ort_stream
        use_async_stream = ort_stream is not None and torch.cuda.is_available()

        if use_async_stream:
            caller_stream = torch.cuda.current_stream(handle.gpu_id)
            in_event = torch.cuda.Event()
            in_event.record(caller_stream)
            ort_stream.wait_event(in_event)
        else:
            cuda_sync.blocking_stream_sync(device=handle.gpu_id)
            io_binding.synchronize_inputs()

        for idx in range(batch_size):
            in_slice = src_in[idx : idx + 1]
            out_slice = dst_out[idx : idx + 1]
            io_binding.bind_input(
                name=slice_input_name,
                device_type="cuda",
                device_id=handle.gpu_id,
                element_type=in_dtype,
                shape=in_slice_shape,
                buffer_ptr=int(in_slice.data_ptr()),
            )
            io_binding.bind_output(
                name=slice_output_name,
                device_type="cuda",
                device_id=handle.gpu_id,
                element_type=out_dtype,
                shape=out_slice_shape,
                buffer_ptr=int(out_slice.data_ptr()),
            )
            if run_opts is not None and idx == batch_size - 1:
                handle.session.run_with_iobinding(io_binding, run_opts)
            else:
                handle.session.run_with_iobinding(io_binding)

        if use_async_stream:
            out_event = torch.cuda.Event()
            out_event.record(ort_stream)
            caller_stream.wait_event(out_event)
            if sync_outputs:
                cuda_sync.blocking_stream_sync(stream=caller_stream)
        else:
            io_binding.synchronize_outputs()

        if dst_out is not slice_output_tensor:
            slice_output_tensor.copy_(dst_out)


def run_onnx_numpy(
    handle: OnnxSessionHandle,
    inputs: Mapping[str, np.ndarray],
    output_names: Sequence[str] | None = None,
) -> list[np.ndarray]:
    """Run an ONNX session using GPU IOBinding when on CUDA, else standard ``run()``."""
    requested_outputs = (
        list(output_names) if output_names is not None else list(handle.output_names)
    )

    if handle.device_type == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                device = torch.device(f"cuda:{handle.gpu_id}")
                gpu_inputs: dict[str, Any] = {}
                for name, array in inputs.items():
                    contig = np.ascontiguousarray(array)
                    gpu_inputs[name] = torch.from_numpy(contig).to(
                        device=device, non_blocking=True
                    )
                return run_onnx_gpu_inputs_to_cpu(
                    handle, gpu_inputs, output_names=requested_outputs
                )
        except Exception as exc:
            logger.debug(
                "CUDA IOBinding fallback to session.run() for %s: %s",
                handle.asset.cache_key if handle.asset else "onnx",
                exc,
            )

    with ort_inference_gate(exclusive=False), _get_session_lock(handle.session):
        raw_outputs = handle.session.run(requested_outputs, dict(inputs))
        return [np.asarray(output_val) for output_val in raw_outputs]
