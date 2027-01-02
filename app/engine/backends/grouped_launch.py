"""CUDA Graph grouped-launch wrapper for fixed-address TensorRT & TensorRT-RTX sessions.

A neural network launches hundreds of small CUDA kernels through a driver lock
shared across threads. TensorRT and TensorRT-RTX can capture those launches once
into a CUDA Graph and replay them in one driver call, provided input/output GPU
addresses remain constant. This module allocates fixed GPU buffers per recorded
shape, copies caller tensors in/out asynchronously on the session's dedicated
CUDA stream, and supports skipping unchanged immutable inputs across calls.
"""

from __future__ import annotations

import ctypes
import gc
import math
import os
import threading
import weakref
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager, nullcontext
from types import SimpleNamespace
from typing import Any

from app.core.console import log_warn
from app.engine.backends import cuda_sync

_TYPES: dict[str, str] = {
    "tensor(float)": "float32",
    "tensor(float16)": "float16",
    "tensor(double)": "float64",
    "tensor(int64)": "int64",
    "tensor(int32)": "int32",
    "tensor(bool)": "bool",
}

_RECORDING = threading.RLock()
_RECORDING_RUNS = 4
_NON_BLOCKING = 1  # CU_STREAM_NON_BLOCKING
_OWN_RECORDINGS_ONLY = 1  # CU_STREAM_CAPTURE_MODE_THREAD_LOCAL
_THREAD = threading.local()
_STREAMS = threading.Lock()
_free_streams: dict[int, list[int]] = {}


def _is_known(shape: Any) -> bool:
    return all(isinstance(size, int) and size > 0 for size in shape)


def has_fixed_sizes(session: Any) -> bool:
    """Return ``True`` when every input and output tensor has fixed positive dimensions."""
    return all(
        value.type in _TYPES and _is_known(value.shape)
        for value in [*session.get_inputs(), *session.get_outputs()]
    )


def _driver() -> Any:
    if os.name == "nt":
        return ctypes.WinDLL("nvcuda.dll")
    return ctypes.CDLL("libcuda.so.1")


def ignore_recordings() -> None:
    """Configure this thread for thread-local CUDA stream capture mode.

    Prevents CUDA graph capture on one worker thread from causing
    ``operation not permitted when stream is capturing`` errors on sibling
    worker or UI threads.
    """
    if getattr(_THREAD, "ready", False):
        return
    try:
        import torch

        if not torch.cuda.is_available():
            return
    except Exception:
        return

    mode = ctypes.c_int(_OWN_RECORDINGS_ONLY)
    try:
        driver = _driver()
        error = driver.cuInit(0) or driver.cuThreadExchangeStreamCaptureMode(
            ctypes.byref(mode)
        )
    except (OSError, AttributeError):
        error = 0
    _THREAD.ready = not error


def wait_for_card(gpu_id: int) -> None:
    """Synchronize ``gpu_id`` once no CUDA Graph capture is active."""
    import torch

    with _RECORDING:
        torch.cuda.synchronize(gpu_id)


def own_stream(gpu_id: int) -> Any:
    """Create or recycle a dedicated non-blocking raw CUDA stream for one session.

    Unlike ``torch.cuda.Stream()`` (which cycles a fixed 32-stream pool), each
    session gets an unshared stream handle so CUDA Graph capture never
    accidentally captures work from another model or thread.
    """
    import torch

    ignore_recordings()
    with _STREAMS:
        waiting = _free_streams.setdefault(gpu_id, [])
        handle = waiting.pop() if waiting else None
    if handle is None:
        created = ctypes.c_void_p()
        with torch.cuda.device(gpu_id):
            torch.cuda.current_stream().synchronize()
            error = _driver().cuStreamCreate(ctypes.byref(created), _NON_BLOCKING)
        if error or not created.value:
            raise RuntimeError(f"Failed to create CUDA stream (error {error}).")
        handle = int(created.value)
    stream = torch.cuda.ExternalStream(handle, device=gpu_id)
    weakref.finalize(stream, _free_streams[gpu_id].append, handle).atexit = False
    return stream


def _copies() -> tuple[Any, Any]:
    driver = _driver()
    on_card, to_card = driver.cuMemcpyDtoDAsync_v2, driver.cuMemcpyHtoDAsync_v2
    for copy_fn, source_type in ((on_card, ctypes.c_uint64), (to_card, ctypes.c_void_p)):
        copy_fn.argtypes = [ctypes.c_uint64, source_type, ctypes.c_size_t, ctypes.c_void_p]
    return on_card, to_card


class _Recorded:
    """Fixed GPU buffers and replay callable for one recorded input shape set."""

    def __init__(self, memory: dict[str, Any], run: Callable[[Any], None]) -> None:
        self.memory = memory
        self.run = run
        self.last_immutable: dict[str, tuple[int, weakref.ref[Any]]] = {}

    def check(self, name: str, element_type: Any, count: int) -> None:
        import numpy as np

        expected = self.memory[name]
        kind = str(expected.dtype).removeprefix("torch.")
        given = kind if element_type is None else np.dtype(element_type).name
        if given != kind or count != expected.numel():
            raise ValueError(
                f"{name}: expected {expected.numel()} values in {kind}, "
                f"got {count} in {given}."
            )


class _Binding:
    """IOBinding-compatible wrapper that records caller addresses for grouped replay."""

    def __init__(
        self,
        recorded: _Recorded | None,
        choose: Callable[[Mapping[str, tuple[int, ...]]], _Recorded] | None = None,
    ) -> None:
        self.recorded = recorded
        self._choose = choose
        self._shapes: dict[str, tuple[int, ...]] = {}
        self._types: dict[str, Any] = {}
        self.inputs: dict[str, int] = {}
        self.immutable_inputs: dict[str, Any] = {}
        self.cpu_inputs: dict[str, Any] = {}
        self.outputs: dict[str, tuple[int, Any]] = {}

    def mark_immutable(self, name: str, tensor: Any) -> None:
        """Declare that ``name``'s bound GPU tensor is read-only for cross-call reuse."""
        self.immutable_inputs[name] = tensor

    def bind_input(
        self,
        name: str,
        device_type: str,
        device_id: int,
        element_type: Any,
        shape: Any,
        buffer_ptr: int,
    ) -> None:
        self._shapes[name] = tuple(int(s) for s in shape)
        self._types[name] = element_type
        if self.recorded is not None:
            self.recorded.check(name, element_type, math.prod(shape))
        expected = (
            list(shape)
            if self.recorded is None
            else list(self.recorded.memory[name].shape)
        )
        single = all(size == 1 for size in [*shape, *expected])
        if device_type != "cuda" or not (single or list(shape) == expected):
            raise ValueError(
                f"{name}: expected {expected} on CUDA, got {list(shape)} ({device_type})."
            )
        self.inputs[name] = int(buffer_ptr)

    def bind_cpu_input(self, name: str, value: Any) -> None:
        import numpy as np

        if self.recorded is None:
            raise ValueError(f"{name}: a GPU tensor was expected.")
        expected = self.recorded.memory[name]
        value = np.ascontiguousarray(
            value, dtype=str(expected.dtype).removeprefix("torch.")
        )
        if value.size != expected.numel():
            raise ValueError(
                f"{name}: expected {list(expected.shape)}, got {list(value.shape)}."
            )
        self.cpu_inputs[name] = value

    def bind_output(
        self,
        name: str,
        device_type: str = "cuda",
        device_id: int = 0,
        element_type: Any = None,
        shape: Any = None,
        buffer_ptr: int | None = None,
    ) -> None:
        if self.recorded is None and self._choose is not None:
            self.recorded = self._choose(self._shapes)
            for given, sizes in self._shapes.items():
                self.recorded.check(given, self._types[given], math.prod(sizes))
        if buffer_ptr is not None and self.recorded is not None and shape is not None:
            self.recorded.check(name, element_type, math.prod(shape))
        own = None
        if buffer_ptr is None:
            import torch

            assert self.recorded is not None
            own = torch.empty_like(self.recorded.memory[name])
            buffer_ptr = int(own.data_ptr())
        self.outputs[name] = (int(buffer_ptr), own)

    def clear_binding_inputs(self) -> None:
        self.inputs.clear()
        self.immutable_inputs.clear()
        self.cpu_inputs.clear()
        self._shapes.clear()
        self._types.clear()
        if self._choose is not None:
            self.recorded = None

    def clear_binding_outputs(self) -> None:
        self.outputs.clear()

    def synchronize_inputs(self) -> None:
        """No-op: copies and compute execute sequentially on the session stream."""

    def synchronize_outputs(self) -> None:
        """No-op: callers synchronize via CUDA events or blocking_stream_sync."""

    def copy_outputs_to_cpu(self) -> list[Any]:
        if any(own is None for _, own in self.outputs.values()):
            raise RuntimeError("Caller already holds output GPU tensors.")
        return [cuda_sync.copy_to_cpu(own).numpy() for _, own in self.outputs.values()]


def _record(
    session: Any,
    gpu_id: int,
    shapes: Mapping[str, tuple[int, ...]],
    alone: Callable[[], AbstractContextManager[Any]],
    runs: int = _RECORDING_RUNS,
    open_plain: Callable[[], Any] | None = None,
    outputs: Mapping[str, tuple[int, ...]] | None = None,
) -> _Recorded:
    import numpy as np
    import onnxruntime
    import torch

    device = f"cuda:{gpu_id}"
    memory = {
        value.name: torch.zeros(
            tuple(shapes[value.name]),
            dtype=getattr(torch, _TYPES[value.type]),
            device=device,
        )
        for value in session.get_inputs()
    }

    def binding(target_session: Any, target_outputs: Mapping[str, tuple[int, ...]]) -> Any:
        fixed = onnxruntime.IOBinding(target_session)
        for value in session.get_inputs():
            kind = np.dtype(_TYPES[value.type]).type
            source = memory[value.name]
            fixed.bind_input(
                value.name, "cuda", gpu_id, kind, list(source.shape), source.data_ptr()
            )
        for value in session.get_outputs():
            if value.name not in target_outputs:
                fixed.bind_output(value.name, "cuda", gpu_id)
                continue
            memory[value.name] = target = torch.zeros(
                tuple(target_outputs[value.name]),
                dtype=getattr(torch, _TYPES[value.type]),
                device=device,
            )
            kind = np.dtype(_TYPES[value.type]).type
            fixed.bind_output(
                value.name, "cuda", gpu_id, kind, list(target.shape), target.data_ptr()
            )
        return fixed

    run_session = session._sess.run_with_iobinding
    pairs = {
        (size, given)
        for value in session.get_inputs()
        for size, given in zip(value.shape, shapes[value.name])
    }
    named = {size: given for size, given in pairs if isinstance(size, str)}
    resolved_outputs: dict[str, tuple[int, ...]] = (
        dict(outputs)
        if outputs
        else {
            value.name: tuple(named.get(size, size) for size in value.shape)
            for value in session.get_outputs()
        }
    )
    with _RECORDING, alone():
        if not all(map(_is_known, resolved_outputs.values())):
            if runs and open_plain is None:
                raise RuntimeError("Output tensor shapes are not statically known.")
            measured = open_plain() if runs and open_plain else session
            torch.cuda.synchronize(gpu_id)
            probe = binding(measured, {})
            measured._sess.run_with_iobinding(probe._iobinding, None)
            torch.cuda.synchronize(gpu_id)
            resolved_outputs = {
                name: tuple(int(dim) for dim in value.shape())
                for name, value in zip(resolved_outputs, probe.get_outputs())
            }
            del probe, measured
        fixed = binding(session, resolved_outputs)
        torch.cuda.synchronize(gpu_id)
        for _ in range(runs):
            run_session(fixed._iobinding, None)
        torch.cuda.synchronize(gpu_id)
    return _Recorded(
        memory, lambda options: run_session(fixed._iobinding, options)
    )


def output_sizes(
    session: Any,
    gpu_id: int,
    alone: Callable[[], AbstractContextManager[Any]] = nullcontext,
    sizes: Mapping[str, int] | None = None,
) -> dict[str, tuple[int, ...]]:
    """Measure output tensor shapes of a plain (non-CUDA-Graph) session."""
    resolved_sizes = sizes or {}
    shapes = {
        value.name: tuple(resolved_sizes.get(size, size) for size in value.shape)
        for value in session.get_inputs()
    }
    recorded = _record(session, gpu_id, shapes, alone, runs=0)
    return {
        value.name: tuple(int(dim) for dim in recorded.memory[value.name].shape)
        for value in session.get_outputs()
    }


def _not_loaded(options: Any) -> None:
    raise RuntimeError("This model could not be loaded again.")


def _free(session: Any) -> None:
    """Release C++ session internals while keeping metadata accessible."""
    for name in ("_inputs_meta", "_outputs_meta", "_overridable_initializers"):
        values = getattr(session, name, None) or []
        copies = [
            SimpleNamespace(name=v.name, shape=list(v.shape), type=v.type)
            for v in values
        ]
        setattr(session, name, copies)
    about = getattr(session, "_model_meta", None)
    names = (
        "producer_name",
        "graph_name",
        "graph_description",
        "domain",
        "description",
        "version",
        "custom_metadata_map",
    )
    copy = SimpleNamespace(**{name: getattr(about, name, None) for name in names})
    session._model_meta = copy
    for name in ("_input_meminfos", "_output_meminfos", "_input_epdevices", "_sess"):
        setattr(session, name, None)
    gc.collect()


def group_launches(
    session: Any,
    gpu_id: int,
    stream_handle: int,
    alone: Callable[[], AbstractContextManager[Any]] = nullcontext,
    sizes: Mapping[str, int] | None = None,
    open_plain: Callable[[], Any] | None = None,
    outputs: Mapping[str, tuple[int, ...]] | None = None,
) -> Any:
    """Wrap ``session`` with fixed-address GPU buffers and CUDA Graph capture/replay."""
    import onnxruntime
    import torch

    on_card, to_card = _copies()
    resolved_sizes = sizes or {}
    shapes = {
        value.name: tuple(resolved_sizes.get(size, size) for size in value.shape)
        for value in session.get_inputs()
    }
    unknown = [name for name, shape in shapes.items() if not _is_known(shape)]
    first = None
    known: dict[tuple[tuple[int, ...], ...], _Recorded] = {}
    if not unknown:
        first = known[tuple(shapes.values())] = _record(
            session, gpu_id, shapes, alone, open_plain=open_plain, outputs=outputs
        )
    elif open_plain is None:
        raise RuntimeError(f"Dynamic input shapes unknown for: {', '.join(unknown)}")

    opening = threading.Lock()
    owner = weakref.ref(session)
    replaced = False

    def choose(given: Mapping[str, tuple[int, ...]]) -> _Recorded:
        nonlocal replaced
        key = tuple(given[name] for name in shapes)
        with opening:
            used = known.get(key)
            if used is not None and used.run is not _not_loaded:
                return used
            assert open_plain is not None
            live_owner = owner()
            if live_owner is None:
                raise RuntimeError("CUDA Graph session has already been unloaded.")
            if not known and not replaced and live_owner._sess is not None:
                try:
                    known[key] = _record(
                        live_owner, gpu_id, given, alone, open_plain=open_plain
                    )
                    return known[key]
                except Exception as error:
                    log_warn("CUDAGraph", f"Capture fallback to plain session: {error}")
            if not replaced:
                with _RECORDING, alone():
                    torch.cuda.synchronize(gpu_id)
                    for prev_used in known.values():
                        prev_used.run = _not_loaded
                    _free(live_owner)
                    vars(live_owner).update(vars(open_plain()))
                    for sizes_of, prev_used in known.items():
                        same = dict(zip(shapes, sizes_of))
                        plain = _record(live_owner, gpu_id, same, nullcontext, runs=0)
                        prev_used.memory, prev_used.run = plain.memory, plain.run
                        prev_used.last_immutable.clear()
                known.clear()
                live_owner.io_binding = lambda: onnxruntime.IOBinding(owner())
                replaced = True
            return _record(live_owner, gpu_id, given, alone, runs=0)

    def move(target: int, source: int, size: int, copy_fn: Any = on_card) -> None:
        error = copy_fn(target, source, size, stream_handle)
        if error:
            raise RuntimeError(f"Async CUDA memcpy failed (CUDA error {error}).")

    def run_grouped(binding: Any, run_options: Any = None) -> None:
        live_owner = owner()
        if live_owner is None:
            raise RuntimeError("Session has been unloaded.")
        if not isinstance(binding, _Binding):
            live_owner._sess.run_with_iobinding(binding._iobinding, run_options)
            return
        used = binding.recorded
        if used is None:
            raise RuntimeError("Inputs must be bound before outputs.")
        memory = used.memory
        last_immutable = used.last_immutable
        for name, address in binding.inputs.items():
            imm_tensor = binding.immutable_inputs.get(name)
            if imm_tensor is not None:
                prev = last_immutable.get(name)
                if prev is not None and prev[0] == address and prev[1]() is imm_tensor:
                    continue
                move(int(memory[name].data_ptr()), address, int(memory[name].nbytes))
                try:
                    last_immutable[name] = (address, weakref.ref(imm_tensor))
                except TypeError:
                    last_immutable.pop(name, None)
            else:
                last_immutable.pop(name, None)
                move(int(memory[name].data_ptr()), address, int(memory[name].nbytes))
        for name, value in binding.cpu_inputs.items():
            last_immutable.pop(name, None)
            move(
                int(memory[name].data_ptr()),
                int(value.ctypes.data),
                int(value.nbytes),
                to_card,
            )
        used.run(run_options)
        for name, (address, _) in binding.outputs.items():
            move(address, int(memory[name].data_ptr()), int(memory[name].nbytes))

    if first is not None:
        session.io_binding = lambda: _Binding(first)
    else:
        session.io_binding = lambda: _Binding(None, choose)
    session.run_with_iobinding = run_grouped
    return session
