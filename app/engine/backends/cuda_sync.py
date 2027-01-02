"""Non-spinning CUDA stream synchronization and reusable pinned H2D/D2H transfers.

Using ``torch.cuda.Event(blocking=True)`` avoids burning a full CPU core on
every host wait, while reusable per-thread pinned staging buffers eliminate
``cudaHostAlloc`` churn and prevent pageable transfers from serializing sibling
worker threads inside the CUDA driver.
"""

from __future__ import annotations

import os
import threading
import weakref
from typing import Any

import numpy as np

_SPIN_SYNC: bool = os.environ.get("VISOMASTER_CUDA_SPIN_SYNC", "0") == "1"
_TLS = threading.local()
_CUDA_OK: bool | None = None

_PINNED_STAGING_MIN_BYTES: int = 64 * 1024
_PINNED_STAGING_MAX_BYTES: int = 512 * 1024


class _StagingSlot:
    __slots__ = ("buf", "h2d_frame", "d2h_frame", "__weakref__")

    def __init__(self) -> None:
        self.buf: Any = None
        self.h2d_frame: Any = None
        self.d2h_frame: Any = None


_STAGING_SLOTS_LOCK = threading.Lock()
_STAGING_SLOTS: weakref.WeakSet[_StagingSlot] = weakref.WeakSet()
_PINNED_STAGING_GENERATION: int = 0


def _cuda_ok() -> bool:
    """Cached CUDA availability check for the per-inference hot path."""
    global _CUDA_OK
    if _CUDA_OK is None:
        try:
            import torch

            _CUDA_OK = bool(torch.cuda.is_available())
        except Exception:
            _CUDA_OK = False
    return _CUDA_OK


def spin_sync_enabled() -> bool:
    """Return ``True`` when ``VISOMASTER_CUDA_SPIN_SYNC=1`` forces spin waits."""
    return _SPIN_SYNC


def blocking_stream_sync(
    stream: Any = None,
    device: int | str | Any = None,
) -> None:
    """Host-wait for a CUDA stream without spinning a CPU core."""
    if not _cuda_ok():
        return

    import torch

    if not torch.cuda.is_initialized():
        return

    if stream is None and device is not None:
        stream = torch.cuda.current_stream(device)

    if _SPIN_SYNC:
        if stream is None:
            torch.cuda.current_stream().synchronize()
        else:
            stream.synchronize()
        return

    if stream is not None:
        stream_dev = getattr(stream, "device", None)
        dev_idx = (
            int(stream_dev.index)
            if stream_dev is not None and stream_dev.index is not None
            else int(torch.cuda.current_device())
        )
    else:
        dev_idx = int(torch.cuda.current_device())

    events_by_dev: dict[int, Any] | None = getattr(_TLS, "sync_events", None)
    if events_by_dev is None:
        events_by_dev = {}
        _TLS.sync_events = events_by_dev

    ev = events_by_dev.get(dev_idx)
    if ev is None:
        if dev_idx != torch.cuda.current_device():
            with torch.cuda.device(dev_idx):
                ev = torch.cuda.Event(blocking=True)
        else:
            ev = torch.cuda.Event(blocking=True)
        events_by_dev[dev_idx] = ev

    if dev_idx != torch.cuda.current_device():
        with torch.cuda.device(dev_idx):
            ev.record(stream)
    else:
        ev.record(stream)
    ev.synchronize()


def _get_thread_staging_slot() -> _StagingSlot:
    slot: _StagingSlot | None = getattr(_TLS, "staging_slot", None)
    if slot is None:
        slot = _StagingSlot()
        _TLS.staging_slot = slot
        with _STAGING_SLOTS_LOCK:
            _STAGING_SLOTS.add(slot)
    return slot


def clear_pinned_staging_buffers() -> None:
    """Release all per-thread pinned staging buffers across live threads."""
    global _PINNED_STAGING_GENERATION
    with _STAGING_SLOTS_LOCK:
        _PINNED_STAGING_GENERATION += 1
        for slot in list(_STAGING_SLOTS):
            slot.buf = None
            slot.h2d_frame = None
            slot.d2h_frame = None


def _get_tls_pinned_staging(nbytes: int) -> tuple[Any, _StagingSlot]:
    import torch

    slot = _get_thread_staging_slot()
    buf = slot.buf
    if buf is not None and int(buf.numel()) >= nbytes:
        return buf, slot
    gen = _PINNED_STAGING_GENERATION
    cap = _PINNED_STAGING_MIN_BYTES
    while cap < nbytes and cap < _PINNED_STAGING_MAX_BYTES:
        cap *= 2
    cap = min(max(cap, nbytes), _PINNED_STAGING_MAX_BYTES)
    buf = torch.empty(cap, dtype=torch.uint8, pin_memory=True)
    with _STAGING_SLOTS_LOCK:
        if _PINNED_STAGING_GENERATION == gen:
            slot.buf = buf
    return buf, slot


def _sync_cuda_devices(
    dev_indices: set[int | None],
    *,
    on_error_slot: _StagingSlot | None = None,
) -> None:
    first_err: BaseException | None = None
    for dev_idx in dev_indices:
        try:
            blocking_stream_sync(device=dev_idx)
        except BaseException as exc:
            if on_error_slot is not None:
                on_error_slot.buf = None
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err


def _clone_on_one_core(host: Any) -> Any:
    """Single-threaded clone of a contiguous CPU tensor to avoid OpenMP thread spin."""
    import torch

    raw = host.reshape(-1).view(torch.uint8).numpy().copy()
    return torch.from_numpy(raw).view(host.dtype).view(host.shape)


def copy_to_cpu(tensor: Any) -> Any:
    """Copy a GPU tensor to CPU via pinned DMA + non-spinning stream sync."""
    import torch

    tensor = tensor.detach()
    if tensor.device.type != "cuda" or tensor.numel() == 0:
        return tensor.cpu()
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    nbytes = int(tensor.numel()) * int(tensor.element_size())
    dev_idx = tensor.device.index
    if nbytes <= _PINNED_STAGING_MAX_BYTES:
        staging, slot = _get_tls_pinned_staging(nbytes)
        view = staging[:nbytes].view(tensor.dtype).view(tensor.shape)
        copy_started = False
        try:
            copy_started = True
            view.copy_(tensor, non_blocking=True)
        finally:
            if copy_started:
                _sync_cuda_devices({dev_idx}, on_error_slot=slot)
        return _clone_on_one_core(view)

    host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
    copy_started = False
    try:
        copy_started = True
        host.copy_(tensor, non_blocking=True)
    finally:
        if copy_started:
            _sync_cuda_devices({dev_idx})
    return host


def copy_many_to_cpu(*tensors: Any) -> tuple[Any, ...]:
    """Copy multiple tensors to CPU with a single non-spinning sync per CUDA device."""
    import torch

    results: list[Any] = [None] * len(tensors)
    cuda_items: list[tuple[int, Any, int, int]] = []
    offset = 0
    for idx, raw in enumerate(tensors):
        t = raw.detach()
        if t.device.type != "cuda" or t.numel() == 0:
            results[idx] = t.cpu()
            continue
        if not t.is_contiguous():
            t = t.contiguous()
        nbytes = int(t.numel()) * int(t.element_size())
        offset = (offset + 15) & ~15
        cuda_items.append((idx, t, offset, nbytes))
        offset += nbytes

    if not cuda_items:
        return tuple(results)

    if offset <= _PINNED_STAGING_MAX_BYTES:
        staging, slot = _get_tls_pinned_staging(offset)
        staged_views = [
            (
                idx,
                t,
                staging[item_offset : item_offset + nbytes]
                .view(t.dtype)
                .view(t.shape),
            )
            for idx, t, item_offset, nbytes in cuda_items
        ]
        pending_devices: set[int | None] = set()
        try:
            for _idx, t, view in staged_views:
                pending_devices.add(t.device.index)
                view.copy_(t, non_blocking=True)
        finally:
            if pending_devices:
                _sync_cuda_devices(pending_devices, on_error_slot=slot)
        for idx, _t, view in staged_views:
            results[idx] = _clone_on_one_core(view)
    else:
        hosts = [
            (idx, t, torch.empty(t.shape, dtype=t.dtype, pin_memory=True))
            for idx, t, _item_offset, _nbytes in cuda_items
        ]
        pending_devices = set()
        try:
            for _idx, t, host in hosts:
                pending_devices.add(t.device.index)
                host.copy_(t, non_blocking=True)
        finally:
            if pending_devices:
                _sync_cuda_devices(pending_devices)
        for idx, _t, host in hosts:
            results[idx] = host

    return tuple(results)


def upload_frame_to_gpu(frame_rgb: np.ndarray, device: str) -> Any:
    """Upload a ``(H, W, 3)`` uint8 RGB numpy frame to ``(3, H, W)`` uint8 on ``device``.

    Reuses a per-thread pinned host buffer on CUDA so repeated video frames avoid
    pageable driver stalls and ``cudaHostAlloc`` churn.
    """
    import torch

    contiguous = np.ascontiguousarray(frame_rgb, dtype=np.uint8)
    if not str(device).startswith("cuda") or not _cuda_ok():
        return (
            torch.from_numpy(contiguous)
            .permute(2, 0, 1)
            .contiguous()
            .to(device)
        )

    slot = _get_thread_staging_slot()
    shape = contiguous.shape
    pinned = slot.h2d_frame
    if pinned is None or tuple(pinned.shape) != shape or pinned.dtype != torch.uint8:
        gen = _PINNED_STAGING_GENERATION
        pinned = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        with _STAGING_SLOTS_LOCK:
            if _PINNED_STAGING_GENERATION == gen:
                slot.h2d_frame = pinned

    pinned.numpy()[...] = contiguous
    gpu_hwc = pinned.to(device=device, non_blocking=True)
    return gpu_hwc.permute(2, 0, 1).contiguous()


def download_frame_to_cpu(frame_gpu_chw: Any) -> np.ndarray:
    """Download a ``(3, H, W)`` uint8 GPU tensor to a ``(H, W, 3)`` uint8 numpy array.

    Reuses a per-thread pinned host buffer and performs a non-spinning stream sync,
    returning an independent contiguous numpy array safe to hand to Qt or FFmpeg.
    """
    import torch

    frame_hwc = frame_gpu_chw.detach().permute(1, 2, 0).contiguous()
    if frame_hwc.device.type != "cuda":
        return np.ascontiguousarray(frame_hwc.cpu().numpy(), dtype=np.uint8)

    slot = _get_thread_staging_slot()
    shape = tuple(int(dim) for dim in frame_hwc.shape)
    pinned = slot.d2h_frame
    if pinned is None or tuple(pinned.shape) != shape or pinned.dtype != torch.uint8:
        gen = _PINNED_STAGING_GENERATION
        pinned = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        with _STAGING_SLOTS_LOCK:
            if _PINNED_STAGING_GENERATION == gen:
                slot.d2h_frame = pinned

    dev_idx = frame_hwc.device.index
    try:
        pinned.copy_(frame_hwc, non_blocking=True)
    finally:
        blocking_stream_sync(device=dev_idx)
    return np.array(pinned.numpy(), dtype=np.uint8, copy=True)


def download_hwc_tensor_to_cpu(tensor_hwc_gpu: Any) -> np.ndarray:
    """Download a ``(H, W, 3)`` uint8 GPU tensor (e.g. NVDEC output) via pinned DMA."""
    import torch

    frame_hwc = tensor_hwc_gpu.detach().contiguous()
    if frame_hwc.device.type != "cuda":
        return np.ascontiguousarray(frame_hwc.cpu().numpy(), dtype=np.uint8)

    slot = _get_thread_staging_slot()
    shape = tuple(int(dim) for dim in frame_hwc.shape)
    pinned = slot.d2h_frame
    if pinned is None or tuple(pinned.shape) != shape or pinned.dtype != torch.uint8:
        gen = _PINNED_STAGING_GENERATION
        pinned = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        with _STAGING_SLOTS_LOCK:
            if _PINNED_STAGING_GENERATION == gen:
                slot.d2h_frame = pinned

    dev_idx = frame_hwc.device.index
    try:
        pinned.copy_(frame_hwc, non_blocking=True)
    finally:
        blocking_stream_sync(device=dev_idx)
    return np.array(pinned.numpy(), dtype=np.uint8, copy=True)
