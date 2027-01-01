"""Cross-platform helper to keep background processing at full speed.

Opts out of Windows 11 EcoQoS power throttling and macOS App Nap so rendering
and inference do not slow down when the window is minimized or occluded.
Set ``VISOMASTER_ALLOW_POWER_THROTTLING=1`` to keep OS defaults.
"""

from __future__ import annotations

import ctypes
import os
import sys
from collections.abc import Callable
from typing import Any

_PROCESS_POWER_THROTTLING = 4
_POWER_THROTTLING_VERSION = 1
_EXECUTION_SPEED_FLAG = 0x1
_IGNORE_TIMER_RESOLUTION_FLAG = 0x4
_WIN_INVALID_PARAMETER = 87

_MACOS_ACTIVITY_USER_INITIATED = 0x00FFFFFF
_MACOS_ACTIVITY_LATENCY_CRITICAL = 0xFF00000000
_macos_activity_token: Any = None


def _apply_windows_flags(apply_mask: Callable[[int], int]) -> tuple[bool, str]:
    """Attempt Win11 execution+timer opt-out, falling back to Win10 execution-only."""
    error_code = apply_mask(_EXECUTION_SPEED_FLAG | _IGNORE_TIMER_RESOLUTION_FLAG)
    if error_code == 0:
        return True, "disabled"
    if error_code == _WIN_INVALID_PARAMETER:
        # Windows 10 rejects _IGNORE_TIMER_RESOLUTION_FLAG; retry execution speed only.
        error_code = apply_mask(_EXECUTION_SPEED_FLAG)
        if error_code == 0:
            return True, "disabled (execution speed only)"
    return False, f"SetProcessInformation failed (error {error_code})"


def _disable_macos_app_nap() -> tuple[bool, str]:
    """Acquire and retain an NSProcessInfo latency-critical activity on macOS."""
    global _macos_activity_token
    if _macos_activity_token is not None:
        return True, "App Nap disabled"

    try:
        ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc_runtime = ctypes.CDLL("/usr/lib/libobjc.dylib")
        for lookup_func in (objc_runtime.objc_getClass, objc_runtime.sel_registerName):
            lookup_func.restype = ctypes.c_void_p
            lookup_func.argtypes = [ctypes.c_char_p]

        def send_objc_msg(
            target: Any,
            selector_name: bytes,
            *args: Any,
            arg_types: tuple[Any, ...] = (),
        ) -> Any:
            prototype = ctypes.CFUNCTYPE(
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, *arg_types
            )
            msg_func = ctypes.cast(objc_runtime.objc_msgSend, prototype)
            return msg_func(target, objc_runtime.sel_registerName(selector_name), *args)

        reason_nsstring = send_objc_msg(
            objc_runtime.objc_getClass(b"NSString"),
            b"stringWithUTF8String:",
            b"Video processing",
            arg_types=(ctypes.c_char_p,),
        )
        process_info = send_objc_msg(
            objc_runtime.objc_getClass(b"NSProcessInfo"), b"processInfo"
        )
        activity_handle = send_objc_msg(
            process_info,
            b"beginActivityWithOptions:reason:",
            _MACOS_ACTIVITY_USER_INITIATED | _MACOS_ACTIVITY_LATENCY_CRITICAL,
            reason_nsstring,
            arg_types=(ctypes.c_uint64, ctypes.c_void_p),
        )
        if not activity_handle:
            return False, "NSProcessInfo refused activity"
        _macos_activity_token = send_objc_msg(activity_handle, b"retain")
        return True, "App Nap disabled"
    except Exception as exc:
        return False, repr(exc)


def disable_power_throttling() -> tuple[bool, str]:
    """Opt out of OS background throttling; returns ``(applied, reason)`` safely."""
    if os.environ.get("VISOMASTER_ALLOW_POWER_THROTTLING", "0") == "1":
        return False, "VISOMASTER_ALLOW_POWER_THROTTLING=1"

    if sys.platform == "darwin":
        return _disable_macos_app_nap()
    if sys.platform != "win32":
        return False, "not Windows/macOS"

    try:
        from ctypes import wintypes

        class _PowerThrottlingState(ctypes.Structure):
            _fields_ = [
                ("Version", wintypes.ULONG),
                ("ControlMask", wintypes.ULONG),
                ("StateMask", wintypes.ULONG),
            ]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessInformation.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetProcessInformation.restype = wintypes.BOOL

        def apply_mask(control_mask: int) -> int:
            # StateMask=0 explicitly disables throttling for the flags set in ControlMask.
            state = _PowerThrottlingState(_POWER_THROTTLING_VERSION, control_mask, 0)
            succeeded = kernel32.SetProcessInformation(
                kernel32.GetCurrentProcess(),
                _PROCESS_POWER_THROTTLING,
                ctypes.byref(state),
                ctypes.sizeof(state),
            )
            return 0 if succeeded else ctypes.get_last_error() or -1

        return _apply_windows_flags(apply_mask)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"
