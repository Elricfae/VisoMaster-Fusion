"""Isolated subprocess runner for building and caching classic TensorRT engines.

Invoked by ``trt_builder.run_isolated_trt_build_probe()`` via::

    python -m app.engine.backends.trt_probe_runner <config.json>

Running the TensorRT engine build in a child process ensures:
  1. A fatal C++/CUDA crash during engine autotuning never kills the main GUI.
  2. Piped stdout/stderr lets the parent stream live build phases to the
     terminal and UI status bar.
  3. Temporary build workspace VRAM is 100% reclaimed by the OS on exit.
"""

from __future__ import annotations

import json
import os
import sys
import traceback


def main() -> int:
    if len(sys.argv) < 2:
        print("[TRT Probe] ERROR: missing config file argument.", flush=True)
        return 1

    config_path = sys.argv[1]
    try:
        with open(config_path, encoding="utf-8") as handle:
            config = json.load(handle)
    except Exception:
        print(f"[TRT Probe] ERROR: failed to read config: {config_path}", flush=True)
        traceback.print_exc()
        return 1

    try:
        from app.engine.backends.dll_bootstrap import register_windows_nvidia_dll_dirs

        register_windows_nvidia_dll_dirs()
        try:
            import tensorrt  # noqa: F401 - initializes Windows TRT wheel DLLs
        except (ImportError, OSError):
            pass
        import onnxruntime
        import torch

        model_path = str(config["model_path"])
        providers_list = config["providers"]
        trt_options = dict(config.get("trt_options") or {})
        session_options_dict = dict(config.get("session_options") or {})

        session_options = onnxruntime.SessionOptions()
        for key, value in session_options_dict.items():
            if hasattr(session_options, key):
                setattr(session_options, key, value)
        for dim_name, dim_value in config.get("fixed_dims") or ():
            session_options.add_free_dimension_override_by_name(
                str(dim_name), int(dim_value)
            )
        session_options.log_severity_level = 1  # INFO surfaces TRT build phases

        gpu_id = int(trt_options.get("device_id", 0))
        if gpu_id != 0 and torch.cuda.is_available():
            torch.cuda.set_device(gpu_id)

        providers: list[object] = []
        trt_requested = False
        for entry in providers_list:
            name = entry[0] if isinstance(entry, (tuple, list)) else entry
            if name == "TensorrtExecutionProvider":
                trt_requested = True
                providers.append((name, trt_options))
            elif isinstance(entry, (tuple, list)) and len(entry) > 1:
                providers.append(tuple(entry))
            else:
                providers.append(name)

        print(
            f"[TRT Probe] Building TensorRT engine for {os.path.basename(model_path)}...",
            flush=True,
        )
        session = onnxruntime.InferenceSession(
            model_path, sess_options=session_options, providers=providers
        )

        if trt_requested and "TensorrtExecutionProvider" not in session.get_providers():
            print(
                "[TRT Probe] ERROR: TensorrtExecutionProvider not active; "
                f"providers={session.get_providers()}",
                flush=True,
            )
            del session
            return 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        del session
        print("[TRT Probe] Engine build and cache flush complete.", flush=True)
        return 0
    except Exception:
        print("[TRT Probe] ERROR during TensorRT engine build.", flush=True)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
