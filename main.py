"""Application entry point for VisoMaster Overhaul."""

from __future__ import annotations

import argparse
import logging
import os
import platform
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Configure PyTorch CUDA allocator BEFORE importing torch so unused segments
# return cleanly to the driver without aggressive split-size churn.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "garbage_collection_threshold:0.8")

# Suppress verbose QtMultimedia FFmpeg backend and libav demuxer probe logs.
os.environ.setdefault("QT_LOGGING_RULES", "qt.multimedia.*=false")
os.environ.setdefault("FFMPEG_LOG_LEVEL", "quiet")
os.environ.setdefault("AV_LOG_LEVEL", "quiet")

# On macOS secondary threads use a 512 KB stack; keep OpenBLAS single-threaded
# before numpy loads to prevent thread-stack overflows.
if sys.platform == "darwin":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def _write_crash_log(error: BaseException) -> Path:
    """Persist a fatal traceback to ``crash_logs/`` and return the log path."""
    crash_log_dir = Path(__file__).resolve().parent / "crash_logs"
    crash_log_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    crash_log_path = crash_log_dir / f"crash_{timestamp}.log"

    with crash_log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"VisoMaster crash report - {datetime.now().isoformat()}\n")
        log_file.write("=" * 70 + "\n")
        log_file.write(f"Python:   {sys.version}\n")
        log_file.write(f"Platform: {platform.platform()}\n")
        log_file.write("=" * 70 + "\n\n")
        traceback.print_exception(
            type(error), error, error.__traceback__, file=log_file
        )
    return crash_log_path


def _parse_cli_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Parse VisoMaster CLI arguments while forwarding unknown flags to Qt."""
    parser = argparse.ArgumentParser(description="VisoMaster Overhaul")
    parser.add_argument(
        "project_path",
        nargs="?",
        type=Path,
        default=None,
        help="Optional .viso project file to open on startup",
    )
    parser.add_argument(
        "--gpu-id",
        type=int,
        default=0,
        help="CUDA GPU device ID to use (default: 0)",
    )
    return parser.parse_known_args(argv)


def _boot_application(argv: list[str]) -> int:
    """Configure runtime guards and launch the PySide6 desktop shell."""
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(name)s: %(message)s",
    )

    # Disable autograd globally when PyTorch is installed (inference-only app).
    try:
        import torch

        torch.set_grad_enabled(False)
    except ImportError:
        pass

    from app.core.power import disable_power_throttling
    from app.ui.application import run_application

    applied, reason = disable_power_throttling()
    if applied:
        logging.getLogger(__name__).info(
            "OS power throttling opt-out active: %s", reason
        )

    parsed_args, remaining_qt_args = _parse_cli_args(argv)
    return run_application(
        gpu_id=parsed_args.gpu_id,
        project_path=parsed_args.project_path,
        qt_args=[sys.argv[0], *remaining_qt_args],
    )


def main() -> int:
    """Run VisoMaster with top-level crash reporting."""
    try:
        return _boot_application(sys.argv[1:])
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        log_output: Path | str
        try:
            log_output = _write_crash_log(exc)
        except Exception as log_err:
            log_output = f"<failed to write crash log: {log_err}>"

        print("\n" + "=" * 70)
        print("[FATAL] VisoMaster crashed.")
        print(f"  Crash log: {log_output}")
        print(f"  Error:     {exc}")
        print("=" * 70)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
