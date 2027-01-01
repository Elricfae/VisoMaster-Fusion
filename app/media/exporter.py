"""Multi-codec FFmpeg video exporter, WAL snapshot helper, and SQLite Jobs runner."""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from app.core.models import ExportProfile, JobRecord
from app.core.paths import get_app_data_dir
from app.engine.backends import BackendRuntime
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.media.compositor import TimelineCompositor
from app.media.frame_source import MediaSourcePool
from app.media.timeline_ops import total_timeline_frames
from app.storage.app_repo import AppRepository
from app.storage.project_repo import ProjectRepository

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, float], None]

_ENCODERS_CACHE: set[str] | None = None
_ENCODERS_LOCK = threading.Lock()


def probe_available_ffmpeg_encoders() -> set[str]:
    """Probe ``ffmpeg -hide_banner -encoders`` once and cache available encoder names."""
    global _ENCODERS_CACHE
    with _ENCODERS_LOCK:
        if _ENCODERS_CACHE is not None:
            return set(_ENCODERS_CACHE)

    ffmpeg_bin = shutil.which("ffmpeg")
    discovered: set[str] = set()
    if ffmpeg_bin is not None:
        try:
            completed = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                timeout=6,
                check=False,
            )
            for line in completed.stdout.splitlines():
                match = re.match(r"^\s*[VAS\.]{6}\s+([A-Za-z0-9_\-]+)\s+", line)
                if match:
                    discovered.add(match.group(1))
        except Exception as exc:
            logger.warning("Failed to probe FFmpeg encoders: %s", exc)

    with _ENCODERS_LOCK:
        _ENCODERS_CACHE = discovered
    return set(discovered)


def resolve_ffmpeg_codec_args(
    export_profile: ExportProfile, available_encoders: set[str]
) -> list[str]:
    """Map an ``ExportProfile`` codec onto hardware or software FFmpeg output flags."""
    codec_key = export_profile.video_codec.lower()
    crf = max(0, min(51, int(export_profile.quality_crf)))

    if codec_key == "h264":
        if sys.platform == "darwin" and "h264_videotoolbox" in available_encoders:
            return ["-c:v", "h264_videotoolbox", "-pix_fmt", "yuv420p"]
        if "h264_nvenc" in available_encoders:
            return ["-c:v", "h264_nvenc", "-cq", str(crf), "-pix_fmt", "yuv420p"]
        return [
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
        ]

    if codec_key == "h265":
        if sys.platform == "darwin" and "hevc_videotoolbox" in available_encoders:
            return ["-c:v", "hevc_videotoolbox", "-pix_fmt", "yuv420p"]
        if "hevc_nvenc" in available_encoders:
            return ["-c:v", "hevc_nvenc", "-cq", str(crf), "-pix_fmt", "yuv420p"]
        return [
            "-c:v",
            "libx265",
            "-crf",
            str(crf),
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
        ]

    if codec_key == "prores":
        return ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]

    if codec_key == "ffv1_lossless":
        return ["-c:v", "ffv1", "-level", "3", "-pix_fmt", "bgr0"]

    return ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p"]


def snapshot_project_db(
    source_viso_path: Path, snapshot_dir: Path, job_id: str
) -> Path:
    """Safely snapshot an open WAL-mode ``.viso`` DB using ``sqlite3.Connection.backup``."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    snapshot_path = snapshot_dir / f"{job_id}.viso"

    source_conn = sqlite3.connect(str(source_viso_path), timeout=15.0)
    target_conn = sqlite3.connect(str(snapshot_path))
    try:
        # SQLite's online backup API merges any pending WAL frames consistently.
        source_conn.backup(target_conn)
    finally:
        target_conn.close()
        source_conn.close()
    return snapshot_path


class VideoExporter:
    """Renders ``TimelineCompositor -> PipelineExecutor -> FFmpeg`` sequentially."""

    def export_project(
        self,
        project_repo: ProjectRepository,
        executor: PipelineExecutor,
        export_profile: ExportProfile,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Path:
        """Render the full timeline to ``export_profile.output_path``."""
        ffmpeg_bin = shutil.which("ffmpeg")
        if ffmpeg_bin is None:
            raise RuntimeError("FFmpeg executable not found on PATH.")

        settings = project_repo.load_settings()
        clips = project_repo.list_clips()
        transitions = project_repo.list_transitions()
        assets = project_repo.list_media_assets()
        stages = project_repo.list_pipeline_stages()
        persons = project_repo.list_persons()
        keyframes = project_repo.list_keyframes()

        if not clips:
            raise ValueError("Cannot export an empty timeline with no clips.")

        output_path = Path(export_profile.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        total_frames = total_timeline_frames(clips)
        width, height = settings.canvas_width, settings.canvas_height
        fps = max(1.0, settings.frames_per_second)
        assets_by_id = {asset.id: asset for asset in assets}

        # Pick first video clip with audio for optional audio muxing.
        audio_source_path: Path | None = None
        if export_profile.include_audio:
            for clip in clips:
                asset = assets_by_id.get(clip.asset_id)
                if (
                    asset
                    and asset.kind == "video"
                    and asset.has_audio
                    and not clip.muted
                ):
                    candidate = Path(asset.file_path)
                    if candidate.is_file():
                        audio_source_path = candidate
                        break

        encoders = probe_available_ffmpeg_encoders()
        codec_args = resolve_ffmpeg_codec_args(export_profile, encoders)
        command = self._build_ffmpeg_command(
            ffmpeg_bin, width, height, fps, codec_args, audio_source_path, output_path
        )

        source_pool = MediaSourcePool()
        compositor = TimelineCompositor(source_pool)
        process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        start_time = time.perf_counter()

        try:
            assert process.stdin is not None
            for frame_idx in range(total_frames):
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    raise RuntimeError("Export canceled by user.")

                composed = compositor.render_frame(
                    frame_index=frame_idx,
                    clips=clips,
                    transitions=transitions,
                    assets_by_id=assets_by_id,
                    canvas_width=width,
                    canvas_height=height,
                )
                if composed is None:
                    process.stdin.write(bytes(width * height * 3))
                else:
                    result_ctx = executor.execute_frame(
                        frame_rgb=composed,
                        frame_index=frame_idx,
                        stages=stages,
                        persons=persons,
                        keyframes=keyframes,
                    )
                    process.stdin.write(result_ctx.frame_rgb.tobytes())

                if on_progress is not None:
                    elapsed = max(1e-3, time.perf_counter() - start_time)
                    on_progress(frame_idx + 1, total_frames, (frame_idx + 1) / elapsed)

            process.stdin.close()
            stderr_output = (
                process.stderr.read().decode("utf-8", errors="replace")
                if process.stderr
                else ""
            )
            return_code = process.wait()
            if return_code != 0:
                raise RuntimeError(
                    f"FFmpeg exited with code {return_code}: {stderr_output[-400:]}"
                )
        finally:
            source_pool.close_all()
            if process.poll() is None:
                process.kill()
                process.wait()

        return output_path

    @staticmethod
    def _build_ffmpeg_command(
        ffmpeg_bin: str,
        width: int,
        height: int,
        fps: float,
        codec_args: list[str],
        audio_source: Path | None,
        output_path: Path,
    ) -> list[str]:
        """Assemble FFmpeg rawvideo stdin command with optional audio stream muxing."""
        command = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps:.4f}",
            "-i",
            "pipe:0",
        ]
        if audio_source is not None:
            command.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a?"])
        else:
            command.extend(["-map", "0:v:0"])
        command.extend(codec_args)
        if audio_source is not None:
            command.extend(["-c:a", "aac", "-shortest"])
        command.append(str(output_path))
        return command


class JobQueueRunner:
    """Executes queued SQLite ``JobRecord`` entries sequentially off the UI thread."""

    def __init__(
        self,
        app_repo: AppRepository,
        registry: ModuleRegistry,
        runtime: BackendRuntime,
        on_job_updated: Callable[[], None] | None = None,
    ) -> None:
        self._app_repo = app_repo
        self._registry = registry
        self._runtime = runtime
        self._on_job_updated = on_job_updated
        self._cancel_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        """Return ``True`` while a background job queue pass is active."""
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def enqueue_project_job(
        self, source_viso_path: Path, job_name: str, export_profile: ExportProfile
    ) -> JobRecord:
        """Snapshot ``source_viso_path`` and store a queued ``JobRecord`` in ``app_data.db``."""
        job = JobRecord(
            name=job_name,
            project_path=str(source_viso_path),
            export_profile=export_profile,
        )
        snapshot_dir = get_app_data_dir() / "job_snapshots"
        snapshot_path = snapshot_project_db(source_viso_path, snapshot_dir, job.id)
        job.snapshot_path = str(snapshot_path)
        self._app_repo.upsert_job(job)
        if self._on_job_updated is not None:
            self._on_job_updated()
        return job

    def start_queue(self) -> None:
        """Start running all queued jobs sequentially in a background thread."""
        with self._lock:
            if self.is_running:
                return
            self._cancel_event.clear()
            self._worker_thread = threading.Thread(
                target=self._run_queued_jobs,
                name="VisoMasterJobRunner",
                daemon=True,
            )
            self._worker_thread.start()

    def cancel_current(self) -> None:
        """Signal the active job (and queue loop) to cancel cleanly."""
        self._cancel_event.set()

    def _run_queued_jobs(self) -> None:
        """Process queued jobs headlessly from their frozen ``.viso`` snapshots."""
        exporter = VideoExporter()
        executor = PipelineExecutor(self._registry, self._runtime)
        try:
            for job in reversed(self._app_repo.list_jobs()):
                if job.status != "queued":
                    continue
                if self._cancel_event.is_set():
                    break
                target_db = Path(job.snapshot_path or job.project_path)
                self._app_repo.update_job_status(job.id, "running", 0.0)
                self._notify()
                try:
                    repo = ProjectRepository(target_db)
                    active_job_id = job.id

                    def _report_job_progress(
                        current_frame: int, total_frames: int, _fps: float
                    ) -> None:
                        self._app_repo.update_job_status(
                            active_job_id,
                            "running",
                            current_frame / float(max(1, total_frames)),
                        )
                        self._notify()

                    exporter.export_project(
                        project_repo=repo,
                        executor=executor,
                        export_profile=job.export_profile,
                        on_progress=_report_job_progress,
                        cancel_event=self._cancel_event,
                    )
                    self._app_repo.update_job_status(job.id, "completed", 1.0)
                except Exception as exc:
                    final_status = (
                        "canceled" if self._cancel_event.is_set() else "failed"
                    )
                    self._app_repo.update_job_status(
                        job.id, final_status, 0.0, error_text=str(exc)
                    )
                self._notify()
        finally:
            executor.unload_all()

    def _notify(self) -> None:
        if self._on_job_updated is not None:
            self._on_job_updated()
