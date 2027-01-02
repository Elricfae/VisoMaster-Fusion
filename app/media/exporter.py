"""Multi-codec CFR/VFR FFmpeg exporter, WAL snapshot helper, and SQLite Jobs runner."""

from __future__ import annotations

import logging
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np

from app.core.models import (
    DetectedFaceRecord,
    ExportProfile,
    JobRecord,
    KeyframeRecord,
    MediaAsset,
    PersonRecord,
    PipelineStageConfig,
    TimelineClip,
    TimelineTransition,
)
from app.core.paths import get_job_snapshots_dir, get_temp_files_dir
from app.engine.backends import BackendRuntime
from app.engine.module_registry import ModuleRegistry
from app.engine.pipeline import PipelineExecutor
from app.media.audio_assembler import assemble_timeline_audio_wav
from app.media.compositor import TimelineCompositor, blend_rgb_frames
from app.media.frame_source import MediaSourcePool
from app.media.render_plan import (
    RenderPlan,
    RenderSegment,
    build_render_plan,
    has_transition_at_frame,
    sample_cfr_frame,
)
from app.storage.app_repo import AppRepository
from app.storage.database import backup_sqlite_database
from app.storage.project_repo import ProjectRepository

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, float], None]
FramePreviewCallback = Callable[[np.ndarray, np.ndarray, int, int, int], None]

_ENCODERS_CACHE: set[str] | None = None
_ENCODERS_LOCK = threading.Lock()
_PREVIEW_MIN_INTERVAL_SEC = 0.065  # ~15 fps cap for live export viewport preview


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
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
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
    return backup_sqlite_database(source_viso_path, snapshot_dir / f"{job_id}.viso")


class _ExportFrameRenderer:
    """Composes and executes the pipeline with a 2-slot cache for still/duplicated frames."""

    def __init__(
        self,
        compositor: TimelineCompositor,
        executor: PipelineExecutor,
        clips: Sequence[TimelineClip],
        transitions: Sequence[TimelineTransition],
        assets_by_id: Mapping[str, MediaAsset],
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord],
        keyframes: Sequence[KeyframeRecord],
        width: int,
        height: int,
        detected_faces: Sequence[DetectedFaceRecord] = (),
    ) -> None:
        self._compositor = compositor
        self._executor = executor
        self._clips = clips
        self._transitions = transitions
        self._assets_by_id = assets_by_id
        self._stages = stages
        self._persons = persons
        self._keyframes = keyframes
        self._detected_faces = tuple(detected_faces)
        self._width = width
        self._height = height
        self._has_keyframes = bool(keyframes)
        self._black_frame: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self._cache: OrderedDict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = (
            OrderedDict()
        )

    def render(
        self, timeline_frame_idx: int, segment: RenderSegment | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(raw_rgb, processed_rgb)`` reusing cached results for static frames."""
        if segment is not None and segment.kind == "gap":
            return self._black_frame, self._black_frame

        clip = segment.clip if segment is not None else None
        asset = segment.asset if segment is not None else None
        cache_key: tuple[str, int] | None = None

        if (
            segment is not None
            and segment.kind == "clip"
            and clip is not None
            and asset is not None
            and not self._has_keyframes
            and not has_transition_at_frame(timeline_frame_idx, clip, self._transitions)
        ):
            if asset.kind == "image":
                cache_key = (clip.id, 0)
            else:
                local_off = max(0, timeline_frame_idx - clip.timeline_start_frame)
                cache_key = (clip.id, clip.source_in_frame + local_off)

        if cache_key is not None and cache_key in self._cache:
            self._cache.move_to_end(cache_key)
            return self._cache[cache_key]

        composed = self._compositor.render_frame(
            frame_index=timeline_frame_idx,
            clips=self._clips,
            transitions=self._transitions,
            assets_by_id=self._assets_by_id,
            canvas_width=self._width,
            canvas_height=self._height,
        )
        if composed is None:
            return self._black_frame, self._black_frame

        result_ctx = self._executor.execute_frame(
            frame_rgb=composed,
            frame_index=timeline_frame_idx,
            stages=self._stages,
            persons=self._persons,
            keyframes=self._keyframes,
            detected_faces=self._detected_faces,
        )
        pair = (composed, result_ctx.frame_rgb)
        if cache_key is not None:
            self._cache[cache_key] = pair
            self._cache.move_to_end(cache_key)
            while len(self._cache) > 2:
                self._cache.popitem(last=False)
        return pair


class VideoExporter:
    """Renders mixed-FPS CFR or VFR timelines + sample-accurate audio through FFmpeg."""

    def export_project(
        self,
        project_repo: ProjectRepository,
        executor: PipelineExecutor,
        export_profile: ExportProfile,
        on_progress: ProgressCallback | None = None,
        cancel_event: threading.Event | None = None,
        on_frame_rendered: FramePreviewCallback | None = None,
    ) -> Path:
        """Render the Editor timeline to ``export_profile.output_path``."""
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
        detected_faces = project_repo.list_detected_faces()

        if not clips:
            raise ValueError("Cannot export an empty timeline with no clips.")

        output_path = Path(export_profile.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        width, height = settings.canvas_width, settings.canvas_height
        assets_by_id = {asset.id: asset for asset in assets}
        plan = build_render_plan(
            clips=clips,
            transitions=transitions,
            assets_by_id=assets_by_id,
            sequence_fps=settings.frames_per_second,
            fps_mode=export_profile.fps_mode,
            requested_output_fps=export_profile.output_fps,
        )

        encoders = probe_available_ffmpeg_encoders()
        codec_args = resolve_ffmpeg_codec_args(export_profile, encoders)
        source_pool = MediaSourcePool()
        compositor = TimelineCompositor(source_pool)
        renderer = _ExportFrameRenderer(
            compositor=compositor,
            executor=executor,
            clips=clips,
            transitions=transitions,
            assets_by_id=assets_by_id,
            stages=stages,
            persons=persons,
            keyframes=keyframes,
            width=width,
            height=height,
            detected_faces=detected_faces,
        )

        start_time = time.perf_counter()
        last_preview_time = 0.0

        def _report_frame(
            raw_rgb: np.ndarray,
            processed_rgb: np.ndarray,
            out_idx: int,
            timeline_frame_idx: int,
        ) -> None:
            nonlocal last_preview_time
            now = time.perf_counter()
            if on_progress is not None:
                elapsed = max(1e-3, now - start_time)
                on_progress(
                    out_idx + 1, plan.total_output_frames, (out_idx + 1) / elapsed
                )
            if on_frame_rendered is not None:
                is_final = (out_idx + 1) >= plan.total_output_frames
                if is_final or (now - last_preview_time) >= _PREVIEW_MIN_INTERVAL_SEC:
                    last_preview_time = now
                    on_frame_rendered(
                        raw_rgb.copy(),
                        processed_rgb.copy(),
                        out_idx,
                        plan.total_output_frames,
                        timeline_frame_idx,
                    )

        try:
            with tempfile.TemporaryDirectory(
                prefix="viso_export_", dir=str(get_temp_files_dir())
            ) as temp_root:
                temp_dir = Path(temp_root)
                audio_wav: Path | None = None
                if export_profile.include_audio:
                    audio_wav = assemble_timeline_audio_wav(
                        plan=plan,
                        output_wav_path=temp_dir / "assembled_audio.wav",
                        cancel_event=cancel_event,
                    )

                if plan.fps_mode == "vfr":
                    self._export_vfr(
                        ffmpeg_bin=ffmpeg_bin,
                        plan=plan,
                        renderer=renderer,
                        width=width,
                        height=height,
                        codec_args=codec_args,
                        audio_wav=audio_wav,
                        output_path=output_path,
                        temp_dir=temp_dir,
                        cancel_event=cancel_event,
                        report_frame=_report_frame,
                    )
                else:
                    self._export_cfr(
                        ffmpeg_bin=ffmpeg_bin,
                        plan=plan,
                        export_profile=export_profile,
                        renderer=renderer,
                        width=width,
                        height=height,
                        codec_args=codec_args,
                        audio_wav=audio_wav,
                        output_path=output_path,
                        cancel_event=cancel_event,
                        report_frame=_report_frame,
                    )
        finally:
            source_pool.close_all()

        return output_path

    def _export_cfr(
        self,
        *,
        ffmpeg_bin: str,
        plan: RenderPlan,
        export_profile: ExportProfile,
        renderer: _ExportFrameRenderer,
        width: int,
        height: int,
        codec_args: list[str],
        audio_wav: Path | None,
        output_path: Path,
        cancel_event: threading.Event | None,
        report_frame: Callable[[np.ndarray, np.ndarray, int, int], None],
    ) -> None:
        """Stream resampled constant-FPS frames and assembled WAV into FFmpeg."""
        command = self._build_ffmpeg_command(
            ffmpeg_bin=ffmpeg_bin,
            width=width,
            height=height,
            fps=plan.output_fps,
            codec_args=codec_args,
            audio_source=audio_wav,
            output_path=output_path,
            faststart=output_path.suffix.lower() == ".mp4",
        )
        process = self._spawn_ffmpeg(command)
        try:
            assert process.stdin is not None
            for out_idx in range(plan.total_output_frames):
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    raise RuntimeError("Export canceled by user.")

                sample = sample_cfr_frame(
                    plan, out_idx, conversion_mode=export_profile.fps_conversion_mode
                )
                raw0, proc0 = renderer.render(
                    sample.primary_timeline_frame, sample.segment
                )
                if sample.secondary_timeline_frame is not None:
                    raw1, proc1 = renderer.render(
                        sample.secondary_timeline_frame, sample.segment
                    )
                    raw_out = blend_rgb_frames(raw0, raw1, sample.blend_alpha)
                    proc_out = blend_rgb_frames(proc0, proc1, sample.blend_alpha)
                else:
                    raw_out, proc_out = raw0, proc0

                process.stdin.write(np.ascontiguousarray(proc_out).tobytes())
                report_frame(raw_out, proc_out, out_idx, sample.primary_timeline_frame)

            self._finalize_ffmpeg(process)
        finally:
            self._cleanup_process(process)

    def _export_vfr(
        self,
        *,
        ffmpeg_bin: str,
        plan: RenderPlan,
        renderer: _ExportFrameRenderer,
        width: int,
        height: int,
        codec_args: list[str],
        audio_wav: Path | None,
        output_path: Path,
        temp_dir: Path,
        cancel_event: threading.Event | None,
        report_frame: Callable[[np.ndarray, np.ndarray, int, int], None],
    ) -> None:
        """Encode native-FPS VFR runs and stream-copy concat with exact audio."""
        if not plan.vfr_runs:
            raise ValueError("VFR render plan contains no runs.")

        ext = output_path.suffix.lower() or ".mp4"
        use_timescale = ext in (".mp4", ".mov")

        # Fast-path: single native-FPS run needs zero temp video or concat step.
        if len(plan.vfr_runs) == 1:
            run = plan.vfr_runs[0]
            command = self._build_ffmpeg_command(
                ffmpeg_bin=ffmpeg_bin,
                width=width,
                height=height,
                fps=run.fps,
                codec_args=codec_args,
                audio_source=audio_wav,
                output_path=output_path,
                timescale_90k=use_timescale,
                faststart=ext == ".mp4",
            )
            self._encode_run_frames(
                command=command,
                run_frames=run.timeline_frames,
                run_segments=run.segments,
                renderer=renderer,
                global_offset=0,
                cancel_event=cancel_event,
                report_frame=report_frame,
            )
            return

        seg_paths: list[Path] = []
        global_offset = 0
        for run_idx, run in enumerate(plan.vfr_runs):
            seg_path = temp_dir / f"vfr_seg_{run_idx:03d}{ext}"
            command = self._build_ffmpeg_command(
                ffmpeg_bin=ffmpeg_bin,
                width=width,
                height=height,
                fps=run.fps,
                codec_args=codec_args,
                audio_source=None,
                output_path=seg_path,
                timescale_90k=use_timescale,
                faststart=False,
            )
            self._encode_run_frames(
                command=command,
                run_frames=run.timeline_frames,
                run_segments=run.segments,
                renderer=renderer,
                global_offset=global_offset,
                cancel_event=cancel_event,
                report_frame=report_frame,
            )
            seg_paths.append(seg_path)
            global_offset += len(run.timeline_frames)

        concat_list = temp_dir / "concat_list.txt"
        lines = []
        for path in seg_paths:
            escaped = path.as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        mux_cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
        ]
        if audio_wav is not None:
            mux_cmd.extend(["-i", str(audio_wav), "-map", "0:v:0", "-map", "1:a:0"])
        else:
            mux_cmd.extend(["-map", "0:v:0"])
        mux_cmd.extend(["-c:v", "copy"])
        if use_timescale:
            mux_cmd.extend(["-video_track_timescale", "90000"])
        if audio_wav is not None:
            mux_cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        if ext == ".mp4":
            mux_cmd.extend(["-movflags", "+faststart"])
        mux_cmd.append(str(output_path))

        completed = subprocess.run(
            mux_cmd,
            capture_output=True,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if completed.returncode != 0:
            err = completed.stderr.decode("utf-8", errors="replace")[-400:]
            raise RuntimeError(
                f"FFmpeg VFR concat failed (code {completed.returncode}): {err}"
            )

    def _encode_run_frames(
        self,
        *,
        command: list[str],
        run_frames: Sequence[int],
        run_segments: Sequence[RenderSegment],
        renderer: _ExportFrameRenderer,
        global_offset: int,
        cancel_event: threading.Event | None,
        report_frame: Callable[[np.ndarray, np.ndarray, int, int], None],
    ) -> None:
        """Encode one constant-rate VFR run of timeline frames."""
        seg_lookup = list(run_segments)
        seg_cursor = 0
        process = self._spawn_ffmpeg(command)
        try:
            assert process.stdin is not None
            for local_idx, tl_frame in enumerate(run_frames):
                if cancel_event is not None and cancel_event.is_set():
                    process.terminate()
                    raise RuntimeError("Export canceled by user.")

                while (
                    seg_cursor + 1 < len(seg_lookup)
                    and tl_frame
                    >= seg_lookup[seg_cursor].timeline_start_frame
                    + seg_lookup[seg_cursor].timeline_duration_frames
                ):
                    seg_cursor += 1
                active_seg = seg_lookup[seg_cursor] if seg_lookup else None
                raw_rgb, proc_rgb = renderer.render(tl_frame, active_seg)
                process.stdin.write(np.ascontiguousarray(proc_rgb).tobytes())
                report_frame(raw_rgb, proc_rgb, global_offset + local_idx, tl_frame)

            self._finalize_ffmpeg(process)
        finally:
            self._cleanup_process(process)

    @staticmethod
    def _spawn_ffmpeg(command: list[str]) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    @staticmethod
    def _finalize_ffmpeg(process: subprocess.Popen[bytes]) -> None:
        if process.stdin is not None:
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

    @staticmethod
    def _cleanup_process(process: subprocess.Popen[bytes]) -> None:
        if process.poll() is None:
            process.kill()
            process.wait()

    @staticmethod
    def _build_ffmpeg_command(
        ffmpeg_bin: str,
        width: int,
        height: int,
        fps: float,
        codec_args: list[str],
        audio_source: Path | None,
        output_path: Path,
        *,
        timescale_90k: bool = False,
        faststart: bool = False,
    ) -> list[str]:
        """Assemble FFmpeg rawvideo stdin command with optional assembled WAV muxing."""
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
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if audio_source is not None:
            command.extend(["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a:0"])
        else:
            command.extend(["-map", "0:v:0"])
        command.extend(codec_args)
        if timescale_90k:
            command.extend(["-video_track_timescale", "90000"])
        if audio_source is not None:
            command.extend(["-c:a", "aac", "-b:a", "192k"])
        if faststart:
            command.extend(["-movflags", "+faststart"])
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
        executor: PipelineExecutor | None = None,
    ) -> None:
        self._app_repo = app_repo
        self._registry = registry
        self._runtime = runtime
        self._shared_executor = executor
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
        snapshot_dir = get_job_snapshots_dir()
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
        from app.engine.backends import grouped_launch

        grouped_launch.ignore_recordings()
        exporter = VideoExporter()
        owns_executor = self._shared_executor is None
        executor = (
            self._shared_executor
            if self._shared_executor is not None
            else PipelineExecutor(self._registry, self._runtime)
        )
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
                        current_frame: int,
                        total_frames: int,
                        _fps: float,
                        *,
                        job_id: str = active_job_id,
                    ) -> None:
                        self._app_repo.update_job_status(
                            job_id,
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
            if owns_executor:
                executor.unload_all()

    def _notify(self) -> None:
        if self._on_job_updated is not None:
            self._on_job_updated()
