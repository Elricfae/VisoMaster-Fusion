"""Sample-accurate multi-clip PCM/WAV audio assembler for timeline export."""

from __future__ import annotations

import logging
import math
import shutil
import subprocess
import threading
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from app.core.models import MediaAsset, TimelineClip, TimelineTransition
from app.media.media_probe import probe_video_info
from app.media.render_plan import RenderPlan, RenderSegment

logger = logging.getLogger(__name__)

EXPORT_AUDIO_RATE = 48000
EXPORT_AUDIO_CHANNELS = 2
_DECLICK_MS = 5.0


def _clip_asset_has_playable_audio(
    clip: TimelineClip | None, asset: MediaAsset | None
) -> bool:
    """Verify that ``(clip, asset)`` is an unmuted video clip whose file actually has audio."""
    if clip is None or asset is None or clip.muted or asset.kind != "video":
        return False
    file_path = Path(asset.file_path)
    if not file_path.is_file():
        return False
    probe = probe_video_info(file_path)
    if probe.probed:
        return probe.has_audio
    return bool(asset.has_audio)


def _segment_has_playable_audio(segment: RenderSegment) -> bool:
    """Return ``True`` if any clip inside ``segment`` carries unmuted playable audio."""
    if segment.kind == "gap":
        return False
    if _clip_asset_has_playable_audio(segment.clip, segment.asset):
        return True
    if segment.kind == "crossfade" and _clip_asset_has_playable_audio(
        segment.secondary_clip, segment.secondary_asset
    ):
        return True
    return False


def _resample_pcm_linear(samples: np.ndarray, target_samples: int) -> np.ndarray:
    """Linearly stretch/compress a short stereo PCM slice to ``target_samples``."""
    src_len = samples.shape[0]
    if src_len == target_samples:
        return samples
    if src_len == 0 or target_samples <= 0:
        return np.zeros((max(0, target_samples), samples.shape[1]), dtype=np.float32)
    src_x: np.ndarray = np.linspace(
        0.0, float(src_len - 1), num=src_len, dtype=np.float64
    )
    dst_x: np.ndarray = np.linspace(
        0.0, float(src_len - 1), num=target_samples, dtype=np.float64
    )
    out = np.empty((target_samples, samples.shape[1]), dtype=np.float32)
    for ch in range(samples.shape[1]):
        out[:, ch] = np.interp(dst_x, src_x, samples[:, ch]).astype(np.float32)
    return out


def _extract_clip_pcm_float32(
    ffmpeg_bin: str,
    file_path: Path,
    start_sec: float,
    duration_sec: float,
    target_samples: int,
    *,
    sample_rate: int = EXPORT_AUDIO_RATE,
    channels: int = EXPORT_AUDIO_CHANNELS,
    cancel_event: threading.Event | None = None,
) -> np.ndarray:
    """Decode ``[start_sec, start_sec + duration_sec]`` into exact ``(target_samples, 2)`` float32."""
    if target_samples <= 0 or duration_sec <= 0.0:
        return np.zeros((max(0, target_samples), channels), dtype=np.float32)

    command = [
        ffmpeg_bin,
        "-v",
        "error",
        "-ss",
        f"{max(0.0, float(start_sec)):.6f}",
        "-t",
        f"{max(0.001, float(duration_sec)):.6f}",
        "-i",
        str(file_path),
        "-vn",
        "-f",
        "s16le",
        "-ac",
        str(int(channels)),
        "-ar",
        str(int(sample_rate)),
        "pipe:1",
    ]
    bytes_per_sample_frame = channels * 2
    target_bytes = target_samples * bytes_per_sample_frame
    chunks: list[bytes] = []
    collected = 0

    proc = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    try:
        assert proc.stdout is not None
        while collected < target_bytes:
            if cancel_event is not None and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("Export canceled by user.")
            want = min(65536, target_bytes - collected)
            data = proc.stdout.read(want)
            if not data:
                break
            chunks.append(data)
            collected += len(data)
    finally:
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=1.0)
            except Exception:
                proc.kill()
                proc.wait()

    raw_bytes = b"".join(chunks)
    usable_bytes = (len(raw_bytes) // bytes_per_sample_frame) * bytes_per_sample_frame
    out: np.ndarray = np.zeros((target_samples, channels), dtype=np.float32)
    if usable_bytes > 0:
        decoded = (
            np.frombuffer(raw_bytes[:usable_bytes], dtype="<i2")
            .reshape(-1, channels)
            .astype(np.float32)
            / 32768.0
        )
        copy_len = min(target_samples, decoded.shape[0])
        out[:copy_len] = decoded[:copy_len]
    return out


def _apply_audio_envelopes(
    samples: np.ndarray,
    segment: RenderSegment,
    transitions: Sequence[TimelineTransition],
    sample_rate: int,
    *,
    continues_from_crossfade: bool = False,
    continues_into_crossfade: bool = False,
) -> np.ndarray:
    """Apply clip gain, transition fade ramps, and 5 ms anti-click edges."""
    num_samples = samples.shape[0]
    if num_samples == 0 or segment.clip is None:
        return samples

    volume = max(0.0, min(2.0, float(segment.clip.volume)))
    if abs(volume - 1.0) > 1e-4:
        samples = samples * volume

    fade_in_samples = 0
    fade_out_samples = 0
    clip_id = segment.clip.id
    src_fps = max(1.0, segment.source_fps)

    for trans in transitions:
        dur_sec = max(2, int(trans.duration_frames)) / src_fps
        if (
            trans.kind == "fade_in"
            and trans.incoming_clip_id == clip_id
            and not continues_from_crossfade
        ):
            fade_in_samples = max(fade_in_samples, int(round(dur_sec * sample_rate)))
        elif (
            trans.kind == "fade_out"
            and trans.outgoing_clip_id == clip_id
            and not continues_into_crossfade
        ):
            fade_out_samples = max(fade_out_samples, int(round(dur_sec * sample_rate)))
        elif trans.kind == "fade_to_black":
            half_samples = int(round((dur_sec * 0.5) * sample_rate))
            if trans.incoming_clip_id == clip_id and not continues_from_crossfade:
                fade_in_samples = max(fade_in_samples, half_samples)
            if trans.outgoing_clip_id == clip_id and not continues_into_crossfade:
                fade_out_samples = max(fade_out_samples, half_samples)

    declick = max(1, int(round((_DECLICK_MS / 1000.0) * sample_rate)))
    eff_in = (
        0
        if continues_from_crossfade
        else min(num_samples // 2, max(fade_in_samples, declick))
    )
    eff_out = (
        0
        if continues_into_crossfade
        else min(num_samples // 2, max(fade_out_samples, declick))
    )

    if eff_in > 1:
        ramp_in: np.ndarray = np.linspace(0.0, 1.0, eff_in, dtype=np.float32)[:, None]
        samples[:eff_in] *= ramp_in
    if eff_out > 1:
        ramp_out: np.ndarray = np.linspace(1.0, 0.0, eff_out, dtype=np.float32)[:, None]
        samples[-eff_out:] *= ramp_out
    return samples


def assemble_timeline_audio_wav(
    plan: RenderPlan,
    output_wav_path: Path,
    *,
    sample_rate: int = EXPORT_AUDIO_RATE,
    channels: int = EXPORT_AUDIO_CHANNELS,
    cancel_event: threading.Event | None = None,
) -> Path | None:
    """Assemble per-clip trimmed audio, overlapping crossfade mixes & silence into one WAV.

    Returns ``None`` when no timeline segment contains unmuted playable audio.
    """
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None or not plan.segments:
        return None

    playable_flags = [_segment_has_playable_audio(seg) for seg in plan.segments]
    if not any(playable_flags):
        return None

    output_wav_path.parent.mkdir(parents=True, exist_ok=True)
    bytes_per_sample_frame = channels * 2
    segments = plan.segments

    with wave.open(str(output_wav_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)

        for idx, (seg, has_audio) in enumerate(
            zip(segments, playable_flags, strict=True)
        ):
            if cancel_event is not None and cancel_event.is_set():
                raise RuntimeError("Export canceled by user.")

            # Cumulative sample boundaries guarantee zero drift across arbitrary clip counts.
            start_sample = int(round(seg.out_start_sec * sample_rate))
            end_sample = int(round(seg.out_end_sec * sample_rate))
            num_samples = max(0, end_sample - start_sample)
            if num_samples == 0:
                continue

            if not has_audio or seg.kind == "gap":
                wav_file.writeframes(bytes(num_samples * bytes_per_sample_frame))
                continue

            if seg.kind == "crossfade":
                theta: np.ndarray = np.linspace(
                    0.0, math.pi * 0.5, num_samples, dtype=np.float32
                )[:, None]
                fade_out_curve = np.cos(theta)
                fade_in_curve = np.sin(theta)
                mixed: np.ndarray = np.zeros((num_samples, channels), dtype=np.float32)

                if (
                    seg.clip is not None
                    and seg.asset is not None
                    and _clip_asset_has_playable_audio(seg.clip, seg.asset)
                ):
                    out_local = max(
                        0, seg.timeline_start_frame - seg.clip.timeline_start_frame
                    )
                    out_start_sec = (seg.clip.source_in_frame + out_local) / max(
                        1.0, seg.source_fps
                    )
                    out_pcm = _extract_clip_pcm_float32(
                        ffmpeg_bin=ffmpeg_bin,
                        file_path=Path(seg.asset.file_path),
                        start_sec=out_start_sec,
                        duration_sec=seg.duration_sec,
                        target_samples=num_samples,
                        sample_rate=sample_rate,
                        channels=channels,
                        cancel_event=cancel_event,
                    )
                    out_vol = max(0.0, min(2.0, float(seg.clip.volume)))
                    mixed += out_pcm * out_vol * fade_out_curve

                if (
                    seg.secondary_clip is not None
                    and seg.secondary_asset is not None
                    and _clip_asset_has_playable_audio(
                        seg.secondary_clip, seg.secondary_asset
                    )
                ):
                    in_fps = max(1.0, float(seg.secondary_fps or seg.source_fps))
                    in_local = max(
                        0,
                        seg.timeline_start_frame
                        - seg.secondary_clip.timeline_start_frame,
                    )
                    in_start_sec = (
                        seg.secondary_clip.source_in_frame + in_local
                    ) / in_fps
                    in_native_dur = seg.timeline_duration_frames / in_fps
                    in_native_samples = max(1, int(round(in_native_dur * sample_rate)))
                    in_pcm = _extract_clip_pcm_float32(
                        ffmpeg_bin=ffmpeg_bin,
                        file_path=Path(seg.secondary_asset.file_path),
                        start_sec=in_start_sec,
                        duration_sec=in_native_dur,
                        target_samples=in_native_samples,
                        sample_rate=sample_rate,
                        channels=channels,
                        cancel_event=cancel_event,
                    )
                    if in_pcm.shape[0] != num_samples:
                        in_pcm = _resample_pcm_linear(in_pcm, num_samples)
                    in_vol = max(0.0, min(2.0, float(seg.secondary_clip.volume)))
                    mixed += in_pcm * in_vol * fade_in_curve

                pcm_i16 = np.clip(mixed * 32767.0, -32768.0, 32767.0).astype("<i2")
                wav_file.writeframes(pcm_i16.tobytes())
                continue

            if seg.clip is None or seg.asset is None:
                wav_file.writeframes(bytes(num_samples * bytes_per_sample_frame))
                continue

            prev_seg = segments[idx - 1] if idx > 0 else None
            next_seg = segments[idx + 1] if (idx + 1) < len(segments) else None
            continues_from_cf = (
                prev_seg is not None
                and prev_seg.kind == "crossfade"
                and prev_seg.secondary_clip is not None
                and prev_seg.secondary_clip.id == seg.clip.id
            )
            continues_into_cf = (
                next_seg is not None
                and next_seg.kind == "crossfade"
                and next_seg.clip is not None
                and next_seg.clip.id == seg.clip.id
            )

            clip_local_start = max(
                0, seg.timeline_start_frame - seg.clip.timeline_start_frame
            )
            source_start_sec = (seg.clip.source_in_frame + clip_local_start) / max(
                1.0, seg.source_fps
            )
            pcm_f32 = _extract_clip_pcm_float32(
                ffmpeg_bin=ffmpeg_bin,
                file_path=Path(seg.asset.file_path),
                start_sec=source_start_sec,
                duration_sec=seg.duration_sec,
                target_samples=num_samples,
                sample_rate=sample_rate,
                channels=channels,
                cancel_event=cancel_event,
            )
            enveloped = _apply_audio_envelopes(
                pcm_f32,
                seg,
                plan.transitions,
                sample_rate,
                continues_from_crossfade=continues_from_cf,
                continues_into_crossfade=continues_into_cf,
            )
            pcm_i16 = np.clip(enveloped * 32767.0, -32768.0, 32767.0).astype("<i2")
            wav_file.writeframes(pcm_i16.tobytes())

    return output_wav_path
