# VisoMaster Overhaul — Architecture Overview

This document describes the modular architecture of the `overhaul` branch.

## Layer Map

```text
app/
├── core/        # Pure Python + Pydantic v2 models, paths, timecode, event bus (zero Qt)
├── storage/     # Two-tier SQLite repositories (.viso projects + global app_data.db)
├── media/       # Non-destructive timeline, cached probing, NVDEC/OpenCV decoding, thumbnails, streaming audio, export
├── engine/      # Module auto-discovery, execution backends, dynamic hybrid pipeline, workers
└── ui/          # PySide6 viewport, detachable docks, fullscreen overlay, viewport-fit timeline, Pipeline tab, Theme Manager
modules/         # Self-contained drop-in pipeline modules (<category>/<module_id>/)
```

### Dependency Rules
- `app/core/` has **no** dependency on `PySide6`, `app/storage/`, `app/engine/`, `app/media/`, or `app/ui/`.
- `app/media/`, `app/storage/`, and `app/engine/` depend only on `app/core/` (and guarded ML/media runtimes), never on `PySide6` or `app/ui/`.
- `modules/*` implement `BaseModule` from `app/engine/contracts.py` and are auto-discovered at startup. Adding or removing any folder inside `modules/` never requires editing core code.
- `app/ui/` binds user interactions to `app/storage/`, `app/media/`, and `app/engine/`, keeping all heavy execution off the Qt main thread.

## Media Capture, Probing & Audio Playback
- **Cached Probing & NVDEC Guards (`app/media/media_probe.py`)**: A bounded LRU cache keyed by `(abspath, mtime_ns, size)` queries container format, codec, rotation, color space, and audio stream presence in a single `ffprobe` call only when needed (never during bulk folder scans or thumbnail extraction). Containers lacking reliable random-access seeking in `PyNvVideoCodec` (`.mkv`, `.webm`, `.flv`, `.gif`) and unsupported codecs route directly to OpenCV.
- **Hardened Decoding Pool (`app/media/nv_decoder.py`, `app/media/frame_source.py`)**:
  - `NvVideoHandle` sanity-verifies and caches frame 0 on open, tracks container timebase PTS, applies GPU display rotation, uses blocking CUDA event sync, and falls back cleanly to OpenCV on seek or premature-EOF errors.
  - `_OpenCvVideoHandle` enables `CAP_PROP_ORIENTATION_AUTO`, FFmpeg open/read timeouts, BT.709 color correction for HD SDR videos, `CAP_PROP_POS_MSEC` PTS extraction, and short forward-step `grab()` seeking.
  - `MediaSourcePool` uses per-handle locking so decoding one clip never blocks another.
- **High-FPS / VFR Preroll Playback & Picture-Led WSOLA Audio (`app/media/playback_buffer.py`, `app/media/audio_sync.py`, `app/ui/widgets/audio_output.py`)**:
  - Adding the first video clip onto an empty timeline adopts its native FPS and canvas resolution automatically so 60 fps / 4K footage plays at 1.0x with zero resize overhead.
  - `PlaybackBufferWorker` decodes and runs enabled pipeline stages sequentially ahead of display, pacing each frame via a single-shot `Qt.TimerType.PreciseTimer` metronome using container VFR PTS deltas (`pts(n+1) - pts(n)`), per-clip native FPS, and adaptive steady worker-pace smoothing when AI stages run slower than real time.
  - `PictureClock`, WSOLA `SoundStretcher`, and lookahead `SoundReader` keep audio locked to each displayed video frame with sink + OS output latency compensation, bit-exact 1.0x pass-through within an 8 ms deadband, pitch-preserving time-stretching under slow AI inference, and seamless loop/seek/clip-cut resync.

## Timeline Zoom & Interval Thumbnails
- **Viewport-Fit Exponential Zoom (`app/ui/widgets/timeline_panel.py`, `timeline_canvas.py`)**: Minimum zoom (`1.0x`) always fits the full timeline to the scroll viewport width with zero horizontal scrollbars regardless of video duration. Zooming in scales exponentially up to the configured `timeline_max_zoom_visible_frames` target with playhead-centered slider zoom, cursor-anchored `Ctrl+Wheel` zoom, and playback auto-scroll.
- **Frame-Accurate Interval Thumbnails (`app/media/thumbnails.py`, `app/storage/project_timeline_repo.py`)**: Dual-thread persistent single-threaded CPU OpenCV workers decode exact video frames (never spawning FFmpeg subprocesses or snapping to keyframes) in ascending frame order per asset, pausing automatically during playback. `TimelineCanvas` places tiles at exact clip-relative intervals with `bisect` reuse tolerance, instant nearest-cached placeholders during zoom/pan, and batched nearest-frame SQLite cache queries.

## Dynamic Hybrid Pipeline
Every frame flows through three sequential phases:
1. **`global_pre`**: Frame-level preparation (e.g., face detection, landmarks, embeddings).
2. **`person`**: Per-Person face sub-pipelines applied to detected faces matched to each grouped `PersonRecord`.
3. **`global_post`**: Optional full-frame post-processing (e.g., color adjustment, frame enhancement).

Each module declares `requires` and `provides` capability tokens (such as `"frame"`, `"faces"`, `"landmarks_5"`). The pipeline validator enforces ordering constraints both in the UI dropdown and during execution.
