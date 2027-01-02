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

## UI Shell, Dock Reduction & Fullscreen Overlays
- **Themed Dock Chrome & Quick-Reopen Edge Rails (`app/ui/shell/dock_chrome.py`, `app/ui/theme/icons.py`)**: Every `QDockWidget` uses a themed `DockTitleBar` (`bg_header`) with **Reduce**, **Float/Dock**, and **Close** HiDPI vector controls and crisp border separation beneath the top viewport toolbar (`QToolBar#toolbar_main`). Reducing a dock (or a tabified dock group such as `Pipeline` / `Export & Jobs` / `Settings`) collapses it into an auto-showing Left, Right, or Bottom edge rail (`0 px` when empty) for one-click reopening without using the View menu.
- **Fullscreen Overlay Mode (`app/ui/shell/fullscreen_overlay.py`, `app/ui/shell/overlay_drawer.py`)**: Entering fullscreen (`F11`) hides the menu bar, status bar, collapsed rails, and top toolbar (mirroring its `QAction`s and moving the live `VramMonitorWidget` into a hover-revealed `"top"` overlay bar). Generous, viewport-transparent hover bands reveal `left`, `right`, `bottom`, and `top` `OverlayDrawer`s without blocking viewport clicks/zoom/pan. Each drawer provides a border **Pin** toggle (with non-overlapping multi-pin geometry) and draggable inner-border resize grips (persisted to `app_prefs`), while preserving tabified right-side panels (`QTabWidget`) and stacked left-side splits (`QSplitter`).
- **Clickable VRAM Monitor, Breakdown Popup & Cleaner (`app/ui/widgets/vram_widget.py`, `app/engine/backends/gpu_memory.py`)**: Mounted on the right side of `QToolBar#toolbar_main` (and moved seamlessly into the top overlay bar in fullscreen), the VRAM monitor polls physical GPU memory via in-process `ctypes` NVML without lazily initializing CUDA. Clicking the VRAM progress bar opens a themed breakdown popup listing every loaded AI model (provider, precision, CUDA Graph status, estimated MiB, individual **Unload**), active NVDEC GPU decoders (**Close Decoders**), and PyTorch active/cache/system totals, alongside a one-click **Clear** button that stops playback and releases all models, NVDEC handles, and GPU caches cleanly.
- **Structured Terminal Logging (`app/core/console.py`)**: Flushed `[INFO]`/`[WARN]`/`[ERROR]` terminal `print()` diagnostics trace startup, detected backends, TRT/TRT-RTX builds, model load latencies and VRAM deltas, unloads, and VRAM clears without per-frame hot-loop spam.
- **Shareable File-Based Themes (`app/storage/theme_store.py`, `app/ui/theme/`)**: The 13-token palette (including `bg_header`) and curated font dropdowns save and discover human-readable `.json` themes directly in `<app_root>/themes/` for easy backup and user exchange.
- **Portable Storage & Database Inspector (`app/core/paths.py`, `app/storage/inspector.py`, `app/ui/widgets/database_inspector_dialog.py`)**: Global settings (`settings/app_data.db`, `settings/job_snapshots/`), workspace databases (`workspaces/default_workspace.viso` and user `*.viso` files), default recording/screenshot outputs (`recordings/`), and export/recovery scratch files (`temp_files/`) all live locally at the project root. The top-level **Database** menu opens a non-modal `DatabaseInspectorDialog` (Read-Only by default with an **Edit Mode** unlock toggle, live UI sync, BLOB thumbnail/embedding summaries, maintenance tools, and readable JSON export).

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
- **Viewport-Fit Exponential Zoom (`app/ui/widgets/timeline_lane.py`, `timeline_panel.py`, `timeline_canvas.py`)**: Minimum zoom (`1.0x`) always fits the full timeline to the scroll viewport width with zero horizontal scrollbars regardless of video duration. Zooming in scales exponentially up to the configured `timeline_max_zoom_visible_frames` target with playhead-centered slider zoom, cursor-anchored `Ctrl+Wheel` zoom, and playback auto-scroll.
- **Dual-Timeline Preview & Editing (`app/ui/shell/preview_session.py`, `playback_controller.py`, `timeline_panel.py`)**:
  - Clicking an asset in the Media Bin loads an ephemeral in-memory `PreviewTimelineSession` (synthetic `PREVIEW_TRACK_ID = "__preview__"`, never persisted to `.viso` SQLite or exported by Jobs) rendered at the asset's native resolution and FPS.
  - `TimelinePanel` hosts stacked collapsible **Preview** and **Editor** `TimelineLaneWidget`s inside a vertical splitter with a shared transport bar (including editable frame-number and `HH:MM:SS:FF` timecode seek boxes synced to whichever lane is active), active-target switcher (`Alt+1` / `Alt+2` or click-to-activate), and a corner badge on `PreviewViewport`.
  - `PlaybackController` maintains independent per-lane playheads, stops playback/audio cleanly on switch, guards single-frame and prerolled playback renders with a monotonic generation token, and passes `keyframes=()` on Preview so live `PipelinePanel` stages and `Persons` can be tested without Editor keyframe jumps.
  - Users can split (`S` / button) or edge-trim Preview clips and drag segments (`application/x-visomaster-preview-clip`) directly down onto the Editor lane (or click **Send to Editor**), inserting exact `[source_in_frame, source_out_frame]` ranges while keeping Preview active for rapid multi-segment extraction.
- **Frame-Accurate Interval Thumbnails (`app/media/thumbnails.py`, `app/media/thumbnail_extractors.py`, `app/storage/project_timeline_repo.py`)**: Parallel contiguous-chunk CPU OpenCV workers (per-thread capture pools, extended `<= 64`-frame forward-grab, direct BGR resizing) and a hybrid batched keyframe-only FFmpeg fast path (`-noaccurate_seek -skip_frame nokey` with progressive MJPEG stdout streaming and automatic OpenCV fallback) accelerate both vertical (`9:16`) and high-resolution (4K–8K VR) strips while continuing uninterrupted during playback. Per-lane generation-stamped batches with in-flight deduplication and single-query SQLite range prefetch keep Preview and Editor strips isolated without redundant restarts, while parallel LIFO cover card workers use libjpeg `Image.draft()` downscaling. `TimelineCanvas` sizes tiles to each asset's native aspect ratio (portrait `9:16`, square `1:1`, `4:3`, `16:9`, and ultrawide `21:9`) at 2x HiDPI decode resolution, placing them at exact clip-relative intervals with `bisect` reuse tolerance, aspect-preserving painting without aggressive cropping, and instant nearest-cached placeholders during zoom/pan.
- **True Overlapping Crossfades (`app/media/timeline_ops.py`, `compositor.py`, `render_plan.py`, `audio_assembler.py`)**: Adding or resizing a `crossfade` non-destructively slides the incoming clip (and downstream clips) left so outgoing and incoming clips genuinely overlap by `duration_frames` without trimming either clip's `[source_in_frame, source_out_frame]`. Both preview/playback and export decode live advancing frames from both clips simultaneously across the entire overlap, mix equal-power (`cos`/`sin`) stereo audio across the overlap with zero dip or click, and restore clips cleanly flush when the crossfade is removed or changed to another transition type.
- **Mixed-FPS Editor Summary & Dynamic `Fit View` (`app/media/timeline_ops.py`, `app/ui/viewport/viewport.py`, `app/ui/shell/project_controller.py`)**:
  - Editor lane headers display true wall-clock duration (`HH:MM:SS`, summing each video clip at its native FPS and still images/gaps at sequence FPS) and surface an inline `⚠ Mixed FPS` warning badge whenever clips have differing frame rates. Legacy default `30 fps` projects containing higher-FPS video clips automatically reconcile to the highest clip FPS.
  - `PreviewViewport` provides a checkable **Fit View** toggle (default ON) that dynamically re-fits frames on viewport resize and frame-dimension changes, automatically deactivates on manual wheel zoom or 100% reset, and re-activates on toggle or viewport double-click.

## Mixed-FPS Multi-Clip Export & Live Render Preview
- **Render Plan & Resampling (`app/media/render_plan.py`, `app/media/exporter.py`)**:
  - Every clip and gap is compiled into an exact wall-clock `RenderPlan` using each video clip's native FPS (`duration_frames / native_fps`) and sequence FPS for still images and gaps.
  - **CFR Mode (Default)**: Outputs a single smooth constant-frame-rate timeline (defaulting to the highest video clip FPS, or an explicit preset) using either **Nearest Frame** (crisp, fast) or **Frame Blend** (weighted linear blend of adjacent processed frames on mismatched clips). A 2-slot processed-frame cache avoids redundant AI inference on held still images and duplicated resampled frames.
  - **VFR Mode (Optional)**: Groups contiguous same-FPS runs into native-rate FFmpeg segments using a shared timescale (`-video_track_timescale 90000` for `.mp4`/`.mov`, native timestamps for `.mkv`) and performs lossless `-c:v copy` concat with an inline compatibility warning in `ExportPanel`.
- **Sample-Accurate Per-Clip Audio (`app/media/audio_assembler.py`)**: Extracts exact `[source_in_frame, source_out_frame]` stereo `48 kHz` PCM slices per clip via FFmpeg, applies clip volume, mute, transition fade-in/fade-out/crossfade envelopes, and 5 ms de-click ramps, pads silent clips/images/gaps with exact sample-aligned silence using cumulative sample boundaries, and muxes the assembled temporary WAV with the exported video.
- **Live Render Preview (`app/ui/shell/playback_controller.py`, `app/ui/shell/project_controller.py`)**: Direct exports stream throttled (~15 fps) `(raw_rgb, processed_rgb)` frames into `PreviewViewport`, advancing the Editor playhead and updating a red `RECORDING · XX%` corner badge while keeping background `JobQueueRunner` jobs headless.

## Dynamic Hybrid Pipeline, Inference Backends & Drop-In Modules
- **Engine Cache Layout (`app/core/paths.py`)**: Compiled execution caches are organized under project-root `RT-Engines/`:
  - `RT-Engines/TRT/FP16`, `RT-Engines/TRT/FP32`, `RT-Engines/TRT/BF16` for TensorRT precision caches.
  - `RT-Engines/RTX/<model_key>/` for TensorRT-RTX runtime caches and FP16-prepared sidecars.
- **Modular Inference Backends (`app/engine/backends/`)**:
  - `runtime.py` (`BackendRuntime`): defaults to **`"auto"`** hybrid legacy routing (`trt_rtx -> tensorrt -> cuda -> coreml -> cpu`), routing TRT-RTX-whitelisted models (`inswapper_128`) to TensorRT-RTX FP16 + CUDA Graph while routing classic-TRT-preferred models (`det_10g`, `w600k_r50`) to classic TensorRT FP16 with tuned CUDA fallback (`arena_extend_strategy=kSameAsRequested`, `cudnn_conv_algo_search=HEURISTIC`, `do_copy_in_default_stream=0`, `use_device_allocator_for_initializers=1`, `ORT_SEQUENTIAL`, `intra=1`, `inter=1`, `allow_spinning=0`).
  - `trt_builder.py` & `trt_probe_runner.py`: enforces strict per-asset `trt_allowed_precisions` whitelisting (e.g., `inswapper_128` classic TRT allows only `BF16` on sm_80+ or `FP32`, never `FP16`), manages version-tagged engine caches and dynamic profiles (`512..640` for `det_10g`), builds engines inside an isolated subprocess, and uses direct `*_ctx.onnx` fast reload when single-subgraph IO matches.
  - `grouped_launch.py`, `cuda_sync.py`, & `iobinding.py`: dedicated per-session `user_compute_stream`, async GPU-to-GPU `torch.cuda.Event` handoff (`disable_synchronize_execution_providers=1`), CUDA Graph capture/replay with `immutable_inputs` copy skipping, reusable per-thread pinned H2D/D2H staging with non-spinning `blocking_stream_sync`, readers/writer `ort_inference_gate`, ORT CUDA arena shrinkage, and ordered `dispose_session_handle` teardown.
  - `gpu_memory.py`: zero-dependency in-process `ctypes` NVML VRAM reader (never forces CUDA context initialization), bounded `nvidia-smi` / `torch.cuda` / macOS `psutil` fallbacks, and sm_80+ BF16/TRT-RTX capability detection.
  - `trt_rtx.py`: Ampere+ (`sm_80+`) guard, plugin registration, GPU LUID/PCI matching, fixed-dimension overrides, FP16 sidecar caching under `RT-Engines/RTX/`, CUDA Graph grouped launches, and pinned output ownership.
  - `asset_loader.py`: `model_assets/` inspection, SHA-256 verification, and atomic on-demand downloading.
- **Shared Face Math & Enrollment (`app/engine/helpers/`, `app/engine/enrollment.py`)**:
  - `alignment.py` & `alignment_gpu.py`: exact closed-form 2D Umeyama similarity (`arcface112`, `arcface128`, `inswapper128`, `arcfacemap`, `ffhq512`), roll/yaw/pitch estimation, zero-padded GPU alignment, packed 4-channel single-warp GPU `paste_face_back_gpu`, cached 4-edge feathered border masks, and separable GPU Gaussian blur.
  - `embedding.py` & `person_matcher.py`: L2 normalization, cosine similarity, GC-cleaned ONNX `emap` extraction, and 1-to-1 greedy Person matching (with optional `match_any_face` fallback).
  - `FaceEnrollmentService`: off-thread source-face embedding extraction, current-frame target capture, and multi-clip Quick Scan clustering reusing the shared `PipelineExecutor` (which is also shared across preview, direct export, and `JobQueueRunner` to prevent double-loading models in VRAM).
- **Standardized Independent Drop-In Module Layout (`modules/<category>/<module_id>/`)**:
  - `models.py`: self-contained `ModelAsset` declarations (paths, URLs, SHA-256, TRT/TRT-RTX hints) — no centralized monolithic `models_data.py`.
  - `settings.py`: typed Python dataclasses (`MODULE_SPEC`, `MODULE_PARAMS`).
  - `helpers.py`: module-local pre/postprocessing.
  - `module.py`: concrete `BaseModule` subclass (`load`, `process`, `unload`, optional `warmup`).
  - `widget.py` (optional): lazy custom Qt widget only when declarative `ParamSpec` fields are insufficient.
  - First end-to-end swap slice: `modules/detectors/retinaface/`, `modules/recognizers/inswapper_arcface/`, and `modules/swappers/inswapper_128/`.
- **Three-Phase Execution & Automatic Person Paste-Back (`app/engine/pipeline.py`)**:
  1. **`global_pre`**: Frame-level preparation (face detection, landmarks, embeddings).
  2. **`person`**: Detected faces are matched to enabled `PersonRecord`s, sorted back-to-front by bbox area, and processed through each Person's sequential stages in canonical aligned face space. At the end of each Person sub-pipeline, `PipelineExecutor` automatically composites `face.swapped_crop` back onto `context.frame_rgb` via `paste_face_back` unless a downstream stage already set `face.composited = True`.
  3. **`global_post`**: Optional full-frame post-processing (color adjustments, frame enhancement).

Each module declares `requires` and `provides` capability tokens (such as `"frame"`, `"faces"`, `"landmarks_5"`, `"embeddings"`, `"swapped_face"`). The pipeline validator enforces ordering constraints both in the UI dropdown and during execution.
