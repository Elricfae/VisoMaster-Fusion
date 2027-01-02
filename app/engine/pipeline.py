"""Capability-validated hybrid pipeline validator and frame executor."""

from __future__ import annotations

import gc
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.console import log_info, log_warn
from app.core.models import (
    DetectedFaceRecord,
    KeyframeRecord,
    PersonRecord,
    PipelineStageConfig,
    decode_embedding_blob,
)
from app.engine.backends import (
    BackendRuntime,
    download_frame_to_cpu,
    query_gpu_memory_mb,
    request_ort_arena_shrink,
    upload_frame_to_gpu,
)
from app.engine.contracts import (
    BaseModule,
    LoadedModelStats,
    ModuleSpec,
    PipelineContext,
)
from app.engine.helpers.alignment import paste_face_back
from app.engine.helpers.alignment_gpu import (
    clear_gpu_alignment_caches,
    paste_face_back_gpu,
)
from app.engine.helpers.embedding import decode_embedding_b64
from app.engine.helpers.person_matcher import match_faces_to_persons
from app.engine.module_registry import ModuleRegistry

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StageValidationIssue:
    """Describes a missing module or unmet upstream capability in a stage chain."""

    stage_id: str
    module_id: str
    missing_capabilities: tuple[str, ...]
    reason: str


def check_module_insertion(
    module_spec: ModuleSpec, available_capabilities: set[str]
) -> tuple[bool, tuple[str, ...]]:
    """Return ``(is_allowed, missing_capabilities)`` for inserting a module."""
    missing = tuple(
        cap for cap in module_spec.requires if cap not in available_capabilities
    )
    return (len(missing) == 0), missing


def capabilities_after_stages(
    stages: Sequence[PipelineStageConfig],
    registry: ModuleRegistry,
    initial_capabilities: set[str],
) -> set[str]:
    """Compute the capability set available after running enabled stages in order."""
    available = set(initial_capabilities)
    for stage_config in stages:
        if not stage_config.enabled:
            continue
        module_cls = registry.get_module_class(stage_config.module_id)
        if module_cls is None:
            continue
        is_allowed, _ = check_module_insertion(module_cls.spec, available)
        if is_allowed:
            available.update(module_cls.spec.provides)
    return available


def validate_stage_chain(
    stages: Sequence[PipelineStageConfig],
    registry: ModuleRegistry,
    initial_capabilities: set[str],
) -> list[StageValidationIssue]:
    """Validate every enabled stage against upstream capabilities in sequential order."""
    issues: list[StageValidationIssue] = []
    available = set(initial_capabilities)

    for stage_config in stages:
        if not stage_config.enabled:
            continue
        module_cls = registry.get_module_class(stage_config.module_id)
        if module_cls is None:
            issues.append(
                StageValidationIssue(
                    stage_id=stage_config.id,
                    module_id=stage_config.module_id,
                    missing_capabilities=(),
                    reason=f"Module '{stage_config.module_id}' is not installed.",
                )
            )
            continue

        is_allowed, missing_caps = check_module_insertion(module_cls.spec, available)
        if not is_allowed:
            issues.append(
                StageValidationIssue(
                    stage_id=stage_config.id,
                    module_id=stage_config.module_id,
                    missing_capabilities=missing_caps,
                    reason=f"Requires upstream: {', '.join(missing_caps)}",
                )
            )
            continue

        available.update(module_cls.spec.provides)

    return issues


def build_default_pipeline(registry: ModuleRegistry) -> list[PipelineStageConfig]:
    """Assemble a quick-start global pipeline using currently discovered modules."""
    default_stages: list[PipelineStageConfig] = []
    candidate_sequence: tuple[tuple[str, str], ...] = (
        ("retinaface", "global_pre"),
        ("inswapper-arcface", "global_pre"),
    )
    for position, (module_id, scope) in enumerate(candidate_sequence):
        module_cls = registry.get_module_class(module_id)
        if module_cls is None:
            continue
        default_stages.append(
            PipelineStageConfig(
                scope=scope,  # type: ignore[arg-type]
                module_id=module_id,
                position=position,
                params=module_cls.get_default_params(),
            )
        )
    return default_stages


def build_default_person_pipeline(
    registry: ModuleRegistry, person_id: str
) -> list[PipelineStageConfig]:
    """Assemble a quick-start per-Person swap sub-pipeline when a swapper is installed."""
    swapper_cls = registry.get_module_class("inswapper-128")
    if swapper_cls is None:
        return []
    return [
        PipelineStageConfig(
            scope="person",
            person_id=person_id,
            module_id="inswapper-128",
            position=0,
            params=swapper_cls.get_default_params(),
        )
    ]


def _apply_keyframe_overrides(
    stage_id: str,
    frame_index: int,
    base_params: dict[str, Any],
    keyframes: Sequence[KeyframeRecord],
) -> dict[str, Any]:
    """Overlay step or linear keyframe values for ``stage_id`` at ``frame_index``."""
    stage_keyframes = [kf for kf in keyframes if kf.stage_id == stage_id]
    if not stage_keyframes:
        return base_params

    merged_params = dict(base_params)
    by_param_key: dict[str, list[KeyframeRecord]] = {}
    for kf in stage_keyframes:
        by_param_key.setdefault(kf.param_key, []).append(kf)

    for param_key, param_kfs in by_param_key.items():
        ordered_kfs = sorted(param_kfs, key=lambda item: item.frame_index)
        previous_kf: KeyframeRecord | None = None
        next_kf: KeyframeRecord | None = None
        for kf in ordered_kfs:
            if kf.frame_index <= frame_index:
                previous_kf = kf
            elif next_kf is None:
                next_kf = kf
                break

        if previous_kf is None:
            continue
        if (
            previous_kf.interpolation == "linear"
            and next_kf is not None
            and isinstance(previous_kf.value, (int, float))
            and isinstance(next_kf.value, (int, float))
            and next_kf.frame_index > previous_kf.frame_index
        ):
            blend_ratio = (frame_index - previous_kf.frame_index) / float(
                next_kf.frame_index - previous_kf.frame_index
            )
            merged_params[param_key] = float(previous_kf.value) + blend_ratio * (
                float(next_kf.value) - float(previous_kf.value)
            )
        else:
            merged_params[param_key] = previous_kf.value

    return merged_params


class PipelineExecutor:
    """Loads active modules on demand and executes the hybrid pipeline per frame."""

    def __init__(self, registry: ModuleRegistry, runtime: BackendRuntime) -> None:
        self.registry = registry
        self.runtime = runtime
        self._instance_lock = threading.Lock()
        self._exec_lock = threading.RLock()
        self._loaded_modules: dict[str, BaseModule] = {}
        self._embedding_cache_key: tuple[Any, ...] | None = None
        self._embedding_cache_val: tuple[
            dict[str, PersonRecord],
            dict[str, list[np.ndarray]],
            dict[str, np.ndarray],
        ] | None = None
        self._frame_counter: int = 0

    def get_module(self, module_id: str) -> BaseModule | None:
        """Return a loaded module instance (loading lazily) for shared reuse."""
        return self._get_or_load_module(module_id)

    def describe_loaded_modules(self) -> list[LoadedModelStats]:
        """Return runtime residency and VRAM telemetry for every loaded module."""
        stats: list[LoadedModelStats] = []
        with self._instance_lock:
            items = list(self._loaded_modules.items())
        for module_id, instance in items:
            try:
                module_stats = instance.get_runtime_stats()
            except Exception:
                module_stats = []
            if module_stats:
                stats.extend(module_stats)
            else:
                stats.append(
                    LoadedModelStats(
                        module_id=module_id,
                        module_name=instance.spec.name,
                        model_name=instance.spec.name,
                        provider=self.runtime.preferred_provider,
                    )
                )
        return stats

    def _get_or_load_module(self, module_id: str) -> BaseModule | None:
        """Return a loaded module instance, loading it lazily if needed."""
        with self._instance_lock:
            existing = self._loaded_modules.get(module_id)
            if existing is not None:
                return existing

            module_cls = self.registry.get_module_class(module_id)
            if module_cls is None:
                logger.warning("Skipping missing pipeline module '%s'.", module_id)
                return None

            module_instance = module_cls()
            module_instance.load(self.runtime)
            self._loaded_modules[module_id] = module_instance
            return module_instance

    def unload_module(self, module_id: str) -> bool:
        """Unload a single loaded module by ID and release its GPU memory."""
        removed: BaseModule | None = None
        with self._exec_lock, self._instance_lock:
            removed = self._loaded_modules.pop(module_id, None)
            if removed is not None:
                try:
                    removed.unload()
                except Exception as exc:
                    log_warn("Pipeline", f"Error unloading module '{module_id}': {exc}")
        if removed is None:
            return False
        log_info("Pipeline", f"Unloaded module '{module_id}'.")
        clear_gpu_alignment_caches()
        gc.collect()
        self.runtime.clear_gpu_cache()
        if self.runtime.event_bus is not None:
            self.runtime.event_bus.emit(
                "engine.model_unloaded", {"module_id": module_id}
            )
        return True

    def has_unused_modules(self, active_module_ids: set[str]) -> bool:
        """Return ``True`` if any currently loaded module is absent from ``active_module_ids``."""
        return any(
            module_id not in active_module_ids
            for module_id in tuple(self._loaded_modules)
        )

    def unload_unused(self, active_module_ids: set[str]) -> None:
        """Unload any cached module no longer referenced by the active pipeline."""
        if not self.has_unused_modules(active_module_ids):
            return
        # Acquire _exec_lock before _instance_lock so active frame execution finishes
        # before any module handle is released (prevents NoneType races on unload).
        with self._exec_lock, self._instance_lock:
            stale_ids = [
                module_id
                for module_id in self._loaded_modules
                if module_id not in active_module_ids
            ]
            for module_id in stale_ids:
                instance = self._loaded_modules.pop(module_id)
                try:
                    instance.unload()
                except Exception as exc:
                    log_warn("Pipeline", f"Error unloading module '{module_id}': {exc}")
        if stale_ids:
            log_info(
                "Pipeline",
                f"Unloaded {len(stale_ids)} unused module(s): {', '.join(stale_ids)}",
            )
            clear_gpu_alignment_caches()
            gc.collect()
            self.runtime.clear_gpu_cache()
            if self.runtime.event_bus is not None:
                self.runtime.event_bus.emit(
                    "engine.model_unloaded", {"module_ids": stale_ids}
                )

    def unload_all(self) -> None:
        """Release every loaded module instance and clear GPU cache."""
        self.unload_unused(set())

    def _get_person_embeddings(
        self,
        persons: Sequence[PersonRecord],
        detected_faces: Sequence[DetectedFaceRecord],
    ) -> tuple[
        dict[str, PersonRecord],
        dict[str, list[np.ndarray]],
        dict[str, np.ndarray],
    ]:
        """Decode and cache source/target identity embeddings across frames."""
        cache_key = (
            tuple(
                (
                    p.id,
                    p.enabled,
                    p.match_threshold,
                    p.source_identity.get("embedding_b64"),
                )
                for p in persons
            ),
            tuple(
                (
                    f.id,
                    f.person_id,
                    hash(f.embedding_blob) if f.embedding_blob else 0,
                )
                for f in detected_faces
            ),
        )
        if self._embedding_cache_key == cache_key and self._embedding_cache_val is not None:
            return self._embedding_cache_val

        persons_by_id = {person.id: person for person in persons}
        target_embeddings: dict[str, list[np.ndarray]] = {}
        for face_record in detected_faces:
            if not face_record.person_id or not face_record.embedding_blob:
                continue
            decoded = decode_embedding_blob(face_record.embedding_blob)
            if decoded.size > 0:
                target_embeddings.setdefault(face_record.person_id, []).append(decoded)

        source_embeddings: dict[str, np.ndarray] = {}
        for person in persons:
            source_emb = decode_embedding_b64(
                person.source_identity.get("embedding_b64")
            )
            if source_emb is not None and source_emb.size > 0:
                source_embeddings[person.id] = source_emb

        result = (persons_by_id, target_embeddings, source_embeddings)
        self._embedding_cache_key = cache_key
        self._embedding_cache_val = result
        return result

    def _maybe_arm_low_vram_shrink(self) -> None:
        self._frame_counter += 1
        if self._frame_counter % 30 != 0:
            return
        used_mb, total_mb = query_gpu_memory_mb(self.runtime.gpu_id)
        if total_mb > 0 and (total_mb - used_mb) < 512:
            request_ort_arena_shrink(self.runtime.gpu_id)

    def execute_frame(
        self,
        frame_rgb: np.ndarray,
        frame_index: int,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord] = (),
        keyframes: Sequence[KeyframeRecord] = (),
        detected_faces: Sequence[DetectedFaceRecord] = (),
    ) -> PipelineContext:
        """Run ``global_pre -> match -> per-Person + paste-back -> global_post`` with OOM retry."""
        for attempt in range(2):
            try:
                return self._execute_frame_once(
                    frame_rgb=frame_rgb,
                    frame_index=frame_index,
                    stages=stages,
                    persons=persons,
                    keyframes=keyframes,
                    detected_faces=detected_faces,
                )
            except Exception as exc:
                is_oom = "out of memory" in str(exc).lower()
                if is_oom and attempt == 0:
                    log_warn(
                        "VRAM",
                        f"GPU out of memory on frame {frame_index}; clearing caches and retrying once.",
                    )
                    clear_gpu_alignment_caches()
                    self.runtime.clear_gpu_cache()
                    continue
                raise
        return PipelineContext(frame_rgb=frame_rgb, frame_index=frame_index)

    def _execute_frame_once(
        self,
        frame_rgb: np.ndarray,
        frame_index: int,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord] = (),
        keyframes: Sequence[KeyframeRecord] = (),
        detected_faces: Sequence[DetectedFaceRecord] = (),
    ) -> PipelineContext:
        global_pre = sorted(
            (s for s in stages if s.scope == "global_pre" and s.enabled),
            key=lambda s: s.position,
        )
        global_post = sorted(
            (s for s in stages if s.scope == "global_post" and s.enabled),
            key=lambda s: s.position,
        )
        has_person_stages = any(s.scope == "person" and s.enabled for s in stages)

        # Fast-path: avoid copying 1080p/4K frames when no pipeline stages are active.
        if not global_pre and not global_post and not has_person_stages:
            return PipelineContext(frame_rgb=frame_rgb, frame_index=frame_index)

        persons_by_id, target_embeddings, source_embeddings = (
            self._get_person_embeddings(persons, detected_faces)
        )

        with self._exec_lock:
            torch_device = self.runtime.resolve_torch_device()
            frame_gpu_chw: Any = None
            if torch_device.startswith("cuda"):
                try:
                    frame_gpu_chw = upload_frame_to_gpu(frame_rgb, torch_device)
                except Exception:
                    frame_gpu_chw = None

            # Avoid an upfront 1080p/4K CPU memcpy when GPU execution is active;
            # only copy on CPU fallback or if a CPU paste-back/global_post mutates it.
            working_frame_rgb = (
                frame_rgb
                if frame_gpu_chw is not None
                else np.array(frame_rgb, copy=True, order="C")
            )
            cpu_frame_owned = frame_gpu_chw is None

            context = PipelineContext(
                frame_rgb=working_frame_rgb,
                frame_index=frame_index,
                frame_gpu_chw=frame_gpu_chw,
                device=torch_device if frame_gpu_chw is not None else "cpu",
                persons_by_id=persons_by_id,
                person_target_embeddings=target_embeddings,
                person_source_embeddings=source_embeddings,
            )

            # Phase 1: Global pre-face stages (detection, landmarks, embeddings).
            for stage_config in global_pre:
                context = self._run_single_stage(context, stage_config, keyframes)

            # Match detected faces to enabled Persons before per-Person pipelines.
            if context.faces and persons:
                match_faces_to_persons(
                    context.faces, persons, context.person_target_embeddings
                )

            # Phase 2: Per-Person face sub-pipelines (sorted back-to-front by bbox area).
            enabled_person_ids = {person.id for person in persons if person.enabled}
            matched_jobs: list[tuple[float, int, str, list[PipelineStageConfig]]] = []
            for face_idx, face_data in enumerate(context.faces):
                matched_person_id = face_data.matched_person_id
                if not matched_person_id or matched_person_id not in enabled_person_ids:
                    continue
                person_stages = sorted(
                    (
                        s
                        for s in stages
                        if s.scope == "person"
                        and s.person_id == matched_person_id
                        and s.enabled
                    ),
                    key=lambda s: s.position,
                )
                if not person_stages:
                    continue
                x1, y1, x2, y2 = (float(v) for v in face_data.bbox_xyxy[:4])
                bbox_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
                matched_jobs.append((bbox_area, face_idx, matched_person_id, person_stages))

            if len(matched_jobs) > 1:
                matched_jobs.sort(key=lambda item: item[0])
                if context.frame_gpu_chw is not None:
                    context.extras["source_frame_gpu_chw"] = (
                        context.frame_gpu_chw.clone()
                    )
                else:
                    context.extras["source_frame_rgb"] = context.frame_rgb.copy()

            gpu_frame_dirty = False
            pre_person_capabilities = set(context.capabilities)
            for _area, face_idx, matched_person_id, person_stages in matched_jobs:
                context.capabilities = set(pre_person_capabilities)
                context.active_face_index = face_idx
                context.active_person_id = matched_person_id
                for stage_config in person_stages:
                    context = self._run_single_stage(context, stage_config, keyframes)

                # Automatic paste-back at end of Person pipeline when not yet composited.
                face_data = context.faces[face_idx]
                if face_data.affine_matrix is not None and not face_data.composited:
                    if (
                        face_data.swapped_crop_gpu is not None
                        and context.frame_gpu_chw is not None
                    ):
                        context.frame_gpu_chw = paste_face_back_gpu(
                            context.frame_gpu_chw,
                            face_data.swapped_crop_gpu,
                            face_data.affine_matrix,
                            face_data.face_mask_gpu,
                            crop_size=face_data.crop_size,
                        )
                        face_data.composited = True
                        gpu_frame_dirty = True
                        context.capabilities.add("composited_frame")
                    elif face_data.swapped_crop is not None:
                        if gpu_frame_dirty and context.frame_gpu_chw is not None:
                            context.frame_rgb = download_frame_to_cpu(
                                context.frame_gpu_chw
                            )
                            cpu_frame_owned = True
                            gpu_frame_dirty = False
                        elif not cpu_frame_owned:
                            context.frame_rgb = np.array(
                                context.frame_rgb, copy=True, order="C"
                            )
                            cpu_frame_owned = True
                        context.frame_rgb = paste_face_back(
                            context.frame_rgb,
                            face_data.swapped_crop,
                            face_data.affine_matrix,
                            face_data.face_mask,
                            crop_size=face_data.crop_size,
                        )
                        face_data.composited = True
                        context.capabilities.add("composited_frame")
                face_data.swapped_crop_gpu = None
                face_data.face_mask_gpu = None

            if gpu_frame_dirty and context.frame_gpu_chw is not None:
                context.frame_rgb = download_frame_to_cpu(context.frame_gpu_chw)
                cpu_frame_owned = True

            context.active_face_index = None
            context.active_person_id = None
            context.extras.pop("source_frame_rgb", None)
            context.extras.pop("source_frame_gpu_chw", None)
            context.frame_gpu_chw = None

            # Phase 3: Global post-face stages (color adjustments, frame enhancers).
            if global_post and not cpu_frame_owned:
                context.frame_rgb = np.array(context.frame_rgb, copy=True, order="C")
                cpu_frame_owned = True
            for stage_config in global_post:
                context = self._run_single_stage(context, stage_config, keyframes)

            if torch_device.startswith("cuda"):
                self._maybe_arm_low_vram_shrink()

            return context

    def _run_single_stage(
        self,
        context: PipelineContext,
        stage_config: PipelineStageConfig,
        keyframes: Sequence[KeyframeRecord],
    ) -> PipelineContext:
        """Execute one stage if installed and its upstream capabilities are satisfied."""
        module_instance = self._get_or_load_module(stage_config.module_id)
        if module_instance is None:
            return context

        is_allowed, missing_caps = check_module_insertion(
            module_instance.spec, context.capabilities
        )
        if not is_allowed:
            logger.warning(
                "Skipping stage '%s' (missing capabilities: %s).",
                stage_config.module_id,
                ", ".join(missing_caps),
            )
            return context

        effective_raw = _apply_keyframe_overrides(
            stage_config.id, context.frame_index, stage_config.params, keyframes
        )
        validated_params = module_instance.resolve_params(effective_raw)
        updated_context = module_instance.process(context, validated_params)
        updated_context.capabilities.update(module_instance.spec.provides)
        return updated_context
