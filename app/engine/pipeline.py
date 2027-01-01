"""Capability-validated hybrid pipeline validator and frame executor."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from app.core.models import KeyframeRecord, PersonRecord, PipelineStageConfig
from app.engine.backends import BackendRuntime
from app.engine.contracts import BaseModule, ModuleSpec, PipelineContext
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
    """Assemble a quick-start default pipeline using currently discovered modules."""
    default_stages: list[PipelineStageConfig] = []
    candidate_sequence: tuple[tuple[str, str], ...] = (
        ("retinaface", "global_pre"),
        ("basic-adjust", "global_post"),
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

    def unload_unused(self, active_module_ids: set[str]) -> None:
        """Unload any cached module no longer referenced by the active pipeline."""
        with self._instance_lock:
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
                    logger.warning("Error unloading module '%s': %s", module_id, exc)
        if stale_ids:
            self.runtime.clear_gpu_cache()

    def unload_all(self) -> None:
        """Release every loaded module instance and clear GPU cache."""
        self.unload_unused(set())

    def execute_frame(
        self,
        frame_rgb: np.ndarray,
        frame_index: int,
        stages: Sequence[PipelineStageConfig],
        persons: Sequence[PersonRecord] = (),
        keyframes: Sequence[KeyframeRecord] = (),
    ) -> PipelineContext:
        """Run ``global_pre -> per-Person -> global_post`` stages on one RGB frame."""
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

        with self._exec_lock:
            context = PipelineContext(
                frame_rgb=frame_rgb.copy(), frame_index=frame_index
            )

            # Phase 1: Global pre-face stages (detection, landmarks, embeddings).
            for stage_config in global_pre:
                context = self._run_single_stage(context, stage_config, keyframes)

            # Phase 2: Per-Person face sub-pipelines for matched faces.
            enabled_person_ids = {person.id for person in persons if person.enabled}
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
                context.active_face_index = face_idx
                for stage_config in person_stages:
                    context = self._run_single_stage(context, stage_config, keyframes)
            context.active_face_index = None

            # Phase 3: Global post-face stages (color adjustments, frame enhancers).
            for stage_config in global_post:
                context = self._run_single_stage(context, stage_config, keyframes)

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
