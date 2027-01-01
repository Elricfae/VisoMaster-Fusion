"""Dynamic module registry, execution backends, hybrid pipeline, and worker pool."""

from __future__ import annotations

from app.engine.backends import PROVIDER_PRIORITY, BackendRuntime
from app.engine.contracts import (
    AssetParam,
    BaseModule,
    BoolParam,
    ChoiceParam,
    ColorParam,
    DetectedFaceData,
    FloatParam,
    IntParam,
    ModelAsset,
    ModuleSpec,
    ParamSpec,
    PipelineContext,
    TextParam,
)
from app.engine.module_registry import ModuleLoadWarning, ModuleRegistry
from app.engine.pipeline import (
    PipelineExecutor,
    StageValidationIssue,
    build_default_pipeline,
    capabilities_after_stages,
    check_module_insertion,
    validate_stage_chain,
)
from app.engine.workers import PreviewWorker

__all__ = [
    "AssetParam",
    "BackendRuntime",
    "BaseModule",
    "BoolParam",
    "ChoiceParam",
    "ColorParam",
    "DetectedFaceData",
    "FloatParam",
    "IntParam",
    "ModelAsset",
    "ModuleLoadWarning",
    "ModuleRegistry",
    "ModuleSpec",
    "PROVIDER_PRIORITY",
    "ParamSpec",
    "PipelineContext",
    "PipelineExecutor",
    "PreviewWorker",
    "StageValidationIssue",
    "TextParam",
    "build_default_pipeline",
    "capabilities_after_stages",
    "check_module_insertion",
    "validate_stage_chain",
]
