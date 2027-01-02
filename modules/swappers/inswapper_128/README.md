# Inswapper 128 Swapper Module

Per-Person face swapper using `model_assets/inswapper_128.fp16.onnx` with optional sub-pixel tiling (128/256/384/512) and identity likeness blending.

## Files
- `models.py`: Declares `inswapper_128.fp16.onnx` metadata (URL, SHA-256, TRT BF16/FP32 and TRT-RTX FP16 hints).
- `settings.py`: Declares `MODULE_SPEC` and `MODULE_PARAMS`.
- `helpers.py`: Space-to-depth/depth-to-space sub-pixel tiling and SLERP/LERP likeness math.
- `module.py`: `Inswapper128Module` (`BaseModule` implementation).

## Capabilities
- **Scope**: `person`
- **Requires**: `frame`, `faces`, `landmarks_5`, `embeddings`
- **Provides**: `swapped_face`, `face_mask`
