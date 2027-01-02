# RetinaFace (`det_10g`) Detector Module

Self-contained drop-in face and 5-point landmark detector for VisoMaster Overhaul.

## Files
- `models.py`: Declares `det_10g.onnx` metadata (URL, SHA-256, TRT/TRT-RTX hints).
- `settings.py`: Declares `MODULE_SPEC` and typed `MODULE_PARAMS`.
- `helpers.py`: Letterbox preprocessing, stride anchor decoding, NMS, and close-up portrait padding.
- `module.py`: `RetinaFaceModule` (`BaseModule` implementation).

## Capabilities
- **Scope**: `global` (`global_pre`)
- **Requires**: `frame`
- **Provides**: `faces`, `landmarks_5`
