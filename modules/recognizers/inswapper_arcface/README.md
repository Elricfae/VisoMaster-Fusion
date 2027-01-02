# Inswapper ArcFace (`w600k_r50`) Recognizer Module

Extracts L2-normalized 512-D ArcFace identity embeddings used for Person matching and Inswapper-family face swapping.

## Files
- `models.py`: Declares `w600k_r50.onnx` metadata (URL, SHA-256, TRT/TRT-RTX fixed dims).
- `settings.py`: Declares `MODULE_SPEC` and `MODULE_PARAMS` (`alignment_mode`).
- `helpers.py`: Pose-aware 112x112 alignment and `[-1, 1]` normalization.
- `module.py`: `InswapperArcFaceModule` (`BaseModule` implementation).

## Capabilities
- **Scope**: `global` (`global_pre`)
- **Requires**: `frame`, `faces`, `landmarks_5`
- **Provides**: `embeddings`
