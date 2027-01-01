# RetinaFace (`retinaface`)

Face and 5-point landmark detector backed by `model_assets/det_10g.onnx`.

- **Scope**: `global`
- **Requires**: `frame`
- **Provides**: `faces`, `landmarks_5`
- **Backends**: TensorRT-RTX, TensorRT, ONNX CUDA, ONNX CoreML, ONNX CPU.
