# Model catalog

CMake copies `config/model_catalog.json` beside the application, where it is
read at startup. Each catalog entry selects an ONNX file, its cached TensorRT
engine file, the architecture adapter, class names, and input/NMS settings.
File names are relative to the runtime `models/` directory.

To try another model, place its ONNX file and class-name file in `models/`, then
add an entry to the catalog. Use `yolov8_detect` only for models whose
preprocessing and detection output match the existing YOLOv8 adapters. Add and
validate a detector adapter before registering a different architecture.

When TensorRT is selected and the configured engine file does not exist, the
application parses the ONNX model and builds the engine on first use. Building
requires the TensorRT ONNX parser and a compatible NVIDIA device. The generated
engine is stored under `models/`; it is machine/TensorRT-version-specific and
is ignored by Git. Model weights are user-provided and are not added to Git by
the catalog workflow.

Nemotron is not registered yet. Select a specific checkpoint and verify its
detection outputs and TensorRT/ONNX support before adding an adapter.
