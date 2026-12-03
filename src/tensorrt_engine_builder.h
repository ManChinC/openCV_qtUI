#ifndef TENSORRT_ENGINE_BUILDER_H
#define TENSORRT_ENGINE_BUILDER_H

#include <string>

void buildTensorRTEngine(const std::string& onnxPath, const std::string& enginePath,
                         int inputSize);

#endif // TENSORRT_ENGINE_BUILDER_H
