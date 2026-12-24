#ifndef TENSORRT_DETECTOR_H
#define TENSORRT_DETECTOR_H

#include "detection.h"

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <memory>
#include <string>

class TensorRTLogger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, const char* message) noexcept override;
};

class TensorRTDetector final : public IObjectDetector
{
public:
    TensorRTDetector(const std::string& enginePath, int inputSize = 640,
                              float confThreshold = 0.25f, float nmsThreshold = 0.45f);
    ~TensorRTDetector() override;

    TensorRTDetector(const TensorRTDetector&) = delete;
    TensorRTDetector& operator=(const TensorRTDetector&) = delete;

    std::vector<Detection> detect(const cv::Mat& bgr) override;
    void setConfidenceThreshold(float threshold) override;

private:
    void releaseCuda() noexcept;

    TensorRTLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;

    nvinfer1::Dims outputDims_{};
    // 輸入是 uint8 NHWC：前處理已在 engine 內，detect() 直接上傳原始 BGR
    bool embeddedPreprocess_ = false;
    bool hasDynamicInputDimension_ = false;
    const char* inputName_ = nullptr;   // 指向 engine_ 內部字串，engine_ 存活期間有效
    const char* outputName_ = nullptr;  // 新增
    nvinfer1::Dims minInputDims_{};     // 動態輸入可接受的範圍（靜態時 min == max）
    nvinfer1::Dims maxInputDims_{};
    nvinfer1::DataType inputType_ = nvinfer1::DataType::kFLOAT;
    nvinfer1::DataType outputType_ = nvinfer1::DataType::kFLOAT;
    void* deviceInput_ = nullptr;
    void* deviceOutput_ = nullptr;
    cudaStream_t stream_ = nullptr;
    std::size_t inputCount_ = 0;
    std::size_t outputCount_ = 0;
    std::size_t inputBytes_ = 0;
    std::size_t outputBytes_ = 0;
    int inputSize_;
    float confThreshold_;
    float nmsThreshold_;
};

#endif // TENSORRT_DETECTOR_H
