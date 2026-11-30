#include "tensorRT_detector.h"

#include <cuda_fp16.h>
#include <opencv2/dnn.hpp>

#include <algorithm>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
void checkCuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": "
                                 + cudaGetErrorString(result));
}

void logCudaCleanup(cudaError_t result, const char* operation) noexcept
{
    if (result != cudaSuccess)
        std::cerr << operation << ": " << cudaGetErrorString(result) << '\n';
}

std::vector<char> readEngineFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file)
        throw std::runtime_error("Cannot open TensorRT engine: " + path);

    const std::streamsize size = file.tellg();
    if (size <= 0)
        throw std::runtime_error("TensorRT engine is empty: " + path);

    std::vector<char> data(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(data.data(), size))
        throw std::runtime_error("Cannot read TensorRT engine: " + path);
    return data;
}

std::size_t tensorVolume(const nvinfer1::Dims& dims, const char* tensorName)
{
    if (dims.nbDims <= 0)
        throw std::runtime_error(std::string("Invalid dimensions for tensor: ") + tensorName);

    std::size_t volume = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0)
            throw std::runtime_error(std::string("Unresolved dimensions for tensor: ")
                                     + tensorName);
        const auto dimension = static_cast<std::size_t>(dims.d[i]);
        if (volume > std::numeric_limits<std::size_t>::max() / dimension)
            throw std::runtime_error(std::string("Tensor is too large: ") + tensorName);
        volume *= dimension;
    }
    return volume;
}

std::size_t elementSize(nvinfer1::DataType type, const char* tensorName)
{
    switch (type) {
    case nvinfer1::DataType::kFLOAT:
        return sizeof(float);
    case nvinfer1::DataType::kHALF:
        return sizeof(__half);
    default:
        throw std::runtime_error(std::string("Unsupported TensorRT data type for tensor: ")
                                 + tensorName);
    }
}
}

void TensorRTLogger::log(Severity severity, const char* message) noexcept
{
    if (severity <= Severity::kWARNING)
        std::cerr << "[TensorRT] " << message << '\n';
}

TensorRTDetector::TensorRTDetector(const std::string& enginePath, int inputSize,
                                   float confThreshold, float nmsThreshold)
    : inputSize_(inputSize)
    , confThreshold_(confThreshold)
    , nmsThreshold_(nmsThreshold)
{
    if (enginePath.empty())
        throw std::invalid_argument("TensorRT engine path must not be empty");
    if (inputSize_ <= 0)
        throw std::invalid_argument("TensorRT input size must be positive");
    setConfidenceThreshold(confThreshold_);
    if (nmsThreshold_ < 0.0f || nmsThreshold_ > 1.0f)
        throw std::invalid_argument("TensorRT NMS threshold must be between 0 and 1");

    try {
        const std::vector<char> plan = readEngineFile(enginePath);
        runtime_.reset(nvinfer1::createInferRuntime(logger_));
        if (!runtime_)
            throw std::runtime_error("Failed to create TensorRT runtime");

        engine_.reset(runtime_->deserializeCudaEngine(plan.data(), plan.size()));
        if (!engine_)
            throw std::runtime_error("Failed to deserialize TensorRT engine");

        context_.reset(engine_->createExecutionContext());
        if (!context_)
            throw std::runtime_error("Failed to create TensorRT execution context");

        if (engine_->getNbIOTensors() != 2)
            throw std::runtime_error("Expected one input and one output tensor");

        for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* name = engine_->getIOTensorName(i);
            if (!name)
                throw std::runtime_error("TensorRT engine returned an empty tensor name");

            const auto mode = engine_->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT)
                inputName_ = name;
            else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
                outputName_ = name;
        }
        if (inputName_.empty() || outputName_.empty())
            throw std::runtime_error("Could not identify YOLO input and output tensors");

        const nvinfer1::Dims engineInputDims = engine_->getTensorShape(inputName_.c_str());
        if (engineInputDims.nbDims != 4)
            throw std::runtime_error("Expected a YOLO input tensor with NCHW dimensions");

        nvinfer1::Dims requestedInputDims{};
        requestedInputDims.nbDims = 4;
        requestedInputDims.d[0] = 1;
        requestedInputDims.d[1] = 3;
        requestedInputDims.d[2] = inputSize_;
        requestedInputDims.d[3] = inputSize_;
        bool hasDynamicInputDimension = false;
        for (int i = 0; i < requestedInputDims.nbDims; ++i) {
            if (engineInputDims.d[i] == -1)
                hasDynamicInputDimension = true;
            else if (engineInputDims.d[i] != requestedInputDims.d[i])
                throw std::runtime_error("Engine input shape does not match 1x3xinputSizexinputSize");
        }
        if (hasDynamicInputDimension
            && !context_->setInputShape(inputName_.c_str(), requestedInputDims))
            throw std::runtime_error("Could not set the TensorRT input shape");

        const nvinfer1::Dims resolvedInputDims =
            context_->getTensorShape(inputName_.c_str());
        inputCount_ = tensorVolume(resolvedInputDims, inputName_.c_str());
        if (inputCount_ != static_cast<std::size_t>(3) * inputSize_ * inputSize_)
            throw std::runtime_error("Resolved TensorRT input shape is not 1x3xSxS");

        outputDims_ = context_->getTensorShape(outputName_.c_str());
        if (outputDims_.nbDims != 3 || outputDims_.d[0] != 1)
            throw std::runtime_error("Expected YOLO output dimensions [1, features, candidates]");
        outputCount_ = tensorVolume(outputDims_, outputName_.c_str());

        inputType_ = engine_->getTensorDataType(inputName_.c_str());
        outputType_ = engine_->getTensorDataType(outputName_.c_str());
        inputBytes_ = inputCount_ * elementSize(inputType_, inputName_.c_str());
        outputBytes_ = outputCount_ * elementSize(outputType_, outputName_.c_str());

        checkCuda(cudaMalloc(&deviceInput_, inputBytes_), "cudaMalloc input");
        checkCuda(cudaMalloc(&deviceOutput_, outputBytes_), "cudaMalloc output");
        checkCuda(cudaStreamCreate(&stream_), "cudaStreamCreate");

        if (!context_->setTensorAddress(inputName_.c_str(), deviceInput_)
            || !context_->setTensorAddress(outputName_.c_str(), deviceOutput_))
            throw std::runtime_error("Could not bind TensorRT input/output buffers");
    } catch (...) {
        releaseCuda();
        throw;
    }
}

TensorRTDetector::~TensorRTDetector()
{
    releaseCuda();
}

void TensorRTDetector::releaseCuda() noexcept
{
    if (stream_)
        logCudaCleanup(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
    if (deviceOutput_) {
        logCudaCleanup(cudaFree(deviceOutput_), "cudaFree output");
        deviceOutput_ = nullptr;
    }
    if (deviceInput_) {
        logCudaCleanup(cudaFree(deviceInput_), "cudaFree input");
        deviceInput_ = nullptr;
    }
    if (stream_) {
        logCudaCleanup(cudaStreamDestroy(stream_), "cudaStreamDestroy");
        stream_ = nullptr;
    }
}

void TensorRTDetector::setConfidenceThreshold(float threshold)
{
    if (threshold < 0.0f || threshold > 1.0f)
        throw std::invalid_argument("TensorRT confidence threshold must be between 0 and 1");
    confThreshold_ = threshold;
}

std::vector<Detection> TensorRTDetector::detect(const cv::Mat& bgr)
{
    if (bgr.empty())
        throw std::invalid_argument("Cannot detect objects in an empty image");
    if (bgr.type() != CV_8UC3)
        throw std::invalid_argument("TensorRT YOLO expects an 8-bit, 3-channel BGR image");

    const int side = std::max(bgr.cols, bgr.rows);
    cv::Mat square = cv::Mat::zeros(side, side, CV_8UC3);
    bgr.copyTo(square(cv::Rect(0, 0, bgr.cols, bgr.rows)));
    const cv::Mat blob = cv::dnn::blobFromImage(
        square, 1.0 / 255.0, cv::Size(inputSize_, inputSize_),
        cv::Scalar(), true, false, CV_32F);
    if (blob.total() != inputCount_)
        throw std::runtime_error("Preprocessed input size does not match the TensorRT engine");

    const float* inputFloats = blob.ptr<float>();
    std::vector<__half> halfInput;
    if (inputType_ == nvinfer1::DataType::kFLOAT) {
        checkCuda(cudaMemcpyAsync(deviceInput_, inputFloats, inputBytes_,
                                  cudaMemcpyHostToDevice, stream_),
                  "cudaMemcpyAsync input");
    } else {
        halfInput.resize(inputCount_);
        std::transform(inputFloats, inputFloats + inputCount_, halfInput.begin(),
                       [] (float value) { return __float2half(value); });
        checkCuda(cudaMemcpyAsync(deviceInput_, halfInput.data(), inputBytes_,
                                  cudaMemcpyHostToDevice, stream_),
                  "cudaMemcpyAsync FP16 input");
    }

    if (!context_->enqueueV3(stream_))
        throw std::runtime_error("TensorRT enqueueV3 failed");
    checkCuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize inference");

    std::vector<float> outputFloats;
    std::vector<__half> outputHalfs;
    if (outputType_ == nvinfer1::DataType::kFLOAT) {
        outputFloats.resize(outputCount_);
        checkCuda(cudaMemcpy(outputFloats.data(), deviceOutput_, outputBytes_,
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy output");
    } else {
        outputHalfs.resize(outputCount_);
        checkCuda(cudaMemcpy(outputHalfs.data(), deviceOutput_, outputBytes_,
                             cudaMemcpyDeviceToHost),
                  "cudaMemcpy FP16 output");
    }

    const bool channelsFirst = outputDims_.d[1] < outputDims_.d[2];
    const int featureCount = channelsFirst ? outputDims_.d[1] : outputDims_.d[2];
    const int candidateCount = channelsFirst ? outputDims_.d[2] : outputDims_.d[1];
    if (featureCount < 5)
        throw std::runtime_error("YOLO output has too few features");

    const auto outputValue = [&](std::size_t index) {
        return outputType_ == nvinfer1::DataType::kFLOAT
            ? outputFloats[index]
            : __half2float(outputHalfs[index]);
    };
    const auto valueAt = [&](int candidate, int feature) {
        const std::size_t index = channelsFirst
            ? static_cast<std::size_t>(feature) * candidateCount + candidate
            : static_cast<std::size_t>(candidate) * featureCount + feature;
        return outputValue(index);
    };

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    for (int i = 0; i < candidateCount; ++i) {
        int classId = 0;
        float confidence = valueAt(i, 4);
        for (int feature = 5; feature < featureCount; ++feature) {
            const float score = valueAt(i, feature);
            if (score > confidence) {
                confidence = score;
                classId = feature - 4;
            }
        }
        if (confidence < confThreshold_)
            continue;

        const float centerX = valueAt(i, 0);
        const float centerY = valueAt(i, 1);
        const float width = valueAt(i, 2);
        const float height = valueAt(i, 3);
        const float scale = static_cast<float>(side) / inputSize_;
        boxes.emplace_back(
            static_cast<int>((centerX - width / 2.0f) * scale),
            static_cast<int>((centerY - height / 2.0f) * scale),
            static_cast<int>(width * scale),
            static_cast<int>(height * scale));
        scores.push_back(confidence);
        classIds.push_back(classId);
    }

    std::vector<int> kept;
    cv::dnn::NMSBoxes(boxes, scores, confThreshold_, nmsThreshold_, kept);

    std::vector<Detection> detections;
    detections.reserve(kept.size());
    const cv::Rect imageBounds(0, 0, bgr.cols, bgr.rows);
    for (int index : kept) {
        const cv::Rect clippedBox = boxes[index] & imageBounds;
        if (!clippedBox.empty())
            detections.push_back({classIds[index], scores[index], clippedBox});
    }
    return detections;
}
