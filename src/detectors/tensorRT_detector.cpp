#include "tensorRT_detector.h"

#include <cuda_fp16.h>
#include <opencv2/dnn.hpp>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace
{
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
    std::vector<char> data(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    if (!file.read(data.data(), size))
        throw std::runtime_error("Cannot read TensorRT engine: " + path);
    return data;
}

std::size_t tensorVolume(const nvinfer1::Dims& dims, const char* tensorName)
//將tensorRT tensor各維度相乘，得到元素總數; 可利用此volume計算配置記憶體與input/output buffer大小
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
    case nvinfer1::DataType::kUINT8:
        return sizeof(std::uint8_t);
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
        runtime_ = std::unique_ptr<nvinfer1::IRuntime>(nvinfer1::createInferRuntime(logger_));
        engine_ = std::unique_ptr<nvinfer1::ICudaEngine>(runtime_->deserializeCudaEngine(plan.data(), plan.size())) ;
        context_ = std::unique_ptr<nvinfer1::IExecutionContext>(engine_->createExecutionContext());

        if (engine_->getNbIOTensors() != 2)
            throw std::runtime_error("Expected one input and one output tensor");

        const char* inputName = nullptr;
        const char* outputName = nullptr;
        for (int i = 0; i < engine_->getNbIOTensors(); ++i) {
            const char* name = engine_->getIOTensorName(i);
            const auto mode = engine_->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT)
                inputName = name;
            else if (mode == nvinfer1::TensorIOMode::kOUTPUT)
                outputName = name;
        }
        if (!inputName || !outputName)
            throw std::runtime_error("Could not identify YOLO input and output tensors");


        inputName_ = inputName;
        outputName_ = outputName;
        inputType_ = engine_->getTensorDataType(inputName);
        outputType_ = engine_->getTensorDataType(outputName);

        const nvinfer1::Dims engineInputDims = engine_->getTensorShape(inputName);
        if (engineInputDims.nbDims != 4)
            throw std::runtime_error("Expected a 4-D input tensor");

        hasDynamicInputDimension_ = false;
        for (int i = 0; i < engineInputDims.nbDims; ++i) {
            if (engineInputDims.d[i] == -1)
                hasDynamicInputDimension_ = true;
        }

        // uint8 + channel 在最後 (NHWC) => 前處理已併入 engine，輸入是原始 BGR 影像
        bool isUint8      = (inputType_ == nvinfer1::DataType::kUINT8); 
        bool lastDimIs3   = (engineInputDims.d[3] == 3);               
        bool secondNotIs3 = (engineInputDims.d[1] != 3);                

        embeddedPreprocess_ = isUint8 && lastDimIs3 && secondNotIs3;
        if (embeddedPreprocess_) {
            if (hasDynamicInputDimension_) {
                minInputDims_ = engine_->getProfileShape(
                    inputName, 0, nvinfer1::OptProfileSelector::kMIN);
                maxInputDims_ = engine_->getProfileShape(
                    inputName, 0, nvinfer1::OptProfileSelector::kMAX);
            } else {
                minInputDims_ = maxInputDims_ = engineInputDims;
            }
            // detect() 一次只處理一張，batch 範圍必須包含 1
            if (minInputDims_.d[0] > 1 || maxInputDims_.d[0] < 1)
                throw std::runtime_error("Engine batch range does not include 1");

            // buffer 只配一次，所以照 MAX 配；每幀再用 setInputShape 指定實際大小
            const nvinfer1::Dims4 maxShape{1, maxInputDims_.d[1], maxInputDims_.d[2], 3};
            
            if (hasDynamicInputDimension_
                && !context_->setInputShape(inputName, maxShape))
                throw std::runtime_error("Could not set the maximum TensorRT input shape");
            inputCount_ = tensorVolume(maxShape, inputName);
        } else {
            if (inputType_ != nvinfer1::DataType::kFLOAT
                && inputType_ != nvinfer1::DataType::kHALF)
                throw std::runtime_error("Engine without embedded preprocessing needs a float or half input");

            nvinfer1::Dims requestedInputDims{};
            requestedInputDims.nbDims = 4;
            requestedInputDims.d[0] = 1;
            requestedInputDims.d[1] = 3;
            requestedInputDims.d[2] = inputSize_;
            requestedInputDims.d[3] = inputSize_;
            for (int i = 0; i < requestedInputDims.nbDims; ++i) {
                if (engineInputDims.d[i] != -1
                    && engineInputDims.d[i] != requestedInputDims.d[i])
                    throw std::runtime_error("Engine input shape does not match 1x3xinputSizexinputSize");
            }
            if (hasDynamicInputDimension_
                && !context_->setInputShape(inputName, requestedInputDims))
                throw std::runtime_error("Could not set the TensorRT input shape");

            const nvinfer1::Dims resolvedInputDims =
                context_->getTensorShape(inputName);
            inputCount_ = tensorVolume(resolvedInputDims, inputName);
            if (inputCount_ != static_cast<std::size_t>(3) * inputSize_ * inputSize_)
                throw std::runtime_error("Resolved TensorRT input shape is not 1x3xSxS");
        }

        outputDims_ = context_->getTensorShape(outputName);
        // buffer allocation 可以直接抓buffer size
        if (outputDims_.nbDims != 3 || outputDims_.d[0] != 1)
            throw std::runtime_error("Expected YOLO output dimensions [1, features, candidates]");
        outputCount_ = tensorVolume(outputDims_, outputName);

        inputBytes_ = inputCount_ * elementSize(inputType_, inputName);
        outputBytes_ = outputCount_ * elementSize(outputType_, outputName);
        // 配記憶體 allocation memory 
        if (cudaMalloc(&deviceInput_, inputBytes_) != cudaSuccess
            || cudaMalloc(&deviceOutput_, outputBytes_) != cudaSuccess
            || cudaStreamCreate(&stream_) != cudaSuccess)
            throw std::runtime_error("CUDA buffer or stream allocation failed");

        if (!context_->setTensorAddress(inputName, deviceInput_)
            || !context_->setTensorAddress(outputName, deviceOutput_))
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
    
    cv::Mat padded;
    const int side = std::max(bgr.cols, bgr.rows);
    if (embeddedPreprocess_){
        const int h = static_cast<int>(std::ceil(bgr.rows / 32.0)) * 32;
        const int w = static_cast<int>(std::ceil(bgr.cols /32.0)) * 32;
        
        if (h < minInputDims_.d[1] || h > maxInputDims_.d[1]
            || w < minInputDims_.d[2] || w > maxInputDims_.d[2])
            throw std::invalid_argument("Image size is outside the engine's supported range");
       
        if (hasDynamicInputDimension_
            && !context_->setInputShape(inputName_, nvinfer1::Dims4{1, h, w, 3}))
            throw std::runtime_error("Could not set the TensorRT input shape");

        cv::copyMakeBorder(bgr, padded, 0, h - bgr.rows, 0, w - bgr.cols,
                           cv::BORDER_CONSTANT | cv::BORDER_ISOLATED, cv::Scalar());
        cudaMemcpyAsync(deviceInput_,  padded.data,
                        static_cast<std::size_t>(h) * w * 3,
                        cudaMemcpyHostToDevice, stream_);
    } else {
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
            cudaMemcpyAsync(deviceInput_, inputFloats, inputBytes_,
                                    cudaMemcpyHostToDevice, stream_);
        } else {
            halfInput.resize(inputCount_);
            std::transform(inputFloats, inputFloats + inputCount_, halfInput.begin(),
                        [] (float value) { return __float2half(value); });
            cudaMemcpyAsync(deviceInput_, halfInput.data(), inputBytes_,
                                    cudaMemcpyHostToDevice, stream_);
        }

    }

    if (!(*context_).enqueueV3(stream_)) // batching -> stream (多執行緒 and 多進程 cuda stream會遇到的問題)
        throw std::runtime_error("TensorRT enqueueV3 failed");
    cudaStreamSynchronize(stream_);
    
    const nvinfer1::Dims outDims = context_->getTensorShape(outputName_);
    const std::size_t count = tensorVolume(outDims, "output");
    const std::size_t bytes = count * elementSize(outputType_, "output");


    std::vector<float> outputFloats;
    std::vector<__half> outputHalfs; 
    if (outputType_ == nvinfer1::DataType::kFLOAT) {
        outputFloats.resize(count);
        cudaMemcpy(outputFloats.data(), deviceOutput_, bytes,
                             cudaMemcpyDeviceToHost);
    } else {
        outputHalfs.resize(outputCount_);
        cudaMemcpy(outputHalfs.data(), deviceOutput_, bytes,
                             cudaMemcpyDeviceToHost);
    }

    const bool channelsFirst = outputDims_.d[1] < outputDims_.d[2];
    const int featureCount = channelsFirst ? outputDims_.d[1] : outputDims_.d[2];
    const int candidateCount = channelsFirst ? outDims.d[2] : outDims.d[1];
    if (featureCount < 5)
        throw std::runtime_error("YOLO output has too few features");

    const auto outputValue = [&](std::size_t index) {
        return outputType_ == nvinfer1::DataType::kFLOAT
            ? outputFloats[index]
            : __half2float(outputHalfs[index]);
    };
    const auto valueAt = [&](int candidate, int feature) {
        const std::size_t index = channelsFirst
            ? static_cast<std::size_t>(feature) * candidateCount + candidate //代表順序上是 feature在前 candidate在後（1,84,8400）
            : static_cast<std::size_t>(candidate) * featureCount + feature; 
        return outputValue(index);
    };
    struct candidateBox { cv::Rect box; float score; int classId; };
    std::vector<candidateBox> dets;
    std::vector<float> classScores;
    classScores.reserve(featureCount - 4);
    const float scale =  embeddedPreprocess_ ? 1.0f: static_cast<float>(side) / inputSize_;

    for (int i = 0; i< candidateCount; ++i){
        classScores.clear();
        for (int feature = 4; feature< featureCount; ++feature)
            classScores.push_back(valueAt(i, feature));

        const auto maxIt = std::max_element(classScores.begin(), classScores.end());
        const float confidence = *maxIt;
        if (confidence < confThreshold_)
            continue;
        const int classId = static_cast<int>(std::distance(classScores.begin(), maxIt));

        const cv::Rect box(static_cast<int>((valueAt(i,0) - valueAt(i,2) / 2.0f) * scale),
                            static_cast<int>((valueAt(i,1) - valueAt(i,3) / 2.0f) * scale),
                            static_cast<int>(valueAt(i,2) * scale),
                            static_cast<int>(valueAt(i,3) * scale)); 

        dets.push_back({box, confidence, classId});
    }

    std::vector<cv::Rect> nmsBoxes;
    std::vector<float> nmsScores;
    nmsBoxes.reserve(dets.size());
    nmsScores.reserve(dets.size());
    for (const auto& det : dets){
        nmsBoxes.emplace_back(det.box);
        nmsScores.emplace_back(det.score);
    }
    std::vector<int> kept;
    cv::dnn::NMSBoxes(nmsBoxes, nmsScores, confThreshold_, nmsThreshold_, kept);

    std::vector<Detection> detections;
    detections.reserve(kept.size());
    const cv::Rect imageBounds(0, 0, bgr.cols, bgr.rows);
    for (int index : kept) {
        const auto& det = dets[static_cast<std::size_t>(index)];
        const cv::Rect clippedBox = det.box & imageBounds;
        if (!clippedBox.empty())
            detections.push_back({det.classId, det.score, clippedBox});
    }
    return detections;
}
