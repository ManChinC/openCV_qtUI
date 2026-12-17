#include "tensorrt_engine_builder.h"

#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace
{
class BuilderLogger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, nvinfer1::AsciiChar const * message) noexcept override
    {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TensorRT builder] " << message << '\n';
    }
};
}

void buildTensorRTEngine(const std::string& onnxPath, const std::string& enginePath)
{
    if (!std::filesystem::is_regular_file(onnxPath))
        throw std::runtime_error("ONNX model file does not exist: " + onnxPath);

    BuilderLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));//config->setFlag(BuilderFlag::kFP16);
    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig()); 
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    std::unique_ptr<nvonnxparser::IParser> parser(
        nvonnxparser::createParser(*network, logger));

    if (!parser->parseFromFile(onnxPath.c_str(),
                               static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING)))
        throw std::runtime_error("Failed to parse ONNX model: " + onnxPath);

    if (network->getNbInputs() != 1)
        throw std::runtime_error("TensorRT model builder currently expects one input tensor");
    
    nvinfer1::ITensor* input = network->getInput(0);

    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);
    const nvinfer1::Dims& dims = input->getDimensions();
    if (dims.nbDims !=4)
        throw std::runtime_error("Expected  a 4-D image input tensor");
    
    bool isDynamic = false;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) isDynamic = true;
    }
    if (isDynamic) {
        // 用 channel=3 的位置判斷版型
        int hIdx = 0, wIdx = 0;
        if (dims.d[3] == 3)      { hIdx = 1; wIdx = 2; }   // NHWC
        else if (dims.d[1] == 3) { hIdx = 2; wIdx = 3; }   // NCHW
        else
            throw std::runtime_error("Cannot tell NHWC from NCHW: channel dimension is not 3");

        nvinfer1::Dims minD = dims, optD = dims, maxD = dims;
        for (int i = 0; i < dims.nbDims; ++i) {
            if (dims.d[i] == -1)                      // 動態維度先給 1，下面再把 H、W 覆蓋掉
                minD.d[i] = optD.d[i] = maxD.d[i] = 1;
        }

        auto setHW = [&](nvinfer1::Dims& d, int h, int w) {
            if (dims.d[hIdx] == -1) d.d[hIdx] = h;
            if (dims.d[wIdx] == -1) d.d[wIdx] = w;
        };
        setHW(minD,   32,   32);
        setHW(optD,  480,  640);
        setHW(maxD, 1080, 1920);

        // 動態 batch
        if (dims.d[0] == -1) {
            minD.d[0] = 1;
            optD.d[0] = 1;   
            maxD.d[0] = 4;   
        }


        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        const char* name = input->getName();
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMIN, minD);
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kOPT, optD);
        profile->setDimensions(name, nvinfer1::OptProfileSelector::kMAX, maxD);

        if (!profile->isValid())
            throw std::runtime_error("Invalid TensorRT optimization profile");
        config->addOptimizationProfile(profile);
    }


    //Model serialization and saving to file
    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    const std::filesystem::path target(enginePath);
    if (!serialized)
        throw std::runtime_error("TensorRT failed to build the engine for: " + onnxPath);
    std::error_code error;

    //先寫到暫存檔enginePath + '.tmp'，再rename到enginePath，避免多執行緒同時寫入造成檔案毀損
    const std::filesystem::path temporary(enginePath + ".tmp");
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file)
            throw std::runtime_error("Cannot create TensorRT engine file: "
                                     + temporary.string());
        file.write(static_cast<const char*>(serialized->data()),
                   static_cast<std::streamsize>(serialized->size()));
        file.flush();
        if (!file) {
            file.close();
            std::filesystem::remove(temporary, error);
            throw std::runtime_error("Failed to write TensorRT engine file: "
                                     + temporary.string());
        }
    }
    std::filesystem::rename(temporary, target, error);
}
