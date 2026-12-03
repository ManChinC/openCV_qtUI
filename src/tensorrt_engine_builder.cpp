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
    void log(Severity severity, const char* message) noexcept override
    {
        if (severity <= Severity::kWARNING)
            std::cerr << "[TensorRT builder] " << message << '\n';
    }
};

std::string parserErrors(const nvonnxparser::IParser& parser)
{
    std::ostringstream message;
    for (int32_t i = 0; i < parser.getNbErrors(); ++i) {
        const nvonnxparser::IParserError* error = parser.getError(i);
        if (error)
            message << "\n" << error->desc();
    }
    return message.str();
}

nvinfer1::Dims4 resolveInputDimensions(const nvinfer1::Dims& dimensions, int inputSize,
                                       const char* inputName)
{
    if (dimensions.nbDims != 4)
        throw std::runtime_error(std::string("Expected one NCHW input tensor: ") + inputName);

    const int expected[] = {1, 3, inputSize, inputSize};
    nvinfer1::Dims4 resolved{};
    for (int i = 0; i < 4; ++i) {
        if (dimensions.d[i] > 0 && dimensions.d[i] != expected[i])
            throw std::runtime_error(std::string("ONNX input dimensions do not match model "
                                                 "catalog inputSize: ") + inputName);
        if (dimensions.d[i] < -1)
            throw std::runtime_error(std::string("Unsupported ONNX input dimension: ")
                                     + inputName);
        if (dimensions.d[i] == 0)
            throw std::runtime_error(std::string("Invalid zero-sized ONNX input dimension: ")
                                     + inputName);
        resolved.d[i] = dimensions.d[i] == -1 ? expected[i] : dimensions.d[i];
    }
    return resolved;
}

void writeEngineAtomically(const nvinfer1::IHostMemory& serialized,
                           const std::string& enginePath)
{
    const std::filesystem::path target(enginePath);
    std::error_code error;
    if (!target.parent_path().empty())
        std::filesystem::create_directories(target.parent_path(), error);
    if (error)
        throw std::runtime_error("Cannot create engine directory: " + error.message());

    const std::filesystem::path temporary(enginePath + ".tmp");
    {
        std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
        if (!file)
            throw std::runtime_error("Cannot create TensorRT engine file: "
                                     + temporary.string());
        file.write(static_cast<const char*>(serialized.data()),
                   static_cast<std::streamsize>(serialized.size()));
        file.flush();
        if (!file) {
            file.close();
            std::filesystem::remove(temporary, error);
            throw std::runtime_error("Failed to write TensorRT engine file: "
                                     + temporary.string());
        }
    }

    std::filesystem::rename(temporary, target, error);
    if (error) {
        const std::string renameError = error.message();
        std::error_code cleanupError;
        std::filesystem::remove(temporary, cleanupError);
        throw std::runtime_error("Cannot finalize TensorRT engine file: " + renameError);
    }
}
}

void buildTensorRTEngine(const std::string& onnxPath, const std::string& enginePath,
                         int inputSize)
{
    if (inputSize <= 0)
        throw std::invalid_argument("TensorRT engine input size must be positive");
    if (!std::filesystem::is_regular_file(onnxPath))
        throw std::runtime_error("ONNX model file does not exist: " + onnxPath);

    BuilderLogger logger;
    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    if (!builder)
        throw std::runtime_error("Failed to create TensorRT builder");

    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network)
        throw std::runtime_error("Failed to create TensorRT network definition");

    std::unique_ptr<nvonnxparser::IParser> parser(
        nvonnxparser::createParser(*network, logger));
    if (!parser)
        throw std::runtime_error("Failed to create TensorRT ONNX parser");
    if (!parser->parseFromFile(onnxPath.c_str(),
                               static_cast<int32_t>(nvinfer1::ILogger::Severity::kWARNING)))
        throw std::runtime_error("Failed to parse ONNX model: " + onnxPath
                                 + parserErrors(*parser));

    if (network->getNbInputs() != 1)
        throw std::runtime_error("TensorRT model builder currently expects one input tensor");
    nvinfer1::ITensor* input = network->getInput(0);
    if (!input || !input->getName())
        throw std::runtime_error("TensorRT ONNX parser returned an unnamed input tensor");
    const nvinfer1::Dims4 resolvedDimensions =
        resolveInputDimensions(input->getDimensions(), inputSize, input->getName());

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config)
        throw std::runtime_error("Failed to create TensorRT builder configuration");
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 1ULL << 30);

    const nvinfer1::Dims& parsedDimensions = input->getDimensions();
    bool hasDynamicDimension = false;
    for (int i = 0; i < parsedDimensions.nbDims; ++i)
        hasDynamicDimension = hasDynamicDimension || parsedDimensions.d[i] == -1;
    if (hasDynamicDimension) {
        nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
        if (!profile)
            throw std::runtime_error("Failed to create TensorRT optimization profile");
        for (const auto selector : {nvinfer1::OptProfileSelector::kMIN,
                                    nvinfer1::OptProfileSelector::kOPT,
                                    nvinfer1::OptProfileSelector::kMAX}) {
            if (!profile->setDimensions(input->getName(), selector, resolvedDimensions))
                throw std::runtime_error("Failed to set dynamic TensorRT input dimensions");
        }
        if (config->addOptimizationProfile(profile) < 0)
            throw std::runtime_error("Failed to add TensorRT optimization profile");
    }

    std::unique_ptr<nvinfer1::IHostMemory> serialized(
        builder->buildSerializedNetwork(*network, *config));
    if (!serialized)
        throw std::runtime_error("TensorRT failed to build a serialized engine");
    if (serialized->size() == 0)
        throw std::runtime_error("TensorRT built an empty serialized engine");
    writeEngineAtomically(*serialized, enginePath);
}
