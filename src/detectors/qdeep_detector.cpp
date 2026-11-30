#include "qdeep_detector.h"

#include <iostream>
#include <stdexcept>

namespace
{
void checkQdeepResult(QRESULT result, const char* operation)
{
    if (result != QDEEP_RS_SUCCESSFUL) {
        throw std::runtime_error(std::string(operation) + " failed (QDEEP error "
                                 + std::to_string(static_cast<unsigned long>(result)) + ")");
    }
}
}

QDeepDetector::QDeepDetector(const std::string& configPath, float confThreshold)
    : confThreshold_(confThreshold)
{
    if (configPath.empty())
        throw std::invalid_argument("QDEEP config path must not be empty");
    if (confThreshold < 0.0f || confThreshold > 1.0f)
        throw std::invalid_argument("Confidence threshold must be between 0 and 1");

    std::string mutableConfigPath = configPath;
    std::cerr << "[QDEEP] CREATE begin" << std::endl;
    const QRESULT createResult = QDEEP_CREATE_OBJECT_DETECT(
        QDEEP_GPU_TYPE_DEFAULT, 0,
        QDEEP_OBJECT_DETECT_CONFIG_MODEL_CUSTOMIZED_LITE_NEW,
        mutableConfigPath.data(), &detector_,
        QDEEP_OBJECT_DETECT_FLAG_TRAJECTORY_TRACKING, nullptr);

    std::cerr << "[QDEEP] CREATE returned, result="
              << static_cast<unsigned long>(createResult)
              << ", detector=" << (detector_ ? "non-null" : "null") << std::endl;
    if (createResult != QDEEP_RS_SUCCESSFUL) {
        if (detector_) {
            const QRESULT cleanupResult = QDEEP_DESTROY_OBJECT_DETECT(detector_);
            detector_ = nullptr;
            if (cleanupResult != QDEEP_RS_SUCCESSFUL)
                std::cerr << "QDEEP_DESTROY_OBJECT_DETECT after failed CREATE failed "
                          << "(QDEEP error "
                          << static_cast<unsigned long>(cleanupResult) << ")\n";
        }
        checkQdeepResult(createResult, "QDEEP_CREATE_OBJECT_DETECT");
    }
    if (!detector_)
        throw std::runtime_error("QDEEP created an empty detector");

    const QRESULT thresholdResult =
        QDEEP_SET_OBJECT_DETECT_PROPERTY(detector_, confThreshold_);
    if (thresholdResult != QDEEP_RS_SUCCESSFUL) {
        QDEEP_DESTROY_OBJECT_DETECT(detector_);
        detector_ = nullptr;
        checkQdeepResult(thresholdResult, "QDEEP_SET_OBJECT_DETECT_PROPERTY");
    }

    std::cerr << "[QDEEP] START begin" << std::endl;
    const QRESULT startResult = QDEEP_START_OBJECT_DETECT(detector_);
    std::cerr << "[QDEEP] START returned, result="
              << static_cast<unsigned long>(startResult) << std::endl;
    if (startResult != QDEEP_RS_SUCCESSFUL) {
        QDEEP_DESTROY_OBJECT_DETECT(detector_);
        detector_ = nullptr;
        checkQdeepResult(startResult, "QDEEP_START_OBJECT_DETECT");
    }
    started_ = true;
}

QDeepDetector::~QDeepDetector()
{
    if (!detector_)
        return;

    if (started_) {
        const QRESULT stopResult = QDEEP_STOP_OBJECT_DETECT(detector_);
        if (stopResult != QDEEP_RS_SUCCESSFUL)
            std::cerr << "QDEEP_STOP_OBJECT_DETECT failed (QDEEP error "
                      << static_cast<unsigned long>(stopResult) << ")\n";
    }

    const QRESULT destroyResult = QDEEP_DESTROY_OBJECT_DETECT(detector_);
    if (destroyResult != QDEEP_RS_SUCCESSFUL)
        std::cerr << "QDEEP_DESTROY_OBJECT_DETECT failed (QDEEP error "
                  << static_cast<unsigned long>(destroyResult) << ")\n";
    else
        std::cout << "QDEEP_DESTROY_OBJECT_DETECT succeeded" << std::endl;
}

std::vector<Detection> QDeepDetector::detect(const cv::Mat& bgr)
{
    if (bgr.empty())
        throw std::invalid_argument("Cannot detect objects in an empty image");
    if (bgr.type() != CV_8UC3)
        throw std::invalid_argument("QDEEP expects an 8-bit, 3-channel BGR image");

    const cv::Mat input = bgr.isContinuous() ? bgr : bgr.clone();
    constexpr ULONG maxDetections = 256;
    std::vector<QDEEP_OBJECT_DETECT_BOUNDING_BOX> objects(maxDetections);
    ULONG objectCount = maxDetections;
    checkQdeepResult(
        QDEEP_SET_VIDEO_OBJECT_DETECT_UNCOMPRESSION_BUFFER(
            detector_, QDEEP_COLORSPACE_TYPE_BGR24,
            static_cast<ULONG>(input.cols), static_cast<ULONG>(input.rows),
            input.data, static_cast<ULONG>(input.total() * input.elemSize()),
            objects.data(), &objectCount,
            QDEEP_OBJECT_DETECT_FLAG_TRAJECTORY_TRACKING),
        "QDEEP_SET_VIDEO_OBJECT_DETECT_UNCOMPRESSION_BUFFER");
    if (objectCount > maxDetections)
        throw std::runtime_error("QDEEP returned more detections than the output buffer can hold");

    std::vector<Detection> result;
    result.reserve(objectCount);
    const cv::Rect imageBounds(0, 0, input.cols, input.rows);
    for (ULONG i = 0; i < objectCount; ++i) {
        const auto& object = objects[i];
        const cv::Rect box(static_cast<int>(object.nX), static_cast<int>(object.nY),
                           static_cast<int>(object.nWidth), static_cast<int>(object.nHeight));
        const cv::Rect clippedBox = box & imageBounds;
        if (clippedBox.empty())
            continue;
        result.push_back({static_cast<int>(object.nClassID), object.fProbability, clippedBox});
    }
    return result;
}

void QDeepDetector::setConfidenceThreshold(float threshold)
{
    if (threshold < 0.0f || threshold > 1.0f)
        throw std::invalid_argument("Confidence threshold must be between 0 and 1");
    if (!detector_)
        throw std::runtime_error("Cannot set QDEEP threshold without a detector");

    checkQdeepResult(QDEEP_SET_OBJECT_DETECT_PROPERTY(detector_, threshold),
                     "QDEEP_SET_OBJECT_DETECT_PROPERTY");
    confThreshold_ = threshold;
}
