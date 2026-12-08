#include "yolo_onnx_detector.h"

#include <algorithm>
#include <stdexcept>

YoloOnnxDetector::YoloOnnxDetector(const std::string& onnxPath, int inputSize,
                                   float confThreshold, float nmsThreshold)
    : net_(cv::dnn::readNetFromONNX(onnxPath))
    , inputSize_(inputSize)
    , confThreshold_(confThreshold)
    , nmsThreshold_(nmsThreshold)
{
    if (inputSize_ <= 0)
        throw std::invalid_argument("YOLO input size must be positive");
    if (confThreshold_ < 0.0f || confThreshold_ > 1.0f)
        throw std::invalid_argument("YOLO confidence threshold must be between 0 and 1");
    if (nmsThreshold_ < 0.0f || nmsThreshold_ > 1.0f)
        throw std::invalid_argument("YOLO NMS threshold must be between 0 and 1");

    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

std::vector<Detection> YoloOnnxDetector::detect(const cv::Mat& bgr)
{
    if (bgr.empty())
        throw std::invalid_argument("Cannot detect objects in an empty image");
    if (bgr.type() != CV_8UC3)
        throw std::invalid_argument("YOLO expects an 8-bit, 3-channel BGR image");

    const int side = std::max(bgr.cols, bgr.rows);
    cv::Mat square = cv::Mat::zeros(side, side, CV_8UC3);
    bgr.copyTo(square(cv::Rect(0, 0, bgr.cols, bgr.rows)));

    const cv::Mat blob = cv::dnn::blobFromImage(
        square, 1.0 / 255.0, cv::Size(inputSize_, inputSize_),
        cv::Scalar(), true, false);
    net_.setInput(blob);
    const cv::Mat output = net_.forward();
    if (output.dims != 3 || output.size[0] != 1 || output.size[1] < 5 || output.size[2] <= 0)
        throw std::runtime_error("Unexpected YOLOv8 output shape");

    const int dimensions = output.size[1];
    const int candidateCount = output.size[2];
    const cv::Mat predictions =
        cv::Mat(dimensions, candidateCount, CV_32F, const_cast<float*>(output.ptr<float>())).t();
    const float scale = static_cast<float>(side) / inputSize_;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> classIds;
    for (int i = 0; i < candidateCount; ++i) {
        const float* row = predictions.ptr<float>(i);
        cv::Mat classScores(1, dimensions - 4, CV_32F, const_cast<float*>(row + 4));
        double score = 0.0;
        cv::Point classLocation;
        cv::minMaxLoc(classScores, nullptr, &score, nullptr, &classLocation);
        if (score < confThreshold_)
            continue;

        const float centerX = row[0];
        const float centerY = row[1];
        const float width = row[2];
        const float height = row[3];
        boxes.emplace_back(
            static_cast<int>((centerX - width / 2.0f) * scale),
            static_cast<int>((centerY - height / 2.0f) * scale),
            static_cast<int>(width * scale),
            static_cast<int>(height * scale));
        scores.push_back(static_cast<float>(score));
        classIds.push_back(classLocation.x);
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

void YoloOnnxDetector::setConfidenceThreshold(float threshold)
{
    if (threshold < 0.0f || threshold > 1.0f)
        throw std::invalid_argument("YOLO confidence threshold must be between 0 and 1");
    confThreshold_ = threshold;
}
