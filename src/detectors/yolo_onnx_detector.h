#ifndef YOLO_ONNX_DETECTOR_H
#define YOLO_ONNX_DETECTOR_H

#include "object_detector.h"

#include <opencv2/dnn.hpp>

class YoloOnnxDetector final : public IObjectDetector
{
public:
    explicit YoloOnnxDetector(const std::string& onnxPath, int inputSize = 640,
                              float confThreshold = 0.25f, float nmsThreshold = 0.45f);

    std::vector<Detection> detect(const cv::Mat& bgr) override;

private:
    cv::dnn::Net net_;
    int inputSize_;
    float confThreshold_;
    float nmsThreshold_;
};

#endif // YOLO_ONNX_DETECTOR_H
