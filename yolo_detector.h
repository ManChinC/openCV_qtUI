#ifndef YOLO_DETECTOR_H
#define YOLO_DETECTOR_H

#include "detector.h"

#include <opencv2/dnn.hpp>

class YoloDetector
{
public:
    explicit YoloDetector(const std::string& onnxPath, int inputSize = 640,
                          float confThreshold = 0.25f, float nmsThreshold = 0.45f);

    std::vector<Detection> detect(const cv::Mat& bgr);

private:
    cv::dnn::Net net_;
    int inputSize_;
    float confThreshold_;
    float nmsThreshold_;
};

#endif // YOLO_DETECTOR_H
