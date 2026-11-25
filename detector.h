#ifndef DETECTOR_H
#define DETECTOR_H
#include <opencv2/dnn.hpp>
#include <string>
#include <vector>

struct Detection {
    int classID;
    float confidence;
    cv::Rect box;
};

class Detector
{
public:
    explicit Detector(const std::string& onnxPath, int inputSize = 640,
                    float confThreshold = 0.25f, float nmsThreshold = 0.45f);
    std::vector<Detection> detect(const cv::Mat& bgr);

private:
    cv::dnn::Net net_;
    int inputSize_;
    float confThreshold_;
    float nmsThreshold_;
};

#endif // DETECTOR_H
