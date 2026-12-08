#ifndef DETECTION_H
#define DETECTION_H

#include <opencv2/core.hpp>
#include <cstdint>
#include <optional>
#include <vector>

struct Detection {
    int classID;
    float confidence;
    cv::Rect box;
    std::optional<std::uint64_t> objectId;
    std::vector<cv::Point> trajectory;
    std::vector<float> featureVector;
};

class IObjectDetector
{
public:
    virtual ~IObjectDetector() = default;
    virtual std::vector<Detection> detect(const cv::Mat& bgr) = 0;
    virtual void setConfidenceThreshold(float threshold) = 0;
};

#endif // DETECTION_H
