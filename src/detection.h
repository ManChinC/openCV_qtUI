#ifndef DETECTION_H
#define DETECTION_H

#include <opencv2/core.hpp>
#include <vector>

struct Detection {
    int classID;
    float confidence;
    cv::Rect box;
};

class IObjectDetector
{
public:
    virtual ~IObjectDetector() = default;
    virtual std::vector<Detection> detect(const cv::Mat& bgr) = 0;
    virtual void setConfidenceThreshold(float threshold) = 0;
};

#endif // DETECTION_H
