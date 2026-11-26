#ifndef OBJECT_DETECTOR_H
#define OBJECT_DETECTOR_H

#include "detection.h"

#include <opencv2/core.hpp>
#include <vector>

class IObjectDetector
{
public:
    virtual ~IObjectDetector() = default;
    virtual std::vector<Detection> detect(const cv::Mat& bgr) = 0;
};

#endif // OBJECT_DETECTOR_H
