#ifndef DETECTION_H
#define DETECTION_H

#include <opencv2/core.hpp>

struct Detection {
    int classID;
    float confidence;
    cv::Rect box;
};

#endif // DETECTION_H
