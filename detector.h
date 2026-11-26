#ifndef DETECTOR_H
#define DETECTOR_H

#include <opencv2/core.hpp>
#include <string>
#include <vector>

#include <QDEEP.H>

struct Detection {
    int classID;
    float confidence;
    cv::Rect box;
};

class Detector
{
public:
    explicit Detector(const std::string& configPath, float confThreshold = 0.25f);
    ~Detector();

    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    std::vector<Detection> detect(const cv::Mat& bgr);

private:
    PVOID detector_ = nullptr;
    float confThreshold_;
};

#endif // DETECTOR_H
