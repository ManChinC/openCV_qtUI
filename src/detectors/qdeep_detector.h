#ifndef QDEEP_DETECTOR_H
#define QDEEP_DETECTOR_H

#include "object_detector.h"

#include <QDEEP.H>

#include <string>

class QDeepDetector final : public IObjectDetector
{
public:
    explicit QDeepDetector(const std::string& configPath, float confThreshold = 0.25f);
    ~QDeepDetector() override;

    QDeepDetector(const QDeepDetector&) = delete;
    QDeepDetector& operator=(const QDeepDetector&) = delete;

    std::vector<Detection> detect(const cv::Mat& bgr) override;

private:
    PVOID detector_ = nullptr;
    float confThreshold_;
};

#endif // QDEEP_DETECTOR_H
