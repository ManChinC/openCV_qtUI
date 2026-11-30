#ifndef QDEEP_DETECTOR_H
#define QDEEP_DETECTOR_H

#include "detection.h"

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
    void setConfidenceThreshold(float threshold) override;

private:
    PVOID detector_ = nullptr;
    float confThreshold_;
    bool started_ = false;
};

#endif // QDEEP_DETECTOR_H
