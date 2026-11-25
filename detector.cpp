#include "detector.h"
#include <algorithm>


Detector::Detector(const std::string & onnxPath, int inputSize,
                        float confThreshold, float nmsThreshold)
    : net_(cv::dnn::readNetFromONNX(onnxPath)), inputSize_(inputSize),confThreshold_(confThreshold),nmsThreshold_(nmsThreshold)

{
    net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

std::vector<Detection> Detector::detect(const cv::Mat& bgr)
{
    // maintain the shape of square
    const int side = std::max(bgr.cols, bgr.rows);
    cv::Mat square = cv::Mat::zeros(side, side, CV_8UC3);
    bgr.copyTo(square(cv::Rect(0,0,bgr.cols,bgr.rows)));
    cv::Mat blob = cv::dnn::blobFromImage(square, 1.0 / 255.0,
                                              cv::Size(inputSize_, inputSize_),
                                              cv::Scalar(), /*swapRB=*/true, /*crop=*/false);
    net_.setInput(blob);
    cv::Mat out = net_.forward();   // [1, 4+C, N]

    const int dims = out.size[1];
    const int n = out.size[2];
    cv::Mat preds = cv::Mat(dims, n, CV_32F, out.ptr<float>()).t();  // transform to [N, 4+C]
    const float scale = static_cast<float>(side)/inputSize_;

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> ids;

    for (int i=0; i<n; ++i){
        const float* row = preds.ptr<float>(i);
        cv::Mat clsScores(1, dims-4, CV_32F, const_cast<float*>(row+4));
        double maxScore;
        cv::Point maxLoc;
        cv::minMaxLoc(clsScores, nullptr, &maxScore, nullptr, &maxLoc);
        if (maxScore< confThreshold_) continue;

        const float cx = row[0], cy = row[1], w = row[2], h = row[3];
        boxes.emplace_back(static_cast<int>((cx-w/2)*scale),
                            static_cast<int>((cy-h/2)*scale),
                            static_cast<int>(w*scale),
                           static_cast<int>(h*scale));
        scores.push_back(static_cast<float>(maxScore));
        ids.push_back(maxLoc.x);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, scores, confThreshold_, nmsThreshold_, keep);

    std::vector<Detection> result;
    for (int k : keep) result.push_back({ids[k], scores[k], boxes[k]});
    return result;
}