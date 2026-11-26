// 不依賴 Qt 的命令列測試工具：驗證偵測結果 + 量測延遲
// 用法：detect_cli <model.onnx|model.engine> <image> [coco.names] [output.jpg]
//   副檔名 .engine -> TensorRT 後端；其他 -> OpenCV DNN 後端

#include "dnn_detector.h"
#ifdef USE_TENSORRT
#include "trt_detector.h"
#endif
#include <opencv2/core/utility.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static bool endsWith(const std::string& s, const std::string& suffix)
{
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

static std::vector<std::string> loadClassNames(const std::string& path)
{
    std::vector<std::string> names;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line))
        if (!line.empty()) names.push_back(line);
    return names;
}

int main(int argc, char** argv)
{
    if (argc < 3) {
        std::cerr << "Usage: " << argv[0]
                  << " <model.onnx|model.engine> <image> [coco.names] [output.jpg]\n";
        return 1;
    }
    const std::string modelPath = argv[1];
    const std::string imagePath = argv[2];
    const std::vector<std::string> names = argc > 3 ? loadClassNames(argv[3]) : std::vector<std::string>{};
    const std::string outPath = argc > 4 ? argv[4] : "result.jpg";

    try {
        std::unique_ptr<IDetector> detector;
        std::string backend;
        if (endsWith(modelPath, ".engine")) {
#ifdef USE_TENSORRT
            detector = std::make_unique<TrtDetector>(modelPath);
            backend = "TensorRT";
#else
            std::cerr << "This build has no TensorRT support (USE_TENSORRT=OFF)\n";
            return 1;
#endif
        } else {
            detector = std::make_unique<DnnDetector>(modelPath);
            backend = "OpenCV DNN (CPU)";
        }

        cv::Mat img = cv::imread(imagePath);
        if (img.empty()) { std::cerr << "Cannot read image: " << imagePath << "\n"; return 1; }

        // 暖機：第一次推論包含初始化，不列入計時
        constexpr int kWarmup = 10, kRuns = 100;
        for (int i = 0; i < kWarmup; ++i) detector->detect(img);

        cv::TickMeter tm;
        std::vector<Detection> dets;
        for (int i = 0; i < kRuns; ++i) {
            tm.start();
            dets = detector->detect(img);
            tm.stop();
        }

        std::cout << "Backend: " << backend << "\n"
                  << "Image:   " << img.cols << "x" << img.rows << "\n"
                  << "Latency (pre+infer+post), avg of " << kRuns << " runs: "
                  << tm.getAvgTimeMilli() << " ms\n"
                  << "Detections: " << dets.size() << "\n";

        for (const auto& d : dets) {
            const std::string name = (d.classID >= 0 && d.classID < static_cast<int>(names.size()))
                                         ? names[d.classID] : std::to_string(d.classID);
            std::cout << "  " << name << " " << cv::format("%.3f", d.confidence)
                      << " box=[" << d.box.x << "," << d.box.y << ","
                      << d.box.width << "," << d.box.height << "]\n";
            cv::rectangle(img, d.box, cv::Scalar(0, 255, 0), 2);
            cv::putText(img, name + " " + cv::format("%.2f", d.confidence),
                        d.box.tl() + cv::Point(0, -5), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                        cv::Scalar(0, 255, 0), 1);
        }
        cv::imwrite(outPath, img);
        std::cout << "Saved: " << outPath << "\n";
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
