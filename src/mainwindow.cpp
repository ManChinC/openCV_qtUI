#include "mainwindow.h"

#include "detectors/qdeep_detector.h"
#include "detectors/yolo_onnx_detector.h"
#include "ui_mainwindow.h"

#include <QCoreApplication>
#include <QFileDialog>
#include <QMessageBox>
#include <algorithm>
#include <chrono>
#include <exception>
#include <fstream>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

static std::vector<std::string> loadClassNames(const std::string& path)
{
    std::ifstream file(path);
    if (!file)
        throw std::runtime_error("Cannot open class names file: " + path);

    std::vector<std::string> names;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty())
            names.push_back(line);
    }
    return names;
}

static QImage matToQImage(const cv::Mat& bgr)
{
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                  QImage::Format_RGB888).copy();
}

static cv::Mat makeDetectionPanel(const cv::Mat& image,
                                  const std::vector<Detection>& detections,
                                  const std::vector<std::string>& classNames,
                                  const std::string& title,
                                  const cv::Scalar& color)
{
    cv::Mat annotated = image.clone();
    for (const auto& detection : detections) {
        const std::string name =
            detection.classID >= 0 && detection.classID < static_cast<int>(classNames.size())
                ? classNames[detection.classID]
                : std::to_string(detection.classID);
        const std::string label = name + " " + cv::format("%.2f", detection.confidence);
        cv::rectangle(annotated, detection.box, color, 2);
        cv::putText(annotated, label,
                    cv::Point(detection.box.x, std::max(15, detection.box.y - 5)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 1);
    }

    cv::Mat panel;
    cv::copyMakeBorder(annotated, panel, 36, 0, 0, 0, cv::BORDER_CONSTANT,
                       cv::Scalar(40, 40, 40));
    cv::putText(panel, title, cv::Point(10, 25), cv::FONT_HERSHEY_SIMPLEX,
                0.7, cv::Scalar(255, 255, 255), 2);
    return panel;
}

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
{
    ui->setupUi(this);

    const QString dir = QCoreApplication::applicationDirPath();
    try {
        qdeepDetector_ = std::make_unique<QDeepDetector>(
            (dir + "/QDEEP.OD.TINY.PERSON.V10N.CFG").toStdString());
        yoloDetector_ = std::make_unique<YoloOnnxDetector>(
            (dir + "/yolov8n.onnx").toStdString());
        yoloClassNames_ = loadClassNames((dir + "/coco.names").toStdString());
    } catch (const std::exception& e) {
        qdeepDetector_.reset();
        yoloDetector_.reset();
        QMessageBox::critical(this, "模型載入失敗", QString::fromStdString(e.what()));
    }
}

MainWindow::~MainWindow()
{
    delete ui;
}

void MainWindow::on_openButton_clicked()
{
    if (!qdeepDetector_ || !yoloDetector_) {
        QMessageBox::warning(this, "Error", "至少一個模型沒有載入成功");
        return;
    }

    const QString path = QFileDialog::getOpenFileName(
        this, "Open the images", QString(), "Images (*.png *.jpg *.jpeg *.bmp)");
    if (path.isEmpty())
        return;

    cv::Mat img = cv::imread(path.toStdString());
    if (img.empty()) {
        QMessageBox::warning(this, "Error", "Failed to read image.");
        return;
    }

    std::vector<Detection> yoloDetections;
    std::vector<Detection> qdeepDetections;
    double yoloElapsedMs = 0.0;
    double qdeepElapsedMs = 0.0;
    try {
        const auto yoloStart = std::chrono::steady_clock::now();
        yoloDetections = yoloDetector_->detect(img);
        yoloElapsedMs = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - yoloStart).count();

        const auto qdeepStart = std::chrono::steady_clock::now();
        qdeepDetections = qdeepDetector_->detect(img);
        qdeepElapsedMs = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - qdeepStart).count();
    } catch (const std::exception& e) {
        QMessageBox::critical(this, "推論失敗", QString::fromStdString(e.what()));
        return;
    }

    const double yoloFps = yoloElapsedMs > 0.0 ? 1000.0 / yoloElapsedMs : 0.0;
    const double qdeepFps = qdeepElapsedMs > 0.0 ? 1000.0 / qdeepElapsedMs : 0.0;
    const cv::Mat yoloPanel = makeDetectionPanel(
        img, yoloDetections, yoloClassNames_,
        cv::format("YOLOv8n | %.2f ms | %.1f FPS", yoloElapsedMs, yoloFps),
        cv::Scalar(255, 100, 0));
    const cv::Mat qdeepPanel = makeDetectionPanel(
        img, qdeepDetections, {"person"},
        cv::format("QDEEP | %.2f ms | %.1f FPS", qdeepElapsedMs, qdeepFps),
        cv::Scalar(0, 220, 0));
    cv::Mat comparison;
    cv::hconcat(yoloPanel, qdeepPanel, comparison);

    ui->imageLabel->setPixmap(QPixmap::fromImage(matToQImage(comparison))
                                  .scaled(ui->imageLabel->size(), Qt::KeepAspectRatio,
                                          Qt::SmoothTransformation));
}
