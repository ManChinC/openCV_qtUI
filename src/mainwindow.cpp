#include "mainwindow.h"

#include "detectors/qdeep_detector.h"
#include "detectors/tensorRT_detector.h"
#include "detectors/yolo_onnx_detector.h"
#include "ui_mainwindow.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QMessageBox>
#include <QStringList>

#include <algorithm>
#include <chrono>
#include <exception>
#include <fstream>
#include <functional>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace
{
std::vector<std::string> loadClassNames(const std::string& path)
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

QImage matToQImage(const cv::Mat& bgr)
{
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                  QImage::Format_RGB888).copy();
}

cv::Mat makeDetectionPanel(const cv::Mat& image,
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
}

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
{
    ui->setupUi(this);
    connect(ui->confidenceSlider, &QSlider::valueChanged, this, [this](int value) {
        ui->confidenceValueLabel->setText(QString::number(value / 100.0, 'f', 2));
    });

    const QString modelsPath = QDir(QCoreApplication::applicationDirPath())
                                   .absoluteFilePath("../models");
    const QDir modelsDirectory(modelsPath);
    const QStringList engineFiles =
        modelsDirectory.entryList({"*.engine"}, QDir::Files, QDir::Name);
    for (const QString& engineFile : engineFiles) {
        ui->tensorRTEngineComboBox->addItem(
            engineFile, modelsDirectory.absoluteFilePath(engineFile));
    }

    const bool hasTensorRTEngines = !engineFiles.isEmpty();
    ui->tensorRTCheckBox->setEnabled(hasTensorRTEngines);
    ui->tensorRTEngineComboBox->setEnabled(
        hasTensorRTEngines && ui->tensorRTCheckBox->isChecked());
    ui->tensorRTCheckBox->setToolTip(
        hasTensorRTEngines ? QString()
                           : "No .engine files found in the models directory.");
    connect(ui->tensorRTCheckBox, &QCheckBox::toggled,
            ui->tensorRTEngineComboBox, &QComboBox::setEnabled);

    const QString namesPath =
        QCoreApplication::applicationDirPath() + "/coco.names";
    try {
        yoloClassNames_ = loadClassNames(namesPath.toStdString());
    } catch (const std::exception& e) {
        QMessageBox::warning(this, "Class names unavailable", QString::fromStdString(e.what()));
    }
}

MainWindow::~MainWindow()
{
    delete ui;
}

void MainWindow::on_openButton_clicked()
{
    const bool useYolo = ui->yoloCheckBox->isChecked();
    const bool useQdeep = ui->qdeepCheckBox->isChecked();
    const bool useTensorRT = ui->tensorRTCheckBox->isChecked();
    if (!useYolo && !useQdeep && !useTensorRT) {
        QMessageBox::warning(this, "No model selected", "Select at least one model.");
        return;
    }
    const QString tensorRTEnginePath =
        ui->tensorRTEngineComboBox->currentData().toString();
    if (useTensorRT && tensorRTEnginePath.isEmpty()) {
        QMessageBox::warning(this, "TensorRT engine required",
                             "No TensorRT .engine file was found in the models directory.");
        return;
    }

    const QString path = QFileDialog::getOpenFileName(
        this, "Open an image", QString(), "Images (*.png *.jpg *.jpeg *.bmp)");
    if (path.isEmpty())
        return;

    const cv::Mat image = cv::imread(path.toStdString());
    if (image.empty()) {
        QMessageBox::warning(this, "Image error", "Failed to read the selected image.");
        return;
    }

    const float confidenceThreshold = ui->confidenceSlider->value() / 100.0f;
    std::vector<cv::Mat> panels;
    QStringList errors;
    const auto runModel =
        [&](bool selected, std::unique_ptr<IObjectDetector>& detector,
            const QString& name, const std::vector<std::string>& classNames,
            const cv::Scalar& color,
            const std::function<std::unique_ptr<IObjectDetector>()>& createDetector) {
            if (!selected)
                return;

            try {
                if (!detector)
                    detector = createDetector();
                detector->setConfidenceThreshold(confidenceThreshold);

                const auto start = std::chrono::steady_clock::now();
                const std::vector<Detection> detections = detector->detect(image);
                const double elapsedMs = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - start).count();
                const double fps = elapsedMs > 0.0 ? 1000.0 / elapsedMs : 0.0;
                panels.push_back(makeDetectionPanel(
                    image, detections, classNames,
                    cv::format("%s | %.2f ms | %.1f FPS",
                               name.toStdString().c_str(), elapsedMs, fps),
                    color));
            } catch (const std::exception& e) {
                errors.push_back(name + ": " + QString::fromStdString(e.what()));
            }
        };

    const QString appDir = QCoreApplication::applicationDirPath();
    const std::string qdeepConfig =
        (appDir + "/QDEEP.OD.TINY.PERSON.V10N.CFG").toStdString();
    const std::string onnxPath = (appDir + "/yolov8n.onnx").toStdString();
    const std::vector<std::string> personNames = {"person"};

    if (tensorRTDetector_ && tensorRTEngineLoadedPath_ != tensorRTEnginePath)
        tensorRTDetector_.reset();

    runModel(useYolo, yoloDetector_, "YOLOv8 ONNX", yoloClassNames_,
             cv::Scalar(255, 100, 0), [&]() -> std::unique_ptr<IObjectDetector> {
                 return std::make_unique<YoloOnnxDetector>(onnxPath);
             });
    runModel(useQdeep, qdeepDetector_, "QDEEP", personNames,
             cv::Scalar(0, 220, 0), [&]() -> std::unique_ptr<IObjectDetector> {
                 return std::make_unique<QDeepDetector>(qdeepConfig, confidenceThreshold);
             });
    runModel(useTensorRT, tensorRTDetector_, "TensorRT YOLOv8", yoloClassNames_,
             cv::Scalar(0, 180, 255), [&]() -> std::unique_ptr<IObjectDetector> {
                 auto detector = std::make_unique<TensorRTDetector>(
                     tensorRTEnginePath.toStdString());
                 tensorRTEngineLoadedPath_ = tensorRTEnginePath;
                 return detector;
             });

    if (panels.empty()) {
        QMessageBox::critical(this, "Detection failed", errors.join('\n'));
        return;
    }
    if (!errors.empty())
        QMessageBox::warning(this, "Some models failed", errors.join('\n'));

    cv::Mat comparison;
    cv::hconcat(panels, comparison);
    ui->imageLabel->setPixmap(QPixmap::fromImage(matToQImage(comparison))
                                  .scaled(ui->imageLabel->size(), Qt::KeepAspectRatio,
                                          Qt::SmoothTransformation));
}
