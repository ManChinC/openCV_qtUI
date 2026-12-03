#include "mainwindow.h"

#include "detectors/qdeep_detector.h"
#include "tensorrt_engine_builder.h"
#include "detectors/tensorRT_detector.h"
#include "detectors/yolo_onnx_detector.h"
#include "ui_mainwindow.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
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

    const QString appDirectory = QCoreApplication::applicationDirPath();
    try {
        modelCatalog_ = loadModelCatalog(appDirectory + "/model_catalog.json");
        for (const ModelCatalogEntry& model : modelCatalog_) {
            ui->modelComboBox->addItem(QString::fromStdString(model.displayName),
                                       QString::fromStdString(model.id));
        }
    } catch (const std::exception& e) {
        QMessageBox::warning(this, "Model catalog unavailable",
                             QString::fromStdString(e.what()));
    }

    const bool hasModels = !modelCatalog_.empty();
    if (!hasModels) {
        ui->yoloCheckBox->setChecked(false);
        ui->tensorRTCheckBox->setChecked(false);
    }
    ui->yoloCheckBox->setEnabled(hasModels);
    ui->tensorRTCheckBox->setEnabled(hasModels);
    ui->modelComboBox->setEnabled(hasModels);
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
    const QString selectedModelId = ui->modelComboBox->currentData().toString();
    const auto selectedModel = std::find_if(
        modelCatalog_.begin(), modelCatalog_.end(), [&](const ModelCatalogEntry& model) {
            return QString::fromStdString(model.id) == selectedModelId;
        });
    if ((useYolo || useTensorRT) && selectedModel == modelCatalog_.end()) {
        QMessageBox::warning(this, "No detection model available",
                             "Select a model from the model catalog.");
        return;
    }
    if ((useYolo || useTensorRT)
        && selectedModel->architecture != "yolov8_detect") {
        QMessageBox::warning(this, "Unsupported model architecture",
                             "The selected model architecture does not have a detector "
                             "adapter yet.");
        return;
    }

    const QString modelsPath = QDir(QCoreApplication::applicationDirPath())
                                   .absoluteFilePath("../models");
    const QString onnxPath = selectedModel == modelCatalog_.end()
        ? QString()
        : QDir(modelsPath).absoluteFilePath(
              QString::fromStdString(selectedModel->onnxFile));
    const QString enginePath = onnxPath.isEmpty()
        ? QString()
        : QDir(modelsPath).absoluteFilePath(
              QString::fromStdString(selectedModel->engineFile));
    std::vector<std::string> modelClassNames;
    if (useYolo || useTensorRT) {
        try {
            const QString namesPath = QDir(modelsPath).absoluteFilePath(
                QString::fromStdString(selectedModel->classNamesFile));
            modelClassNames = loadClassNames(namesPath.toStdString());
        } catch (const std::exception& e) {
            QMessageBox::warning(this, "Class names unavailable",
                                 QString::fromStdString(e.what()));
            return;
        }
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
    const std::vector<std::string> personNames = {"person"};

    if (yoloDetector_ && yoloOnnxLoadedPath_ != onnxPath)
        yoloDetector_.reset();
    if (tensorRTDetector_ && tensorRTEngineLoadedPath_ != enginePath)
        tensorRTDetector_.reset();

    const QString modelDisplayName =
        selectedModel == modelCatalog_.end()
            ? QString()
            : QString::fromStdString(selectedModel->displayName);
    const QString onnxModelLabel = modelDisplayName + " ONNX";
    const QString tensorRTModelLabel = modelDisplayName + " TensorRT";
    runModel(useYolo, yoloDetector_, onnxModelLabel, modelClassNames,
             cv::Scalar(255, 100, 0), [&]() -> std::unique_ptr<IObjectDetector> {
                 if (!QFileInfo(onnxPath).isFile())
                     throw std::runtime_error("ONNX model file does not exist: "
                                              + onnxPath.toStdString());
                 auto detector = std::make_unique<YoloOnnxDetector>(
                     onnxPath.toStdString(), selectedModel->inputSize,
                     confidenceThreshold, selectedModel->nmsThreshold);
                 yoloOnnxLoadedPath_ = onnxPath;
                 return detector;
             });
    runModel(useQdeep, qdeepDetector_, "QDEEP", personNames,
             cv::Scalar(0, 220, 0), [&]() -> std::unique_ptr<IObjectDetector> {
                 return std::make_unique<QDeepDetector>(qdeepConfig, confidenceThreshold);
             });
    runModel(useTensorRT, tensorRTDetector_, tensorRTModelLabel, modelClassNames,
             cv::Scalar(0, 180, 255), [&]() -> std::unique_ptr<IObjectDetector> {
                 if (!QFileInfo(enginePath).isFile()) {
                     if (!QFileInfo(onnxPath).isFile())
                         throw std::runtime_error("ONNX model file does not exist: "
                                                  + onnxPath.toStdString());
                     buildTensorRTEngine(onnxPath.toStdString(), enginePath.toStdString(),
                                         selectedModel->inputSize);
                 }
                 auto detector = std::make_unique<TensorRTDetector>(
                     enginePath.toStdString(), selectedModel->inputSize,
                     confidenceThreshold, selectedModel->nmsThreshold);
                 tensorRTEngineLoadedPath_ = enginePath;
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
