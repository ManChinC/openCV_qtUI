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
#include <cmath>
#include <chrono>
#include <exception>
#include <fstream>
#include <functional>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace
{
enum ModelItemRole
{
    OnnxPathRole = Qt::UserRole + 1,
    EnginePathRole,
    ClassNamesPathRole,
    OnnxExistsRole,
    EngineExistsRole
};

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
    // Everything scales with the image so text stays readable after the
    // panels are shrunk to fit the display.
    const double imageScale = std::max(1.0, std::max(image.cols, image.rows) / 640.0);
    for (const auto& detection : detections) {
        const std::string name =
            detection.classID >= 0 && detection.classID < static_cast<int>(classNames.size())
                ? classNames[detection.classID]
                : std::to_string(detection.classID);
        const std::string label = name + " " + cv::format("%.2f", detection.confidence);
        const int boxThickness = std::max(2, static_cast<int>(std::lround(2 * imageScale)));
        cv::rectangle(annotated, detection.box, color, boxThickness);

        // Label font follows the box size, then fits within the box width.
        const int boxSpan = std::min(detection.box.width, detection.box.height * 2);
        double fontScale = std::clamp(boxSpan / 160.0, 0.35, 1.0) * imageScale;
        const int textThickness = std::max(1, static_cast<int>(std::lround(fontScale * 1.5)));
        int baseline = 0;
        cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                            fontScale, textThickness, &baseline);
        if (detection.box.width > 0 && textSize.width > detection.box.width) {
            fontScale = std::max(0.25, fontScale * detection.box.width / textSize.width);
            textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                       fontScale, textThickness, &baseline);
        }
        const int labelH = textSize.height + baseline + 2;
        const int top = std::max(0, detection.box.y - labelH);
        cv::rectangle(annotated,
                      cv::Rect(detection.box.x, top, textSize.width + 4, labelH),
                      color, cv::FILLED);
        cv::putText(annotated, label,
                    cv::Point(detection.box.x + 2, top + textSize.height + 1),
                    cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(0, 0, 0),
                    textThickness, cv::LINE_AA);
    }

    // Title bar height and font scale with the image; shrink to fit the width.
    const int barHeight = static_cast<int>(std::lround(36 * imageScale));
    cv::Mat panel;
    cv::copyMakeBorder(annotated, panel, barHeight, 0, 0, 0, cv::BORDER_CONSTANT,
                       cv::Scalar(40, 40, 40));
    const int margin = static_cast<int>(std::lround(10 * imageScale));
    const int maxWidth = std::max(1, panel.cols - 2 * margin);
    double fontScale = 0.7 * imageScale;
    int thickness = std::max(1, static_cast<int>(std::lround(2 * imageScale)));
    int baseline = 0;
    // Fit against a fixed reference title (longest typical one) so every panel
    // gets the same font size regardless of its own title length.
    const std::string reference = "YOLOv8n TensorRT | 000.00 ms | 00.0 FPS";
    cv::Size textSize = cv::getTextSize(reference, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
    if (textSize.width > maxWidth) {
        fontScale = std::max(0.2, fontScale * maxWidth / textSize.width);
        thickness = std::max(1, static_cast<int>(std::lround(fontScale * 2.5)));
    }
    textSize = cv::getTextSize(title, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
    if (textSize.width > maxWidth) {  // unusually long custom model name
        fontScale = std::max(0.2, fontScale * maxWidth / textSize.width);
        textSize = cv::getTextSize(title, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
    }
    cv::putText(panel, title, cv::Point(margin, (barHeight + textSize.height) / 2),
                cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255),
                thickness, cv::LINE_AA);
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
    const QDir modelsDir(QDir(appDirectory).absoluteFilePath("../models"));
    try {
        modelCatalog_ = loadModelCatalog(appDirectory + "/model_catalog.json");
        for (const ModelCatalogEntry& model : modelCatalog_) {
            const QString onnxPath =
                modelsDir.filePath(QString::fromStdString(model.onnxFile));
            const QString enginePath =
                modelsDir.filePath(QString::fromStdString(model.engineFile));
            const QString classNamesPath =
                modelsDir.filePath(QString::fromStdString(model.classNamesFile));
            const bool hasOnnx = QFileInfo(onnxPath).isFile();
            const bool hasEngine = QFileInfo(enginePath).isFile();

            QString status;
            if (!hasOnnx && !hasEngine)
                status = " [ONNX/engine missing]";
            else if (!hasOnnx)
                status = " [ONNX missing; engine available]";
            else if (!hasEngine)
                status = " [engine will build on use]";
            else
                status = " [ONNX and engine available]";

            const int index = ui->modelComboBox->count();
            ui->modelComboBox->addItem(
                QString::fromStdString(model.displayName) + status,
                QString::fromStdString(model.id));
            ui->modelComboBox->setItemData(index, onnxPath, OnnxPathRole);
            ui->modelComboBox->setItemData(index, enginePath, EnginePathRole);
            ui->modelComboBox->setItemData(index, classNamesPath, ClassNamesPathRole);
            ui->modelComboBox->setItemData(index, hasOnnx, OnnxExistsRole);
            ui->modelComboBox->setItemData(index, hasEngine, EngineExistsRole);
        }
    } catch (const std::exception& e) {
        QMessageBox::warning(this, "Model catalog unavailable",
                             QString::fromStdString(e.what()));
    }

    const bool hasModels = !modelCatalog_.empty();
    ui->modelComboBox->setEnabled(hasModels);
    const auto updateModelAvailability = [this](int index) {
        const bool hasOnnx =
            index >= 0 && ui->modelComboBox->itemData(index, OnnxExistsRole).toBool();
        const bool hasEngine =
            index >= 0 && ui->modelComboBox->itemData(index, EngineExistsRole).toBool();
        ui->yoloCheckBox->setEnabled(hasOnnx);
        ui->tensorRTCheckBox->setEnabled(hasOnnx || hasEngine);
        if (!hasOnnx)
            ui->yoloCheckBox->setChecked(false);
        if (!hasOnnx && !hasEngine)
            ui->tensorRTCheckBox->setChecked(false);
    };
    connect(ui->modelComboBox,
            QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, updateModelAvailability);
    updateModelAvailability(ui->modelComboBox->currentIndex());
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
    const int selectedModelIndex = ui->modelComboBox->currentIndex();
    QString onnxPath;
    QString enginePath;
    QString classNamesPath;
    bool hasOnnx = false;
    bool hasEngine = false;
    if (selectedModelIndex >= 0) {
        onnxPath =
            ui->modelComboBox->itemData(selectedModelIndex, OnnxPathRole).toString();
        enginePath =
            ui->modelComboBox->itemData(selectedModelIndex, EnginePathRole).toString();
        classNamesPath =
            ui->modelComboBox->itemData(selectedModelIndex, ClassNamesPathRole).toString();
        hasOnnx =
            ui->modelComboBox->itemData(selectedModelIndex, OnnxExistsRole).toBool();
        hasEngine =
            ui->modelComboBox->itemData(selectedModelIndex, EngineExistsRole).toBool();
    }
    if ((useYolo || useTensorRT) && selectedModel == modelCatalog_.end()) {
        QMessageBox::warning(this, "No detection model available",
                             "Select a model from the model catalog.");
        return;
    }
    if (useYolo && !hasOnnx) {
        QMessageBox::warning(this, "ONNX model unavailable",
                             "The selected model's ONNX file was not found.");
        return;
    }
    if (useTensorRT && !hasEngine && !hasOnnx) {
        QMessageBox::warning(this, "TensorRT model unavailable",
                             "Neither a TensorRT engine nor its ONNX source was found.");
        return;
    }

    std::vector<std::string> modelClassNames;
    if (useYolo || useTensorRT) {
        try {
            modelClassNames = loadClassNames(classNamesPath.toStdString());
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
    const std::vector<std::string> personNames = {"Person"};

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
                 if (!hasEngine) {
                     if (!hasOnnx)
                         throw std::runtime_error(
                             "Neither a TensorRT engine nor its ONNX source was found.");
                     buildTensorRTEngine(onnxPath.toStdString(), enginePath.toStdString());
                     hasEngine = true;
                     ui->modelComboBox->setItemData(
                         selectedModelIndex, true, EngineExistsRole);
                     ui->modelComboBox->setItemText(
                         selectedModelIndex,
                         QString::fromStdString(selectedModel->displayName)
                             + " [ONNX and engine available]");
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

