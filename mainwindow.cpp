#include "mainwindow.h"
#include "./ui_mainwindow.h"
#include <QFileDialog>
#include <QCoreApplication>
#include <QMessageBox>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <fstream>

static QImage matToQImage(const cv::Mat& bgr)
{
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step),
                  QImage::Format_RGB888).copy();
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

MainWindow::MainWindow(QWidget *parent)
    : QMainWindow(parent)
    , ui(new Ui::MainWindow)
{
    ui->setupUi(this);

    const QString dir = QCoreApplication::applicationDirPath();
    try {
        detector_   = std::make_unique<Detector>((dir + "/yolov8n.onnx").toStdString());
        classNames_ = loadClassNames((dir + "/coco.names").toStdString());
    } catch (const cv::Exception& e) {
        QMessageBox::critical(this, "模型載入失敗", QString::fromStdString(e.what()));
    }
}

MainWindow::~MainWindow()
{
    delete ui;
}



void MainWindow::on_openButton_clicked()
{
    if (!detector_) {
        QMessageBox::warning(this, "Error", "模型沒有載入成功");
        return;
    }

    const QString path = QFileDialog::getOpenFileName(this,"Open the images", QString(),"Images (*.png *.jpg *.jpeg *.bmp)");
    if (path.isEmpty()) return;

    cv::Mat img = cv::imread(path.toStdString());
    if (img.empty()) {
        QMessageBox::warning(this,"Error","Failed to read image.");
        return;
    }
/*
    for (const auto& d : detector_->detect(img)){
        cv::rectangle(img, d.box, cv::Scalar(0, 255, 0), 2);
        const std::string label = std::to_string(d.classID)+ " "
                                  + cv::format("%.2f",d.confidence);
        cv::putText(img, label, d.box.tl() + cv::Point(0, -5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
    }
*/

    std::vector<Detection> dets;
    try {
        dets = detector_->detect(img);
    } catch (const cv::Exception& e) {
        QMessageBox::critical(this, "推論失敗", QString::fromStdString(e.what()));
        return;
    }

    for (const auto& d : dets) {
        const std::string name = (d.classID >= 0 && d.classID < static_cast<int>(classNames_.size()))
        ? classNames_[d.classID]
        : std::to_string(d.classID);
        const std::string label = name + " " + cv::format("%.2f", d.confidence);
        cv::rectangle(img, d.box, cv::Scalar(0, 255, 0), 2);
        cv::putText(img, label, d.box.tl() + cv::Point(0, -5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.75, cv::Scalar(0, 255, 0), 1);
    }

    ui->imageLabel->setPixmap(QPixmap::fromImage(matToQImage(img))
                                  .scaled(ui->imageLabel->size(), Qt::KeepAspectRatio,
                                          Qt::SmoothTransformation));
}

