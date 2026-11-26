#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include <memory>
#include <QMainWindow>
#include "detector.h"
#include "yolo_detector.h"


QT_BEGIN_NAMESPACE
namespace Ui {
class MainWindow;
}
QT_END_NAMESPACE

class MainWindow : public QMainWindow
{
    Q_OBJECT

public:
    explicit MainWindow(QWidget *parent = nullptr);
    ~MainWindow() override;

private slots:
    void on_openButton_clicked();

private:
    Ui::MainWindow *ui;
    std::unique_ptr<Detector> qdeepDetector_;
    std::unique_ptr<YoloDetector> yoloDetector_;
    std::vector<std::string> yoloClassNames_;
};
#endif // MAINWINDOW_H
