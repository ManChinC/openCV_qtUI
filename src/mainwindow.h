#ifndef MAINWINDOW_H
#define MAINWINDOW_H

#include "detection.h"
#include "detectors/model_catalog.h"

#include <memory>
#include <string>
#include <vector>

#include <QMainWindow>
#include <QString>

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
    std::unique_ptr<IObjectDetector> yoloDetector_;
    std::unique_ptr<IObjectDetector> qdeepDetector_;
    std::unique_ptr<IObjectDetector> tensorRTDetector_;
    std::vector<ModelCatalogEntry> modelCatalog_;
    QString yoloOnnxLoadedPath_;
    QString tensorRTEngineLoadedPath_;
};

#endif // MAINWINDOW_H
