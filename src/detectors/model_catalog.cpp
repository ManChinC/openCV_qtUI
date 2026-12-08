#include "model_catalog.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonParseError>
#include <QJsonValue>

#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace
{
std::string requiredString(const QJsonObject& object, const char* key)
{
    const QJsonValue value = object.value(QLatin1String(key));
    if (!value.isString() || value.toString().trimmed().isEmpty())
        throw std::runtime_error(std::string("Model catalog field must be a non-empty string: ")
                                 + key);
    return value.toString().toStdString();
}

std::string requiredFileName(const QJsonObject& object, const char* key)
{
    const std::string name = requiredString(object, key);
    const QString path = QString::fromStdString(name);
    if (QDir::isAbsolutePath(path) || QFileInfo(path).fileName() != path)
        throw std::runtime_error(std::string("Model catalog file must be a file name: ") + key);
    return name;
}
}

std::vector<ModelCatalogEntry> loadModelCatalog(const QString& catalogPath)
{
    QFile file(catalogPath);
    if (!file.open(QIODevice::ReadOnly))
        throw std::runtime_error("Cannot open model catalog: "
                                 + catalogPath.toStdString());

    QJsonParseError parseError{};
    const QJsonDocument document = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (parseError.error != QJsonParseError::NoError || !document.isObject())
        throw std::runtime_error("Invalid model catalog: "
                                 + parseError.errorString().toStdString());

    const QJsonValue modelsValue = document.object().value(QStringLiteral("models"));
    if (!modelsValue.isArray())
        throw std::runtime_error("Model catalog must contain a models array");

    std::vector<ModelCatalogEntry> models;
    std::unordered_set<std::string> ids;
    const QJsonArray modelArray = modelsValue.toArray();
    models.reserve(static_cast<std::size_t>(modelArray.size()));
    for (const QJsonValue& value : modelArray) {
        if (!value.isObject())
            throw std::runtime_error("Each model catalog entry must be an object");

        const QJsonObject object = value.toObject();
        ModelCatalogEntry model;
        model.id = requiredString(object, "id");
        model.displayName = requiredString(object, "displayName");
        model.architecture = requiredString(object, "architecture");
        model.onnxFile = requiredFileName(object, "onnxFile");
        model.engineFile = requiredFileName(object, "engineFile");
        model.classNamesFile = requiredFileName(object, "classNamesFile");

        const QJsonValue inputSize = object.value(QStringLiteral("inputSize"));
        if (!inputSize.isDouble() || inputSize.toInt() <= 0)
            throw std::runtime_error("Model catalog inputSize must be a positive integer");
        model.inputSize = inputSize.toInt();

        const QJsonValue nmsThreshold = object.value(QStringLiteral("nmsThreshold"));
        if (!nmsThreshold.isDouble() || nmsThreshold.toDouble() < 0.0
            || nmsThreshold.toDouble() > 1.0)
            throw std::runtime_error("Model catalog nmsThreshold must be between 0 and 1");
        model.nmsThreshold = static_cast<float>(nmsThreshold.toDouble());

        if (!ids.insert(model.id).second)
            throw std::runtime_error("Duplicate model ID in catalog: " + model.id);
        models.push_back(std::move(model));
    }

    if (models.empty())
        throw std::runtime_error("Model catalog contains no models");
    return models;
}
