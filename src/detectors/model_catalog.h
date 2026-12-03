#ifndef MODEL_CATALOG_H
#define MODEL_CATALOG_H

#include <QString>

#include <string>
#include <vector>

struct ModelCatalogEntry
{
    std::string id;
    std::string displayName;
    std::string architecture;
    std::string onnxFile;
    std::string engineFile;
    std::string classNamesFile;
    int inputSize;
    float nmsThreshold;
};

std::vector<ModelCatalogEntry> loadModelCatalog(const QString& catalogPath);

#endif // MODEL_CATALOG_H
