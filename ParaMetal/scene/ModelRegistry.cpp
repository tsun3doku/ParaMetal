#include "ModelRegistry.hpp"

#include <algorithm>
#include <iostream>

#include "runtime/RuntimeProducts.hpp"
#include "scene/Model.hpp"

ModelRegistry::ModelRegistry() = default;
ModelRegistry::~ModelRegistry() = default;

void ModelRegistry::clearModels() {
    models.clear();
    retiringModels.clear();
    visibleModelIds.clear();
    recycledModelIds.clear();
    nextModelId = 1;
}

uint32_t ModelRegistry::addModel(std::unique_ptr<Model> model) {
    if (!model) {
        return 0;
    }

    const uint32_t modelId = acquireModelId();
    if (modelId == 0) {
        return 0;
    }
    models.emplace(modelId, std::move(model));
    return modelId;
}

bool ModelRegistry::removeModelByID(uint32_t modelId) {
    if (modelId == 0) {
        return false;
    }

    const auto it = models.find(modelId);
    if (it == models.end()) {
        return false;
    }
    if (retiringModels.find(modelId) != retiringModels.end()) {
        std::cerr << "[ModelRegistry] Error: retiring slot occupied during removal for model "
                  << modelId << std::endl;
        return false;
    }

    visibleModelIds.erase(modelId);
    retiringModels.emplace(modelId, std::move(it->second));
    models.erase(it);
    return true;
}

void ModelRegistry::clearAllRetiring() {
    for (const auto& [modelId, model] : retiringModels) {
        (void)model;
        recycleModelId(modelId);
    }
    retiringModels.clear();
}

std::vector<uint32_t> ModelRegistry::getRenderableModelIds() const {
    std::vector<uint32_t> modelIds;
    modelIds.reserve(visibleModelIds.size());
    for (uint32_t modelId : visibleModelIds) {
        if (findModel(modelId) == nullptr) {
            continue;
        }
        modelIds.push_back(modelId);
    }

    std::sort(modelIds.begin(), modelIds.end());
    return modelIds;
}

bool ModelRegistry::hasModel(uint32_t modelId) const {
    return models.find(modelId) != models.end();
}

bool ModelRegistry::isRetiring(uint32_t modelId) const {
    return retiringModels.find(modelId) != retiringModels.end();
}

bool ModelRegistry::setModelVisible(uint32_t modelId, bool visible) {
    if (modelId == 0 || !hasModel(modelId)) {
        return false;
    }

    if (visible) {
        visibleModelIds.insert(modelId);
    } else {
        visibleModelIds.erase(modelId);
    }

    return true;
}

bool ModelRegistry::isModelVisible(uint32_t modelId) const {
    return visibleModelIds.find(modelId) != visibleModelIds.end();
}

bool ModelRegistry::exportProduct(uint32_t modelId, ModelProduct& outProduct) const {
    outProduct = {};

    const Model* model = findModel(modelId);
    if (!model) {
        return false;
    }

    outProduct.runtimeModelId = modelId;
    outProduct.vertexBuffer = model->getVertexBuffer();
    outProduct.vertexBufferOffset = model->getVertexBufferOffset();
    outProduct.indexBuffer = model->getIndexBuffer();
    outProduct.indexBufferOffset = model->getIndexBufferOffset();
    outProduct.indexCount = static_cast<uint32_t>(model->getIndices().size());
    outProduct.renderVertexBuffer = model->getRenderVertexBuffer();
    outProduct.renderVertexBufferOffset = model->getRenderVertexBufferOffset();
    outProduct.renderIndexBuffer = model->getRenderIndexBuffer();
    outProduct.renderIndexBufferOffset = model->getRenderIndexBufferOffset();
    outProduct.renderIndexCount = static_cast<uint32_t>(model->getRenderIndices().size());
    return outProduct.isValid();
}

bool ModelRegistry::setModelMatrix(uint32_t modelId, const glm::mat4& matrix) {
    Model* model = findModel(modelId);
    if (!model) {
        return false;
    }

    model->setModelMatrix(matrix);
    return true;
}

bool ModelRegistry::tryGetModelMatrix(uint32_t modelId, glm::mat4& outMatrix) const {
    const Model* model = findModel(modelId);
    if (!model) {
        return false;
    }

    outMatrix = model->getModelMatrix();
    return true;
}

bool ModelRegistry::tryGetLocalBounds(
    uint32_t modelId,
    glm::vec3& outMin,
    glm::vec3& outMax) const {
    const Model* model = findModel(modelId);
    return model && model->getLocalBounds(outMin, outMax);
}

bool ModelRegistry::tryGetRenderGeometry(
    uint32_t modelId,
    VkBuffer& outVertexBuffer,
    VkDeviceSize& outVertexBufferOffset,
    VkBuffer& outIndexBuffer,
    VkDeviceSize& outIndexBufferOffset,
    uint32_t& outIndexCount) const {
    outVertexBuffer = VK_NULL_HANDLE;
    outVertexBufferOffset = 0;
    outIndexBuffer = VK_NULL_HANDLE;
    outIndexBufferOffset = 0;
    outIndexCount = 0;

    const Model* model = findModel(modelId);
    if (!model) return false;

    outVertexBuffer = model->getRenderVertexBuffer();
    outVertexBufferOffset = model->getRenderVertexBufferOffset();
    outIndexBuffer = model->getRenderIndexBuffer();
    outIndexBufferOffset = model->getRenderIndexBufferOffset();
    outIndexCount = static_cast<uint32_t>(model->getRenderIndices().size());
    return outVertexBuffer != VK_NULL_HANDLE &&
        outIndexBuffer != VK_NULL_HANDLE && outIndexCount != 0;
}

bool ModelRegistry::tryGetWorldBounds(
    uint32_t modelId,
    glm::vec3& outMin,
    glm::vec3& outMax) const {
    const Model* model = findModel(modelId);
    return model && model->getWorldBounds(outMin, outMax);
}

Model* ModelRegistry::findModel(uint32_t modelId) {
    const auto it = models.find(modelId);
    if (it == models.end()) {
        return nullptr;
    }
    return it->second.get();
}

const Model* ModelRegistry::findModel(uint32_t modelId) const {
    const auto it = models.find(modelId);
    if (it == models.end()) {
        return nullptr;
    }
    return it->second.get();
}

bool ModelRegistry::isReservedModelId(uint32_t modelId) {
    return modelId == stencil::None || modelId == stencil::Reserved;
}

uint32_t ModelRegistry::acquireModelId() {
    const auto isInUse = [this](uint32_t modelId) {
        return models.find(modelId) != models.end() || retiringModels.find(modelId) != retiringModels.end();
    };

    while (!recycledModelIds.empty()) {
        const uint32_t candidate = recycledModelIds.back();
        recycledModelIds.pop_back();
        if (candidate == 0 || candidate > MaxStencilModelId || isReservedModelId(candidate)) {
            continue;
        }
        if (!isInUse(candidate)) {
            return candidate;
        }
    }

    while (nextModelId <= MaxStencilModelId && (isReservedModelId(nextModelId) || isInUse(nextModelId))) {
        ++nextModelId;
    }

    if (nextModelId > MaxStencilModelId) {
        std::cerr << "[ModelRegistry] Exhausted stencil model IDs" << std::endl;
        return 0;
    }

    return nextModelId++;
}

void ModelRegistry::recycleModelId(uint32_t modelId) {
    if (modelId == 0 || modelId > MaxStencilModelId || isReservedModelId(modelId)) {
        return;
    }

    if (std::find(recycledModelIds.begin(), recycledModelIds.end(), modelId) == recycledModelIds.end()) {
        recycledModelIds.push_back(modelId);
    }
}
