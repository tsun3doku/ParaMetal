#pragma once

#include <vulkan/vulkan.h>

#include <glm/glm.hpp>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "util/StencilValues.hpp"

class Model;
struct ModelProduct;

class ModelRegistry {
public:
    ModelRegistry();
    ~ModelRegistry();

    ModelRegistry(const ModelRegistry&) = delete;
    ModelRegistry& operator=(const ModelRegistry&) = delete;
    void clearModels();
    uint32_t addModel(std::unique_ptr<Model> model);
    bool removeModelByID(uint32_t modelId);
    bool hasAnyRetiring() const { return !retiringModels.empty(); }
    void clearAllRetiring();
    std::vector<uint32_t> getRenderableModelIds() const;
    bool hasModel(uint32_t modelId) const;
    bool isRetiring(uint32_t modelId) const;
    bool setModelVisible(uint32_t modelId, bool visible);
    bool isModelVisible(uint32_t modelId) const;
    bool exportProduct(uint32_t modelId, ModelProduct& outProduct) const;
    bool tryGetRenderGeometry(
        uint32_t modelId,
        VkBuffer& outVertexBuffer,
        VkDeviceSize& outVertexBufferOffset,
        VkBuffer& outIndexBuffer,
        VkDeviceSize& outIndexBufferOffset,
        uint32_t& outIndexCount) const;
    bool setModelMatrix(uint32_t modelId, const glm::mat4& matrix);
    bool tryGetModelMatrix(uint32_t modelId, glm::mat4& outMatrix) const;
    bool tryGetLocalBounds(uint32_t modelId, glm::vec3& outMin, glm::vec3& outMax) const;
    bool tryGetWorldBounds(uint32_t modelId, glm::vec3& outMin, glm::vec3& outMax) const;
    const Model* getModel(uint32_t modelId) const { return findModel(modelId); }

private:
    static constexpr uint32_t MaxStencilModelId = stencil::MaxModelId;
    static bool isReservedModelId(uint32_t modelId);
    uint32_t acquireModelId();
    void recycleModelId(uint32_t modelId);

    Model* findModel(uint32_t modelId);
    const Model* findModel(uint32_t modelId) const;

    std::unordered_map<uint32_t, std::unique_ptr<Model>> models;
    std::unordered_map<uint32_t, std::unique_ptr<Model>> retiringModels;
    std::unordered_set<uint32_t> visibleModelIds;
    std::vector<uint32_t> recycledModelIds;
    uint32_t nextModelId = 1;
};
