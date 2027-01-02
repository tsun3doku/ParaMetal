#pragma once

#include "renderers/VoronoiRenderer.hpp"
#include "runtime/VoronoiDisplayController.hpp"

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

class PointRenderer;
class UniformBufferManager;
class VulkanDevice;
class CommandPool;
class MemoryAllocator;

namespace render {

class VoronoiDisplayRenderer {
public:
    VoronoiDisplayRenderer(VulkanDevice& device, MemoryAllocator& allocator, UniformBufferManager& uniformBufferManager, CommandPool& renderCommandPool);
    ~VoronoiDisplayRenderer();

    bool initializeSurface(VkRenderPass renderPass, uint32_t surfaceSubpass, uint32_t maxFramesInFlight);
    bool initializePoints(VkRenderPass renderPass, uint32_t overlaySubpass, uint32_t maxFramesInFlight);
    void apply(uint64_t socketKey, const VoronoiDisplayController::Config& config);
    void remove(uint64_t socketKey);
    void renderSurface(VkCommandBuffer commandBuffer, uint32_t frameIndex);
    void renderPoints(VkCommandBuffer commandBuffer, uint32_t frameIndex, VkExtent2D extent);
    const std::unordered_set<uint32_t>& suppressedRuntimeModelIds() const {
        return suppressedModelIds;
    }
    void cleanup();

private:
    void rebuildBindings();

    std::unique_ptr<VoronoiRenderer> voronoiRenderer;
    std::unique_ptr<PointRenderer> pointRenderer;
    std::unordered_map<uint64_t, VoronoiDisplayController::Config> configsBySocket;
    std::vector<VoronoiRenderer::RenderBinding> voronoiBindings;
    std::unordered_set<uint32_t> suppressedModelIds;
    bool surfaceInitialized = false;
    bool pointsInitialized = false;
};

}
