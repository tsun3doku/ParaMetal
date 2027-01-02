#pragma once

#include "framegraph/FramePass.hpp"
#include "framegraph/FrameGraphTypes.hpp"

#include <vector>

class ModelRegistry;
class IntrinsicRenderer;
class UniformBufferManager;
class VulkanDevice;
class VkFrameGraphRuntime;

namespace render {

class VoronoiDisplayRenderer;

class GeometryPass : public Pass {
public:
    GeometryPass(
        VulkanDevice& device,
        VkFrameGraphRuntime& frameGraphRuntime,
        ModelRegistry& resources,
        IntrinsicRenderer& intrinsicRenderer,
        UniformBufferManager& ubo,
        uint32_t framesInFlight,
        framegraph::PassId passId,
        VoronoiDisplayRenderer& voronoiDisplayRenderer);

    const char* name() const override;
    bool create() override;
    void resize(VkExtent2D extent) override;
    void updateDescriptors() override;
    void record(const FrameContext& context, const SceneView& view, const RenderFlags& flags, RenderServices& services) override;
    void destroy() override;

    VkDescriptorSetLayout getDescriptorSetLayout() const;
    VkDescriptorSet getDescriptorSet(uint32_t frameIndex) const;

private:
    bool createGeometryDescriptorPool(uint32_t maxFramesInFlight);
    bool createGeometryDescriptorSetLayout();
    bool createGeometryDescriptorSets(ModelRegistry& modelRegistry, UniformBufferManager& uniformBufferManager, uint32_t maxFramesInFlight);
    bool createGeometryPipeline();
    bool createStencilOnlyPipeline();

    ::VulkanDevice& vulkanDevice;
    VkFrameGraphRuntime& frameGraphRuntime;
    ModelRegistry& modelRegistry;
    IntrinsicRenderer& intrinsicRenderer;
    UniformBufferManager& uniformBufferManager;
    VoronoiDisplayRenderer& voronoiDisplayRenderer;
    uint32_t maxFramesInFlight = 0;
    framegraph::PassId passId{};

    VkDescriptorPool geometryDescriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout geometryDescriptorSetLayout = VK_NULL_HANDLE;
    std::vector<VkDescriptorSet> geometryDescriptorSets;

    VkPipelineLayout geometryPipelineLayout = VK_NULL_HANDLE;
    VkPipeline geometryPipeline = VK_NULL_HANDLE;
    VkPipeline stencilOnlyPipeline = VK_NULL_HANDLE;
    bool ready = false;
};

} // namespace render


