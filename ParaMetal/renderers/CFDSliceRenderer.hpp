#pragma once

#include <vulkan/vulkan.h>
#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <unordered_map>
#include <vector>

#include "cfd/CFDSliceGeometry.hpp"
#include "cuda/CudaExternalBuffer.hpp"
#include "vulkan/VulkanExternalBuffer.hpp"

class VulkanDevice;
class MemoryAllocator;
class UniformBufferManager;
class CommandPool;

namespace render {

class CFDSliceRenderer {
public:
    struct RenderBinding {
        uint64_t bindingKey = 0;

        VkBuffer velocityBuffer = VK_NULL_HANDLE;
        VkDeviceSize velocityBufferOffset = 0;

        uint32_t fluidNodeCount = 0;
        glm::vec3 domainMin{0.0f};
        glm::vec3 domainMax{0.0f};

        uint32_t planeAxis = 0;
        float planeFraction = 0.5f;
        bool showWireframe = false;

        const uint32_t* faceFragmentACuda = nullptr;
        const uint32_t* faceFragmentBCuda = nullptr;
        const glm::dvec3* faceAreaVectorCuda = nullptr;
        const uint32_t* faceLoopOffsetsCuda = nullptr;
        const uint32_t* loopVertexOffsetsCuda = nullptr;
        const glm::dvec3* loopVerticesCuda = nullptr;
        const uint32_t* fragmentToSpaceIndexCuda = nullptr;
        const glm::vec4* nodeCentroidsCuda = nullptr;
        const uint2* faceCellsCuda = nullptr;
        const uint32_t* cellIncidenceOffsetsCuda = nullptr;
        const uint32_t* cellIncidenceFacesCuda = nullptr;
        uint32_t flowFaceCount = 0;
        uint32_t fragmentCount = 0;
        uint32_t faceCount = 0;
        uint32_t loopCount = 0;
        uint32_t loopVertexCount = 0;
        uint64_t sliceGeometryHash = 0;
    };

    CFDSliceRenderer(
        VulkanDevice& device,
        MemoryAllocator& allocator,
        UniformBufferManager& uniformBufferManager,
        CommandPool& commandPool);
    ~CFDSliceRenderer();

    void initialize(VkRenderPass renderPass, uint32_t subpass, uint32_t maxFramesInFlight);
    void render(
        VkCommandBuffer commandBuffer,
        uint32_t frameIndex,
        VkExtent2D viewportExtent,
        const std::vector<RenderBinding>& slices,
        uint32_t palette,
        float minSpeed,
        float maxSpeed);
    void cleanup();

private:
    struct SliceGeometryBuffer {
        VulkanExternalBuffer triangleBuffer;
        CudaExternalBuffer triangleMapping;
        uint32_t triangleVertexCount = 0;
        VulkanExternalBuffer lineBuffer;
        CudaExternalBuffer lineMapping;
        uint32_t lineVertexCount = 0;
        VulkanExternalBuffer vertexNodeOffsetBuffer;
        CudaExternalBuffer vertexNodeOffsetMapping;
        VulkanExternalBuffer vertexWeightBuffer;
        CudaExternalBuffer vertexWeightMapping;
        uint32_t sharedVertexCount = 0;
        uint32_t supportCount = 0;
        uint64_t sourceHash = 0;
        uint32_t axis = UINT32_MAX;
        double coordinate = 0.0;
        uint32_t loopVertexCount = 0;
        bool failed = false;
    };

    bool createPaletteTextures();
    void destroyPaletteTextures();
    bool createDescriptorSetLayout();
    bool createDescriptorPool(uint32_t maxFramesInFlight);
    bool createDescriptorSets(uint32_t maxFramesInFlight);
    bool createPipelineLayout();
    bool createPipeline(VkRenderPass renderPass, uint32_t subpass, bool wireframe, VkPipeline& outPipeline);

    bool isRenderable(const RenderBinding& binding) const;
    void updateDescriptorSet(VkDescriptorSet set, uint32_t frameIndex, const RenderBinding& binding,
                             const SliceGeometryBuffer& buffers);
    bool updateGeometry(uint64_t key, uint32_t frameIndex, const RenderBinding& binding,
                        uint32_t axis, double coordinate);

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    UniformBufferManager& uniformBufferManager;
    CommandPool& commandPool;

    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    std::vector<VkDescriptorPool> descriptorPools;
    std::vector<std::vector<VkDescriptorSet>> descriptorSets;

    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline fillPipeline = VK_NULL_HANDLE;
    VkPipeline wireframePipeline = VK_NULL_HANDLE;

    std::unordered_map<uint64_t, std::vector<std::unique_ptr<SliceGeometryBuffer>>> geometryBuffersByBinding;

    VkImage infernoImage = VK_NULL_HANDLE;
    VkDeviceMemory infernoMemory = VK_NULL_HANDLE;
    VkImageView infernoView = VK_NULL_HANDLE;
    VkImage viridisImage = VK_NULL_HANDLE;
    VkDeviceMemory viridisMemory = VK_NULL_HANDLE;
    VkImageView viridisView = VK_NULL_HANDLE;
    VkImage inferno2Image = VK_NULL_HANDLE;
    VkDeviceMemory inferno2Memory = VK_NULL_HANDLE;
    VkImageView inferno2View = VK_NULL_HANDLE;
    VkImage parulaImage = VK_NULL_HANDLE;
    VkDeviceMemory parulaMemory = VK_NULL_HANDLE;
    VkImageView parulaView = VK_NULL_HANDLE;
    VkImage turboImage = VK_NULL_HANDLE;
    VkDeviceMemory turboMemory = VK_NULL_HANDLE;
    VkImageView turboView = VK_NULL_HANDLE;
    VkSampler paletteSampler = VK_NULL_HANDLE;

    int cudaDevice = -1;
    bool initialized = false;
};

} // namespace render

