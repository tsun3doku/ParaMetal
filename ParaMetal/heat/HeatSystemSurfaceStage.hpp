#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

class CommandPool;
class HeatDomainRuntime;
class HeatModelRuntime;
class MemoryAllocator;
class VulkanDevice;

class HeatSystemSurfaceStage {
public:
    HeatSystemSurfaceStage(
        VulkanDevice& device,
        MemoryAllocator& memoryAllocator,
        CommandPool& renderCommandPool,
        CommandPool& transferCommandPool,
        uint32_t maxFramesInFlight);
    ~HeatSystemSurfaceStage();

    bool createDescriptorPool(uint32_t numModels);
    bool createDescriptorSetLayout();
    bool createPipeline();

    bool prepareSurfaceData(
        const HeatDomainRuntime& domainRuntime,
        const std::vector<uint32_t>& modelRuntimeModelIds,
        const std::unordered_map<uint32_t, uint32_t>& simNodeCounts);
    void clearGMLSSurfaceBuffers(
        const HeatDomainRuntime& domainRuntime);
    bool buildGmlsSurfaceWeights(
        const HeatDomainRuntime& domainRuntime,
        const std::unordered_map<uint32_t, std::array<float, 16>>& modelLocalToWorldByModelId);
    bool readSurfaceTemperatures(
        const HeatDomainRuntime& domainRuntime,
        const std::vector<uint32_t>& modelRuntimeModelIds,
        const std::vector<std::vector<glm::vec3>>& modelSurfacePositions,
        const std::vector<std::vector<glm::vec3>>& modelSurfaceNormals,
        const std::vector<std::vector<uint32_t>>& modelSurfaceTriangleIndices,
        std::vector<std::vector<float>>& temperaturesByModel,
        std::string& outError) const;

    void dispatchSurfaceTemperatureUpdates(
        VkCommandBuffer commandBuffer,
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
        bool replayFromHistory,
        bool currentIsB,
        uint32_t currentFrame) const;

    void dispatchSurfaceGradientUpdates(
        VkCommandBuffer commandBuffer,
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
        bool replayFromHistory,
        bool currentIsB,
        uint32_t currentFrame) const;

    VkDescriptorPool getDescriptorPool() const { return descriptorPool; }
    VkDescriptorSetLayout getDescriptorSetLayout() const { return descriptorSetLayout; }
    VkDescriptorSetLayout getGradientDescriptorSetLayout() const { return gradientDescriptorSetLayout; }

private:
    void dispatchSurfacePass(
        VkCommandBuffer commandBuffer,
        VkPipeline pipeline,
        VkPipelineLayout layout,
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
        bool replayFromHistory,
        bool currentIsB,
        bool isGradientPass,
        uint32_t currentFrame) const;

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    CommandPool& renderCommandPool;
    CommandPool& transferCommandPool;
    uint32_t maxFramesInFlight = 0;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkDescriptorSetLayout gradientDescriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout gradientPipelineLayout = VK_NULL_HANDLE;
    VkPipeline gradientPipeline = VK_NULL_HANDLE;
};
