#pragma once

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>

class HeatFluidRuntime;
class HeatModelRuntime;

class HeatPlaybackRuntime {
public:
    void recordInitialFrames(
        VkCommandBuffer commandBuffer,
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
        HeatFluidRuntime* fluidRuntime) const;
    void recordCompletedFrame(
        VkCommandBuffer commandBuffer,
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
        HeatFluidRuntime* fluidRuntime,
        bool temperatureBufferAIsCurrent) const;
};
