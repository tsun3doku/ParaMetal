#pragma once

#include "runtime/SimulationHistory.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

class VulkanDevice;
class MemoryAllocator;
class FrameSync;

class HeatSystemPlayback {
public:
    HeatSystemPlayback(FrameSync& frameSync, SimulationHistoryBudget& budget);
    ~HeatSystemPlayback();

    HeatSystemPlayback(const HeatSystemPlayback&) = delete;
    HeatSystemPlayback& operator=(const HeatSystemPlayback&) = delete;

    bool initialize(VulkanDevice& device, MemoryAllocator& allocator, uint32_t cellCount, uint32_t frameCapacity, uint32_t maxFramesInFlight);

    void reset();
    void cleanup();

    bool beginSubmission(uint32_t renderFrameSlot);
    bool recordFrame(VkCommandBuffer cmd, uint32_t renderFrameSlot, VkBuffer srcTempBuffer, VkDeviceSize srcOffset);
    void onComputeSubmitted(uint32_t renderFrameSlot);
    bool pollCompleted();

    bool stageReplayFrame(VkCommandBuffer cmd, uint32_t displayFrame, uint32_t renderFrameSlot, VkBuffer& outBuffer, VkDeviceSize& outOffset);

    uint32_t getRecordedFrameCount() const { return availableFrames; }
    uint32_t getFrameCapacity() const { return history.getFrameCapacity(); }
    uint32_t getNodeCount() const { return cellCount; }
    bool isValid() const { return initialized; }

private:
    static constexpr uint32_t MaxFramesPerSubmission = 2u;

    struct DownloadSlot {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        void* mapped = nullptr;
        uint32_t frameCount = 0;
        uint32_t firstFrame = 0;
        bool submitted = false;
    };

    struct ReplaySlot {
        VkBuffer uploadBuffer = VK_NULL_HANDLE;
        VkDeviceSize uploadOffset = 0;
        void* uploadMapped = nullptr;
        VkBuffer deviceBuffer = VK_NULL_HANDLE;
        VkDeviceSize deviceOffset = 0;
    };

    void clearDownloadSlot(DownloadSlot& slot);

    FrameSync& frameSync;
    SimulationHistory history;
    MemoryAllocator* allocator = nullptr;

    std::vector<DownloadSlot> downloadSlots;
    std::vector<ReplaySlot> replaySlots;

    uint32_t cellCount = 0;
    size_t frameBytes = 0;

    uint32_t submittedFrames = 0;
    uint32_t availableFrames = 0;

    bool recordingStopped = false;
    bool initialized = false;
};
