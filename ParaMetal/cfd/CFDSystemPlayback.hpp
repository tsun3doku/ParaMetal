#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <vulkan/vulkan.h>

#include "../cuda/CudaBuffer.cuh"
#include "../runtime/SimulationHistory.hpp"

class MemoryAllocator;

class CFDSystemPlayback {
public:
    CFDSystemPlayback(MemoryAllocator& allocator, SimulationHistoryBudget& budget);

    ~CFDSystemPlayback();

    CFDSystemPlayback(const CFDSystemPlayback&) = delete;
    CFDSystemPlayback& operator=(const CFDSystemPlayback&) = delete;

    bool initialize(uint32_t nodeCount, uint32_t frameCapacity, uint32_t maxFramesInFlight);
    bool recordFrame(const float4* source, cudaStream_t stream);
    bool pollCompletedTransfers();
    bool stageFrameVulkan(uint32_t frame, uint32_t frameSlot, VkBuffer& outBuffer, VkDeviceSize& outOffset);

    const float4* uploadFrameCuda(uint32_t frame, cudaStream_t stream);

    void reset();
    void cleanup();

    uint32_t getRecordedFrameCount() const {
        return availableFrames;
    }

    bool isValid() const {
        return initialized;
    }

private:
    static constexpr uint32_t RecordingSlotCount = 4u;

    struct RecordingSlot {
        float4* data = nullptr;
        cudaEvent_t completion = nullptr;
    };

    struct StagingSlot {
        VkBuffer buffer = VK_NULL_HANDLE;
        VkDeviceSize offset = 0;
        void* mapped = nullptr;
    };

    bool completeOldestTransfer(bool wait);
    bool initializeCudaUpload();

    MemoryAllocator& allocator;
    SimulationHistory history;

    std::array<RecordingSlot, RecordingSlotCount> recordingSlots{};
    std::vector<StagingSlot> stagingSlots;

    cudaUtils::CudaBuffer<float4> playbackVelocity;

    float4* uploadData = nullptr;
    cudaEvent_t uploadCompletion = nullptr;
    bool uploadPending = false;

    uint32_t nodeCount = 0;

    uint32_t submittedFrames = 0;
    uint32_t availableFrames = 0;

    size_t frameBytes = 0;

    bool recordingStopped = false;
    bool initialized = false;
};
