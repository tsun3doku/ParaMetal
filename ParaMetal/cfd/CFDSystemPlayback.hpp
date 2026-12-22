#pragma once

#include <cstdint>

#include <cuda_runtime.h>
#include <vulkan/vulkan.h>

#include "../vulkan/VulkanExternalBuffer.hpp"
#include "../cuda/CudaExternalBuffer.hpp"

class VulkanDevice;

// Per-step velocity frames stored with aligned frame stride.
class CFDSystemPlayback {
public:
    ~CFDSystemPlayback();

    bool initialize(VulkanDevice& device, int cudaDevice, uint32_t nodeCount, uint32_t frameCapacity);
    void cleanup();

    bool recordFrame(const float4* source, cudaStream_t stream);

    void reset();

    const float4* frameCuda(uint32_t frame) const {
        if (frame >= recordedFrames) return nullptr;
        const auto* base = reinterpret_cast<const uint8_t*>(historyMapping.getPointer());
        return reinterpret_cast<const float4*>(base + size_t(frame) * frameStride);
    }

    uint32_t getRecordedFrameCount() const { return recordedFrames; }
    uint32_t getFrameCapacity() const { return frameCapacity; }
    uint32_t getNodeCount() const { return nodeCount; }
    VkDeviceSize getFrameStride() const { return frameStride; }
    bool isValid() const { return historyExternal.isValid() && historyMapping.getPointer() != nullptr; }

    VkBuffer getHistoryBuffer() const { return historyExternal.getBuffer(); }
    VkDeviceSize getHistoryBufferOffset() const { return 0; }

private:
    VulkanExternalBuffer historyExternal;
    CudaExternalBuffer historyMapping;
    uint32_t nodeCount = 0;
    uint32_t frameCapacity = 0;
    uint32_t recordedFrames = 0;
    VkDeviceSize frameStride = 0;
};
