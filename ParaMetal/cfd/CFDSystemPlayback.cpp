#include "CFDSystemPlayback.hpp"

#include "vulkan/VulkanDevice.hpp"
#include "../cuda/CudaCheck.cuh"

#include <glm/glm.hpp>

CFDSystemPlayback::~CFDSystemPlayback() {
    cleanup();
}

bool CFDSystemPlayback::initialize(VulkanDevice& device, int cudaDevice, uint32_t nodeCount_, uint32_t frameCapacity_) {
    cleanup();
    if (nodeCount_ == 0 || frameCapacity_ == 0) {
        return false;
    }

    const VkDeviceSize alignment = device.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;
    const VkDeviceSize rawStride = static_cast<VkDeviceSize>(nodeCount_) * sizeof(glm::vec4);
    const VkDeviceSize alignedStride = (rawStride + alignment - 1) & ~(alignment - 1);
    const VkDeviceSize totalSize = static_cast<VkDeviceSize>(frameCapacity_) * alignedStride;

    constexpr VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!historyExternal.initialize(device, totalSize, usage) ||
        !historyMapping.ensureMapped(historyExternal, cudaDevice)) {
        cleanup();
        return false;
    }

    nodeCount = nodeCount_;
    frameCapacity = frameCapacity_;
    recordedFrames = 0;
    frameStride = alignedStride;
    return true;
}

void CFDSystemPlayback::cleanup() {
    historyMapping.cleanup();
    historyExternal.cleanup();
    nodeCount = 0;
    frameCapacity = 0;
    recordedFrames = 0;
    frameStride = 0;
}

bool CFDSystemPlayback::recordFrame(const float4* source, cudaStream_t stream) {
    if (!isValid() || source == nullptr || recordedFrames >= frameCapacity) {
        return false;
    }
    auto* base = reinterpret_cast<uint8_t*>(historyMapping.getPointer());
    float4* destination = reinterpret_cast<float4*>(base + size_t(recordedFrames) * frameStride);
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(destination, source,
                            size_t(nodeCount) * sizeof(glm::vec4),
                            cudaMemcpyDeviceToDevice, stream),
            "record velocity history")) {
        return false;
    }
    ++recordedFrames;
    return true;
}

void CFDSystemPlayback::reset() {
    recordedFrames = 0;
}
