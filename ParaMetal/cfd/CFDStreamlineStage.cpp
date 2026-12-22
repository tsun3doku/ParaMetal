#include "CFDStreamlineStage.hpp"

#include "../cuda/CudaCheck.cuh"
#include "vulkan/VulkanDevice.hpp"

#include <iostream>

CFDStreamlineStage::CFDStreamlineStage(VulkanDevice& vulkanDevice)
    : vulkanDevice(vulkanDevice) {
}

CFDStreamlineStage::~CFDStreamlineStage() {
    cleanup();
}

void CFDStreamlineStage::cleanup() {
    ready = false;
    outputMapping.cleanup();
    outputExternal.cleanup();
    outputSize = 0;
    seedCount = 0;
}

bool CFDStreamlineStage::initialize(uint32_t seeds, int cudaDevice) {
    cleanup();
    if (seeds == 0u) {
        return false;
    }
    if (!createOutputBuffer(seeds, cudaDevice)) {
        cleanup();
        return false;
    }
    seedCount = seeds;
    ready = true;
    return true;
}

bool CFDStreamlineStage::createOutputBuffer(uint32_t seeds, int cudaDevice) {
    const VkDeviceSize bytes =
        VkDeviceSize(seeds) * MaxSegmentsPerLine * 2u * sizeof(glm::vec4);
    constexpr VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!outputExternal.initialize(vulkanDevice, bytes, usage) ||
        !outputMapping.ensureMapped(outputExternal, cudaDevice)) {
        std::cerr << "[CFDStreamlineStage] Failed to allocate CUDA-interoperable line vertex buffer ("
                  << (bytes / (1024u * 1024u)) << " MB)." << std::endl;
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaMemset(outVertices(), 0, size_t(bytes)),
            "clear streamline vertex buffer")) {
        return false;
    }
    outputSize = bytes;
    return true;
}

bool CFDStreamlineStage::launch(const cfd::CFDStreamlineLaunch& input, cudaStream_t stream) {
    if (!isValid()) return false;
    cfd::CFDStreamlineLaunch launchInput = input;
    launchInput.outVertices = outVertices();
    return cfd::launchCFDStreamlines(launchInput, stream);
}

bool CFDStreamlineStage::clearOutput(cudaStream_t stream) {
    if (!isValid()) return false;
    return cudaUtils::cudaCheck(
        cudaMemsetAsync(outVertices(), 0, size_t(outputSize), stream),
        "clear streamline vertex buffer");
}
