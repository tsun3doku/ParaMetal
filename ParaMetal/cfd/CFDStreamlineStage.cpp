#include "CFDStreamlineStage.hpp"

#include "CFDRuntime.hpp"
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
    d_seeds.reset();
    d_seedFragments.reset();
    seedCountValue = 0;
    seedStepLength = 0.0f;
}

bool CFDStreamlineStage::buildSeeds(
    cfd::CFDRuntime& runtime,
    int cudaDevice,
    const uint32_t* boundaryFaceIndices,
    const uint32_t* faceFragmentA,
    const uint32_t* faceBoundaryElements,
    const double* faceAreas,
    const glm::dvec3* faceAreaVectors,
    const glm::dvec3* faceMoments,
    const uint32_t* boundaryTypesHost,
    uint32_t boundaryFaceCount,
    uint32_t boundaryTypeCount,
    const fragmentQuery::DeviceFragmentGeometry& geometry,
    cudaStream_t stream) {
    cleanup();
    if (boundaryFaceCount > 0u) {
        if (!d_seeds.allocate(boundaryFaceCount) ||
            !d_seedFragments.allocate(boundaryFaceCount)) {
            cleanup();
            return false;
        }
    }
    uint32_t builtSeedCount = 0u;
    float builtStepLength = 0.0f;
    if (!runtime.buildStreamlineSeeds(
            boundaryFaceIndices,
            faceFragmentA,
            faceBoundaryElements,
            faceAreas,
            faceAreaVectors,
            faceMoments,
            boundaryTypesHost,
            boundaryFaceCount,
            boundaryTypeCount,
            d_seeds.get(),
            boundaryFaceCount,
            builtSeedCount,
            builtStepLength,
            geometry,
            d_seedFragments.get(),
            stream) ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync streamline seeds")) {
        cleanup();
        return false;
    }
    seedCountValue = builtSeedCount;
    seedStepLength = builtStepLength;
    if (seedCountValue > 0u && d_seeds.get() != nullptr && d_seedFragments.get() != nullptr) {
        if (!createOutputBuffer(seedCountValue, cudaDevice)) {
            std::cerr << "[CFDStreamlineStage] Streamline output unavailable; streamlines disabled"
                      << std::endl;
            cleanup();
        }
    }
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
    ready = true;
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
