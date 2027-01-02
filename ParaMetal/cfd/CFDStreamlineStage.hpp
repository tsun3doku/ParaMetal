#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include "../vulkan/VulkanExternalBuffer.hpp"
#include "../cuda/CudaExternalBuffer.hpp"
#include "../cuda/CudaBuffer.cuh"
#include "cuda/CFDStreamlines.cuh"

class VulkanDevice;

namespace cfd {
class CFDRuntime;
}

class CFDStreamlineStage {
public:
    static constexpr uint32_t MaxSegmentsPerLine = 256;

    explicit CFDStreamlineStage(VulkanDevice& vulkanDevice);
    ~CFDStreamlineStage();

    bool buildSeeds(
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
        cudaStream_t stream = nullptr);
    void cleanup();

    bool launch(const cfd::CFDStreamlineLaunch& input, cudaStream_t stream);
    bool clearOutput(cudaStream_t stream);

    const float4* seedPositions() const {
        return reinterpret_cast<const float4*>(d_seeds.get());
    }
    const uint32_t* seedFragments() const { return d_seedFragments.get(); }
    uint32_t seedCount() const { return seedCountValue; }
    float stepLength() const { return seedStepLength; }

    VkBuffer vertexBuffer() const { return outputExternal.getBuffer(); }
    VkDeviceSize vertexBufferOffset() const { return 0; }
    uint32_t vertexCount() const { return seedCountValue * MaxSegmentsPerLine * 2u; }
    bool isValid() const {
        return ready && outputExternal.isValid() && outputMapping.getPointer() != nullptr;
    }

private:
    bool createOutputBuffer(uint32_t seeds, int cudaDevice);
    float4* outVertices() const {
        return reinterpret_cast<float4*>(outputMapping.getPointer());
    }

    VulkanDevice& vulkanDevice;
    VulkanExternalBuffer outputExternal;
    CudaExternalBuffer outputMapping;
    VkDeviceSize outputSize = 0;
    uint32_t seedCountValue = 0;
    float seedStepLength = 0.0f;
    cudaUtils::CudaBuffer<glm::vec4> d_seeds;
    cudaUtils::CudaBuffer<uint32_t> d_seedFragments;
    bool ready = false;
};
