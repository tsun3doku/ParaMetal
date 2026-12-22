#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>
#include <vulkan/vulkan.h>

#include "../vulkan/VulkanExternalBuffer.hpp"
#include "../cuda/CudaExternalBuffer.hpp"
#include "cuda/CFDStreamlines.cuh"

class VulkanDevice;

class CFDStreamlineStage {
public:
    static constexpr uint32_t MaxSegmentsPerLine = 256;

    explicit CFDStreamlineStage(VulkanDevice& vulkanDevice);
    ~CFDStreamlineStage();

    bool initialize(uint32_t seeds, int cudaDevice);
    void cleanup();

    bool launch(const cfd::CFDStreamlineLaunch& input, cudaStream_t stream);
    bool clearOutput(cudaStream_t stream);

    VkBuffer vertexBuffer() const { return outputExternal.getBuffer(); }
    VkDeviceSize vertexBufferOffset() const { return 0; }
    uint32_t vertexCount() const { return seedCount * MaxSegmentsPerLine * 2u; }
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
    uint32_t seedCount = 0;
    bool ready = false;
};
