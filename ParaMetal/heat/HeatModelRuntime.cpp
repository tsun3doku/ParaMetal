#include "HeatModelRuntime.hpp"

#include "cuda/CudaVulkanDevice.hpp"
#include "heat/HeatSystemPlayback.hpp"
#include "util/GeometryUtils.hpp"
#include "vulkan/CommandBufferManager.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>
#include <map>

HeatModelRuntime::HeatModelRuntime(
    VulkanDevice& device,
    MemoryAllocator& allocator,
    const std::vector<glm::vec3>& surfacePositions,
    const std::vector<glm::vec3>& surfaceNormals,
    const std::vector<uint32_t>& surfaceTriangleIndices,
    float initialTemperatureValueC)
    : vulkanDevice(device),
      memoryAllocator(allocator),
      surfacePositions(surfacePositions),
      surfaceNormals(surfaceNormals),
      surfaceTriangleIndices(surfaceTriangleIndices),
      initialTemperatureC(initialTemperatureValueC) {
    initialized = !surfacePositions.empty() &&
        surfaceNormals.size() == surfacePositions.size() &&
        !surfaceTriangleIndices.empty();
}

HeatModelRuntime::~HeatModelRuntime() {
    cleanup();
}

void HeatModelRuntime::setMaterialProperties(float density, float specificHeat, float conductivity) {
    this->density = density;
    this->specificHeat = specificHeat;
    this->conductivity = conductivity;
}

void HeatModelRuntime::clearSurfaceBuffers() {
    if (surfaceBuffer != VK_NULL_HANDLE || surfaceGradientBuffer != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(vulkanDevice.getDevice());
    }
    freeBuffer(memoryAllocator, surfaceBuffer, surfaceBufferOffset);
    freeBuffer(memoryAllocator, surfaceGradientBuffer, surfaceGradientBufferOffset);
}

bool HeatModelRuntime::allocateSurfaceBuffers(CommandPool& uploadPool) {
    clearSurfaceBuffers();
    const size_t vertexCount = getSurfaceVertexCount();
    if (vertexCount == 0 || surfaceNormals.size() != vertexCount ||
        surfaceTriangleIndices.size() < 3) {
        return false;
    }

    const std::vector<float> vertexAreas = computeVertexAreas(surfacePositions, surfaceTriangleIndices);
    std::vector<heat::SurfacePoint> surfacePoints(vertexCount);
    for (size_t vertexId = 0; vertexId < vertexCount; ++vertexId) {
        heat::SurfacePoint& surfacePoint = surfacePoints[vertexId];
        surfacePoint.position = surfacePositions[vertexId];
        surfacePoint.temperatureC = initialTemperatureC;
        surfacePoint.normal = surfaceNormals[vertexId];
        surfacePoint.vertexArea = vertexId < vertexAreas.size() ? vertexAreas[vertexId] : 0.0f;
        surfacePoint.color = glm::vec4(1.0f);
    }

    const VkDeviceSize storageAlignment =
        vulkanDevice.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;
    VkBuffer newSurfaceBuffer = VK_NULL_HANDLE;
    VkDeviceSize newSurfaceOffset = 0;
    VkBuffer newGradientBuffer = VK_NULL_HANDLE;
    VkDeviceSize newGradientOffset = 0;
    if (uploadDeviceBuffer(
            memoryAllocator,
            uploadPool,
            surfacePoints.data(),
            sizeof(heat::SurfacePoint) * vertexCount,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            storageAlignment,
            newSurfaceBuffer,
            newSurfaceOffset) != VK_SUCCESS) {
        return false;
    }
    std::vector<glm::vec4> zeroGradients(vertexCount, glm::vec4(0.0f));
    if (uploadDeviceBuffer(
            memoryAllocator,
            uploadPool,
            zeroGradients.data(),
            sizeof(glm::vec4) * vertexCount,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            storageAlignment,
            newGradientBuffer,
            newGradientOffset) != VK_SUCCESS) {
        freeBuffer(memoryAllocator, newSurfaceBuffer, newSurfaceOffset);
        return false;
    }
    surfaceBuffer = newSurfaceBuffer;
    surfaceBufferOffset = newSurfaceOffset;
    surfaceGradientBuffer = newGradientBuffer;
    surfaceGradientBufferOffset = newGradientOffset;
    return true;
}

void HeatModelRuntime::cleanup() {
    clearSurfaceBuffers();
    clearGMLSSurfaceBuffers();
    if (playback) {
        playback->cleanup();
        playback.reset();
    }

    surfaceComputeSets.fill(VK_NULL_HANDLE);
    surfaceGradientComputeSets.fill(VK_NULL_HANDLE);
    surfaceHistoryComputeSets.fill(VK_NULL_HANDLE);
    surfaceGradientHistorySets.fill(VK_NULL_HANDLE);

    cleanupSimulationBuffers();
    initialized = false;
}

void HeatModelRuntime::cleanupPlayback() {
    if (playback) {
        playback->cleanup();
        playback.reset();
    }
}

bool HeatModelRuntime::initializePlayback(uint32_t frameCapacity) {
    if (simNodeCount == 0 || frameCapacity == 0) return true;
    if (!tempBufferA.isValid() || !tempBufferB.isValid()) return false;
    if (!playback) {
        playback = std::make_unique<HeatSystemPlayback>();
    }
    if (playback->isValid() &&
        playback->getFrameCapacity() == frameCapacity &&
        playback->getNodeCount() == simNodeCount) {
        return true;
    }
    if (!playback->initialize(vulkanDevice, memoryAllocator, simNodeCount, frameCapacity)) {
        playback->cleanup();
        playback.reset();
        return false;
    }
    return true;
}

bool HeatModelRuntime::allocateGMLSSurfaceBuffers(
    size_t stencilCount,
    size_t valueWeightCount,
    size_t gradientWeightCount) {
    clearGMLSSurfaceBuffers();
    if (stencilCount == 0 || valueWeightCount == 0 || gradientWeightCount == 0) {
        return false;
    }
    const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        return false;
    }
    const auto allocateMapped = [&](VulkanExternalBuffer& buffer,
                                    CudaExternalBuffer& cudaBuffer,
                                    size_t bytes) {
        return buffer.initialize(
                   vulkanDevice, VkDeviceSize(bytes),
                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) &&
            cudaBuffer.ensureMapped(buffer, cudaDevice);
    };
    if (!allocateMapped(gmlsStencilBuffer, cudaGmlsStencilBuffer,
                        stencilCount * sizeof(heat::GMLSSurfaceStencil)) ||
        !allocateMapped(gmlsValueWeightBuffer, cudaGmlsValueWeightBuffer,
                        valueWeightCount * sizeof(gmls::GMLSValueWeight)) ||
        !allocateMapped(gmlsGradientWeightBuffer, cudaGmlsGradientWeightBuffer,
                        gradientWeightCount * sizeof(gmls::GMLSGradientWeight))) {
        clearGMLSSurfaceBuffers();
        return false;
    }
    gmlsStencilCount = stencilCount;
    gmlsSurfaceWeightCount = valueWeightCount;
    gmlsSurfaceGradientWeightCount = gradientWeightCount;
    return true;
}

heat::GMLSSurfaceStencil* HeatModelRuntime::gmlsStencilDevice() const {
    return reinterpret_cast<heat::GMLSSurfaceStencil*>(cudaGmlsStencilBuffer.getPointer());
}

gmls::GMLSValueWeight* HeatModelRuntime::gmlsValueWeightDevice() const {
    return reinterpret_cast<gmls::GMLSValueWeight*>(cudaGmlsValueWeightBuffer.getPointer());
}

gmls::GMLSGradientWeight* HeatModelRuntime::gmlsGradientWeightDevice() const {
    return reinterpret_cast<gmls::GMLSGradientWeight*>(
        cudaGmlsGradientWeightBuffer.getPointer());
}

void HeatModelRuntime::clearGMLSSurfaceBuffers() {
    if (gmlsStencilCount > 0 || gmlsSurfaceWeightCount > 0 ||
        gmlsSurfaceGradientWeightCount > 0) {
        (void)cudaDeviceSynchronize();
    }
    cudaGmlsStencilBuffer.cleanup();
    cudaGmlsValueWeightBuffer.cleanup();
    cudaGmlsGradientWeightBuffer.cleanup();
    gmlsStencilBuffer.cleanup();
    gmlsValueWeightBuffer.cleanup();
    gmlsGradientWeightBuffer.cleanup();
    gmlsStencilCount = 0;
    gmlsSurfaceWeightCount = 0;
    gmlsSurfaceGradientWeightCount = 0;
}

bool HeatModelRuntime::updateAllDescriptors(
    VkDescriptorSetLayout surfaceLayout,
    VkDescriptorSetLayout gradientLayout,
    VkDescriptorPool surfacePool,
    bool forceReallocate) {
    const size_t surfaceVertexCount = getSurfaceVertexCount();
    if (surfaceVertexCount == 0 ||
        gmlsStencilDevice() == nullptr ||
        gmlsValueWeightDevice() == nullptr ||
        gmlsGradientWeightDevice() == nullptr ||
        surfaceBuffer == VK_NULL_HANDLE ||
        surfaceGradientBuffer == VK_NULL_HANDLE ||
        !tempBufferA.isValid() ||
        !tempBufferB.isValid() ||
        simNodeCount == 0) {
        return false;
    }

    if (forceReallocate) {
        surfaceComputeSets.fill(VK_NULL_HANDLE);
        surfaceGradientComputeSets.fill(VK_NULL_HANDLE);
        surfaceHistoryComputeSets.fill(VK_NULL_HANDLE);
        surfaceGradientHistorySets.fill(VK_NULL_HANDLE);
    }

    if (surfaceComputeSets[0] == VK_NULL_HANDLE || surfaceComputeSets[1] == VK_NULL_HANDLE) {
        const std::array<VkDescriptorSetLayout, 2> layouts{surfaceLayout, surfaceLayout};
        VkDescriptorSetAllocateInfo allocInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, surfacePool, 2, layouts.data()};
        std::array<VkDescriptorSet, 2> sets{VK_NULL_HANDLE, VK_NULL_HANDLE};
        if (vkAllocateDescriptorSets(vulkanDevice.getDevice(), &allocInfo, sets.data()) != VK_SUCCESS) {
            return false;
        }
        surfaceComputeSets = sets;
    }

    if (surfaceGradientComputeSets[0] == VK_NULL_HANDLE ||
        surfaceGradientComputeSets[1] == VK_NULL_HANDLE) {
        const std::array<VkDescriptorSetLayout, 2> layouts{gradientLayout, gradientLayout};
        VkDescriptorSetAllocateInfo allocInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, surfacePool, 2, layouts.data()};
        std::array<VkDescriptorSet, 2> sets{VK_NULL_HANDLE, VK_NULL_HANDLE};
        if (vkAllocateDescriptorSets(vulkanDevice.getDevice(), &allocInfo, sets.data()) != VK_SUCCESS) {
            return false;
        }
        surfaceGradientComputeSets = sets;
    }

    if (surfaceHistoryComputeSets[0] == VK_NULL_HANDLE ||
        surfaceHistoryComputeSets[1] == VK_NULL_HANDLE ||
        surfaceGradientHistorySets[0] == VK_NULL_HANDLE ||
        surfaceGradientHistorySets[1] == VK_NULL_HANDLE) {
        const std::array<VkDescriptorSetLayout, 4> layouts{
            surfaceLayout, surfaceLayout, gradientLayout, gradientLayout};
        VkDescriptorSetAllocateInfo allocInfo{
            VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, surfacePool, 4, layouts.data()};
        std::array<VkDescriptorSet, 4> sets{
            VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
        if (vkAllocateDescriptorSets(vulkanDevice.getDevice(), &allocInfo, sets.data()) != VK_SUCCESS) {
            return false;
        }
        surfaceHistoryComputeSets = {sets[0], sets[1]};
        surfaceGradientHistorySets = {sets[2], sets[3]};
    }

    if (surfaceComputeSets[0] == VK_NULL_HANDLE || surfaceComputeSets[1] == VK_NULL_HANDLE ||
        surfaceGradientComputeSets[0] == VK_NULL_HANDLE || surfaceGradientComputeSets[1] == VK_NULL_HANDLE ||
        surfaceHistoryComputeSets[0] == VK_NULL_HANDLE || surfaceHistoryComputeSets[1] == VK_NULL_HANDLE ||
        surfaceGradientHistorySets[0] == VK_NULL_HANDLE || surfaceGradientHistorySets[1] == VK_NULL_HANDLE) {
        return false;
    }

    VkDescriptorBufferInfo surfaceInfo{
        surfaceBuffer, surfaceBufferOffset, sizeof(heat::SurfacePoint) * surfaceVertexCount};
    VkDescriptorBufferInfo gradientInfo{
        surfaceGradientBuffer, surfaceGradientBufferOffset, sizeof(glm::vec4) * surfaceVertexCount};
    VkDescriptorBufferInfo gmlsStencilInfo{
        gmlsStencilBuffer.getBuffer(), 0, gmlsStencilCount * sizeof(heat::GMLSSurfaceStencil)};
    VkDescriptorBufferInfo gmlsValueWeightInfo{
        gmlsValueWeightBuffer.getBuffer(), 0, gmlsSurfaceWeightCount * sizeof(gmls::GMLSValueWeight)};
    VkDescriptorBufferInfo gmlsGradientWeightInfo{
        gmlsGradientWeightBuffer.getBuffer(), 0,
        gmlsSurfaceGradientWeightCount * sizeof(gmls::GMLSGradientWeight)};
    const std::array<VkBuffer, 2> tempBuffers{tempBufferA.getBuffer(), tempBufferB.getBuffer()};

    for (uint32_t pass = 0; pass < 2; ++pass) {
        VkDescriptorBufferInfo nodeTempInfo{tempBuffers[pass], 0, simNodeCount * sizeof(float)};
        const VkDescriptorSet surfaceSet = surfaceComputeSets[pass];
        const VkDescriptorSet gradientSet = surfaceGradientComputeSets[pass];
        const std::array<VkWriteDescriptorSet, 4> sTempWrites{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, surfaceSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &nodeTempInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, surfaceSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &surfaceInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, surfaceSet, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsStencilInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, surfaceSet, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsValueWeightInfo, nullptr}}};
        vkUpdateDescriptorSets(vulkanDevice.getDevice(),
            static_cast<uint32_t>(sTempWrites.size()), sTempWrites.data(), 0, nullptr);

        const std::array<VkWriteDescriptorSet, 5> sGradWrites{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientSet, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &nodeTempInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientSet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &surfaceInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientSet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gradientInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientSet, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsStencilInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientSet, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsGradientWeightInfo, nullptr}}};
        vkUpdateDescriptorSets(vulkanDevice.getDevice(),
            static_cast<uint32_t>(sGradWrites.size()), sGradWrites.data(), 0, nullptr);
    }

    for (uint32_t pass = 0; pass < 2; ++pass) {
        const VkDescriptorSet historySet = surfaceHistoryComputeSets[pass];
        const VkDescriptorSet gradientHistorySet = surfaceGradientHistorySets[pass];
        const std::array<VkWriteDescriptorSet, 3> hTempWrites{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, historySet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &surfaceInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, historySet, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsStencilInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, historySet, 11, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsValueWeightInfo, nullptr}}};
        vkUpdateDescriptorSets(vulkanDevice.getDevice(),
            static_cast<uint32_t>(hTempWrites.size()), hTempWrites.data(), 0, nullptr);

        const std::array<VkWriteDescriptorSet, 4> hGradWrites{{
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientHistorySet, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &surfaceInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientHistorySet, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gradientInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientHistorySet, 10, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsStencilInfo, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, gradientHistorySet, 12, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &gmlsGradientWeightInfo, nullptr}}};
        vkUpdateDescriptorSets(vulkanDevice.getDevice(),
            static_cast<uint32_t>(hGradWrites.size()), hGradWrites.data(), 0, nullptr);
    }
    return true;
}

bool HeatModelRuntime::setVolumetricPowerDensity(float powerDensity) {
    if (!std::isfinite(powerDensity)) return false;
    volumetricPowerDensity = powerDensity;
    return true;
}


bool HeatModelRuntime::ensureSimulationBuffers(uint32_t nodeCount) {
    if (this->simNodeCount == nodeCount && tempBufferA.isValid() && tempBufferB.isValid()) {
        return true;
    }

    cleanupSimulationBuffers();
    this->simNodeCount = nodeCount;

    if (nodeCount == 0) return true;

    const VkDeviceSize byteSize = nodeCount * sizeof(float);
    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (!tempBufferA.initialize(vulkanDevice, byteSize, usage)) {
        std::cerr << "[HeatSystem] ensureSimulationBuffers FAILED: tempBufferA.initialize"
                  << " nodeCount=" << nodeCount << " byteSize=" << byteSize << std::endl;
        return false;
    }
    if (!tempBufferB.initialize(vulkanDevice, byteSize, usage)) {
        std::cerr << "[HeatSystem] ensureSimulationBuffers FAILED: tempBufferB.initialize"
                  << " nodeCount=" << nodeCount << " byteSize=" << byteSize << std::endl;
        return false;
    }
    return true;
}

void HeatModelRuntime::cleanupSimulationBuffers() {
    cudaTempBufferA.cleanup();
    cudaTempBufferB.cleanup();
    tempBufferA.cleanup();
    tempBufferB.cleanup();
}

void HeatModelRuntime::updateHistoryDescriptorOffset(uint32_t displayFrame, uint32_t currentFrame) {
    const bool useB = (currentFrame % 2) == 1;
    const VkDescriptorSet historySet = surfaceHistoryComputeSets[useB ? 1u : 0u];
    const VkDescriptorSet gradientSet = surfaceGradientHistorySets[useB ? 1u : 0u];

    if (historySet == VK_NULL_HANDLE ||
        gradientSet == VK_NULL_HANDLE ||
        !playback || !playback->isValid() ||
        simNodeCount == 0 ||
        displayFrame >= playback->getRecordedFrameCount()) {
        return;
    }

    VkDeviceSize offset =
        playback->getHistoryBufferOffset() +
        static_cast<VkDeviceSize>(displayFrame) * playback->getFrameStride();
    VkDeviceSize size = static_cast<VkDeviceSize>(simNodeCount) * sizeof(float);

    VkDescriptorBufferInfo bufferInfo{};
    bufferInfo.buffer = playback->getHistoryBuffer();
    bufferInfo.offset = offset;
    bufferInfo.range = size;

    VkWriteDescriptorSet write{};
    write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    write.dstSet = historySet;
    write.dstBinding = 0;
    write.dstArrayElement = 0;
    write.descriptorCount = 1;
    write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    write.pBufferInfo = &bufferInfo;

    vkUpdateDescriptorSets(vulkanDevice.getDevice(), 1, &write, 0, nullptr);

    write.dstSet = gradientSet;
    vkUpdateDescriptorSets(vulkanDevice.getDevice(), 1, &write, 0, nullptr);
}
