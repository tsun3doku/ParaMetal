#include "VoronoiSystem.hpp"

#include "vulkan/CommandBufferManager.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanDevice.hpp"

#include <iostream>

VoronoiSystem::VoronoiSystem(
    VulkanDevice& vulkanDevice,
    MemoryAllocator& memoryAllocator,
    CommandPool& commandPool) {
    voronoiSystemBuildStage = std::make_unique<VoronoiSystemBuildStage>(vulkanDevice, memoryAllocator, commandPool);
}

VoronoiSystem::~VoronoiSystem() = default;

void VoronoiSystem::setSeedPositions(const std::vector<glm::vec4>& positions) {
    runtime.setSeedPositions(positions);
}

void VoronoiSystem::setDomainGeometry(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& triangleIndices) {
    runtime.setDomainGeometry(positions, triangleIndices);
}

void VoronoiSystem::setEmbeddedGeometry(
    const std::vector<uint32_t>& runtimeModelIds,
    const std::vector<std::vector<glm::vec3>>& positions,
    const std::vector<std::vector<uint32_t>>& triangleIndices,
    const std::vector<std::vector<glm::vec3>>& surfacePositions,
    const std::vector<std::vector<uint32_t>>& surfaceVertexLocationTypes,
    const std::vector<std::vector<uint32_t>>& surfaceVertexElementIds,
    const std::vector<std::vector<glm::vec3>>& surfaceVertexBaryCoords,
    float volumePadding) {
    runtime.setEmbeddedGeometry(runtimeModelIds, positions, triangleIndices, surfacePositions,
                                surfaceVertexLocationTypes, surfaceVertexElementIds, surfaceVertexBaryCoords, volumePadding);
}

void VoronoiSystem::setParams(int voxelResolution) {
    runtime.setParams(voxelResolution);
}

void VoronoiSystem::setLloydParams(
    int iterations,
    float volumeThreshold,
    float damping) {
    runtime.setLloydParams(iterations, volumeThreshold, damping);
}

void VoronoiSystem::setContactRange(float range) {
    runtime.setContactRange(range);
}

bool VoronoiSystem::ensureConfigured() {
    if (!runtime.isReady()) {
        if (!rebuildVoronoiRuntime()) {
            std::cerr << "[VoronoiSystem] rebuildVoronoiRuntime returned false" << std::endl;
            return false;
        }
    }

    return true;
}

bool VoronoiSystem::rebuildVoronoiRuntime() {
    if (!voronoiSystemBuildStage->buildDomain(runtime)) {
        std::cerr << "[VoronoiSystem] buildDomain returned false" << std::endl;
        return false;
    }
    runtime.markReady();
    return true;
}
