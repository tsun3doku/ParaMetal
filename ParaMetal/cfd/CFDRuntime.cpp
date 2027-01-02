#include "CFDRuntime.hpp"
#include "CFDBoundaryConditions.hpp"
#include "vulkan/VulkanDevice.hpp"

namespace cfd {

CFDRuntime::CFDRuntime() = default;

CFDRuntime::~CFDRuntime() {
    cleanup();
}

bool CFDRuntime::initialize(
    VulkanDevice& device,
    int cudaDevice,
    uint32_t fluidNodeCount,
    uint32_t globalFaceCount,
    uint32_t globalBoundaryFaceCount) {
    cleanup();

    inFluidNodeCount = fluidNodeCount;
    inGlobalFaceCount = globalFaceCount;
    inGlobalBoundaryFaceCount = globalBoundaryFaceCount;

    constexpr VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    if (fluidNodeCount > 0) {
        const VkDeviceSize size = static_cast<VkDeviceSize>(fluidNodeCount) * sizeof(glm::vec4);
        if (!velocityExternal.initialize(device, size, usage)) {
            cleanup();
            return false;
        }
        if (!velocityMapping.ensureMapped(velocityExternal, cudaDevice)) {
            cleanup();
            return false;
        }

        const VkDeviceSize gradSize = static_cast<VkDeviceSize>(fluidNodeCount) * 3 * sizeof(glm::vec4);
        if (!velocityGradientsExternal.initialize(device, gradSize, usage)) {
            cleanup();
            return false;
        }
        if (!velocityGradientsMapping.ensureMapped(velocityGradientsExternal, cudaDevice)) {
            cleanup();
            return false;
        }

        if (!centroidExternal.initialize(device, size, usage)) {
            cleanup();
            return false;
        }
        if (!centroidMapping.ensureMapped(centroidExternal, cudaDevice)) {
            cleanup();
            return false;
        }
    }

    if (globalFaceCount > 0) {
        const VkDeviceSize size = static_cast<VkDeviceSize>(globalFaceCount) * sizeof(float);
        if (!outFaceFlux.initialize(device, size, usage)) {
            cleanup();
            return false;
        }
        if (!outFaceFluxMapping.ensureMapped(outFaceFlux, cudaDevice)) {
            cleanup();
            return false;
        }
    }

    if (globalBoundaryFaceCount > 0) {
        const VkDeviceSize size = static_cast<VkDeviceSize>(globalBoundaryFaceCount) * sizeof(float);
        if (!outBoundaryFlux.initialize(device, size, usage)) {
            cleanup();
            return false;
        }
        if (!outBoundaryFluxMapping.ensureMapped(outBoundaryFlux, cudaDevice)) {
            cleanup();
            return false;
        }
    }

    return true;
}

bool CFDRuntime::setBoundaryConditions(
    const std::vector<uint32_t>& types,
    const std::vector<glm::vec3>& velocities,
    const std::vector<uint32_t>& conditionByElement,
    uint64_t mappingHash,
    uint64_t typeHash,
    uint64_t valueHash) {
    if (types.size() != velocities.size()) {
        return false;
    }
    for (uint32_t type : types) {
        if (type > BoundaryTypePressureOutlet) {
            return false;
        }
    }
    const uint32_t conditionCount = static_cast<uint32_t>(types.size() + 1u);
    for (uint32_t condition : conditionByElement) {
        if (condition >= conditionCount) {
            return false;
        }
    }
    domainBoundaryTypes = types;
    domainBoundaryVelocities = velocities;
    boundaryConditionByElement = conditionByElement;
    boundaryMappingHash = mappingHash;
    boundaryTypeHash = typeHash;
    boundaryValueHash = valueHash;
    return true;
}

void CFDRuntime::cleanup() {
    clearTopology();
    domainBoundaryTypes.clear();
    domainBoundaryVelocities.clear();
    boundaryConditionByElement.clear();
    boundaryMappingHash = 0;
    boundaryTypeHash = 0;
    boundaryValueHash = 0;
    velocityMapping.cleanup();
    velocityGradientsMapping.cleanup();
    outFaceFluxMapping.cleanup();
    outBoundaryFluxMapping.cleanup();
    centroidMapping.cleanup();

    velocityExternal.cleanup();
    velocityGradientsExternal.cleanup();
    outFaceFlux.cleanup();
    outBoundaryFlux.cleanup();
    centroidExternal.cleanup();

    inFluidNodeCount = 0;
    inGlobalFaceCount = 0;
    inGlobalBoundaryFaceCount = 0;
}

} // namespace cfd
