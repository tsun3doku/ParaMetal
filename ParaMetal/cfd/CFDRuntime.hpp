#pragma once

#include "../vulkan/VulkanExternalBuffer.hpp"
#include "../cuda/CudaExternalBuffer.hpp"
#include "../cuda/CudaBuffer.cuh"
#include "CFDGpuStructs.hpp"
#include <glm/glm.hpp>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <vulkan/vulkan.h>

class VulkanDevice;

namespace fragmentQuery {
struct DeviceFragmentGeometry;
}

namespace cfd {

class CFDRuntime {
public:
    CFDRuntime();
    ~CFDRuntime();

    bool initialize(
        VulkanDevice& device,
        int cudaDevice,
        uint32_t fluidNodeCount,
        uint32_t globalFaceCount,
        uint32_t globalBoundaryFaceCount);

    bool setBoundaryConditions(
        const std::vector<uint32_t>& domainBoundaryTypes,
        const std::vector<glm::vec3>& domainBoundaryVelocities,
        const std::vector<uint32_t>& boundaryConditionByElement,
        uint64_t boundaryMappingHash,
        uint64_t boundaryTypeHash,
        uint64_t boundaryValueHash);

    uint32_t boundaryConditionCount() const {
        return static_cast<uint32_t>(domainBoundaryTypes.size() + 1u);
    }
    uint32_t embeddedWallBoundary() const {
        return static_cast<uint32_t>(domainBoundaryTypes.size());
    }

    bool buildTopology(
        const uint32_t* fragmentOwnerModelIds,
        const glm::dvec3* fragmentCentroids,
        const double* fragmentVolumes,
        const uint32_t* faceFragmentA,
        const uint32_t* faceFragmentB,
        const double* faceAreas,
        const glm::dvec3* faceAreaVectors,
        const glm::dvec3* faceMoments,
        const uint8_t* faceTypes,
        const uint32_t* faceBoundaryElements,
        const uint32_t* boundaryFaceIndices,
        const uint32_t* inFragmentToFluid,
        const uint32_t* inFluidToFragment,
        uint32_t fragmentCount,
        uint32_t faceCount,
        uint32_t boundaryFaceCount,
        uint32_t spaceFragmentCount,
        cudaStream_t stream = nullptr);

    void cleanup();

    uint32_t getPressureComponentCount() const { return pressureComponentCount; }

    const uint2* faceCellsCuda() const { return d_faceCells.get(); }
    const float4* faceAreaVectorsCuda() const {
        return d_faceAreaVectors.get();
    }
    const uint32_t* faceGlobalIndexCuda() const { return d_faceGlobalIndex.get(); }
    const CFDBoundaryFaceGpu* boundaryFacesCuda() const { return d_boundaryFaces.get(); }
    const uint32_t* boundaryGlobalIndexCuda() const { return d_boundaryGlobalIndex.get(); }
    const uint32_t* boundarySourceFaceCuda() const { return d_boundarySourceFace.get(); }
    const float* cellVolumesCuda() const { return d_cellVolumes.get(); }
    const glm::vec4* cellCentroidsCuda() const {
        return reinterpret_cast<const glm::vec4*>(centroidMapping.getPointer());
    }
    const float4* viscousFaceGeometryCuda() const {
        return d_viscousFaceGeometry.get();
    }
    const uint32_t* pressureComponentsCuda() const { return d_pressureComponents.get(); }
    const uint32_t* fragmentToFluidCuda() const { return inFragmentToFluid; }
    const uint32_t* fluidToFragmentCuda() const { return inFluidToFragment; }
    const uint32_t* incidenceOffsetsCuda() const { return d_incidenceOffsets.get(); }
    const uint32_t* incidenceFacesCuda() const { return d_incidenceFaces.get(); }
    uint32_t flowFaceCount() const { return outFaceCount; }
    uint32_t flowBoundaryFaceCount() const { return outBoundaryFaceCount; }

    bool buildStreamlineSeeds(
        const uint32_t* boundaryFaceIndices,
        const uint32_t* faceFragmentA,
        const uint32_t* faceBoundaryElements,
        const double* faceAreas,
        const glm::dvec3* faceAreaVectors,
        const glm::dvec3* faceMoments,
        const uint32_t* boundaryTypesHost,
        uint32_t boundaryFaceCount,
        uint32_t boundaryTypeCount,
        glm::vec4* outSeeds,
        uint32_t seedCapacity,
        uint32_t& outSeedCount,
        float& outStepLength,
        const fragmentQuery::DeviceFragmentGeometry& geometry,
        uint32_t* outSeedFragments,
        cudaStream_t stream = nullptr);
    
    glm::vec4* velocityCuda() {
        return reinterpret_cast<glm::vec4*>(velocityMapping.getPointer());
    }

    float* faceFluxCuda() {
        return outFaceFluxMapping.getPointer();
    }

    float* boundaryFluxCuda() {
        return outBoundaryFluxMapping.getPointer();
    }

    VkBuffer velocityBuffer() const { return velocityExternal.getBuffer(); }
    VkBuffer faceFluxBuffer() const { return outFaceFlux.getBuffer(); }
    VkBuffer boundaryFluxBuffer() const { return outBoundaryFlux.getBuffer(); }
    VkBuffer velocityGradientsBuffer() const { return velocityGradientsExternal.getBuffer(); }
    VkBuffer cellCentroidBuffer() const { return centroidExternal.getBuffer(); }

    float4* velocityGradientsCuda() {
        return reinterpret_cast<float4*>(velocityGradientsMapping.getPointer());
    }

    const VulkanExternalBuffer& getFaceFluxExternalBuffer() const { return outFaceFlux; }
    const VulkanExternalBuffer& getBoundaryFluxExternalBuffer() const { return outBoundaryFlux; }

    uint32_t getFluidNodeCount() const { return inFluidNodeCount; }
    uint32_t getGlobalFaceCount() const { return inGlobalFaceCount; }
    uint32_t getGlobalBoundaryFaceCount() const { return inGlobalBoundaryFaceCount; }

private:
    void clearTopology();

    VulkanExternalBuffer velocityExternal;
    CudaExternalBuffer velocityMapping;

    VulkanExternalBuffer velocityGradientsExternal;
    CudaExternalBuffer velocityGradientsMapping;

    VulkanExternalBuffer outFaceFlux;
    CudaExternalBuffer outFaceFluxMapping;

    VulkanExternalBuffer outBoundaryFlux;
    CudaExternalBuffer outBoundaryFluxMapping;

    VulkanExternalBuffer centroidExternal;
    CudaExternalBuffer centroidMapping;

    const uint32_t* inFragmentToFluid = nullptr;
    const uint32_t* inFluidToFragment = nullptr;

    uint32_t inFluidNodeCount = 0;
    uint32_t inFragmentCount = 0;
    uint32_t inGlobalFaceCount = 0;
    uint32_t inGlobalBoundaryFaceCount = 0;

    uint32_t pressureComponentCount = 0;

    cudaUtils::CudaBuffer<uint2> d_faceCells;
    cudaUtils::CudaBuffer<float4> d_faceAreaVectors;
    cudaUtils::CudaBuffer<uint32_t> d_faceGlobalIndex;
    cudaUtils::CudaBuffer<CFDBoundaryFaceGpu> d_boundaryFaces;
    cudaUtils::CudaBuffer<uint32_t> d_boundaryGlobalIndex;
    cudaUtils::CudaBuffer<uint32_t> d_boundarySourceFace;
    cudaUtils::CudaBuffer<float> d_cellVolumes;
    cudaUtils::CudaBuffer<float4> d_viscousFaceGeometry;
    cudaUtils::CudaBuffer<uint32_t> d_pressureComponents;
    cudaUtils::CudaBuffer<uint32_t> d_incidenceOffsets;
    cudaUtils::CudaBuffer<uint32_t> d_incidenceFaces;
    uint32_t outFaceCount = 0;
    uint32_t outBoundaryFaceCount = 0;

    std::vector<uint32_t> domainBoundaryTypes;
    std::vector<glm::vec3> domainBoundaryVelocities;
    std::vector<uint32_t> boundaryConditionByElement;
    uint64_t boundaryMappingHash = 0;
    uint64_t boundaryTypeHash = 0;
    uint64_t boundaryValueHash = 0;
};

} // namespace cfd


