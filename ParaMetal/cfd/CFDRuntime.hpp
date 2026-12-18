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

    bool buildTopology(
        const uint32_t* fragmentOwnerModelIds,
        const glm::dvec3* fragmentCentroids,
        const double* fragmentVolumes,
        const uint32_t* faceFragmentA,
        const uint32_t* faceFragmentB,
        const double* faceAreasA,
        const double* faceAreasB,
        const glm::dvec3* faceAreaVectorsA,
        const glm::dvec3* faceAreaVectorsB,
        const glm::dvec3* faceMomentsA,
        const glm::dvec3* faceMomentsB,
        const uint8_t* faceTypes,
        const uint32_t* faceDomainFaces,
        const uint32_t* boundaryFaceIndices,
        const uint32_t* spaceToFragmentIndex,
        uint32_t fragmentCount,
        uint32_t faceCount,
        uint32_t boundaryFaceCount,
        uint32_t spaceFragmentCount,
        cudaStream_t stream = nullptr);

    void cleanup();

    uint32_t pressureComponentCount() const { return outPressureComponentCount; }

    const uint2* faceCellsCuda() const { return d_faceCells.get(); }
    const float4* faceAreaVectorsCuda() const {
        return d_faceAreaVectors.get();
    }
    const uint32_t* faceGlobalIndexCuda() const { return d_faceGlobalIndex.get(); }
    const CFDBoundaryFaceGpu* boundaryFacesCuda() const { return d_boundaryFaces.get(); }
    const uint32_t* boundaryGlobalIndexCuda() const { return d_boundaryGlobalIndex.get(); }
    const uint32_t* boundarySourceFaceCuda() const { return d_boundarySourceFace.get(); }
    const float* cellVolumesCuda() const { return d_cellVolumes.get(); }
    const glm::vec4* cellCentroidsCuda() const { return d_cellCentroids.get(); }
    const float4* viscousFaceGeometryCuda() const {
        return d_viscousFaceGeometry.get();
    }
    const uint32_t* pressureComponentsCuda() const { return d_pressureComponents.get(); }
    const uint32_t* fragmentToFluidCuda() const { return d_fragmentToFluid.get(); }
    const uint32_t* fluidToFragmentCuda() const { return d_fluidToFragment.get(); }
    const uint32_t* incidenceOffsetsCuda() const { return d_incidenceOffsets.get(); }
    const uint32_t* incidenceFacesCuda() const { return d_incidenceFaces.get(); }
    uint32_t flowFaceCount() const { return outFaceCount; }
    uint32_t flowBoundaryFaceCount() const { return outBoundaryFaceCount; }

    bool buildStreamlineSeeds(
        const uint32_t* boundaryFaceIndices,
        const uint32_t* faceFragmentA,
        const uint32_t* faceDomainFaces,
        const double* faceAreasA,
        const glm::dvec3* faceAreaVectorsA,
        const glm::dvec3* faceMomentsA,
        const uint32_t* boundaryTypesHost,
        uint32_t boundaryFaceCount,
        uint32_t boundaryTypeCount,
        glm::vec4* outSeeds,
        uint32_t seedCapacity,
        uint32_t& outSeedCount,
        float& outStepLength,
        cudaStream_t stream = nullptr);

    bool buildSeedToFluidMapping(
        const uint32_t* seedToSpaceIndex,
        const uint32_t* spaceToFragmentIndex,
        uint32_t seedCount,
        uint32_t spaceFragmentCount,
        uint32_t* outSeedToFluid,
        cudaStream_t stream = nullptr);

    bool writeFluidCentroids(glm::vec4* outCentroids, cudaStream_t stream = nullptr);

    void clearTopology();

    glm::vec4* velocityCuda() {
        return reinterpret_cast<glm::vec4*>(outVelocityMapping.getPointer());
    }

    float* faceFluxCuda() {
        return outFaceFluxMapping.getPointer();
    }

    float* boundaryFluxCuda() {
        return outBoundaryFluxMapping.getPointer();
    }

    VkBuffer velocityBuffer() const { return outVelocity.getBuffer(); }
    VkBuffer faceFluxBuffer() const { return outFaceFlux.getBuffer(); }
    VkBuffer boundaryFluxBuffer() const { return outBoundaryFlux.getBuffer(); }
    VkBuffer velocityGradientsBuffer() const { return outVelocityGradients.getBuffer(); }

    float4* velocityGradientsCuda() {
        return reinterpret_cast<float4*>(outVelocityGradientsMapping.getPointer());
    }

    const VulkanExternalBuffer& getVelocityExternalBuffer() const { return outVelocity; }
    const VulkanExternalBuffer& getFaceFluxExternalBuffer() const { return outFaceFlux; }
    const VulkanExternalBuffer& getBoundaryFluxExternalBuffer() const { return outBoundaryFlux; }
    const VulkanExternalBuffer& getVelocityGradientsExternalBuffer() const { return outVelocityGradients; }

    uint32_t getFluidNodeCount() const { return inFluidNodeCount; }
    uint32_t getGlobalFaceCount() const { return inGlobalFaceCount; }
    uint32_t getGlobalBoundaryFaceCount() const { return inGlobalBoundaryFaceCount; }

private:
    VulkanExternalBuffer outVelocity;
    CudaExternalBuffer outVelocityMapping;

    VulkanExternalBuffer outVelocityGradients;
    CudaExternalBuffer outVelocityGradientsMapping;

    VulkanExternalBuffer outFaceFlux;
    CudaExternalBuffer outFaceFluxMapping;

    VulkanExternalBuffer outBoundaryFlux;
    CudaExternalBuffer outBoundaryFluxMapping;

    uint32_t inFluidNodeCount = 0;
    uint32_t inFragmentCount = 0;
    uint32_t inGlobalFaceCount = 0;
    uint32_t inGlobalBoundaryFaceCount = 0;

    uint32_t outPressureComponentCount = 0;

    cudaUtils::CudaBuffer<uint2> d_faceCells;
    cudaUtils::CudaBuffer<float4> d_faceAreaVectors;
    cudaUtils::CudaBuffer<uint32_t> d_faceGlobalIndex;
    cudaUtils::CudaBuffer<CFDBoundaryFaceGpu> d_boundaryFaces;
    cudaUtils::CudaBuffer<uint32_t> d_boundaryGlobalIndex;
    cudaUtils::CudaBuffer<uint32_t> d_boundarySourceFace;
    cudaUtils::CudaBuffer<float> d_cellVolumes;
    cudaUtils::CudaBuffer<glm::vec4> d_cellCentroids;
    cudaUtils::CudaBuffer<float4> d_viscousFaceGeometry;
    cudaUtils::CudaBuffer<uint32_t> d_pressureComponents;
    cudaUtils::CudaBuffer<uint32_t> d_fragmentToFluid;
    cudaUtils::CudaBuffer<uint32_t> d_fluidToFragment;
    cudaUtils::CudaBuffer<uint32_t> d_incidenceCounts;
    cudaUtils::CudaBuffer<uint32_t> d_incidenceOffsets;
    cudaUtils::CudaBuffer<uint32_t> d_incidenceCursor;
    cudaUtils::CudaBuffer<uint32_t> d_incidenceFaces;
    uint32_t outFaceCount = 0;
    uint32_t outBoundaryFaceCount = 0;
};

} // namespace cfd
