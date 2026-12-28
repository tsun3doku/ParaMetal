#include "VoronoiSystemBuildStage.hpp"

#include "renderers/PointRenderer.hpp"
#include "runtime/RuntimeProducts.hpp"
#include "voronoi/VoronoiCandidate.hpp"
#include "voronoi/VoronoiGpuStructs.hpp"
#include "voronoi/VoronoiRuntime.hpp"
#include "voronoi/cuda/KNNNeighbors.hpp"
#include "voronoi/cuda/RVD.hpp"
#include "voronoi/cuda/VoronoiCellField.cuh"
#include "cuda/CudaBuffer.cuh"
#include "cuda/CudaVulkanDevice.hpp"

#include "vulkan/CommandBufferManager.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <utility>

VoronoiSystemBuildStage::VoronoiSystemBuildStage(VulkanDevice& vulkanDevice, MemoryAllocator& memoryAllocator, CommandPool& commandPool)
    : vulkanDevice(vulkanDevice), memoryAllocator(memoryAllocator), commandPool(commandPool) {
    knn = std::make_unique<voronoi::KNNNeighbors>();
    if (!knn->initialize(vulkanDevice)) knn.reset();

    rvd = std::make_unique<voronoi::RVD>();
    if (!rvd->initialize(vulkanDevice)) rvd.reset();

    candidate = std::make_unique<voronoi::VoronoiCandidate>(vulkanDevice, memoryAllocator, commandPool);
}

VoronoiSystemBuildStage::~VoronoiSystemBuildStage() {
    cleanup();
}

bool VoronoiSystemBuildStage::buildGlobalDomain(VoronoiRuntime& runtime) {
    const auto& runtimeModelIds = runtime.getGlobalRemeshRuntimeModelIds();
    const auto& positions = runtime.getGlobalRemeshPositions();
    const auto& triangleIndices = runtime.getGlobalRemeshTriangleIndices();
    const auto& intrinsicSurfacePositions = runtime.getGlobalRemeshSurfacePositions();
    const auto& intrinsicLocationTypes = runtime.getGlobalRemeshSurfaceVertexLocationTypes();
    const auto& intrinsicElementIds = runtime.getGlobalRemeshSurfaceVertexElementIds();
    const auto& intrinsicBaryCoords = runtime.getGlobalRemeshSurfaceVertexBaryCoords();
    const std::vector<glm::vec4>& seeds = runtime.getSeedPositions();
    const std::array<glm::vec3, 8>& corners = runtime.getPointDomainCorners();
    if (!rvd ||
        runtimeModelIds.empty() ||
        seeds.size() < 4u ||
        positions.size() != runtimeModelIds.size() ||
        triangleIndices.size() != runtimeModelIds.size() ||
        intrinsicSurfacePositions.size() != runtimeModelIds.size() ||
        intrinsicLocationTypes.size() != runtimeModelIds.size() ||
        intrinsicElementIds.size() != runtimeModelIds.size() ||
        intrinsicBaryCoords.size() != runtimeModelIds.size()) {
        if (runtimeModelIds.empty()) {
            std::cerr << "[VoronoiBuild] Global domain requires at least one remesh instance"
                      << std::endl;
        } else if (seeds.size() < 4u) {
            std::cerr << "[VoronoiBuild] Global domain requires at least 4 seeds" << std::endl;
        } else {
            std::cerr << "[VoronoiBuild] Global domain input size mismatch" << std::endl;
        }
        return false;
    }

    glm::vec3 boundsMin(std::numeric_limits<float>::max());
    glm::vec3 boundsMax(-std::numeric_limits<float>::max());
    for (const glm::vec3& corner : corners) {
        boundsMin = glm::min(boundsMin, corner);
        boundsMax = glm::max(boundsMax, corner);
    }
    const glm::vec3 extent = boundsMax - boundsMin;
    if (!(extent.x > 0.0f) || !(extent.y > 0.0f) || !(extent.z > 0.0f) ||
        !std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z)) {
        std::cerr << "[VoronoiBuild] Global domain bounds are degenerate" << std::endl;
        return false;
    }
    const float longestExtent = std::max(std::max(extent.x, extent.y), extent.z);
    const int resolution = runtime.getVoxelResolution();
    if (resolution < 2) return false;
    const float spacing = longestExtent / static_cast<float>(resolution - 1);
    if (!(spacing > 0.0f) || !std::isfinite(spacing)) return false;
    const float padding = runtime.getGlobalVolumePadding() + spacing;
    const glm::vec3 gridMin = boundsMin - glm::vec3(padding);
    const glm::vec3 gridSize = extent + glm::vec3(2.0f * padding);
    const glm::ivec3 gridDim(
        std::max(2, int(std::ceil(gridSize.x / spacing))),
        std::max(2, int(std::ceil(gridSize.y / spacing))),
        std::max(2, int(std::ceil(gridSize.z / spacing))));

    std::vector<voronoi::ModelGeometry> geometries;
    geometries.reserve(runtimeModelIds.size());

    for (size_t i = 0; i < runtimeModelIds.size(); ++i) {
        if (intrinsicLocationTypes[i].size() != intrinsicSurfacePositions[i].size() ||
            intrinsicElementIds[i].size() != intrinsicSurfacePositions[i].size() ||
            intrinsicBaryCoords[i].size() != intrinsicSurfacePositions[i].size()) {
            std::cerr << "[VoronoiBuild] intrinsic surface metadata size mismatch model="
                      << runtimeModelIds[i] << std::endl;
            return false;
        }
        geometries.push_back({
            runtimeModelIds[i],
            &positions[i],
            &triangleIndices[i],
            static_cast<uint32_t>(runtime.getVoxelResolution()),
            &intrinsicSurfacePositions[i],
            &intrinsicLocationTypes[i],
            &intrinsicElementIds[i],
            &intrinsicBaryCoords[i]});
    }

    const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        std::cerr << "[VoronoiBuild] no matching CUDA device" << std::endl;
        return false;
    }

    if (!knn || !knn->buildSpatialIndex(seeds)) {
        std::cerr << "[VoronoiBuild] KNN buildSpatialIndex failed" << std::endl;
        return false;
    }

    voronoi::RVDConfig config{};
    config.contactRange = runtime.getContactRange();
    config.lloydIterations = static_cast<uint32_t>(
        std::max(0, runtime.getLloydIterations()));
    config.lloydVolumeThresholdFraction = runtime.getLloydVolumeThreshold();
    config.lloydDamping = runtime.getLloydDamping();

    voronoi::RVDInput input{};
    input.seeds = &seeds;
    input.seedSpatialIndex = knn.get();
    input.domainCorners = &corners;
    input.geometries = &geometries;

    voronoi::RVDResult result;
    if (!rvd->build(input, config, result)) {
        if (result.geometryStatus != voronoi::RVDGeometryStatus::Success) {
            std::cerr << "[VoronoiBuild] RVD build failed: "
                      << voronoi::rvdGeometryStatusName(result.geometryStatus)
                      << std::endl;
        } else {
            std::cerr << "[VoronoiBuild] RVD build failed" << std::endl;
        }
        return false;
    }

    if (result.seedPositions.empty()) {
        result.seedPositions = seeds;
    }
    const auto& resolvedSeeds = result.seedPositions;
    if (!runtime.setDomainMetadata(
            boundsMin,
            boundsMax,
            gridMin,
            gridDim,
            spacing)) {
        std::cerr << "[VoronoiBuild] Runtime topology materialization failed" << std::endl;
        return false;
    }

    outGlobalFragmentIdGridCuda.cleanup();
    outGlobalFragmentIdGridExternal.cleanup();
    outGlobalFragmentIdGridBuffer = VK_NULL_HANDLE;
    outGlobalFragmentIdGridBufferOffset = 0;

    {
        const size_t totalVoxels =
            size_t(gridDim.x) * size_t(gridDim.y) * size_t(gridDim.z);
        if (totalVoxels > 0 && cudaDevice >= 0 &&
            cudaSetDevice(cudaDevice) == cudaSuccess &&
            outGlobalFragmentIdGridExternal.initialize(
                vulkanDevice,
                VkDeviceSize(totalVoxels) * sizeof(uint32_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) &&
            outGlobalFragmentIdGridCuda.ensureMapped(outGlobalFragmentIdGridExternal, cudaDevice)) {
            uint32_t* devFragmentIds = reinterpret_cast<uint32_t*>(outGlobalFragmentIdGridCuda.getPointer());
            fragmentQuery::DeviceFragmentGeometry geometry{};
            geometry.fragmentFaceOffsets = rvd->fragmentFaceOffsetsCuda();
            geometry.fragmentFaceSides = rvd->fragmentFaceSidesCuda();
            geometry.faceFragmentA = rvd->faceFragmentACuda();
            geometry.faceFragmentB = rvd->faceFragmentBCuda();
            geometry.faceLoopOffsets = rvd->faceLoopOffsetsCuda();
            geometry.loopVertexOffsets = rvd->loopVertexOffsetsCuda();
            geometry.loopVertices = reinterpret_cast<const double3*>(rvd->loopVerticesCuda());
            geometry.faceAreaVectors = reinterpret_cast<const double3*>(rvd->faceAreaVectorsCuda());
            if (voronoi::buildFragmentIdGrid(knn->deviceKnn(),
                    gridMin, gridDim, spacing, boundsMin, boundsMax,
                    rvd->cellFragmentOffsetsCuda(), rvd->cellFragmentsCuda(),
                    rvd->fragmentOwnerModelIdsCuda(), geometry, devFragmentIds, 0)) {
                outGlobalFragmentIdGridBuffer = outGlobalFragmentIdGridExternal.getBuffer();
                outGlobalFragmentIdGridBufferOffset = 0;
            } else {
                std::cerr << "[VoronoiBuild] warning: buildFragmentIdGrid failed; space volume visualization unavailable" << std::endl;
            }
        } else {
            std::cerr << "[VoronoiBuild] warning: GPU fragment ID grid allocation failed" << std::endl;
        }
    }
    runtime.setSeedPositions(resolvedSeeds, corners);

    return true;
}

bool VoronoiSystemBuildStage::buildGlobalDisplayCandidates(VoronoiRuntime& runtime) {
    const auto& seeds = runtime.getSeedPositions();
    const auto& runtimeModelIds = runtime.getGlobalRemeshRuntimeModelIds();
    const auto& surfacePositions = runtime.getGlobalRemeshSurfacePositions();
    const auto& surfaceTriangleIndices = runtime.getGlobalRemeshSurfaceTriangleIndices();
    if (!knn ||
        seeds.size() < 2u ||
        runtimeModelIds.empty() ||
        surfacePositions.size() != runtimeModelIds.size() ||
        surfaceTriangleIndices.size() != runtimeModelIds.size()) {
        return false;
    }

    outCandidateNodeCount = static_cast<uint32_t>(seeds.size());
    const uint32_t neighborCount = std::min(uint32_t{50}, outCandidateNodeCount - 1u);
    if (neighborCount == 0) return false;

    cudaCandidateNeighborExternal.cleanup();
    outCandidateNeighborExternal.cleanup();
    outCandidateNeighborIndicesBuffer = VK_NULL_HANDLE;
    outCandidateNeighborIndicesBufferOffset = 0;
    const VkDeviceSize neighborBytes = VkDeviceSize(outCandidateNodeCount) *
        VkDeviceSize(neighborCount) * sizeof(uint32_t);
    if (!outCandidateNeighborExternal.initialize(
            vulkanDevice, neighborBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT) ||
        !cudaCandidateNeighborExternal.ensureMapped(
            outCandidateNeighborExternal, knn->cudaDeviceOrdinal())) {
        cudaCandidateNeighborExternal.cleanup();
        outCandidateNeighborExternal.cleanup();
        return false;
    }
    auto* mappedNeighbors = reinterpret_cast<uint32_t*>(
        cudaCandidateNeighborExternal.getPointer());
    if (mappedNeighbors == nullptr ||
        !knn->buildNeighbors(neighborCount, mappedNeighbors)) {
        cudaCandidateNeighborExternal.cleanup();
        outCandidateNeighborExternal.cleanup();
        return false;
    }
    outCandidateNeighborIndicesBuffer = outCandidateNeighborExternal.getBuffer();
    outCandidateNeighborIndicesBufferOffset = 0;

    if (!uploadCandidateInputs(seeds)) return false;

    if (!candidate || !candidate->build(runtimeModelIds, surfacePositions, surfaceTriangleIndices)) {
        return false;
    }
    return candidate->getModelCount() > 0;
}

const std::vector<uint32_t>& VoronoiSystemBuildStage::getGlobalDisplayFaceCounts() const {
    static const std::vector<uint32_t> empty;
    return candidate ? candidate->getFaceCounts() : empty;
}

const std::vector<VkBuffer>& VoronoiSystemBuildStage::getGlobalDisplayVertexBuffers() const {
    static const std::vector<VkBuffer> empty;
    return candidate ? candidate->getVertexBuffers() : empty;
}

const std::vector<VkDeviceSize>& VoronoiSystemBuildStage::getGlobalDisplayVertexBufferOffsets() const {
    static const std::vector<VkDeviceSize> empty;
    return candidate ? candidate->getVertexBufferOffsets() : empty;
}

const std::vector<VkBuffer>& VoronoiSystemBuildStage::getGlobalDisplayFaceIndexBuffers() const {
    static const std::vector<VkBuffer> empty;
    return candidate ? candidate->getFaceIndexBuffers() : empty;
}

const std::vector<VkDeviceSize>& VoronoiSystemBuildStage::getGlobalDisplayFaceIndexBufferOffsets() const {
    static const std::vector<VkDeviceSize> empty;
    return candidate ? candidate->getFaceIndexBufferOffsets() : empty;
}

const std::vector<VkBuffer>& VoronoiSystemBuildStage::getGlobalDisplayCandidateBuffers() const {
    static const std::vector<VkBuffer> empty;
    return candidate ? candidate->getCandidateBuffers() : empty;
}

const std::vector<VkDeviceSize>& VoronoiSystemBuildStage::getGlobalDisplayCandidateBufferOffsets() const {
    static const std::vector<VkDeviceSize> empty;
    return candidate ? candidate->getCandidateBufferOffsets() : empty;
}

bool VoronoiSystemBuildStage::uploadCandidateInputs(const std::vector<glm::vec4>& positions) {
    if (positions.empty()) return false;
    const VkDeviceSize alignment = vulkanDevice.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;
    VkBuffer newSeedBuffer = VK_NULL_HANDLE;
    VkDeviceSize newSeedOffset = 0;
    if (uploadDeviceBuffer(memoryAllocator, commandPool, positions.data(),
                           positions.size() * sizeof(glm::vec4),
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                           alignment, newSeedBuffer, newSeedOffset) != VK_SUCCESS) {
        return false;
    }

    std::vector<PointRenderer::PointVertex> pointVertices;
    pointVertices.reserve(positions.size());
    for (const glm::vec4& p : positions) {
        pointVertices.push_back({
            glm::vec3(p),
            glm::vec3(1.0f, 0.0f, 0.0f)
        });
    }

    VkBuffer newPointVertexBuffer = VK_NULL_HANDLE;
    VkDeviceSize newPointVertexOffset = 0;
    if (uploadDeviceBuffer(memoryAllocator, commandPool, pointVertices.data(),
                           pointVertices.size() * sizeof(PointRenderer::PointVertex),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                           alignof(PointRenderer::PointVertex),
                           newPointVertexBuffer, newPointVertexOffset) != VK_SUCCESS) {
        memoryAllocator.free(newSeedBuffer, newSeedOffset);
        return false;
    }

    if (outSeedPositionBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outSeedPositionBuffer, outSeedPositionBufferOffset);
    }
    if (outCandidatePointVertexBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outCandidatePointVertexBuffer, outCandidatePointVertexBufferOffset);
    }

    outSeedPositionBuffer = newSeedBuffer;
    outSeedPositionBufferOffset = newSeedOffset;
    outCandidatePointVertexBuffer = newPointVertexBuffer;
    outCandidatePointVertexBufferOffset = newPointVertexOffset;
    return true;
}

void VoronoiSystemBuildStage::copyGpu(VoronoiProduct& product) const {
    product.candidateNodeCount = outCandidateNodeCount;
    product.candidateNeighborIndicesBuffer = outCandidateNeighborIndicesBuffer;
    product.candidateNeighborIndicesBufferOffset = outCandidateNeighborIndicesBufferOffset;
    product.seedPositionBuffer = outSeedPositionBuffer;
    product.seedPositionBufferOffset = outSeedPositionBufferOffset;
    product.candidatePointVertexBuffer = outCandidatePointVertexBuffer;
    product.candidatePointVertexBufferOffset = outCandidatePointVertexBufferOffset;
    product.globalFragmentIdGridBuffer = outGlobalFragmentIdGridBuffer;
    product.globalFragmentIdGridBufferOffset = outGlobalFragmentIdGridBufferOffset;

    if (rvd) {
        product.fragmentOwnerModelIdsCuda = rvd->fragmentOwnerModelIdsCuda();
        product.fragmentCentroidsCuda = rvd->fragmentCentroidsCuda();
        product.fragmentVolumesCuda = rvd->fragmentVolumesCuda();
        product.faceFragmentACuda = rvd->faceFragmentACuda();
        product.faceFragmentBCuda = rvd->faceFragmentBCuda();
        product.faceAreasCuda = rvd->faceAreasCuda();
        product.faceAreaVectorsCuda = rvd->faceAreaVectorsCuda();
        product.faceMomentsCuda = rvd->faceMomentsCuda();
        product.faceTypesCuda = rvd->faceTypesCuda();
        product.faceDomainFacesCuda = rvd->faceDomainFacesCuda();
        product.faceLoopOffsetsCuda = rvd->faceLoopOffsetsCuda();
        product.loopVertexOffsetsCuda = rvd->loopVertexOffsetsCuda();
        product.loopVerticesCuda = rvd->loopVerticesCuda();
        product.fragmentFaceOffsetsCuda = rvd->fragmentFaceOffsetsCuda();
        product.fragmentFaceSidesCuda = rvd->fragmentFaceSidesCuda();
            product.boundaryFaceIndicesCuda = rvd->boundaryFaceIndicesCuda();
        product.contactCouplingFaceACuda = rvd->contactCouplingFaceACuda();
        product.contactCouplingFragmentACuda = rvd->contactCouplingFragmentACuda();
        product.contactCouplingFaceBCuda = rvd->contactCouplingFaceBCuda();
        product.contactCouplingFragmentBCuda = rvd->contactCouplingFragmentBCuda();
        product.contactCouplingAreasCuda = rvd->contactCouplingAreasCuda();
        product.fragmentToSpaceIndexCuda = rvd->fragmentToSpaceIndexCuda();
        product.spaceToFragmentIndexCuda = rvd->spaceToFragmentIndexCuda();
        product.surfaceIncidence.runtimeModelIds = rvd->surfaceIncidenceRuntimeModelIds();
        product.surfaceIncidence.vertexCounts = rvd->surfaceIncidenceVertexCounts();
        product.surfaceIncidence.vertexOffsets = rvd->surfaceIncidenceVertexOffsetsCuda();
        product.surfaceIncidence.vertexFragments = rvd->surfaceIncidenceVertexFragmentsCuda();
        product.deviceFragmentCount = rvd->fragmentCountCuda();
        product.deviceFaceCount = rvd->faceCountCuda();
        product.deviceLoopCount = rvd->loopCountCuda();
        product.deviceLoopVertexCount = rvd->loopVertexCountCuda();
        product.deviceBoundaryFaceCount = rvd->boundaryFaceCountCuda();
        product.deviceContactCouplingCount = rvd->contactCouplingCountCuda();
        product.deviceSpaceFragmentCount = rvd->spaceFragmentCountCuda();
        product.deviceSeedCount = rvd->seedCountCuda();
        }

    if (candidate) {
        candidate->copyGpu(product);
    }
}

void VoronoiSystemBuildStage::cleanup() {
    if (knn) knn->cleanup();
    if (rvd) rvd->cleanup();

    cudaCandidateNeighborExternal.cleanup();
    outCandidateNeighborExternal.cleanup();
    outCandidateNeighborIndicesBuffer = VK_NULL_HANDLE;
    outCandidateNeighborIndicesBufferOffset = 0;
    if (outSeedPositionBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outSeedPositionBuffer, outSeedPositionBufferOffset);
        outSeedPositionBuffer = VK_NULL_HANDLE;
        outSeedPositionBufferOffset = 0;
    }
    if (outCandidatePointVertexBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outCandidatePointVertexBuffer, outCandidatePointVertexBufferOffset);
        outCandidatePointVertexBuffer = VK_NULL_HANDLE;
        outCandidatePointVertexBufferOffset = 0;
    }
    outGlobalFragmentIdGridCuda.cleanup();
    outGlobalFragmentIdGridExternal.cleanup();
    outGlobalFragmentIdGridBuffer = VK_NULL_HANDLE;
    outGlobalFragmentIdGridBufferOffset = 0;

    if (candidate) {
        candidate->cleanup();
    }

    outCandidateNodeCount = 0;
}


