#include "VoronoiSystemBuildStage.hpp"

#include "renderers/PointRenderer.hpp"
#include "runtime/RuntimeProducts.hpp"
#include "voronoi/VoronoiGpuStructs.hpp"
#include "voronoi/VoronoiRuntime.hpp"
#include "voronoi/cuda/KNNNeighbors.hpp"
#include "voronoi/cuda/RVD.hpp"
#include "voronoi/cuda/VoronoiCellField.cuh"
#include "cuda/CudaBuffer.cuh"
#include "cuda/CudaVulkanDevice.hpp"
#include <cuda_runtime.h>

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
}

VoronoiSystemBuildStage::~VoronoiSystemBuildStage() {
    cleanup();
}

bool VoronoiSystemBuildStage::buildDomain(VoronoiRuntime& runtime) {
    const auto& runtimeModelIds = runtime.getEmbeddedRuntimeModelIds();
    const auto& embeddedPositions = runtime.getEmbeddedPositions();
    const auto& embeddedTriangleIndices = runtime.getEmbeddedTriangleIndices();
    const auto& intrinsicSurfacePositions = runtime.getEmbeddedIntrinsicPositions();
    const auto& intrinsicLocationTypes = runtime.getEmbeddedIntrinsicVertexLocationTypes();
    const auto& intrinsicElementIds = runtime.getEmbeddedIntrinsicVertexElementIds();
    const auto& intrinsicBaryCoords = runtime.getEmbeddedIntrinsicVertexBaryCoords();
    const std::vector<glm::vec4>& seeds = runtime.getSeedPositions();
    const std::vector<glm::vec3>& domainPositions = runtime.getDomainPositions();
    const std::vector<uint32_t>& domainTriangleIndices = runtime.getDomainTriangleIndices();
    if (!rvd || !knn ||
        domainPositions.empty() ||
        domainTriangleIndices.empty() ||
        domainTriangleIndices.size() % 3u != 0u ||
        seeds.empty() ||
        embeddedPositions.size() != runtimeModelIds.size() ||
        embeddedTriangleIndices.size() != runtimeModelIds.size() ||
        intrinsicSurfacePositions.size() != runtimeModelIds.size() ||
        intrinsicLocationTypes.size() != runtimeModelIds.size() ||
        intrinsicElementIds.size() != runtimeModelIds.size() ||
        intrinsicBaryCoords.size() != runtimeModelIds.size()) {
        if (domainPositions.empty() || domainTriangleIndices.empty()) {
            std::cerr << "[VoronoiBuild] Domain requires a closed domain surface"
                      << std::endl;
        } else if (seeds.empty()) {
            std::cerr << "[VoronoiBuild] Domain requires seeds" << std::endl;
        } else {
            std::cerr << "[VoronoiBuild] Domain input size mismatch" << std::endl;
        }
        return false;
    }

    glm::vec3 boundsMin(std::numeric_limits<float>::max());
    glm::vec3 boundsMax(-std::numeric_limits<float>::max());
    for (const glm::vec3& position : domainPositions) {
        if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
            !std::isfinite(position.z)) {
            std::cerr << "[VoronoiBuild] Domain contains a non-finite position" << std::endl;
            return false;
        }
        boundsMin = glm::min(boundsMin, position);
        boundsMax = glm::max(boundsMax, position);
    }
    const glm::vec3 extent = boundsMax - boundsMin;
    if (!(extent.x > 0.0f) || !(extent.y > 0.0f) || !(extent.z > 0.0f) ||
        !std::isfinite(extent.x) || !std::isfinite(extent.y) || !std::isfinite(extent.z)) {
        std::cerr << "[VoronoiBuild] Domain bounds are degenerate" << std::endl;
        return false;
    }
    const float longestExtent = std::max(std::max(extent.x, extent.y), extent.z);
    const int resolution = runtime.getVoxelResolution();
    if (resolution < 2) return false;
    const float spacing = longestExtent / static_cast<float>(resolution - 1);
    if (!(spacing > 0.0f) || !std::isfinite(spacing)) return false;
    const float padding = runtime.getVolumePadding() + spacing;
    const glm::vec3 gridMin = boundsMin - glm::vec3(padding);
    const glm::vec3 gridSize = extent + glm::vec3(2.0f * padding);
    const glm::ivec3 gridDim(
        std::max(2, int(std::ceil(gridSize.x / spacing))),
        std::max(2, int(std::ceil(gridSize.y / spacing))),
        std::max(2, int(std::ceil(gridSize.z / spacing))));

    voronoi::ModelGeometry domainGeometry{};
    domainGeometry.runtimeModelId = voronoi::ExteriorRegionId;
    domainGeometry.positions = &domainPositions;
    domainGeometry.indices = &domainTriangleIndices;
    domainGeometry.voxelResolution = static_cast<uint32_t>(runtime.getVoxelResolution());

    std::vector<voronoi::ModelGeometry> embeddedGeometries;
    embeddedGeometries.reserve(runtimeModelIds.size());

    for (size_t i = 0; i < runtimeModelIds.size(); ++i) {
        if (intrinsicLocationTypes[i].size() != intrinsicSurfacePositions[i].size() ||
            intrinsicElementIds[i].size() != intrinsicSurfacePositions[i].size() ||
            intrinsicBaryCoords[i].size() != intrinsicSurfacePositions[i].size()) {
            std::cerr << "[VoronoiBuild] intrinsic surface metadata size mismatch model="
                      << runtimeModelIds[i] << std::endl;
            return false;
        }
        embeddedGeometries.push_back({
            runtimeModelIds[i],
            &embeddedPositions[i],
            &embeddedTriangleIndices[i],
            static_cast<uint32_t>(runtime.getVoxelResolution()),
            &intrinsicSurfacePositions[i],
            &intrinsicLocationTypes[i],
            &intrinsicElementIds[i],
            &intrinsicBaryCoords[i]});
    }

    cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        std::cerr << "[VoronoiBuild] no matching CUDA device" << std::endl;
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
    input.domainGeometry = &domainGeometry;
    input.embeddedGeometries = &embeddedGeometries;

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
        std::cerr << "[VoronoiBuild] RVD build returned no seeds" << std::endl;
        return false;
    }
    if (!knn || knn->seedCount() != result.seedPositions.size()) {
        std::cerr << "[VoronoiBuild] KNN seed index is inconsistent with RVD seeds" << std::endl;
        return false;
    }
    const auto& resolvedSeeds = result.seedPositions;
    outDomainElementCount = static_cast<uint32_t>(domainTriangleIndices.size() / 3u);
    outEmbeddedModelCount = static_cast<uint32_t>(runtimeModelIds.size());
    runtime.setDomainMetadata(
        boundsMin,
        boundsMax,
        gridMin,
        gridDim,
        spacing);

    outFragmentIdGridCuda.cleanup();
    outFragmentIdGridExternal.cleanup();
    outFragmentIdGridBuffer = VK_NULL_HANDLE;
    outFragmentIdGridBufferOffset = 0;

    {
        const size_t totalVoxels =
            size_t(gridDim.x) * size_t(gridDim.y) * size_t(gridDim.z);
        if (totalVoxels > 0 && cudaDevice >= 0 &&
            cudaSetDevice(cudaDevice) == cudaSuccess &&
            outFragmentIdGridExternal.initialize(
                vulkanDevice,
                VkDeviceSize(totalVoxels) * sizeof(uint32_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT) &&
            outFragmentIdGridCuda.ensureMapped(outFragmentIdGridExternal, cudaDevice)) {
            uint32_t* devFragmentIds = reinterpret_cast<uint32_t*>(outFragmentIdGridCuda.getPointer());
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
                    rvd->cellFullyOccupiedCuda(),
                    rvd->fragmentOwnerModelIdsCuda(), geometry, devFragmentIds, 0)) {
                outFragmentIdGridBuffer = outFragmentIdGridExternal.getBuffer();
                outFragmentIdGridBufferOffset = 0;
            } else {
                std::cerr << "[VoronoiBuild] warning: buildFragmentIdGrid failed; space volume visualization unavailable" << std::endl;
            }
        } else {
            std::cerr << "[VoronoiBuild] warning: GPU fragment ID grid allocation failed" << std::endl;
        }
    }
    if (!uploadSeedPositions(resolvedSeeds)) {
        std::cerr << "[VoronoiBuild] seed display upload failed; continuing without seed display"
                  << std::endl;
        clearSeedPositions();
    }
    if (!uploadPointGeometry(resolvedSeeds)) {
        std::cerr << "[VoronoiBuild] point display upload failed; continuing without point display"
                  << std::endl;
        clearPointGeometry();
    }
    if (!uploadSurfaceGeometry(result)) {
        std::cerr << "[VoronoiBuild] surface display upload failed; continuing without surface display"
                  << std::endl;
        clearSurfaceGeometry();
    }
    result.surfaceVertices.reset();
    result.cellNeighborOffsets.reset();
    result.cellNeighbors.reset();
    runtime.setSeedPositions(resolvedSeeds);

    return true;
}

bool VoronoiSystemBuildStage::uploadSeedPositions(const std::vector<glm::vec4>& positions) {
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

    if (outSeedPositionBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outSeedPositionBuffer, outSeedPositionBufferOffset);
    }
    outSeedPositionBuffer = newSeedBuffer;
    outSeedPositionBufferOffset = newSeedOffset;
    return true;
}

bool VoronoiSystemBuildStage::uploadPointGeometry(const std::vector<glm::vec4>& positions) {
    if (positions.empty()) return false;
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
        return false;
    }

    if (outPointVertexBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outPointVertexBuffer, outPointVertexBufferOffset);
    }
    outPointVertexBuffer = newPointVertexBuffer;
    outPointVertexBufferOffset = newPointVertexOffset;
    return true;
}

bool VoronoiSystemBuildStage::uploadCudaBufferToVulkan(
    const void* source,
    size_t bytes,
    VkBufferUsageFlags usage,
    VulkanExternalBuffer& external,
    CudaExternalBuffer& cuda,
    VkBuffer& outBuffer,
    VkDeviceSize& outOffset,
    const char* label) {
    cuda.cleanup();
    external.cleanup();
    outBuffer = VK_NULL_HANDLE;
    outOffset = 0;
    if (source == nullptr || bytes == 0) return true;
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        std::cerr << "[VoronoiBuild] " << label << ": no matching CUDA device" << std::endl;
        return false;
    }
    if (!external.initialize(vulkanDevice, VkDeviceSize(bytes), usage) ||
        !cuda.ensureMapped(external, cudaDevice)) {
        cuda.cleanup();
        external.cleanup();
        return false;
    }
    void* destination = reinterpret_cast<void*>(cuda.getPointer());
    if (destination == nullptr ||
        cudaMemcpyAsync(destination, source, bytes, cudaMemcpyDeviceToDevice, 0) != cudaSuccess ||
        cudaStreamSynchronize(0) != cudaSuccess) {
        cuda.cleanup();
        external.cleanup();
        return false;
    }
    outBuffer = external.getBuffer();
    outOffset = 0;
    return true;
}

void VoronoiSystemBuildStage::clearSurfaceGeometry() {
    outSurfaceVertexCuda.cleanup();
    outSurfaceVertexExternal.cleanup();
    outCellNeighborOffsetsCuda.cleanup();
    outCellNeighborOffsetsExternal.cleanup();
    outCellNeighborsCuda.cleanup();
    outCellNeighborsExternal.cleanup();
    outSurfaceVertexBuffer = VK_NULL_HANDLE;
    outSurfaceVertexBufferOffset = 0;
    outSurfaceVertexCount = 0;
    outDomainSurfaceVertexCount = 0;
    outEmbeddedSurfaceVertexCounts.clear();
    outCellNeighborOffsetsBuffer = VK_NULL_HANDLE;
    outCellNeighborOffsetsBufferOffset = 0;
    outCellNeighborsBuffer = VK_NULL_HANDLE;
    outCellNeighborsBufferOffset = 0;
}

void VoronoiSystemBuildStage::clearSeedPositions() {
    if (outSeedPositionBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outSeedPositionBuffer, outSeedPositionBufferOffset);
        outSeedPositionBuffer = VK_NULL_HANDLE;
        outSeedPositionBufferOffset = 0;
    }
}

void VoronoiSystemBuildStage::clearPointGeometry() {
    if (outPointVertexBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outPointVertexBuffer, outPointVertexBufferOffset);
        outPointVertexBuffer = VK_NULL_HANDLE;
        outPointVertexBufferOffset = 0;
    }
}

bool VoronoiSystemBuildStage::uploadSurfaceGeometry(const voronoi::RVDResult& result) {
    clearSurfaceGeometry();
    if (result.surfaceVertices.size() == 0u) {
        return true;
    }

    if (result.surfaceVertices.size() > 0u) {
        if (!uploadCudaBufferToVulkan(
                result.surfaceVertices.get(),
                result.surfaceVertices.size() * sizeof(voronoi::VoronoiSurfaceVertex),
                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                outSurfaceVertexExternal,
                outSurfaceVertexCuda,
                outSurfaceVertexBuffer,
                outSurfaceVertexBufferOffset,
                "surface vertex upload")) {
            return false;
        }
        outSurfaceVertexCount = static_cast<uint32_t>(result.surfaceVertices.size());
    }
    outDomainSurfaceVertexCount = result.domainSurfaceVertexCount;
    outEmbeddedSurfaceVertexCounts = result.embeddedSurfaceVertexCounts;
    uint64_t countTotal = outDomainSurfaceVertexCount;
    for (uint32_t count : outEmbeddedSurfaceVertexCounts) {
        countTotal += uint64_t(count);
    }
    if (countTotal != uint64_t(result.surfaceVertices.size())) {
        return false;
    }

    if (result.cellNeighborOffsets.size() > 0u) {
        if (!uploadCudaBufferToVulkan(
                result.cellNeighborOffsets.get(),
                result.cellNeighborOffsets.size() * sizeof(uint32_t),
                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                outCellNeighborOffsetsExternal,
                outCellNeighborOffsetsCuda,
                outCellNeighborOffsetsBuffer,
                outCellNeighborOffsetsBufferOffset,
                "cell neighbor offset upload")) {
            return false;
        }
        if (result.cellNeighbors.size() > 0u) {
            if (!uploadCudaBufferToVulkan(
                    result.cellNeighbors.get(),
                    result.cellNeighbors.size() * sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    outCellNeighborsExternal,
                    outCellNeighborsCuda,
                    outCellNeighborsBuffer,
                    outCellNeighborsBufferOffset,
                    "cell neighbor upload")) {
                return false;
            }
        } else {
            cudaUtils::CudaBuffer<uint32_t> emptyNeighbors;
            if (!emptyNeighbors.allocate(1u) ||
                cudaMemsetAsync(emptyNeighbors.get(), 0, sizeof(uint32_t), 0) != cudaSuccess ||
                !uploadCudaBufferToVulkan(
                    emptyNeighbors.get(),
                    sizeof(uint32_t),
                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    outCellNeighborsExternal,
                    outCellNeighborsCuda,
                    outCellNeighborsBuffer,
                    outCellNeighborsBufferOffset,
                    "empty cell neighbor upload")) {
                return false;
            }
        }
    }
    return true;
}

void VoronoiSystemBuildStage::copyGpu(VoronoiProduct& product) const {
    product.surfaceVertexCount = outSurfaceVertexCount;
    product.domainSurfaceVertexCount = outDomainSurfaceVertexCount;
    product.embeddedSurfaceVertexCounts = outEmbeddedSurfaceVertexCounts;
    product.surfaceVertexBuffer = outSurfaceVertexBuffer;
    product.surfaceVertexBufferOffset = outSurfaceVertexBufferOffset;
    product.seedPositionBuffer = outSeedPositionBuffer;
    product.seedPositionBufferOffset = outSeedPositionBufferOffset;
    product.pointVertexBuffer = outPointVertexBuffer;
    product.pointVertexBufferOffset = outPointVertexBufferOffset;
    product.cellNeighborOffsetsBuffer = outCellNeighborOffsetsBuffer;
    product.cellNeighborOffsetsBufferOffset = outCellNeighborOffsetsBufferOffset;
    product.cellNeighborsBuffer = outCellNeighborsBuffer;
    product.cellNeighborsBufferOffset = outCellNeighborsBufferOffset;
    product.fragmentIdGridBuffer = outFragmentIdGridBuffer;
    product.fragmentIdGridBufferOffset = outFragmentIdGridBufferOffset;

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
        product.faceBoundaryElementsCuda = rvd->faceBoundaryElementsCuda();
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
        product.surfaceIncidenceRuntimeModelIds = rvd->surfaceIncidenceRuntimeModelIds();
        product.surfaceIncidenceVertexCounts = rvd->surfaceIncidenceVertexCounts();
        product.surfaceIncidenceVertexOffsetsCuda = rvd->surfaceIncidenceVertexOffsetsCuda();
        product.surfaceIncidenceVertexFragmentsCuda = rvd->surfaceIncidenceVertexFragmentsCuda();
        product.deviceFragmentCount = rvd->fragmentCountCuda();
        product.deviceFaceCount = rvd->faceCountCuda();
        product.deviceLoopCount = rvd->loopCountCuda();
        product.deviceLoopVertexCount = rvd->loopVertexCountCuda();
        product.deviceBoundaryFaceCount = rvd->boundaryFaceCountCuda();
        product.deviceContactCouplingCount = rvd->contactCouplingCountCuda();
        product.deviceSpaceFragmentCount = rvd->spaceFragmentCountCuda();
        product.deviceSeedCount = rvd->seedCountCuda();
        }

    product.domainElementCount = outDomainElementCount;
    product.embeddedModelCount = outEmbeddedModelCount;
}

void VoronoiSystemBuildStage::cleanup() {
    if (knn) knn->cleanup();
    if (rvd) rvd->cleanup();

    clearSeedPositions();
    clearPointGeometry();
    clearSurfaceGeometry();
    outFragmentIdGridCuda.cleanup();
    outFragmentIdGridExternal.cleanup();
    outFragmentIdGridBuffer = VK_NULL_HANDLE;
    outFragmentIdGridBufferOffset = 0;

    outDomainElementCount = 0;
    outEmbeddedModelCount = 0;
}


