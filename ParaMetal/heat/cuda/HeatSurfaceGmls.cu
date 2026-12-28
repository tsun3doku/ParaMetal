#include "HeatSurfaceGmls.cuh"

#include "../../cuda/CudaCheck.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace heat::surfaceGmls {

namespace {

constexpr uint32_t BlockSize = 256u;
constexpr uint32_t InvalidIndex = 0xffffffffu;

__device__ inline void reportTopologyError(uint32_t* error, uint32_t index) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], index);
}

__global__ void markModelFragmentsKernel(
    uint32_t fragmentCount,
    const uint32_t* __restrict__ ownerModelIds,
    uint32_t runtimeModelId,
    uint32_t* __restrict__ flags) {
    const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
    if (fragment >= fragmentCount) return;
    flags[fragment] = ownerModelIds[fragment] == runtimeModelId ? 1u : 0u;
}

__global__ void buildLocalNodeMapAndSamplesKernel(
    uint32_t fragmentCount,
    const uint32_t* __restrict__ ownerModelIds,
    const glm::dvec3* __restrict__ centroids,
    uint32_t runtimeModelId,
    const uint32_t* __restrict__ prefix,
    uint32_t modelNodeCount,
    uint32_t* __restrict__ localNodeByFragment,
    uint32_t* __restrict__ globalCellByLocalNode,
    glm::vec4* __restrict__ samplePositions,
    uint32_t* __restrict__ error) {
    const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
    if (fragment >= fragmentCount) return;
    if (ownerModelIds[fragment] != runtimeModelId) {
        localNodeByFragment[fragment] = InvalidIndex;
        return;
    }
    const uint32_t localNode = prefix[fragment];
    localNodeByFragment[fragment] = localNode;
    if (localNode >= modelNodeCount) {
        reportTopologyError(error, fragment);
        return;
    }
    globalCellByLocalNode[localNode] = fragment;
    const glm::dvec3 centroid = centroids[fragment];
    if (!isfinite(centroid.x) || !isfinite(centroid.y) || !isfinite(centroid.z)) {
        reportTopologyError(error, fragment);
        return;
    }
    samplePositions[localNode] = glm::vec4(
        static_cast<float>(centroid.x),
        static_cast<float>(centroid.y),
        static_cast<float>(centroid.z),
        1.0f);
}

__global__ void mapAnchorOffsetsKernel(
    uint32_t targetVertexCount,
    const uint32_t* __restrict__ tableOffsets,
    uint32_t base,
    uint32_t total,
    uint32_t* __restrict__ anchorOffsets,
    uint32_t* __restrict__ error) {
    const uint32_t vertex = blockIdx.x * blockDim.x + threadIdx.x;
    if (vertex > targetVertexCount) return;
    const uint32_t value = tableOffsets[vertex];
    if (value < base || value > total) {
        reportTopologyError(error, vertex);
        return;
    }
    anchorOffsets[vertex] = value - base;
    if (vertex < targetVertexCount) {
        const uint32_t next = tableOffsets[vertex + 1u];
        if (next < value || next > total || next == value) {
            reportTopologyError(error, vertex);
        }
    }
}

__global__ void mapAnchorIndicesKernel(
    uint32_t anchorCount,
    uint32_t base,
    uint32_t fragmentCount,
    const uint32_t* __restrict__ incidenceVertexFragments,
    const uint32_t* __restrict__ localNodeByFragment,
    uint32_t modelNodeCount,
    uint32_t* __restrict__ anchorIndices,
    uint32_t* __restrict__ error) {
    const uint32_t entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry >= anchorCount) return;
    const uint32_t fragment = incidenceVertexFragments[base + entry];
    if (fragment >= fragmentCount) {
        reportTopologyError(error, entry);
        return;
    }
    const uint32_t localNode = localNodeByFragment[fragment];
    if (localNode >= modelNodeCount) {
        reportTopologyError(error, entry);
        return;
    }
    anchorIndices[entry] = localNode;
}

__global__ void countThermalNeighborsKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    uint32_t runtimeModelId,
    const uint32_t* __restrict__ ownerModelIds,
    const uint32_t* __restrict__ faceFragmentA,
    const uint32_t* __restrict__ faceFragmentB,
    const uint32_t* __restrict__ localNodeByFragment,
    uint32_t modelNodeCount,
    uint32_t* __restrict__ degreeCounts,
    uint32_t* __restrict__ error) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const uint32_t a = faceFragmentA[face];
    const uint32_t b = faceFragmentB[face];
    if (a == InvalidIndex || b == InvalidIndex) return;
    if (a >= fragmentCount || b >= fragmentCount) {
        reportTopologyError(error, face);
        return;
    }
    if (a == b) return;
    if (ownerModelIds[a] != runtimeModelId || ownerModelIds[b] != runtimeModelId) return;
    const uint32_t localA = localNodeByFragment[a];
    const uint32_t localB = localNodeByFragment[b];
    if (localA >= modelNodeCount || localB >= modelNodeCount || localA == localB) {
        reportTopologyError(error, face);
        return;
    }
    atomicAdd(&degreeCounts[localA], 1u);
    atomicAdd(&degreeCounts[localB], 1u);
}

__global__ void fillThermalNeighborsKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    uint32_t runtimeModelId,
    const uint32_t* __restrict__ ownerModelIds,
    const uint32_t* __restrict__ faceFragmentA,
    const uint32_t* __restrict__ faceFragmentB,
    const uint32_t* __restrict__ localNodeByFragment,
    uint32_t modelNodeCount,
    uint32_t* __restrict__ cursor,
    uint32_t adjacencyCapacity,
    uint32_t* __restrict__ adjacencyIndices,
    uint32_t* __restrict__ error) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const uint32_t a = faceFragmentA[face];
    const uint32_t b = faceFragmentB[face];
    if (a == InvalidIndex || b == InvalidIndex) return;
    if (a >= fragmentCount || b >= fragmentCount) {
        reportTopologyError(error, face);
        return;
    }
    if (a == b) return;
    if (ownerModelIds[a] != runtimeModelId || ownerModelIds[b] != runtimeModelId) return;
    const uint32_t localA = localNodeByFragment[a];
    const uint32_t localB = localNodeByFragment[b];
    if (localA >= modelNodeCount || localB >= modelNodeCount || localA == localB) {
        reportTopologyError(error, face);
        return;
    }
    const uint32_t slotA = atomicAdd(&cursor[localA], 1u);
    if (slotA >= adjacencyCapacity) {
        reportTopologyError(error, localA);
        return;
    }
    adjacencyIndices[slotA] = localB;
    const uint32_t slotB = atomicAdd(&cursor[localB], 1u);
    if (slotB >= adjacencyCapacity) {
        reportTopologyError(error, localB);
        return;
    }
    adjacencyIndices[slotB] = localA;
}

__global__ void buildSurfaceStencilsKernel(
    uint32_t targetCount,
    const uint32_t* __restrict__ supportOffsets,
    const uint32_t* __restrict__ targetStatus,
    GMLSSurfaceStencil* __restrict__ stencils,
    uint32_t* __restrict__ failedCount) {
    const uint32_t target = blockIdx.x * blockDim.x + threadIdx.x;
    if (target >= targetCount) return;
    GMLSSurfaceStencil stencil{};
    const uint32_t status = targetStatus[target];
    bool ok = status == static_cast<uint32_t>(gmls::TargetStatus::Ok);
    if (ok) {
        const uint32_t offset = supportOffsets[target];
        const uint32_t end = supportOffsets[target + 1u];
        if (offset > end) {
            ok = false;
        } else {
            stencil.valueWeightOffset = offset;
            stencil.valueWeightCount = end - offset;
            stencil.gradientWeightOffset = offset;
            stencil.gradientWeightCount = end - offset;
        }
    }
    if (!ok) {
        stencil = {};
        atomicAdd(failedCount, 1u);
    }
    stencils[target] = stencil;
}

bool scanExclusive(
    cudaUtils::CudaBuffer<uint8_t>& scratch,
    const uint32_t* counts,
    uint32_t* offsets,
    int count,
    cudaStream_t stream,
    const char* label) {
    size_t bytes = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, counts, offsets, count, stream) != cudaSuccess) {
        return false;
    }
    if (bytes > scratch.size() && !scratch.allocate(bytes)) {
        return false;
    }
    return cudaUtils::cudaCheck(
        cub::DeviceScan::ExclusiveSum(scratch.get(), bytes, counts, offsets, count, stream),
        label);
}

bool clearErrorPair(cudaUtils::CudaBuffer<uint32_t>& error, cudaStream_t stream) {
    return cudaUtils::cudaCheck(
               cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
               "clear thermal topology error") &&
           cudaUtils::cudaCheck(
               cudaMemsetAsync(error.get() + 1u, 0xFF, sizeof(uint32_t), stream),
               "initialize thermal topology error index");
}

bool readErrorPair(
    const cudaUtils::CudaBuffer<uint32_t>& error,
    cudaStream_t stream,
    uint32_t (&host)[2],
    const char* label) {
    return cudaUtils::cudaCheck(
               cudaMemcpyAsync(host, error.get(), 2u * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, stream),
               label) &&
           cudaUtils::cudaCheck(cudaStreamSynchronize(stream), label);
}

} // namespace

bool buildThermalSupportTopology(
    const ThermalSupportInputs& inputs,
    ThermalSupportTopology& outputs,
    cudaStream_t stream) {
    outputs = {};
    if (inputs.runtimeModelId == 0u ||
        inputs.fragmentCount == 0u ||
        inputs.modelNodeCount == 0u ||
        inputs.targetVertexCount == 0u ||
        inputs.fragmentOwnerModelIds == nullptr ||
        inputs.fragmentCentroids == nullptr ||
        inputs.faceFragmentA == nullptr ||
        inputs.faceFragmentB == nullptr ||
        inputs.incidenceVertexOffsets == nullptr ||
        inputs.incidenceVertexFragments == nullptr) {
        return false;
    }
    if (inputs.fragmentCount >= static_cast<uint32_t>(std::numeric_limits<int>::max()) ||
        inputs.modelNodeCount >= static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        return false;
    }

    uint32_t tableBounds[2] = {0u, 0u};
    const uint32_t* tableOffsets = inputs.incidenceVertexOffsets;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&tableBounds[0], tableOffsets, sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read incidence fragment base") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&tableBounds[1], tableOffsets + inputs.targetVertexCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read incidence fragment end") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize incidence bounds")) {
        return false;
    }
    const uint32_t incidenceBase = tableBounds[0];
    const uint32_t incidenceEnd = tableBounds[1];
    if (incidenceBase > incidenceEnd) return false;
    const uint32_t anchorCount = incidenceEnd - incidenceBase;
    if (anchorCount == 0u) {
        std::cerr << "[HeatSurfaceGmls] empty surface incidence anchors model="
                  << inputs.runtimeModelId << std::endl;
        return false;
    }

    cudaUtils::CudaBuffer<uint32_t> flags;
    cudaUtils::CudaBuffer<uint32_t> prefix;
    cudaUtils::CudaBuffer<uint32_t> localNodeByFragment;
    cudaUtils::CudaBuffer<uint32_t> error;
    cudaUtils::CudaBuffer<uint8_t> scratch;
    if (!flags.allocate(size_t(inputs.fragmentCount) + 1u) ||
        !prefix.allocate(size_t(inputs.fragmentCount) + 1u) ||
        !localNodeByFragment.allocate(inputs.fragmentCount) ||
        !error.allocate(2u) ||
        !outputs.samplePositions.allocate(inputs.modelNodeCount) ||
        !outputs.globalCellByLocalNode.allocate(inputs.modelNodeCount) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                flags.get(), 0,
                (size_t(inputs.fragmentCount) + 1u) * sizeof(uint32_t), stream),
            "clear thermal model fragment flags") ||
        !clearErrorPair(error, stream)) {
        return false;
    }

    const uint32_t fragmentBlocks =
        (inputs.fragmentCount + BlockSize - 1u) / BlockSize;
    markModelFragmentsKernel<<<fragmentBlocks, BlockSize, 0, stream>>>(
        inputs.fragmentCount, inputs.fragmentOwnerModelIds, inputs.runtimeModelId, flags.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch thermal model fragment flags") ||
        !scanExclusive(
            scratch, flags.get(), prefix.get(), int(inputs.fragmentCount) + 1,
            stream, "scan thermal model fragment flags")) {
        return false;
    }
    uint32_t ownedFragmentCount = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&ownedFragmentCount, prefix.get() + inputs.fragmentCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read thermal model fragment count") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize thermal model fragment count")) {
        return false;
    }
    if (ownedFragmentCount != inputs.modelNodeCount) {
        std::cerr << "[HeatSurfaceGmls] thermal node count mismatch model="
                  << inputs.runtimeModelId << " mapped=" << ownedFragmentCount
                  << " expected=" << inputs.modelNodeCount << std::endl;
        return false;
    }
    if (!clearErrorPair(error, stream)) return false;
    buildLocalNodeMapAndSamplesKernel<<<fragmentBlocks, BlockSize, 0, stream>>>(
        inputs.fragmentCount,
        inputs.fragmentOwnerModelIds,
        inputs.fragmentCentroids,
        inputs.runtimeModelId,
        prefix.get(),
        inputs.modelNodeCount,
        localNodeByFragment.get(),
        outputs.globalCellByLocalNode.get(),
        outputs.samplePositions.get(),
        error.get());
    uint32_t hostError[2] = {0u, 0u};
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch thermal local node mapping") ||
        !readErrorPair(error, stream, hostError, "read thermal local node mapping error")) {
        return false;
    }
    if (hostError[0] != 0u) {
        std::cerr << "[HeatSurfaceGmls] thermal local node mapping failed model="
                  << inputs.runtimeModelId << " errors=" << hostError[0]
                  << " firstFragment=" << hostError[1] << std::endl;
        return false;
    }

    if (!outputs.anchorOffsets.allocate(size_t(inputs.targetVertexCount) + 1u) ||
        !outputs.anchorIndices.allocate(anchorCount) ||
        !clearErrorPair(error, stream)) {
        return false;
    }
    const uint32_t anchorOffsetBlocks =
        (inputs.targetVertexCount + 1u + BlockSize - 1u) / BlockSize;
    mapAnchorOffsetsKernel<<<anchorOffsetBlocks, BlockSize, 0, stream>>>(
        inputs.targetVertexCount, tableOffsets, incidenceBase, incidenceEnd,
        outputs.anchorOffsets.get(), error.get());
    const uint32_t anchorBlocks = (anchorCount + BlockSize - 1u) / BlockSize;
    mapAnchorIndicesKernel<<<anchorBlocks, BlockSize, 0, stream>>>(
        anchorCount, incidenceBase, inputs.fragmentCount,
        inputs.incidenceVertexFragments, localNodeByFragment.get(),
        inputs.modelNodeCount, outputs.anchorIndices.get(), error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch thermal anchor mapping") ||
        !readErrorPair(error, stream, hostError, "read thermal anchor mapping error")) {
        return false;
    }
    if (hostError[0] != 0u) {
        std::cerr << "[HeatSurfaceGmls] thermal anchor mapping failed model="
                  << inputs.runtimeModelId << " errors=" << hostError[0]
                  << " firstEntry=" << hostError[1] << std::endl;
        return false;
    }
    outputs.anchorCount = anchorCount;

    cudaUtils::CudaBuffer<uint32_t> degreeCounts;
    cudaUtils::CudaBuffer<uint8_t> adjacencyScratch;
    if (!degreeCounts.allocate(size_t(inputs.modelNodeCount) + 1u) ||
        !outputs.adjacencyOffsets.allocate(size_t(inputs.modelNodeCount) + 1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                degreeCounts.get(), 0,
                (size_t(inputs.modelNodeCount) + 1u) * sizeof(uint32_t), stream),
            "clear thermal neighbor counts") ||
        !clearErrorPair(error, stream)) {
        return false;
    }
    const uint32_t faceBlocks =
        (inputs.faceCount + BlockSize - 1u) / BlockSize;
    if (inputs.faceCount > 0u) {
        countThermalNeighborsKernel<<<faceBlocks, BlockSize, 0, stream>>>(
            inputs.faceCount,
            inputs.fragmentCount,
            inputs.runtimeModelId,
            inputs.fragmentOwnerModelIds,
            inputs.faceFragmentA,
            inputs.faceFragmentB,
            localNodeByFragment.get(),
            inputs.modelNodeCount,
            degreeCounts.get(),
            error.get());
        if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch thermal neighbor count")) {
            return false;
        }
    }
    if (inputs.faceCount > 0u) {
        if (!readErrorPair(error, stream, hostError, "read thermal neighbor count error")) {
            return false;
        }
        if (hostError[0] != 0u) {
            std::cerr << "[HeatSurfaceGmls] thermal neighbor count failed model="
                      << inputs.runtimeModelId << " errors=" << hostError[0]
                      << " firstFace=" << hostError[1] << std::endl;
            return false;
        }
    }
    if (!scanExclusive(
            adjacencyScratch, degreeCounts.get(), outputs.adjacencyOffsets.get(),
            int(inputs.modelNodeCount) + 1, stream, "scan thermal neighbor offsets")) {
        return false;
    }
    uint32_t adjacencyCount = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&adjacencyCount,
                            outputs.adjacencyOffsets.get() + inputs.modelNodeCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read thermal adjacency count") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize thermal adjacency count")) {
        return false;
    }
    if (!outputs.adjacencyIndices.allocate(std::max<uint32_t>(1u, adjacencyCount))) {
        return false;
    }
    if (adjacencyCount > 0u && inputs.faceCount > 0u) {
        cudaUtils::CudaBuffer<uint32_t> cursor;
        if (!cursor.allocate(size_t(inputs.modelNodeCount) + 1u) ||
            !cudaUtils::cudaCheck(
                cudaMemcpyAsync(
                    cursor.get(), outputs.adjacencyOffsets.get(),
                    (size_t(inputs.modelNodeCount) + 1u) * sizeof(uint32_t),
                    cudaMemcpyDeviceToDevice, stream),
                "copy thermal neighbor cursors") ||
            !clearErrorPair(error, stream)) {
            return false;
        }
        fillThermalNeighborsKernel<<<faceBlocks, BlockSize, 0, stream>>>(
            inputs.faceCount,
            inputs.fragmentCount,
            inputs.runtimeModelId,
            inputs.fragmentOwnerModelIds,
            inputs.faceFragmentA,
            inputs.faceFragmentB,
            localNodeByFragment.get(),
            inputs.modelNodeCount,
            cursor.get(),
            adjacencyCount,
            outputs.adjacencyIndices.get(),
            error.get());
        if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch thermal neighbor fill") ||
            !readErrorPair(error, stream, hostError, "read thermal neighbor fill error")) {
            return false;
        }
        if (hostError[0] != 0u) {
            std::cerr << "[HeatSurfaceGmls] thermal neighbor fill failed model="
                      << inputs.runtimeModelId << " errors=" << hostError[0]
                      << " firstIndex=" << hostError[1] << std::endl;
            return false;
        }
    }
    outputs.adjacencyCount = adjacencyCount;
    return true;
}

bool launchSurfaceStencilBuild(
    uint32_t targetCount,
    const uint32_t* supportOffsets,
    const uint32_t* targetStatus,
    GMLSSurfaceStencil* outStencils,
    uint32_t* outFailedCount,
    cudaStream_t stream) {
    if (targetCount == 0u) return true;
    if (supportOffsets == nullptr || targetStatus == nullptr ||
        outStencils == nullptr || outFailedCount == nullptr) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(outFailedCount, 0, sizeof(uint32_t), stream),
            "clear GMLS stencil failure count")) {
        return false;
    }
    const uint32_t blocks = (targetCount + BlockSize - 1u) / BlockSize;
    buildSurfaceStencilsKernel<<<blocks, BlockSize, 0, stream>>>(
        targetCount, supportOffsets, targetStatus, outStencils, outFailedCount);
    return cudaUtils::cudaCheck(cudaGetLastError(), "launch GMLS surface stencil build");
}

} // namespace heat::surfaceGmls
