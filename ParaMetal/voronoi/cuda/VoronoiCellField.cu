#include "VoronoiCellField.cuh"
#include "../../cuda/CudaCheck.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <iostream>

namespace voronoi {

constexpr auto cudaOk = cudaUtils::cudaCheck;
constexpr uint32_t BlockSize = 256;

__global__ void buildFragmentIdGridKernel(
    uint32_t* outFragmentIds,
    DeviceKnn knn,
    float3 gridMin,
    int3 gridDim,
    float cellSize,
    double3 domainMin,
    double3 domainMax,
    const uint32_t* cellFragmentOffsets,
    const uint32_t* cellFragments,
    const uint8_t* cellFullyOccupied,
    const uint32_t* fragmentOwnerModelIds,
    fragmentQuery::DeviceFragmentGeometry geometry,
    uint32_t totalVoxels)
{
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= totalVoxels) return;

    const int x = int(index % uint32_t(gridDim.x));
    const int y = int((index / uint32_t(gridDim.x)) % uint32_t(gridDim.y));
    const int z = int(index / uint32_t(gridDim.x * gridDim.y));
    const double3 point = make_double3(
        double(gridMin.x) + x * double(cellSize),
        double(gridMin.y) + y * double(cellSize),
        double(gridMin.z) + z * double(cellSize));
    if (point.x < domainMin.x || point.y < domainMin.y || point.z < domainMin.z ||
        point.x > domainMax.x || point.y > domainMax.y || point.z > domainMax.z) {
        outFragmentIds[index] = InvalidFragmentId;
        return;
    }

    const uint32_t cell = nearestSeed(point, knn);
    if (cell == InvalidNeighborId || cell >= knn.seedCount) {
        outFragmentIds[index] = InvalidFragmentId;
        return;
    }

    const uint32_t begin = cellFragmentOffsets[cell];
    const uint32_t end = cellFragmentOffsets[cell + 1u];
    if (begin >= end) {
        outFragmentIds[index] = InvalidFragmentId;
        return;
    }
    if (cellFullyOccupied != nullptr && cellFullyOccupied[cell] != 0u &&
        end == begin + 1u) {
        const uint32_t fragment = cellFragments[begin];
        outFragmentIds[index] =
            fragmentOwnerModelIds[fragment] == 0xffffffffu
                ? fragment : SolidFragmentId;
        return;
    }
    uint32_t spaceFragment = InvalidFragmentId;
    bool insideSolid = false;
    for (uint32_t entry = begin; entry < end; ++entry) {
        const uint32_t fragment = cellFragments[entry];
        if (!fragmentQuery::pointInFragment(geometry, fragment, point)) continue;
        if (fragmentOwnerModelIds[fragment] == 0xffffffffu) {
            if (spaceFragment != InvalidFragmentId) {
                outFragmentIds[index] = InvalidFragmentId;
                return;
            }
            spaceFragment = fragment;
        } else {
            insideSolid = true;
        }
    }
    outFragmentIds[index] = spaceFragment != InvalidFragmentId
        ? spaceFragment
        : (insideSolid ? SolidFragmentId : InvalidFragmentId);
}

bool buildFragmentIdGrid(
    const DeviceKnn& knn,
    glm::vec3 gridMin,
    glm::ivec3 gridDim,
    float cellSize,
    glm::vec3 domainMin,
    glm::vec3 domainMax,
    const uint32_t* cellFragmentOffsets,
    const uint32_t* cellFragments,
    const uint8_t* cellFullyOccupied,
    const uint32_t* fragmentOwnerModelIds,
    const fragmentQuery::DeviceFragmentGeometry& geometry,
    uint32_t* outFragmentIds,
    cudaStream_t stream)
{
    if (knn.seedCount == 0u || cellFragmentOffsets == nullptr || cellFragments == nullptr ||
        fragmentOwnerModelIds == nullptr) {
        return false;
    }
    if (gridDim.x < 2 || gridDim.y < 2 || gridDim.z < 2 || !(cellSize > 0.0f) ||
        !std::isfinite(cellSize)) {
        return false;
    }
    const size_t totalVoxels64 = size_t(gridDim.x) * gridDim.y * gridDim.z;
    if (totalVoxels64 == 0 || totalVoxels64 > UINT32_MAX || outFragmentIds == nullptr) {
        return false;
    }
    const uint32_t totalVoxels = static_cast<uint32_t>(totalVoxels64);
    const uint32_t gridBlocks = (totalVoxels + BlockSize - 1) / BlockSize;
    buildFragmentIdGridKernel<<<gridBlocks, BlockSize, 0, stream>>>(
        outFragmentIds, knn,
        make_float3(gridMin.x, gridMin.y, gridMin.z),
        make_int3(gridDim.x, gridDim.y, gridDim.z), cellSize,
        make_double3(domainMin.x, domainMin.y, domainMin.z),
        make_double3(domainMax.x, domainMax.y, domainMax.z),
        cellFragmentOffsets, cellFragments, cellFullyOccupied,
        fragmentOwnerModelIds, geometry, totalVoxels);
    if (!cudaOk(cudaGetLastError(), "launch buildFragmentIdGridKernel")) return false;
    return cudaOk(cudaStreamSynchronize(stream), "synchronize buildFragmentIdGrid");
}

} // namespace voronoi
