#pragma once

#include <cstdint>
#include <vector>

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include "KNNNeighborsKernels.cuh"
#include "../../cuda/FragmentQuery.cuh"

namespace voronoi {

inline constexpr uint32_t InvalidFragmentId = 0xFFFFFFFFu;
inline constexpr uint32_t SolidFragmentId = 0xFFFFFFFEu;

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
    cudaStream_t stream);

} // namespace voronoi
