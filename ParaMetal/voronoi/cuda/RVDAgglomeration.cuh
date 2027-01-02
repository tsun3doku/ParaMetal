#pragma once

#include "RVD.hpp"
#include "RVDFragments.cuh"
#include "RVDGpuStructs.cuh"
#include "RVDBaseCells.cuh"
#include "RVDSurfacePartition.hpp"

#include "../../cuda/CudaBuffer.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

namespace voronoi {

bool agglomerateFragments(
    const BaseCellDomain &baseDomain,
    const double4 *domainMoments,
    uint32_t totalBaseFragmentFaces,
    RVDBuildScratch &build,
    cudaUtils::CudaBuffer<FragmentFaceGpu> &fragmentFacesScratch,
    cudaUtils::CudaBuffer<uint32_t> &outFaceFragmentA,
    cudaUtils::CudaBuffer<uint32_t> &outFaceFragmentB,
    cudaUtils::CudaBuffer<double> &outFaceAreas,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceAreaVectors,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceMoments,
    cudaUtils::CudaBuffer<uint8_t> &outFaceTypes,
    cudaUtils::CudaBuffer<uint32_t> &outFaceBoundaryElements,
    uint32_t &outFaceCount,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentOwnerModelIds,
    cudaUtils::CudaBuffer<glm::dvec3> &outFragmentCentroids,
    cudaUtils::CudaBuffer<double> &outFragmentVolumes,
    uint32_t &outFragmentCount,
    cudaUtils::CudaBuffer<uint32_t> &outFaceLoopOffsets,
    cudaUtils::CudaBuffer<uint32_t> &outLoopVertexOffsets,
    cudaUtils::CudaBuffer<glm::dvec3> &outLoopVertices,
    uint32_t &outLoopCount,
    uint32_t &outLoopVertexCount,
    cudaUtils::CudaBuffer<uint32_t> &outCellFragmentOffsets,
    cudaUtils::CudaBuffer<uint32_t> &outCellFragments,
    cudaUtils::CudaBuffer<uint8_t> &outCellFullyOccupied,
    uint32_t &outCellMembershipCount,
    cudaUtils::CudaBuffer<uint32_t> &outSurfaceRegionFinalFragments,
    cudaStream_t stream = nullptr);

} // namespace voronoi

