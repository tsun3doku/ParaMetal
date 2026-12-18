#pragma once

#include "RVD.hpp"
#include "RVDBaseCells.cuh"
#include "RVDSurfacePartition.hpp"

#include <cstdint>


namespace voronoi {

bool buildContactCouplings(
    const SurfacePartitionDevice &surfacePartition,
    uint32_t originalBaseRegionCount,
    const uint32_t *oldFaceToNew,
    uint32_t oldFaceCount,
    const FragmentFaceGpu *compactFaces,
    uint32_t compactFaceCount,
    const uint32_t *fragmentOwnerModelIds,
    uint32_t fragmentCount,
    const BaseCellDomain &baseDomain,
    double contactRange,
    cudaUtils::CudaBuffer<uint32_t> &outFaceA,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentA,
    cudaUtils::CudaBuffer<uint32_t> &outFaceB,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentB,
    cudaUtils::CudaBuffer<double> &outAreas,
    uint32_t &outCount,
    cudaStream_t stream = nullptr);

} // namespace voronoi
