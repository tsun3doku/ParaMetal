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
    uint32_t totalBaseFragmentFaces,
    const FragmentGpu *inputFragments,
    uint32_t inputFragmentCount,
    const FragmentFaceGpu *inputFaces,
    uint32_t inputFaceCount,
    RVDBuildScratch &result,
    cudaUtils::CudaBuffer<FragmentFaceGpu> &fragmentFacesScratch,
    cudaUtils::CudaBuffer<uint32_t> &outFaceFragmentA,
    cudaUtils::CudaBuffer<uint32_t> &outFaceFragmentB,
    cudaUtils::CudaBuffer<double> &outFaceAreasA,
    cudaUtils::CudaBuffer<double> &outFaceAreasB,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceAreaVectorsA,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceAreaVectorsB,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceMomentsA,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceMomentsB,
    cudaUtils::CudaBuffer<uint8_t> &outFaceTypes,
    cudaUtils::CudaBuffer<uint32_t> &outFaceDomainFaces,
    uint32_t &outFaceCount,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentCellIds,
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
    uint32_t &outCellMembershipCount,
    cudaStream_t stream = nullptr);

} // namespace voronoi
