#pragma once

#include "RVD.hpp"
#include "RVDBaseCells.cuh"
#include "RVDBaseFaceTopology.hpp"
#include "RVDRestriction.cuh"
#include "RVDSurfacePartition.hpp"
#include "RVDSurfacePartition.cuh"

#include <cstdint>
#include <vector>

namespace voronoi {

struct RVDBuildScratch {
    cudaUtils::CudaBuffer<uint32_t> devFaceLoopOffsets;
    cudaUtils::CudaBuffer<uint32_t> devLoopVertexOffsets;
    cudaUtils::CudaBuffer<glm::dvec3> devLoopVertices;
    cudaUtils::CudaBuffer<uint32_t> devLoopVertexIds;
    cudaUtils::CudaBuffer<FragmentGpu> devFragments;
    cudaUtils::CudaBuffer<FragmentFaceGpu> devFaces;
    cudaUtils::CudaBuffer<uint32_t> devOldFaceToNew;

    uint32_t devFragmentCount = 0u;
    uint32_t devFaceCount = 0u;
};

bool verifySolidAreas(
    const BaseFaceTopology &faceTopology,
    const BaseCellDomain &baseDomain,
    const std::vector<ModelRestriction> &models,
    const ModelRestriction &domainRestriction,
    cudaStream_t stream = cudaStream_t(0));

bool buildFragmentsAndFaces(
    const RVDInput &input,
    const BaseCellDomain &baseDomain,
    const BaseFaceTopology &faceTopology,
    const std::vector<ModelRestriction> &models,
    const ModelRestriction &domainRestriction,
    const SurfacePartitionDevice &surfacePartition,
    uint32_t &totalBaseFragmentFaces,
    RVDBuildScratch &result,
    cudaStream_t stream = cudaStream_t(0));

} // namespace voronoi
