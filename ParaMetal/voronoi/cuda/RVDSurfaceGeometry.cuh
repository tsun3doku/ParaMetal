#pragma once

#include "RVD.hpp"
#include "RVDBaseFaceTopology.hpp"
#include "RVDSurfacePartition.cuh"

#include <cuda_runtime.h>

#include <vector>

namespace voronoi {

enum class SurfaceGeometryStatus {
  Success,
  GeometryRejected,
  CudaFailure
};

bool buildCellNeighborCSR(
    const BaseFaceTopology& faceTopology,
    uint32_t cellCount,
    cudaUtils::CudaBuffer<uint32_t>& outOffsets,
    cudaUtils::CudaBuffer<uint32_t>& outNeighbors,
    cudaStream_t stream);

SurfaceGeometryStatus buildSurfaceVertexGeometry(
    const SurfacePartitionDevice& surfacePartition,
    uint32_t embeddedModelCount,
    cudaUtils::CudaBuffer<VoronoiSurfaceVertex>& outVertices,
    uint32_t& outDomainVertexCount,
    std::vector<uint32_t>& outEmbeddedVertexCounts,
    cudaStream_t stream);

} // namespace voronoi
