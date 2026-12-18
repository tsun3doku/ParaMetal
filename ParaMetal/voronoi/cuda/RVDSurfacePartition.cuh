#pragma once

#include "../../cuda/CudaBuffer.cuh"

#include <cstdint>

namespace voronoi {

struct SurfaceRegionOutput {
  double3 moment;
  double3 normal;
  double area;
  uint32_t cellId;
  uint32_t modelIndex;
  uint32_t runtimeModelId;
  uint32_t sourceTriangleId;
  uint32_t outsideMaterialId;
  uint32_t firstVertex;
  uint32_t vertexCount;
  uint32_t contactFacing;
};

struct SurfacePartitionDevice {
  cudaUtils::CudaBuffer<SurfaceRegionOutput> outputs;
  cudaUtils::CudaBuffer<double3> vertices;
  cudaUtils::CudaBuffer<uint32_t> vertexOffsets;
  uint32_t regionCount = 0u;
  uint32_t vertexCount = 0u;
};

} // namespace voronoi
