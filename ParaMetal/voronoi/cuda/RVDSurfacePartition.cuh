#pragma once

#include "../../cuda/CudaBuffer.cuh"
#include "RVDModelGeometry.cuh"

#include <cstdint>
#include <vector>

namespace voronoi {

inline constexpr uint32_t RVDSurfacePatchCapacity = 48u;
inline constexpr uint32_t RVDMaxPatchCuts = 8u;
inline constexpr uint32_t RVDSurfaceClipCapacity =
    RVDSurfacePatchCapacity + RVDMaxPatchCuts + 1u;

struct SurfaceRegionOutput {
  double3 moment;
  double3 normal;
  double area;
  uint32_t cellId;
  uint32_t modelIndex;
  uint32_t runtimeModelId;
  uint32_t outsideMaterialId;
  uint32_t firstVertex;
  uint32_t vertexCount;
  uint32_t contactFacing;
  uint32_t sourceTriangleId;
  uint32_t isDomain;
};

struct SurfacePartitionDevice {
  cudaUtils::CudaBuffer<SurfaceRegionOutput> outputs;
  cudaUtils::CudaBuffer<double3> vertices;
  cudaUtils::CudaBuffer<uint32_t> vertexIds;
  uint32_t regionCount = 0u;
  uint32_t vertexCount = 0u;
};

struct IntrinsicRegionIncidence {
  cudaUtils::CudaBuffer<uint32_t> offsets;
  cudaUtils::CudaBuffer<uint32_t> regionIds;
  uint32_t vertexCount = 0u;
  uint32_t entryCount = 0u;
};

struct SurfaceIncidenceDevice {
  std::vector<uint32_t> runtimeModelIds;
  std::vector<uint32_t> vertexCounts;
  cudaUtils::CudaBuffer<uint32_t> vertexOffsets;
  cudaUtils::CudaBuffer<uint32_t> vertexFragments;
};

bool resolveIntrinsicSurfaceRegions(
    const std::vector<cudaGeometry::DeviceModelGeometry> &geometries,
    const SurfacePartitionDevice &surfacePartition,
    std::vector<IntrinsicRegionIncidence> &outIncidences,
    cudaStream_t stream = nullptr);

bool finalizeSurfaceIncidence(
    const std::vector<IntrinsicRegionIncidence> &regionIncidences,
    const cudaUtils::CudaBuffer<uint32_t> &regionFinalFragments,
    uint32_t regionCount,
    uint32_t finalFragmentCount,
    const std::vector<uint32_t> &runtimeModelIds,
    SurfaceIncidenceDevice &outIncidence,
    cudaStream_t stream = nullptr);

} // namespace voronoi
