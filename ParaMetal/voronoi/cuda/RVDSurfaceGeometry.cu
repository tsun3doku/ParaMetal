#include "RVDSurfaceGeometry.cuh"
#include "RVDHostUtils.cuh"
#include "../../cuda/PlanarTriangulation.cuh"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <vector>

namespace voronoi {

static constexpr uint32_t SurfaceGeometryBlockSize = 128;

static __device__ inline double dot3d(double3 a, double3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

static __device__ inline double3 cross3d(double3 a, double3 b) {
  return make_double3(
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x);
}

static __device__ inline double3 sub3d(double3 a, double3 b) {
  return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

static __device__ inline double3 mul3d(double3 a, double scale) {
  return make_double3(a.x * scale, a.y * scale, a.z * scale);
}

static __device__ inline double2 projectDouble3(double3 p, double3 u, double3 v) {
  return make_double2(dot3d(p, u), dot3d(p, v));
}

template <typename Emit>
static __device__ inline bool triangulateRegion(
    const SurfaceRegionOutput& region,
    const double3* vertices,
    uint32_t vertexCount,
    Emit emit) {
  const uint32_t count = region.vertexCount;
  if (count < 3u || count > RVDSurfaceClipCapacity ||
      vertices == nullptr || region.firstVertex > vertexCount ||
      count > vertexCount - region.firstVertex) {
    return false;
  }

  double3 points[RVDSurfaceClipCapacity];
  for (uint32_t i = 0u; i < count; ++i) {
    points[i] = vertices[region.firstVertex + i];
  }

  double3 normal = region.normal;
  const double normalLength = sqrt(dot3d(normal, normal));
  if (!(normalLength > 0.0) || !isfinite(normalLength)) return false;
  normal = mul3d(normal, 1.0 / normalLength);

  const double3 reference = fabs(normal.x) < 0.9
      ? make_double3(1.0, 0.0, 0.0)
      : make_double3(0.0, 1.0, 0.0);
  double3 u = cross3d(reference, normal);
  const double uLength = sqrt(dot3d(u, u));
  if (!(uLength > 0.0) || !isfinite(uLength)) return false;
  u = mul3d(u, 1.0 / uLength);
  const double3 v = cross3d(normal, u);

  double3 local[RVDSurfaceClipCapacity];
  double minX = 1.0e300, minY = 1.0e300;
  double maxX = -1.0e300, maxY = -1.0e300;
  const double3 localOrigin = points[0];
  auto fillLocal = [&]() {
    minX = 1.0e300;
    minY = 1.0e300;
    maxX = -1.0e300;
    maxY = -1.0e300;
    for (uint32_t i = 0u; i < count; ++i) {
      const double2 p = projectDouble3(sub3d(points[i], localOrigin), u, v);
      local[i] = make_double3(p.x, p.y, 0.0);
      minX = fmin(minX, p.x);
      maxX = fmax(maxX, p.x);
      minY = fmin(minY, p.y);
      maxY = fmax(maxY, p.y);
    }
  };
  auto signedArea = [&]() {
    double twice = 0.0;
    for (uint32_t i = 0u; i < count; ++i) {
      const uint32_t j = (i + 1u == count) ? 0u : i + 1u;
      twice += local[i].x * local[j].y - local[i].y * local[j].x;
    }
    return 0.5 * twice;
  };

  fillLocal();
  const double extentX = maxX - minX;
  const double extentY = maxY - minY;
  const double extentSq = fmax(extentX * extentX, extentY * extentY);
  if (!(extentSq > 0.0) || !isfinite(extentSq)) return false;

  double area = signedArea();
  if (!isfinite(area) || fabs(area) < 1.0e-14 * extentSq) return false;
  if (area < 0.0) {
    for (uint32_t i = 0u; i < count / 2u; ++i) {
      const double3 tmp = points[i];
      points[i] = points[count - 1u - i];
      points[count - 1u - i] = tmp;
    }
    fillLocal();
    area = signedArea();
    if (!(area > 0.0) || !isfinite(area)) return false;
  }

  const double convexityTolerance = 1.0e-12 * extentSq;
  bool convex = true;
  for (uint32_t i = 0u; i < count; ++i) {
    const uint32_t previous = (i == 0u) ? count - 1u : i - 1u;
    const uint32_t next = (i + 1u == count) ? 0u : i + 1u;
    const double2 a = make_double2(local[previous].x, local[previous].y);
    const double2 b = make_double2(local[i].x, local[i].y);
    const double2 c = make_double2(local[next].x, local[next].y);
    if (planarTriangulation::cross2(a, b, c) < -convexityTolerance) {
      convex = false;
    }
  }

  if (convex) {
    for (uint32_t i = 1u; i + 1u < count; ++i) {
      emit(points[0], points[i], points[i + 1u]);
    }
    return true;
  }

  uint32_t work[RVDSurfaceClipCapacity];
  for (uint32_t i = 0u; i < count; ++i) work[i] = i;
  double triangulatedArea = 0.0;
  const double triangleTolerance = 1.0e-12 * area;
  return planarTriangulation::triangulate(
      work, count, local, 2u, triangleTolerance, triangulatedArea,
      [&](uint32_t a, uint32_t b, uint32_t c) {
        emit(points[a], points[b], points[c]);
      });
}

static __global__ void countCellNeighborsKernel(
    uint32_t faceCount,
    const BaseFace* faces,
    uint32_t cellCount,
    uint32_t* counts) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId >= faceCount) return;
  const BaseFace& face = faces[faceId];
  if (face.cellA == InvalidId || face.cellB == InvalidId ||
      face.cellA >= cellCount || face.cellB >= cellCount ||
      face.cellA == face.cellB) {
    return;
  }
  atomicAdd(counts + face.cellA, 1u);
  atomicAdd(counts + face.cellB, 1u);
}

static __global__ void initializeNeighborCursorKernel(
    uint32_t cellCount,
    const uint32_t* offsets,
    uint32_t* cursor) {
  const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell < cellCount) cursor[cell] = offsets[cell];
}

static __global__ void scatterCellNeighborsKernel(
    uint32_t faceCount,
    const BaseFace* faces,
    uint32_t cellCount,
    uint32_t* cursor,
    uint32_t* neighbors) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId >= faceCount) return;
  const BaseFace& face = faces[faceId];
  if (face.cellA == InvalidId || face.cellB == InvalidId ||
      face.cellA >= cellCount || face.cellB >= cellCount ||
      face.cellA == face.cellB) {
    return;
  }
  const uint32_t slotA = atomicAdd(cursor + face.cellA, 1u);
  const uint32_t slotB = atomicAdd(cursor + face.cellB, 1u);
  neighbors[slotA] = face.cellB;
  neighbors[slotB] = face.cellA;
}

static __global__ void buildSurfaceRegionSourceKeysKernel(
    uint32_t regionCount,
    const SurfaceRegionOutput* regions,
    uint32_t embeddedModelCount,
    uint32_t* outSourceKeys,
    uint32_t* outRegionIds,
    RvdPackedError* packedError) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount) return;
  outRegionIds[regionId] = regionId;
  const SurfaceRegionOutput& region = regions[regionId];
  if (region.isDomain != 0u) {
    outSourceKeys[regionId] = 0u;
    return;
  }
  if (region.modelIndex >= embeddedModelCount) {
    rvdReportErrorOnce(
        packedError, uint32_t(RVDStatus::InvalidIndex), regionId);
    outSourceKeys[regionId] = 0u;
    return;
  }
  outSourceKeys[regionId] = region.modelIndex + 1u;
}

static __global__ void countSurfaceGeometryKernel(
    uint32_t regionCount,
    const uint32_t* sortedRegionIds,
    const SurfaceRegionOutput* regions,
    const double3* vertices,
    uint32_t vertexCount,
    uint32_t* outSortedVertexCounts,
    uint32_t* outSourceVertexCounts,
    RvdPackedError* packedError) {
  const uint32_t sortedPosition = blockIdx.x * blockDim.x + threadIdx.x;
  if (sortedPosition >= regionCount) return;
  const uint32_t regionId = sortedRegionIds[sortedPosition];
  if (regionId >= regionCount) {
    rvdReportErrorOnce(
        packedError, uint32_t(RVDStatus::InvalidIndex), sortedPosition);
    outSortedVertexCounts[sortedPosition] = 0u;
    return;
  }
  uint32_t triangleCount = 0u;
  const bool ok = triangulateRegion(
      regions[regionId], vertices, vertexCount,
      [&](const double3&, const double3&, const double3&) {
        ++triangleCount;
      });
  if (!ok) {
    rvdReportErrorOnce(
        packedError, uint32_t(RVDStatus::NonFiniteGeometry), regionId);
    outSortedVertexCounts[sortedPosition] = 0u;
    return;
  }
  const uint32_t vertexCountForRegion = triangleCount * 3u;
  outSortedVertexCounts[sortedPosition] = vertexCountForRegion;
  const uint32_t sourceIndex = regions[regionId].isDomain != 0u
      ? 0u
      : regions[regionId].modelIndex + 1u;
  if (vertexCountForRegion != 0u) {
    atomicAdd(outSourceVertexCounts + sourceIndex, vertexCountForRegion);
  }
}

static __global__ void emitSurfaceGeometryKernel(
    uint32_t regionCount,
    const uint32_t* sortedRegionIds,
    const SurfaceRegionOutput* regions,
    const double3* vertices,
    uint32_t vertexCount,
    const uint32_t* sortedVertexOffsets,
    VoronoiSurfaceVertex* outVertices,
    RvdPackedError* packedError) {
  const uint32_t sortedPosition = blockIdx.x * blockDim.x + threadIdx.x;
  if (sortedPosition >= regionCount) return;
  const uint32_t regionId = sortedRegionIds[sortedPosition];
  if (regionId >= regionCount) {
    rvdReportErrorOnce(
        packedError, uint32_t(RVDStatus::InvalidIndex), sortedPosition);
    return;
  }

  const uint32_t begin = sortedVertexOffsets[sortedPosition];
  const uint32_t end = sortedVertexOffsets[sortedPosition + 1u];
  const uint32_t cellId = regions[regionId].cellId;
  uint32_t cursor = begin;

  auto emit = [&](const double3& a, const double3& b, const double3& c) {
    if (cursor + 3u > end) {
      rvdReportErrorOnce(
          packedError, uint32_t(RVDStatus::InvalidIndex), regionId);
      return;
    }
    VoronoiSurfaceVertex va{};
    va.position.x = static_cast<float>(a.x);
    va.position.y = static_cast<float>(a.y);
    va.position.z = static_cast<float>(a.z);
    va.cellId = cellId;
    outVertices[cursor++] = va;

    VoronoiSurfaceVertex vb{};
    vb.position.x = static_cast<float>(b.x);
    vb.position.y = static_cast<float>(b.y);
    vb.position.z = static_cast<float>(b.z);
    vb.cellId = cellId;
    outVertices[cursor++] = vb;

    VoronoiSurfaceVertex vc{};
    vc.position.x = static_cast<float>(c.x);
    vc.position.y = static_cast<float>(c.y);
    vc.position.z = static_cast<float>(c.z);
    vc.cellId = cellId;
    outVertices[cursor++] = vc;
  };

  const bool ok = triangulateRegion(
      regions[regionId], vertices, vertexCount, emit);
  if (!ok || cursor != end) {
    rvdReportErrorOnce(
        packedError, uint32_t(RVDStatus::NonFiniteGeometry), regionId);
  }
}

bool buildCellNeighborCSR(
    const BaseFaceTopology& faceTopology,
    uint32_t cellCount,
    cudaUtils::CudaBuffer<uint32_t>& outOffsets,
    cudaUtils::CudaBuffer<uint32_t>& outNeighbors,
    cudaStream_t stream) {
  outOffsets.reset();
  outNeighbors.reset();
  if (cellCount == 0u) return true;
  if (cellCount > std::numeric_limits<uint32_t>::max() / 2u) return false;

  cudaUtils::CudaBuffer<uint32_t> counts;
  if (!outOffsets.allocate(size_t(cellCount) + 1u) ||
      !counts.allocate(cellCount) ||
      !rvdHost::zero(
          counts.get(), size_t(cellCount) * sizeof(uint32_t), stream,
          "clear cell neighbor counts") ||
      !rvdHost::zero(
          outOffsets.get(), (size_t(cellCount) + 1u) * sizeof(uint32_t),
          stream, "clear cell neighbor offsets")) {
    return false;
  }

  const uint32_t faceCount = faceTopology.totalBaseFaces;
  if (faceCount > 0u && faceTopology.devBaseFaces.get() != nullptr) {
    if (uint64_t(faceCount) * 2u >
        uint64_t(std::numeric_limits<uint32_t>::max())) {
      return false;
    }
    countCellNeighborsKernel<<<
        rvdHost::blockCount(faceCount), rvdHost::BlockSize, 0, stream>>>(
        faceCount, faceTopology.devBaseFaces.get(), cellCount, counts.get());
    if (!rvdHost::checkLaunch("launch cell neighbor count")) return false;

    cudaUtils::CudaBuffer<uint8_t> scanScratch;
    if (!rvdHost::inclusiveSum(
            counts.get(), outOffsets.get() + 1u, int(cellCount),
            scanScratch, stream) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                outOffsets.get(), 0, sizeof(uint32_t), stream),
            "initialize cell neighbor offsets")) {
      return false;
    }
  }

  uint32_t totalNeighbors = 0u;
  if (!rvdHost::readAt(
          totalNeighbors, outOffsets.get(), cellCount, stream,
          "read total cell neighbors")) {
    return false;
  }
  if (totalNeighbors == 0u) return true;
  if (totalNeighbors > uint32_t(std::numeric_limits<int>::max())) return false;

  cudaUtils::CudaBuffer<uint32_t> cursor;
  if (!outNeighbors.allocate(totalNeighbors) ||
      (faceCount > 0u && !cursor.allocate(cellCount))) {
    outNeighbors.reset();
    return false;
  }
  if (faceCount == 0u || faceTopology.devBaseFaces.get() == nullptr) {
    return true;
  }

  initializeNeighborCursorKernel<<<
      rvdHost::blockCount(cellCount), rvdHost::BlockSize, 0, stream>>>(
      cellCount, outOffsets.get(), cursor.get());
  if (!rvdHost::checkLaunch("launch cell neighbor cursor initialization")) {
    outNeighbors.reset();
    return false;
  }
  scatterCellNeighborsKernel<<<
      rvdHost::blockCount(faceCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, faceTopology.devBaseFaces.get(), cellCount,
      cursor.get(), outNeighbors.get());
  if (!rvdHost::checkLaunch("launch cell neighbor scatter")) {
    outNeighbors.reset();
    return false;
  }
  return true;
}

SurfaceGeometryStatus buildSurfaceVertexGeometry(
    const SurfacePartitionDevice& surfacePartition,
    uint32_t embeddedModelCount,
    cudaUtils::CudaBuffer<VoronoiSurfaceVertex>& outVertices,
    uint32_t& outDomainVertexCount,
    std::vector<uint32_t>& outEmbeddedVertexCounts,
    cudaStream_t stream) {
  outVertices.reset();
  outDomainVertexCount = 0u;
  outEmbeddedVertexCounts.assign(embeddedModelCount, 0u);
  if (surfacePartition.regionCount == 0u) return SurfaceGeometryStatus::Success;
  if (surfacePartition.outputs.get() == nullptr ||
      surfacePartition.vertices.get() == nullptr ||
      embeddedModelCount > std::numeric_limits<uint32_t>::max() - 1u ||
      surfacePartition.regionCount >
          uint32_t(std::numeric_limits<int>::max()) ||
      surfacePartition.vertices.size() !=
          size_t(surfacePartition.vertexCount) ||
      surfacePartition.vertexCount > uint32_t(std::numeric_limits<int>::max())) {
    return SurfaceGeometryStatus::GeometryRejected;
  }

  const uint32_t sourceCount = embeddedModelCount + 1u;
  cudaUtils::CudaBuffer<uint32_t> sourceKeys;
  cudaUtils::CudaBuffer<uint32_t> sortedSourceKeys;
  cudaUtils::CudaBuffer<uint32_t> regionIds;
  cudaUtils::CudaBuffer<uint32_t> sortedRegionIds;
  cudaUtils::CudaBuffer<uint32_t> sortedVertexCounts;
  cudaUtils::CudaBuffer<uint32_t> sortedVertexOffsets;
  cudaUtils::CudaBuffer<uint32_t> sourceVertexCounts;
  cudaUtils::CudaBuffer<RvdPackedError> packedError;
  if (!sourceKeys.allocate(surfacePartition.regionCount) ||
      !sortedSourceKeys.allocate(surfacePartition.regionCount) ||
      !regionIds.allocate(surfacePartition.regionCount) ||
      !sortedRegionIds.allocate(surfacePartition.regionCount) ||
      !sortedVertexCounts.allocate(surfacePartition.regionCount) ||
      !sortedVertexOffsets.allocate(size_t(surfacePartition.regionCount) + 1u) ||
      !sourceVertexCounts.allocate(sourceCount) ||
      !packedError.allocate(1u) ||
      !rvdHost::zero(
          packedError.get(), sizeof(RvdPackedError), stream,
          "clear surface geometry error") ||
      !rvdHost::zero(
          sourceVertexCounts.get(), size_t(sourceCount) * sizeof(uint32_t), stream,
          "clear surface geometry source counts")) {
    return SurfaceGeometryStatus::CudaFailure;
  }

  buildSurfaceRegionSourceKeysKernel<<<
      rvdHost::blockCount(surfacePartition.regionCount, SurfaceGeometryBlockSize),
      SurfaceGeometryBlockSize, 0, stream>>>(
      surfacePartition.regionCount,
      surfacePartition.outputs.get(),
      embeddedModelCount,
      sourceKeys.get(),
      regionIds.get(),
      packedError.get());
  if (!rvdHost::checkLaunch("launch surface region source keys")) {
    return SurfaceGeometryStatus::CudaFailure;
  }

  RvdPackedError hostError = 0;
  if (!rvdHost::readPackedError(packedError, stream, hostError)) {
    return SurfaceGeometryStatus::CudaFailure;
  }
  if (hostError != 0u) {
    std::cerr << "[RVDSurfaceGeometry] source key failed code="
              << rvdErrorCode(hostError)
              << " region=" << rvdErrorId(hostError) << std::endl;
    return SurfaceGeometryStatus::GeometryRejected;
  }

  cudaUtils::CudaBuffer<uint8_t> sortScratch;
  if (!rvdHost::sortPairs(
          sourceKeys.get(), sortedSourceKeys.get(),
          regionIds.get(), sortedRegionIds.get(),
          int(surfacePartition.regionCount), sortScratch, stream)) {
    return SurfaceGeometryStatus::CudaFailure;
  }

  countSurfaceGeometryKernel<<<
      rvdHost::blockCount(surfacePartition.regionCount, SurfaceGeometryBlockSize),
      SurfaceGeometryBlockSize, 0, stream>>>(
      surfacePartition.regionCount,
      sortedRegionIds.get(),
      surfacePartition.outputs.get(),
      surfacePartition.vertices.get(),
      surfacePartition.vertexCount,
      sortedVertexCounts.get(),
      sourceVertexCounts.get(),
      packedError.get());
  if (!rvdHost::checkLaunch("launch surface geometry count")) {
    return SurfaceGeometryStatus::CudaFailure;
  }

  if (!rvdHost::readPackedError(packedError, stream, hostError)) {
    return SurfaceGeometryStatus::CudaFailure;
  }
  if (hostError != 0u) {
    std::cerr << "[RVDSurfaceGeometry] count failed code="
              << rvdErrorCode(hostError)
              << " region=" << rvdErrorId(hostError) << std::endl;
    return SurfaceGeometryStatus::GeometryRejected;
  }

  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!rvdHost::inclusiveSum(
          sortedVertexCounts.get(), sortedVertexOffsets.get() + 1u,
          int(surfacePartition.regionCount), scanScratch, stream) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(sortedVertexOffsets.get(), 0, sizeof(uint32_t), stream),
          "initialize surface geometry offsets")) {
    return SurfaceGeometryStatus::CudaFailure;
  }

  uint32_t totalVertices = 0u;
  if (!rvdHost::readAt(
          totalVertices, sortedVertexOffsets.get(), surfacePartition.regionCount,
          stream, "read total surface geometry vertices")) {
    return SurfaceGeometryStatus::CudaFailure;
  }
  std::vector<uint32_t> hostSourceCounts(sourceCount, 0u);
  if (!rvdHost::copyToHost(
          hostSourceCounts.data(), sourceVertexCounts.get(), sourceCount,
          stream, "read surface geometry source counts")) {
    return SurfaceGeometryStatus::CudaFailure;
  }
  uint64_t sourceTotal = 0u;
  for (uint32_t count : hostSourceCounts) {
    sourceTotal += uint64_t(count);
  }
  if (sourceTotal != uint64_t(totalVertices)) {
    std::cerr << "[RVDSurfaceGeometry] source count mismatch total="
              << totalVertices << " sources=" << sourceTotal << std::endl;
    return SurfaceGeometryStatus::GeometryRejected;
  }
  outDomainVertexCount = hostSourceCounts[0];
  outEmbeddedVertexCounts.assign(
      hostSourceCounts.begin() + 1, hostSourceCounts.end());
  if (totalVertices == 0u) return SurfaceGeometryStatus::Success;

  if (!outVertices.allocate(totalVertices) ||
      !rvdHost::zero(
          packedError.get(), sizeof(RvdPackedError), stream,
          "clear surface geometry emit error")) {
    outVertices.reset();
    return SurfaceGeometryStatus::CudaFailure;
  }

  emitSurfaceGeometryKernel<<<
      rvdHost::blockCount(surfacePartition.regionCount, SurfaceGeometryBlockSize),
      SurfaceGeometryBlockSize, 0, stream>>>(
      surfacePartition.regionCount,
      sortedRegionIds.get(),
      surfacePartition.outputs.get(),
      surfacePartition.vertices.get(),
      surfacePartition.vertexCount,
      sortedVertexOffsets.get(),
      outVertices.get(),
      packedError.get());
  if (!rvdHost::checkLaunch("launch surface geometry emit")) {
    outVertices.reset();
    return SurfaceGeometryStatus::CudaFailure;
  }

  if (!rvdHost::readPackedError(packedError, stream, hostError)) {
    outVertices.reset();
    return SurfaceGeometryStatus::CudaFailure;
  }
  if (hostError != 0u) {
    std::cerr << "[RVDSurfaceGeometry] emit failed code="
              << rvdErrorCode(hostError)
              << " region=" << rvdErrorId(hostError) << std::endl;
    outVertices.reset();
    return SurfaceGeometryStatus::GeometryRejected;
  }
  return SurfaceGeometryStatus::Success;
}

} // namespace voronoi
