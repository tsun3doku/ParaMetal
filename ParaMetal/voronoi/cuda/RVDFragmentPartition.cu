#include "RVDFragmentPartition.cuh"
#include "RVDFragments.cuh"
#include "RVDHostUtils.cuh"
#include "../../cuda/RobustPredicates.cuh"
#include "../../cuda/CudaMath.cuh"
#include "../../cuda/PlanarTriangulation.cuh"
#include <cfloat>
#include <cmath>
#include <iostream>
#include <limits>

namespace voronoi::fragmentPartition {
enum ErrorCode : uint32_t {
  ErrorInvalidInput = 1,
  ErrorInvalidVertex,
  ErrorInvalidLoop,
  ErrorNonManifoldEdge,
  ErrorInvalidShell,
  ErrorConservation,
  ErrorContainment,
  ErrorTriangulation,
  ErrorRemap,
  ErrorEdgeOccurrenceCount,
  ErrorEdgeSectorWinding,
  ErrorEdgeSectorCoincidence,
  ErrorDuplicateEdgeSide,
};

constexpr double TwoPi = 6.283185307179586476925286766559;

__device__ inline void reportError(RvdPackedError *error, uint32_t code, uint32_t id) {
  rvdReportErrorOnce(error, code, id);
}

__device__ inline uint64_t sortableDouble(double value) {
  uint64_t bits = uint64_t(__double_as_longlong(value));
  const uint64_t mask = (bits & 0x8000000000000000ull) ? 0xffffffffffffffffull : 0x8000000000000000ull;
  return bits ^ mask;
}

__device__ inline uint32_t componentRoot(uint32_t *labels, uint32_t value) {
  while (true) {
    const uint32_t parent = atomicAdd(labels + value, 0u);
    if (parent == value) return value;
    const uint32_t grandparent = atomicAdd(labels + parent, 0u);
    atomicCAS(labels + value, parent, grandparent);
    value = grandparent;
  }
}

__device__ inline void uniteRoots(uint32_t *labels, uint32_t a, uint32_t b) {
  while (true) {
    a = componentRoot(labels, a);
    b = componentRoot(labels, b);
    if (a == b) return;
    const uint32_t low = min(a, b);
    const uint32_t high = max(a, b);
    if (atomicCAS(labels + high, high, low) == high) return;
  }
}

__device__ inline bool pointOnSegmentExact(double3 a, double3 b, double3 p) {
  if (p.x < fmin(a.x, b.x) || p.x > fmax(a.x, b.x) || p.y < fmin(a.y, b.y) || p.y > fmax(a.y, b.y) ||
      p.z < fmin(a.z, b.z) || p.z > fmax(a.z, b.z))
    return false;
  if (cudaRobust::orient2dFilteredDouble(make_double2(a.x, a.y), make_double2(b.x, b.y), make_double2(p.x, p.y)).sign !=
      0)
    return false;
  if (cudaRobust::orient2dFilteredDouble(make_double2(a.x, a.z), make_double2(b.x, b.z), make_double2(p.x, p.z)).sign !=
      0)
    return false;
  return cudaRobust::orient2dFilteredDouble(make_double2(a.y, a.z), make_double2(b.y, b.z), make_double2(p.y, p.z))
             .sign == 0;
}

__device__ inline bool samePoint(double3 a, double3 b) {
  return a.x == b.x && a.y == b.y && a.z == b.z;
}

template <typename Emit>
__device__ inline void forEachEdgeSplit(
    uint32_t edge,
    uint32_t fragmentCount,
    const uint32_t *edgeFragmentIds,
    const uint32_t *edgeVertexFrom,
    const uint32_t *edgeVertexTo,
    const double3 *edgePointFrom,
    const double3 *edgePointTo,
    const uint32_t *fragmentVertexOffsets,
    const uint32_t *sortedVertexOccurrences,
    const uint32_t *vertexIds,
    const double3 *vertexPositions,
    Emit emit) {
  const uint32_t fromId = edgeVertexFrom[edge];
  const uint32_t toId = edgeVertexTo[edge];
  const double3 from = edgePointFrom[edge];
  const double3 to = edgePointTo[edge];
  if (fromId == toId || samePoint(from, to)) return;
  const uint32_t fragment = edgeFragmentIds[edge];
  if (fragment >= fragmentCount) return;
  const uint32_t begin = fragmentVertexOffsets[fragment];
  const uint32_t end = fragmentVertexOffsets[fragment + 1u];
  const double minX = fmin(from.x, to.x);
  const double maxX = fmax(from.x, to.x);
  uint32_t low = begin, high = end;
  while (low < high) {
    const uint32_t mid = (low + high) >> 1u;
    if (vertexPositions[sortedVertexOccurrences[mid]].x < minX)
      low = mid + 1u;
    else
      high = mid;
  }
  const uint32_t first = low;
  high = end;
  while (low < high) {
    const uint32_t mid = (low + high) >> 1u;
    if (vertexPositions[sortedVertexOccurrences[mid]].x <= maxX)
      low = mid + 1u;
    else
      high = mid;
  }
  for (uint32_t i = first; i < low; ++i) {
    const uint32_t occurrence = sortedVertexOccurrences[i];
    const uint32_t candidateId = vertexIds[occurrence];
    if (candidateId == fromId || candidateId == toId) continue;
    const double3 candidate = vertexPositions[occurrence];
    if (samePoint(candidate, from) || samePoint(candidate, to)) continue;
    if (!pointOnSegmentExact(from, to, candidate)) continue;
    emit(candidateId, candidate);
  }
}

__global__ void countSideEdgesAndVerticesKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    const FragmentFaceGpu *faces,
    const uint32_t *faceLoopOffsets,
    const uint32_t *loopVertexOffsets,
    const uint32_t *loopVertexIds,
    uint32_t *sideEdgeCounts,
    uint32_t *sideVertexCounts,
    const uint32_t *fragmentFlags,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const uint32_t fragment = side == 0u ? faces[face].fragmentA : faces[face].fragmentB;
  sideEdgeCounts[sideId] = 0u;
  sideVertexCounts[sideId] = 0u;
  if (fragment == InvalidId || fragment >= fragmentCount || fragmentFlags[fragment] == 0u) return;
  const uint32_t loopBegin = faceLoopOffsets[face];
  const uint32_t loopEnd = faceLoopOffsets[face + 1u];
  if (loopBegin > loopEnd || loopEnd > loopCount) {
    reportError(error, ErrorInvalidLoop, face);
    return;
  }
  uint32_t edgeCount = 0u;
  uint32_t vertexCount = 0u;
  for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
    const uint32_t begin = loopVertexOffsets[loop];
    const uint32_t end = loopVertexOffsets[loop + 1u];
    if (begin > end || end > loopVertexCount || end - begin < 3u) {
      reportError(error, ErrorInvalidLoop, loop);
      return;
    }
    const uint32_t count = end - begin;
    for (uint32_t i = 0u; i < count; ++i) {
      const uint32_t current = side == 0u ? begin + i : end - 1u - i;
      const uint32_t next = side == 0u ? begin + ((i + 1u) % count) : end - 1u - ((i + 1u) % count);
      const uint32_t fromId = loopVertexIds[current];
      const uint32_t toId = loopVertexIds[next];
      if (fromId == InvalidId || toId == InvalidId) {
        reportError(error, ErrorInvalidVertex, face);
        return;
      }
      ++vertexCount;
      if (fromId != toId) ++edgeCount;
    }
  }
  sideEdgeCounts[sideId] = edgeCount;
  sideVertexCounts[sideId] = vertexCount;
}

__global__ void emitOriginalEdgesKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    const FragmentFaceGpu *faces,
    const uint32_t *faceLoopOffsets,
    const uint32_t *loopVertexOffsets,
    const uint32_t *loopVertexIds,
    const double3 *loopVertices,
    const uint32_t *sideEdgeOffsets,
    uint32_t *edgeFragmentIds,
    uint32_t *edgeSideIds,
    uint32_t *edgeVertexFrom,
    uint32_t *edgeVertexTo,
    double3 *edgePointFrom,
    double3 *edgePointTo,
    const uint32_t *fragmentFlags,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const uint32_t fragment = side == 0u ? faces[face].fragmentA : faces[face].fragmentB;
  if (fragment == InvalidId || fragment >= fragmentCount || fragmentFlags[fragment] == 0u) return;
  const uint32_t loopBegin = faceLoopOffsets[face];
  const uint32_t loopEnd = faceLoopOffsets[face + 1u];
  if (loopBegin > loopEnd || loopEnd > loopCount) {
    reportError(error, ErrorInvalidLoop, face);
    return;
  }
  uint32_t output = sideEdgeOffsets[sideId];
  for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
    const uint32_t begin = loopVertexOffsets[loop];
    const uint32_t end = loopVertexOffsets[loop + 1u];
    if (begin > end || end > loopVertexCount || end - begin < 3u) {
      reportError(error, ErrorInvalidLoop, loop);
      return;
    }
    const uint32_t count = end - begin;
    for (uint32_t i = 0u; i < count; ++i) {
      const uint32_t current = side == 0u ? begin + i : end - 1u - i;
      const uint32_t next = side == 0u ? begin + ((i + 1u) % count) : end - 1u - ((i + 1u) % count);
      const uint32_t fromId = loopVertexIds[current];
      const uint32_t toId = loopVertexIds[next];
      if (fromId == toId) continue;
      edgeFragmentIds[output] = fragment;
      edgeSideIds[output] = sideId;
      edgeVertexFrom[output] = fromId;
      edgeVertexTo[output] = toId;
      edgePointFrom[output] = loopVertices[current];
      edgePointTo[output] = loopVertices[next];
      ++output;
    }
  }
}

__global__ void emitSideVerticesKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    const FragmentFaceGpu *faces,
    const uint32_t *faceLoopOffsets,
    const uint32_t *loopVertexOffsets,
    const uint32_t *loopVertexIds,
    const double3 *loopVertices,
    const uint32_t *sideVertexOffsets,
    uint32_t *vertexFragments,
    uint32_t *vertexIds,
    double3 *vertexPositions,
    const uint32_t *fragmentFlags,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const uint32_t fragment = side == 0u ? faces[face].fragmentA : faces[face].fragmentB;
  if (fragment == InvalidId || fragment >= fragmentCount || fragmentFlags[fragment] == 0u) return;
  const uint32_t loopBegin = faceLoopOffsets[face];
  const uint32_t loopEnd = faceLoopOffsets[face + 1u];
  if (loopBegin > loopEnd || loopEnd > loopCount) {
    reportError(error, ErrorInvalidLoop, face);
    return;
  }
  uint32_t output = sideVertexOffsets[sideId];
  for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
    const uint32_t begin = loopVertexOffsets[loop];
    const uint32_t end = loopVertexOffsets[loop + 1u];
    if (begin > end || end > loopVertexCount || end - begin < 3u) {
      reportError(error, ErrorInvalidLoop, loop);
      return;
    }
    const uint32_t count = end - begin;
    for (uint32_t i = 0u; i < count; ++i) {
      const uint32_t index = side == 0u ? begin + i : end - 1u - i;
      const uint32_t id = loopVertexIds[index];
      if (id == InvalidId) {
        reportError(error, ErrorInvalidVertex, face);
        return;
      }
      vertexFragments[output] = fragment;
      vertexIds[output] = id;
      vertexPositions[output] = loopVertices[index];
      ++output;
    }
  }
}

__global__ void computeVertexXKeysKernel(uint32_t count, const double3 *positions, uint64_t *keys, uint32_t *indices) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  keys[i] = sortableDouble(positions[i].x);
  indices[i] = i;
}

__global__ void
gatherUint32KeysKernel(uint32_t count, const uint32_t *indices, const uint32_t *source, uint32_t *keys) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  keys[i] = source[indices[i]];
}

__global__ void
gatherUint64KeysKernel(uint32_t count, const uint32_t *indices, const uint64_t *source, uint64_t *keys) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  keys[i] = source[indices[i]];
}

__global__ void countFragmentVerticesKernel(uint32_t count, const uint32_t *fragmentIds, uint32_t *counts) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) atomicAdd(counts + fragmentIds[i], 1u);
}

__global__ void countEdgeSplitsKernel(
    uint32_t edgeCount,
    uint32_t fragmentCount,
    const uint32_t *edgeFragmentIds,
    const uint32_t *edgeVertexFrom,
    const uint32_t *edgeVertexTo,
    const double3 *edgePointFrom,
    const double3 *edgePointTo,
    const uint32_t *fragmentVertexOffsets,
    const uint32_t *sortedVertexOccurrences,
    const uint32_t *vertexIds,
    const double3 *vertexPositions,
    uint32_t *splitCounts,
    RvdPackedError *error) {
  const uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edgeCount) return;
  uint32_t count = 0u;
  forEachEdgeSplit(
      edge, fragmentCount, edgeFragmentIds, edgeVertexFrom, edgeVertexTo, edgePointFrom, edgePointTo,
      fragmentVertexOffsets, sortedVertexOccurrences, vertexIds, vertexPositions, [&](uint32_t, double3) { ++count; });
  splitCounts[edge] = count;
  if (edgeFragmentIds[edge] >= fragmentCount) reportError(error, ErrorInvalidInput, edge);
}

__global__ void emitEdgeSplitsKernel(
    uint32_t edgeCount,
    uint32_t fragmentCount,
    const uint32_t *edgeFragmentIds,
    const uint32_t *edgeVertexFrom,
    const uint32_t *edgeVertexTo,
    const double3 *edgePointFrom,
    const double3 *edgePointTo,
    const uint32_t *fragmentVertexOffsets,
    const uint32_t *sortedVertexOccurrences,
    const uint32_t *vertexIds,
    const double3 *vertexPositions,
    const uint32_t *splitOffsets,
    uint32_t *splitEdgeIds,
    uint32_t *splitVertexIds,
    double3 *splitPositions,
    double *splitParameters,
    RvdPackedError *error) {
  const uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edgeCount) return;
  uint32_t output = splitOffsets[edge];
  const double3 from = edgePointFrom[edge];
  const double3 to = edgePointTo[edge];
  const double3 direction = cudaMath::sub3(to, from);
  const double lengthSq = cudaMath::dot3(direction, direction);
  forEachEdgeSplit(
      edge, fragmentCount, edgeFragmentIds, edgeVertexFrom, edgeVertexTo, edgePointFrom, edgePointTo,
      fragmentVertexOffsets, sortedVertexOccurrences, vertexIds, vertexPositions,
      [&](uint32_t vertexId, double3 position) {
        if (!(lengthSq > 0.0)) {
          reportError(error, ErrorInvalidShell, edge);
          return;
        }
        const double3 offset = cudaMath::sub3(position, from);
        splitEdgeIds[output] = edge;
        splitVertexIds[output] = vertexId;
        splitPositions[output] = position;
        splitParameters[output] = cudaMath::dot3(offset, direction) / lengthSq;
        ++output;
      });
}

__global__ void
computeSplitParameterKeysKernel(uint32_t count, const double *parameters, uint64_t *keys, uint32_t *indices) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  keys[i] = sortableDouble(parameters[i]);
  indices[i] = i;
}

__global__ void initializeIndicesKernel(uint32_t count, uint32_t *indices) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) indices[i] = i;
}

__global__ void countSortedEdgeIdsKernel(uint32_t count, const uint32_t *edgeIds, uint32_t *counts) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) atomicAdd(counts + edgeIds[i], 1u);
}

__global__ void compactEdgeSplitsKernel(
    uint32_t edgeCount,
    const uint32_t *edgeSplitOffsets,
    const uint32_t *sortedSplitIndices,
    const uint32_t *splitVertexIds,
    const double3 *splitPositions,
    uint32_t *uniqueCounts,
    uint32_t *uniqueVertexIds,
    double3 *uniquePositions) {
  const uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edgeCount) return;
  const uint32_t begin = edgeSplitOffsets[edge];
  const uint32_t end = edgeSplitOffsets[edge + 1u];
  uint32_t count = 0u;
  for (uint32_t i = begin; i < end; ++i) {
    const uint32_t index = sortedSplitIndices[i];
    const uint32_t vertex = splitVertexIds[index];
    bool duplicate = false;
    for (uint32_t k = 0u; k < count; ++k) {
      if (uniqueVertexIds[begin + k] == vertex) {
        duplicate = true;
        break;
      }
    }
    if (duplicate) continue;
    uniqueVertexIds[begin + count] = vertex;
    uniquePositions[begin + count] = splitPositions[index];
    ++count;
  }
  uniqueCounts[edge] = count;
}

__global__ void countAtomicEdgesKernel(
    uint32_t edgeCount,
    const uint32_t *edgeVertexFrom,
    const uint32_t *edgeVertexTo,
    const uint32_t *uniqueCounts,
    uint32_t *atomicCounts) {
  const uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edgeCount) return;
  atomicCounts[edge] = edgeVertexFrom[edge] != edgeVertexTo[edge] ? uniqueCounts[edge] + 1u : 0u;
}

__global__ void emitAtomicEdgesKernel(
    uint32_t edgeCount,
    const uint32_t *edgeFragmentIds,
    const uint32_t *edgeSideIds,
    const uint32_t *edgeVertexFrom,
    const uint32_t *edgeVertexTo,
    const double3 *edgePointFrom,
    const double3 *edgePointTo,
    const uint32_t *edgeSplitOffsets,
    const uint32_t *uniqueCounts,
    const uint32_t *splitVertexIds,
    const double3 *splitPositions,
    const uint32_t *atomicOffsets,
    uint32_t *atomicSideIds,
    uint32_t *atomicVertexFrom,
    uint32_t *atomicVertexTo,
    int32_t *atomicDirections,
    double3 *atomicPointFrom,
    double3 *atomicPointTo) {
  const uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edgeCount) return;
  const uint32_t splitBegin = edgeSplitOffsets[edge];
  const uint32_t splitEnd = splitBegin + uniqueCounts[edge];
  uint32_t output = atomicOffsets[edge];
  uint32_t previousId = edgeVertexFrom[edge];
  double3 previousPoint = edgePointFrom[edge];
  const uint32_t toId = edgeVertexTo[edge];
  const double3 toPoint = edgePointTo[edge];
  for (uint32_t split = splitBegin; split < splitEnd; ++split) {
    const uint32_t nextId = splitVertexIds[split];
    const double3 nextPoint = splitPositions[split];
    if (nextId != previousId) {
      atomicSideIds[output] = edgeSideIds[edge];
      atomicVertexFrom[output] = previousId;
      atomicVertexTo[output] = nextId;
      atomicDirections[output] = previousId < nextId ? 1 : -1;
      atomicPointFrom[output] = previousPoint;
      atomicPointTo[output] = nextPoint;
      ++output;
    }
    previousId = nextId;
    previousPoint = nextPoint;
  }
  if (toId != previousId) {
    atomicSideIds[output] = edgeSideIds[edge];
    atomicVertexFrom[output] = previousId;
    atomicVertexTo[output] = toId;
    atomicDirections[output] = previousId < toId ? 1 : -1;
    atomicPointFrom[output] = previousPoint;
    atomicPointTo[output] = toPoint;
  }
}

__global__ void computeAtomicKeysKernel(
    uint32_t count,
    const uint32_t *atomicSideIds,
    const uint32_t *atomicVertexFrom,
    const uint32_t *atomicVertexTo,
    const double3 *atomicPointFrom,
    const double3 *atomicPointTo,
    const FragmentFaceGpu *faces,
    uint64_t *angleKeys,
    uint64_t *edgeKeys,
    uint32_t *fragmentKeys,
    RvdPackedError *error) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint32_t sideId = atomicSideIds[i];
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const FragmentFaceGpu &record = faces[face];
  const uint32_t fragment = side == 0u ? record.fragmentA : record.fragmentB;
  const double area = record.area;
  const double3 areaVector = side == 0u ? record.areaVector : cudaMath::mul3(record.areaVector, -1.0);
  if (fragment == InvalidId || !(area > 0.0) || !isfinite(area)) {
    reportError(error, ErrorInvalidInput, i);
    return;
  }
  const double3 normal = cudaMath::mul3(areaVector, 1.0 / area);
  const uint32_t fromId = atomicVertexFrom[i];
  const uint32_t toId = atomicVertexTo[i];
  const uint32_t lo = min(fromId, toId);
  const uint32_t hi = max(fromId, toId);
  const double3 pFrom = atomicPointFrom[i];
  const double3 pTo = atomicPointTo[i];
  const double3 pLo = fromId < toId ? pFrom : pTo;
  const double3 pHi = fromId < toId ? pTo : pFrom;
  const double3 axis = cudaMath::sub3(pHi, pLo);
  const double axisLength = sqrt(cudaMath::dot3(axis, axis));
  if (!(axisLength > 0.0)) {
    reportError(error, ErrorInvalidShell, i);
    return;
  }
  const double3 unitAxis = cudaMath::mul3(axis, 1.0 / axisLength);
  const double3 u = rvdHost::makeBasisU(unitAxis);
  const double3 v = cudaMath::cross3(unitAxis, u);
  const double3 direction = cudaMath::sub3(pTo, pFrom);
  const double3 inward = cudaMath::cross3(normal, direction);
  const double angle = atan2(cudaMath::dot3(inward, v), cudaMath::dot3(inward, u));
  if (!isfinite(angle)) {
    reportError(error, ErrorInvalidShell, i);
    return;
  }
  angleKeys[i] = sortableDouble(angle);
  edgeKeys[i] = (uint64_t(lo) << 32u) | uint64_t(hi);
  fragmentKeys[i] = fragment;
}

__global__ void markAtomicGroupStartsKernel(
    uint32_t count,
    const uint32_t *sortedOccurrences,
    const uint64_t *edgeKeys,
    const uint32_t *fragmentKeys,
    uint32_t *flags) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (i == 0u) {
    flags[i] = 1u;
    return;
  }
  const uint32_t a = sortedOccurrences[i - 1u];
  const uint32_t b = sortedOccurrences[i];
  flags[i] = (edgeKeys[a] != edgeKeys[b] || fragmentKeys[a] != fragmentKeys[b]) ? 1u : 0u;
}

__global__ void pairSectorsKernel(
    uint32_t groupCount,
    uint32_t totalOccurrences,
    const uint32_t *groupStarts,
    const uint32_t *sortedOccurrences,
    const uint64_t *angleKeys,
    const uint32_t *atomicSideIds,
    const int32_t *atomicDirections,
    uint32_t *sideLabels,
    RvdPackedError *error) {
  const uint32_t group = blockIdx.x * blockDim.x + threadIdx.x;
  if (group >= groupCount) return;
  const uint32_t begin = groupStarts[group];
  const uint32_t end = group + 1u < groupCount ? groupStarts[group + 1u] : totalOccurrences;
  const uint32_t count = end - begin;
  if (count < 2u || (count & 1u) != 0u) {
    reportError(error, ErrorEdgeOccurrenceCount, group);
    return;
  }
  for (uint32_t k = 0u; k < count; ++k) {
    const uint32_t current = sortedOccurrences[begin + k];
    const uint32_t next = sortedOccurrences[begin + ((k + 1u) % count)];
    const int32_t dir = atomicDirections[current];
    const int32_t nextDir = atomicDirections[next];
    if (dir == nextDir) {
      reportError(error, ErrorEdgeSectorWinding, group);
      return;
    }
    if (angleKeys[current] == angleKeys[next]) {
      reportError(error, ErrorEdgeSectorCoincidence, group);
      return;
    }
    const uint32_t currentSide = atomicSideIds[current];
    for (uint32_t j = 0u; j < k; ++j) {
      if (atomicSideIds[sortedOccurrences[begin + j]] == currentSide) {
        reportError(error, ErrorDuplicateEdgeSide, group);
        return;
      }
    }
    if (dir < 0) {
      const uint32_t sideA = atomicSideIds[current];
      const uint32_t sideB = atomicSideIds[next];
      if (sideA == sideB) {
        reportError(error, ErrorDuplicateEdgeSide, group);
        return;
      }
      uniteRoots(sideLabels, sideA, sideB);
    }
  }
}

__global__ void initializeLabelsKernel(uint32_t count, uint32_t *labels) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) labels[i] = i;
}

__global__ void compressShellLabelsKernel(
    uint32_t faceCount,
    const FragmentFaceGpu *faces,
    const uint32_t *fragmentFlags,
    uint32_t *labels,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const uint32_t fragment = side == 0u ? faces[face].fragmentA : faces[face].fragmentB;
  if (fragment == InvalidId || fragmentFlags[fragment] == 0u) {
    labels[sideId] = InvalidId;
    return;
  }
  const uint32_t root = componentRoot(labels, sideId);
  atomicExch(labels + sideId, root);
  if (root >= 2u * faceCount) reportError(error, ErrorInvalidShell, sideId);
}

__global__ void accumulateShellsKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    const FragmentFaceGpu *faces,
    const FragmentGpu *fragments,
    const uint32_t *shellLabels,
    double *shellVolumes,
    double *shellAbsVolumes,
    double3 *shellMoments,
    uint32_t *shellFragmentIds,
    uint32_t *shellSampleOwners,
    double3 *shellSamplePoints,
    const uint32_t *fragmentFlags,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const FragmentFaceGpu &record = faces[face];
  const uint32_t fragment = side == 0u ? record.fragmentA : record.fragmentB;
  if (fragment == InvalidId || fragment >= fragmentCount || fragmentFlags[fragment] == 0u) return;
  const uint32_t shell = shellLabels[sideId];
  if (shell == InvalidId || shell >= 2u * faceCount) {
    reportError(error, ErrorInvalidShell, sideId);
    return;
  }
  const double area = record.area;
  const double3 areaVector = side == 0u ? record.areaVector : cudaMath::mul3(record.areaVector, -1.0);
  const double3 moment = record.moment;
  if (!(area > 0.0) || !isfinite(area) || !isfinite(areaVector.x) || !isfinite(areaVector.y) ||
      !isfinite(areaVector.z) || !isfinite(moment.x) || !isfinite(moment.y) || !isfinite(moment.z)) {
    reportError(error, ErrorInvalidShell, sideId);
    return;
  }
  const double3 centroid = cudaMath::mul3(moment, 1.0 / area);
  const double3 relative = cudaMath::sub3(centroid, fragments[fragment].centroid);
  const double pyramidVolume = cudaMath::dot3(relative, areaVector) / 3.0;
  const double3 firstMoment = cudaMath::mul3(relative, 0.75 * pyramidVolume);
  if (!isfinite(pyramidVolume) || !isfinite(firstMoment.x) || !isfinite(firstMoment.y) || !isfinite(firstMoment.z)) {
    reportError(error, ErrorInvalidShell, sideId);
    return;
  }
  atomicAdd(shellVolumes + shell, pyramidVolume);
  atomicAdd(shellAbsVolumes + shell, fabs(pyramidVolume));
  atomicAdd(&shellMoments[shell].x, firstMoment.x);
  atomicAdd(&shellMoments[shell].y, firstMoment.y);
  atomicAdd(&shellMoments[shell].z, firstMoment.z);
  atomicExch(shellFragmentIds + shell, fragment);
  if (atomicCAS(shellSampleOwners + shell, InvalidId, sideId) == InvalidId) {
    shellSamplePoints[shell] = centroid;
  }
}

__global__ void validateShellsKernel(
    uint32_t sideCount,
    const uint32_t *shellLabels,
    const double *shellVolumes,
    const double *shellAbsVolumes,
    const double3 *shellMoments,
    const uint32_t *shellFragmentIds,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= sideCount || shellLabels[sideId] != sideId) return;
  const double volume = shellVolumes[sideId];
  const double tolerance = 256.0 * DBL_EPSILON * shellAbsVolumes[sideId] + 1.0e-30;
  if (shellFragmentIds[sideId] == InvalidId || !isfinite(volume) || !(fabs(volume) > tolerance) ||
      !isfinite(shellMoments[sideId].x) || !isfinite(shellMoments[sideId].y) || !isfinite(shellMoments[sideId].z)) {
    reportError(error, ErrorInvalidShell, sideId);
  }
}

__global__ void triangulateFaceLoopsKernel(
    uint32_t faceCount,
    const FragmentFaceGpu *faces,
    const uint32_t *faceLoopOffsets,
    const uint32_t *loopVertexOffsets,
    const double3 *loopVertices,
    const uint32_t *shellLabels,
    const uint32_t *positiveFlags,
    const uint32_t *containmentFlags,
    uint32_t *workBuffer,
    uint32_t *triangleCount,
    uint32_t triangleCapacity,
    double3 *triangleA,
    double3 *triangleB,
    double3 *triangleC,
    uint32_t *triangleShellIds,
    RvdPackedError *error) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  const FragmentFaceGpu &record = faces[face];
  uint32_t shellA = record.fragmentA != InvalidId ? shellLabels[face * 2u] : InvalidId;
  uint32_t shellB = record.fragmentB != InvalidId ? shellLabels[face * 2u + 1u] : InvalidId;
  if (shellA != InvalidId && (positiveFlags[shellA] == 0u || containmentFlags[record.fragmentA] == 0u))
    shellA = InvalidId;
  if (shellB != InvalidId && (positiveFlags[shellB] == 0u || containmentFlags[record.fragmentB] == 0u))
    shellB = InvalidId;
  if (shellA == InvalidId && shellB == InvalidId) return;
  const double3 normal = record.areaVector;
  const double ax = fabs(normal.x), ay = fabs(normal.y), az = fabs(normal.z);
  const uint32_t axis = (ax >= ay && ax >= az) ? 0u : (ay >= az ? 1u : 2u);
  const uint32_t loopBegin = faceLoopOffsets[face];
  const uint32_t loopEnd = faceLoopOffsets[face + 1u];
  for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
    const uint32_t begin = loopVertexOffsets[loop];
    const uint32_t end = loopVertexOffsets[loop + 1u];
    const uint32_t count = end - begin;
    if (count < 3u) {
      reportError(error, ErrorTriangulation, loop);
      return;
    }
    const double projectedArea = planarTriangulation::loopArea(begin, end, loopVertices, axis);
    if (projectedArea == 0.0 || !isfinite(projectedArea)) {
      reportError(error, ErrorTriangulation, loop);
      return;
    }
    const bool reverseRing = projectedArea < 0.0;
    uint32_t *work = workBuffer + begin;
    for (uint32_t i = 0u; i < count; ++i)
      work[i] = reverseRing ? count - 1u - i : i;
    const double3 *points = loopVertices + begin;
    double area = 0.0;
    const bool ok = planarTriangulation::triangulate(
        work, count, points, axis, 0.0, area, [&](uint32_t ia, uint32_t ib, uint32_t ic) {
          double3 pa = points[ia], pb = points[ib], pc = points[ic];
          if (reverseRing) {
            const double3 t = pb;
            pb = pc;
            pc = t;
          }
          if (shellA != InvalidId) {
            const uint32_t slot = atomicAdd(triangleCount, 1u);
            if (slot >= triangleCapacity) {
              reportError(error, ErrorTriangulation, loop);
            } else {
              triangleA[slot] = pa;
              triangleB[slot] = pb;
              triangleC[slot] = pc;
              triangleShellIds[slot] = shellA;
            }
          }
          if (shellB != InvalidId) {
            const uint32_t slot = atomicAdd(triangleCount, 1u);
            if (slot >= triangleCapacity) {
              reportError(error, ErrorTriangulation, loop);
            } else {
              triangleA[slot] = pa;
              triangleB[slot] = pc;
              triangleC[slot] = pb;
              triangleShellIds[slot] = shellB;
            }
          }
        });
    if (!ok) {
      reportError(error, ErrorTriangulation, loop);
      return;
    }
  }
}

__global__ void
countTrianglesPerShellKernel(uint32_t triangleCount, const uint32_t *triangleShellIds, uint32_t *shellTriangleCounts) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < triangleCount) atomicAdd(shellTriangleCounts + triangleShellIds[i], 1u);
}

__global__ void scatterTrianglesKernel(
    uint32_t triangleCount,
    const uint32_t *triangleShellIds,
    const double3 *triangleA,
    const double3 *triangleB,
    const double3 *triangleC,
    uint32_t *cursor,
    double3 *sortedA,
    double3 *sortedB,
    double3 *sortedC) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= triangleCount) return;
  const uint32_t slot = atomicAdd(cursor + triangleShellIds[i], 1u);
  sortedA[slot] = triangleA[i];
  sortedB[slot] = triangleB[i];
  sortedC[slot] = triangleC[i];
}

__global__ void markShellSignFlagsKernel(
    uint32_t sideCount,
    const uint32_t *shellLabels,
    const double *shellVolumes,
    const uint32_t *shellFragmentIds,
    uint32_t *positiveFlags,
    uint32_t *negativeFlags) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= sideCount) return;
  uint32_t positive = 0u, negative = 0u;
  if (shellLabels[sideId] == sideId && shellFragmentIds[sideId] != InvalidId) {
    if (shellVolumes[sideId] > 0.0)
      positive = 1u;
    else if (shellVolumes[sideId] < 0.0)
      negative = 1u;
  }
  positiveFlags[sideId] = positive;
  negativeFlags[sideId] = negative;
}

__global__ void scatterFlaggedKernel(uint32_t count, const uint32_t *flags, const uint32_t *offsets, uint32_t *output) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || flags[i] == 0u) return;
  output[offsets[i]] = i;
}

__global__ void countFragmentPositivesKernel(
    uint32_t count, const uint32_t *positiveShells, const uint32_t *shellFragmentIds, uint32_t *counts) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) atomicAdd(counts + shellFragmentIds[positiveShells[i]], 1u);
}

__global__ void gatherPositiveFragmentKeysKernel(
    uint32_t count, const uint32_t *positiveShells, const uint32_t *shellFragmentIds, uint32_t *keys) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) keys[i] = shellFragmentIds[positiveShells[i]];
}

__global__ void initTriangleCursorKernel(uint32_t sideCount, const uint32_t *offsets, uint32_t *cursor) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < sideCount) cursor[i] = offsets[i];
}

__global__ void containmentKernel(
    uint32_t negativeCount,
    const uint32_t *negativeShells,
    const double3 *shellSamplePoints,
    const uint32_t *shellFragmentIds,
    const double *shellVolumes,
    const uint32_t *positiveShells,
    const uint32_t *positiveFragmentOffsets,
    const uint32_t *triangleShellOffsets,
    const double3 *triangleA,
    const double3 *triangleB,
    const double3 *triangleC,
    uint32_t *negativeParents,
    RvdPackedError *error) {
  const uint32_t query = blockIdx.x;
  if (query >= negativeCount) return;
  __shared__ double reduction[256];
  __shared__ uint32_t bestShell;
  __shared__ double bestVolume;
  const uint32_t negativeShell = negativeShells[query];
  const double3 point = shellSamplePoints[negativeShell];
  const uint32_t fragment = shellFragmentIds[negativeShell];
  if (threadIdx.x == 0u) {
    bestShell = InvalidId;
    bestVolume = DBL_MAX;
  }
  __syncthreads();
  const uint32_t begin = positiveFragmentOffsets[fragment];
  const uint32_t end = positiveFragmentOffsets[fragment + 1u];
  for (uint32_t slot = begin; slot < end; ++slot) {
    const uint32_t positiveShell = positiveShells[slot];
    const uint32_t triBegin = triangleShellOffsets[positiveShell];
    const uint32_t triEnd = triangleShellOffsets[positiveShell + 1u];
    double local = 0.0;
    for (uint32_t t = triBegin + threadIdx.x; t < triEnd; t += blockDim.x) {
      const double3 a = cudaMath::sub3(triangleA[t], point);
      const double3 b = cudaMath::sub3(triangleB[t], point);
      const double3 c = cudaMath::sub3(triangleC[t], point);
      const double la = sqrt(cudaMath::dot3(a, a));
      const double lb = sqrt(cudaMath::dot3(b, b));
      const double lc = sqrt(cudaMath::dot3(c, c));
      if (!(la > 0.0) || !(lb > 0.0) || !(lc > 0.0)) continue;
      const double numerator = cudaMath::dot3(a, cudaMath::cross3(b, c));
      const double denominator =
          la * lb * lc + cudaMath::dot3(a, b) * lc + cudaMath::dot3(b, c) * la + cudaMath::dot3(c, a) * lb;
      local += 2.0 * atan2(numerator, denominator);
    }
    reduction[threadIdx.x] = local;
    __syncthreads();
    for (uint32_t stride = blockDim.x >> 1u; stride > 0u; stride >>= 1u) {
      if (threadIdx.x < stride) reduction[threadIdx.x] += reduction[threadIdx.x + stride];
      __syncthreads();
    }
    if (threadIdx.x == 0u) {
      const double winding = reduction[0];
      if (!isfinite(winding) || (fabs(winding) > 0.5 && fabs(fabs(winding) - 4.0 * 3.14159265358979323846) > 1.0)) {
        reportError(error, ErrorContainment, negativeShell);
      } else if (fabs(winding) > TwoPi) {
        if (shellVolumes[positiveShell] < bestVolume) {
          bestVolume = shellVolumes[positiveShell];
          bestShell = positiveShell;
        }
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0u) {
    negativeParents[negativeShell] = bestShell;
    if (bestShell == InvalidId) reportError(error, ErrorContainment, negativeShell);
  }
}

__global__ void assignPositiveComponentsKernel(
    uint32_t componentCount,
    const uint32_t *positiveShells,
    const uint32_t *shellFragmentIds,
    const double *shellVolumes,
    const double3 *shellMoments,
    uint32_t *shellComponentIds,
    uint32_t *componentProvisionalIds,
    double *componentVolumes,
    double3 *componentMoments,
    RvdPackedError *error) {
  const uint32_t component = blockIdx.x * blockDim.x + threadIdx.x;
  if (component >= componentCount) return;
  const uint32_t shell = positiveShells[component];
  const uint32_t fragment = shellFragmentIds[shell];
  if (fragment == InvalidId) {
    reportError(error, ErrorInvalidShell, shell);
    return;
  }
  shellComponentIds[shell] = component;
  componentProvisionalIds[component] = fragment;
  componentVolumes[component] = shellVolumes[shell];
  componentMoments[component] = shellMoments[shell];
}

__global__ void assignNegativeComponentsKernel(
    uint32_t negativeCount,
    const uint32_t *negativeShells,
    const uint32_t *negativeParents,
    uint32_t *shellComponentIds,
    RvdPackedError *error) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= negativeCount) return;
  const uint32_t shell = negativeShells[i];
  const uint32_t parent = negativeParents[shell];
  if (parent == InvalidId || parent >= UINT32_MAX) {
    reportError(error, ErrorContainment, shell);
    return;
  }
  const uint32_t component = shellComponentIds[parent];
  if (component == InvalidId) {
    reportError(error, ErrorContainment, shell);
    return;
  }
  shellComponentIds[shell] = component;
}

__global__ void accumulateNegativeComponentsKernel(
    uint32_t negativeCount,
    const uint32_t *negativeShells,
    const uint32_t *shellComponentIds,
    const double *shellVolumes,
    const double3 *shellMoments,
    double *componentVolumes,
    double3 *componentMoments) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= negativeCount) return;
  const uint32_t shell = negativeShells[i];
  const uint32_t component = shellComponentIds[shell];
  if (component == InvalidId) return;
  atomicAdd(componentVolumes + component, shellVolumes[shell]);
  atomicAdd(&componentMoments[component].x, shellMoments[shell].x);
  atomicAdd(&componentMoments[component].y, shellMoments[shell].y);
  atomicAdd(&componentMoments[component].z, shellMoments[shell].z);
}

__global__ void buildFinalFragmentsKernel(
    uint32_t componentCount,
    const uint32_t *componentProvisionalIds,
    const double *componentVolumes,
    const double3 *componentMoments,
    const FragmentGpu *provisional,
    FragmentGpu *outFragments,
    RvdPackedError *error) {
  const uint32_t component = blockIdx.x * blockDim.x + threadIdx.x;
  if (component >= componentCount) return;
  const uint32_t fragment = componentProvisionalIds[component];
  const double volume = componentVolumes[component];
  const double3 moment = componentMoments[component];
  if (fragment == InvalidId || !(volume > 0.0) || !isfinite(volume) || !isfinite(moment.x) || !isfinite(moment.y) ||
      !isfinite(moment.z)) {
    printf(
        "[RVDPartition] Invalid component=%u "
        "fragment=%u volume=%.17g "
        "moment=(%.17g, %.17g, %.17g)\n",
        component, fragment, volume, moment.x, moment.y, moment.z);

    reportError(error, ErrorConservation, component);
    return;
  }
  const double3 offset = cudaMath::mul3(moment, 1.0 / volume);
  const double3 centroid = cudaMath::add3(provisional[fragment].centroid, offset);
  if (!isfinite(centroid.x) || !isfinite(centroid.y) || !isfinite(centroid.z)) {
    reportError(error, ErrorConservation, component);
    return;
  }
  FragmentGpu record{};
  record.cellId = provisional[fragment].cellId;
  record.ownerModelId = provisional[fragment].ownerModelId;
  record.volume = volume;
  record.centroid = centroid;
  record.fillsBaseCell = provisional[fragment].fillsBaseCell;
  outFragments[component] = record;
}

__global__ void validateFragmentConservationKernel(
    uint32_t fragmentCount,
    const uint32_t *fragmentFlags,
    const FragmentGpu *provisional,
    const uint32_t *componentOffsets,
    const double *componentVolumes,
    const double3 *componentMoments,
    const double4 *baseMoments,
    double invBaseVolumeScale,
    RvdPackedError *error) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  if (fragmentFlags[fragment] == 0u) return;
  const uint32_t begin = componentOffsets[fragment];
  const uint32_t end = componentOffsets[fragment + 1u];
  if (begin == end) {
    printf(
        "[RVDPartition] Missing positive shell "
        "fragment=%u cell=%u material=%u\n",
        fragment, provisional[fragment].cellId, provisional[fragment].ownerModelId);

    reportError(error, ErrorConservation, fragment);
    return;
  }
  double volumeSum = 0.0;
  double3 momentSum = make_double3(0.0, 0.0, 0.0);
  double3 absMomentSum = make_double3(0.0, 0.0, 0.0);
  for (uint32_t component = begin; component < end; ++component) {
    volumeSum += componentVolumes[component];
    momentSum = cudaMath::add3(momentSum, componentMoments[component]);
    absMomentSum = cudaMath::add3(
        absMomentSum, make_double3(
                          fabs(componentMoments[component].x), fabs(componentMoments[component].y),
                          fabs(componentMoments[component].z)));
  }
  const FragmentGpu &source = provisional[fragment];
  const double expectedVolume = source.volume;
  const double baseVolume = baseMoments[source.cellId].w * invBaseVolumeScale / 6.0;
  const double lengthScale = cbrt(fmax(baseVolume, 1.0e-30));
  const double momentScale = expectedVolume * lengthScale;
  constexpr double RelativeTolerance = 1.0e-6;
  constexpr double RoundoffFactor = 256.0 * DBL_EPSILON;

  const double volumeRoundoff = RoundoffFactor * baseVolume;
  const double momentRoundoff = volumeRoundoff * lengthScale;

  const double volumeTolerance = fmax(RelativeTolerance * expectedVolume, volumeRoundoff);

  const double3 momentTolerance = make_double3(
      fmax(RelativeTolerance * fmax(absMomentSum.x, momentScale), momentRoundoff),
      fmax(RelativeTolerance * fmax(absMomentSum.y, momentScale), momentRoundoff),
      fmax(RelativeTolerance * fmax(absMomentSum.z, momentScale), momentRoundoff));
  if (!isfinite(volumeSum) || fabs(volumeSum - expectedVolume) > volumeTolerance || !isfinite(momentSum.x) ||
      !isfinite(momentSum.y) || !isfinite(momentSum.z) || fabs(momentSum.x) > momentTolerance.x ||
      fabs(momentSum.y) > momentTolerance.y || fabs(momentSum.z) > momentTolerance.z) {
    printf(
        "[RVDPartition] fragment=%u cell=%u "
        "material=%u components=%u\n"
        "  expectedVolume=%.17g\n"
        "  actualVolume=%.17g\n"
        "  volumeError=%.17g tolerance=%.17g\n"
        "  moment=(%.17g, %.17g, %.17g)\n"
        "  momentTolerance=(%.17g, %.17g, %.17g)\n"
        "  centroidError=(%.17g, %.17g, %.17g)\n",
        fragment, source.cellId, source.ownerModelId, end - begin, expectedVolume, volumeSum,
        volumeSum - expectedVolume, volumeTolerance, momentSum.x, momentSum.y, momentSum.z, momentTolerance.x,
        momentTolerance.y, momentTolerance.z, momentSum.x / volumeSum, momentSum.y / volumeSum,
        momentSum.z / volumeSum);

    reportError(error, ErrorConservation, fragment);
  }
}

__global__ void buildSideToFinalFragmentKernel(
    uint32_t faceCount,
    const FragmentFaceGpu *faces,
    const uint32_t *fragmentFlags,
    const uint32_t *unmarkedOffsets,
    uint32_t unmarkedBase,
    const uint32_t *shellLabels,
    const uint32_t *shellComponentIds,
    uint32_t *sideToFinalFragment,
    RvdPackedError *error) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t side = sideId & 1u;
  const uint32_t fragment = side == 0u ? faces[face].fragmentA : faces[face].fragmentB;
  if (fragment == InvalidId) {
    sideToFinalFragment[sideId] = InvalidId;
    return;
  }
  if (fragmentFlags[fragment] == 0u) {
    sideToFinalFragment[sideId] = unmarkedBase + unmarkedOffsets[fragment];
    return;
  }
  const uint32_t shell = shellLabels[sideId];
  if (shell == InvalidId || shell >= 2u * faceCount) {
    reportError(error, ErrorRemap, sideId);
    return;
  }
  const uint32_t finalFragment = shellComponentIds[shell];
  if (finalFragment == InvalidId) {
    reportError(error, ErrorRemap, sideId);
    return;
  }
  sideToFinalFragment[sideId] = finalFragment;
}

__global__ void remapFaceFragmentsKernel(
    uint32_t faceCount, const uint32_t *sideToFinalFragment, FragmentFaceGpu *faces, RvdPackedError *error) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  FragmentFaceGpu &record = faces[face];
  if (record.fragmentA != InvalidId) {
    const uint32_t mapped = sideToFinalFragment[face * 2u];
    if (mapped == InvalidId) {
      reportError(error, ErrorRemap, face);
      return;
    }
    record.fragmentA = mapped;
  }
  if (record.fragmentB != InvalidId) {
    const uint32_t mapped = sideToFinalFragment[face * 2u + 1u];
    if (mapped == InvalidId) {
      reportError(error, ErrorRemap, face);
      return;
    }
    record.fragmentB = mapped;
  }
}

__global__ void markSurfaceFragmentFlagsKernel(
    uint32_t faceCount, uint32_t baseFaceCount, const FragmentFaceGpu *faces, uint32_t *fragmentFlags) {
  const uint32_t i = baseFaceCount + blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= faceCount) return;
  const FragmentFaceGpu &face = faces[i];
  if (face.fragmentA != InvalidId) atomicOr(fragmentFlags + face.fragmentA, 1u);
  if (face.fragmentB != InvalidId) atomicOr(fragmentFlags + face.fragmentB, 1u);
}

__global__ void
markUnmarkedFlagsKernel(uint32_t fragmentCount, const uint32_t *fragmentFlags, uint32_t *unmarkedFlags) {
  const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f < fragmentCount) unmarkedFlags[f] = fragmentFlags[f] == 0u ? 1u : 0u;
}

__global__ void emitUnmarkedFragmentsKernel(
    uint32_t fragmentCount,
    const uint32_t *unmarkedFlags,
    const uint32_t *unmarkedOffsets,
    uint32_t unmarkedBase,
    const FragmentGpu *provisional,
    FragmentGpu *finalFragments) {
  const uint32_t f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= fragmentCount || unmarkedFlags[f] == 0u) return;
  finalFragments[unmarkedBase + unmarkedOffsets[f]] = provisional[f];
}

__global__ void markFragmentContainmentKernel(
    uint32_t negativeCount,
    const uint32_t *negativeShells,
    const uint32_t *shellFragmentIds,
    uint32_t *containmentFlags) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < negativeCount) atomicOr(containmentFlags + shellFragmentIds[negativeShells[i]], 1u);
}

bool checkError(cudaUtils::CudaBuffer<RvdPackedError> &deviceError, cudaStream_t stream, const char *stage) {
  RvdPackedError hostError = 0;
  if (!rvdHost::readPackedError(deviceError, stream, hostError)) return false;
  if (hostError != 0) {
    std::cerr << "[RVDFragmentPartition] " << stage << " failed code=" << rvdErrorCode(hostError)
              << " id=" << rvdErrorId(hostError) << std::endl;
    return false;
  }
  return true;
}

bool scanUint32(
    const uint32_t *counts,
    uint32_t *offsets,
    uint32_t count,
    cudaUtils::CudaBuffer<uint8_t> &scratch,
    cudaStream_t stream) {
  if (count == 0u) {
    return cudaUtils::cudaCheck(cudaMemsetAsync(offsets, 0, sizeof(uint32_t), stream), "clear partition scan origin");
  }
  return rvdHost::inclusiveSum(counts, offsets + 1, int(count), scratch, stream) &&
         cudaUtils::cudaCheck(cudaMemsetAsync(offsets, 0, sizeof(uint32_t), stream), "clear partition scan origin");
}
} // namespace voronoi::fragmentPartition

namespace voronoi {
using namespace fragmentPartition;

bool partitionDisconnectedFragments(
    RVDBuildScratch &build, uint32_t totalBaseFragmentFaces, const BaseCellDomain &baseDomain, cudaStream_t stream) {
  const uint32_t faceCount = build.devFaceCount;
  const uint32_t fragmentCount = build.devFragmentCount;
  const uint32_t baseFaceCount = totalBaseFragmentFaces;
  const uint32_t loopCount = build.devLoopVertexOffsets.size() > 0u ? uint32_t(build.devLoopVertexOffsets.size()) - 1u : 0u;
  const uint32_t loopVertexCount = uint32_t(build.devLoopVertices.size());
  if (faceCount == 0u || fragmentCount == 0u) return true;
  if (faceCount > UINT32_MAX / 2u || loopCount == 0u || loopVertexCount == 0u || build.devFaces.get() == nullptr ||
      build.devFragments.get() == nullptr || build.devFaceLoopOffsets.size() < size_t(faceCount) + 1u ||
      build.devLoopVertexOffsets.size() < size_t(loopCount) + 1u || build.devLoopVertices.size() < loopVertexCount ||
      build.devLoopVertexIds.size() < loopVertexCount) {
    std::cerr << "[RVDFragmentPartition] invalid input topology" << std::endl;
    return false;
  }
  if (faceCount < baseFaceCount) return false;
  if (baseFaceCount == faceCount) return true;
  const uint32_t surfaceFaceCount = faceCount - baseFaceCount;
  const uint32_t sideCount = 2u * faceCount;
  cudaUtils::CudaBuffer<RvdPackedError> deviceError;
  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  cudaUtils::CudaBuffer<uint32_t> fragmentFlags;
  if (!deviceError.allocate(1u) ||
      !rvdHost::zero(deviceError.get(), sizeof(RvdPackedError), stream, "clear fragment partition error") ||
      !fragmentFlags.allocate(fragmentCount) ||
      !rvdHost::zero(
          fragmentFlags.get(), size_t(fragmentCount) * sizeof(uint32_t), stream, "clear fragment partition flags")) {
    return false;
  }
  markSurfaceFragmentFlagsKernel<<<rvdHost::blockCount(surfaceFaceCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, baseFaceCount, build.devFaces.get(), fragmentFlags.get());
  if (!rvdHost::checkLaunch("launch surface fragment flags")) return false;
  cudaUtils::CudaBuffer<uint32_t> sideEdgeCounts, sideEdgeOffsets;
  cudaUtils::CudaBuffer<uint32_t> sideVertexCounts, sideVertexOffsets;
  if (!sideEdgeCounts.allocate(sideCount) || !sideEdgeOffsets.allocate(size_t(sideCount) + 1u) ||
      !sideVertexCounts.allocate(sideCount) || !sideVertexOffsets.allocate(size_t(sideCount) + 1u)) {
    return false;
  }
  countSideEdgesAndVerticesKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, fragmentCount, loopCount, loopVertexCount, build.devFaces.get(), build.devFaceLoopOffsets.get(),
      build.devLoopVertexOffsets.get(), build.devLoopVertexIds.get(), sideEdgeCounts.get(), sideVertexCounts.get(),
      fragmentFlags.get(), deviceError.get());
  if (!rvdHost::checkLaunch("launch fragment side edge count") ||
      !scanUint32(sideEdgeCounts.get(), sideEdgeOffsets.get(), sideCount, scanScratch, stream) ||
      !scanUint32(sideVertexCounts.get(), sideVertexOffsets.get(), sideCount, scanScratch, stream) ||
      !checkError(deviceError, stream, "side edge count")) {
    return false;
  }
  uint32_t edgeUseCount = 0u, vertexOccurrenceCount = 0u;
  if (!rvdHost::readAt(edgeUseCount, sideEdgeOffsets.get(), sideCount, stream, "read fragment edge use count") ||
      !rvdHost::readAt(
          vertexOccurrenceCount, sideVertexOffsets.get(), sideCount, stream, "read fragment vertex occurrence count")) {
    return false;
  }
  if (edgeUseCount == 0u || vertexOccurrenceCount == 0u) {
    std::cerr << "[RVDFragmentPartition] empty boundary topology" << std::endl;
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> edgeFragmentIds, edgeSideIds;
  cudaUtils::CudaBuffer<uint32_t> edgeVertexFrom, edgeVertexTo;
  cudaUtils::CudaBuffer<double3> edgePointFrom, edgePointTo;
  cudaUtils::CudaBuffer<uint32_t> vertexFragments, vertexIds;
  cudaUtils::CudaBuffer<double3> vertexPositions;
  if (!edgeFragmentIds.allocate(edgeUseCount) || !edgeSideIds.allocate(edgeUseCount) ||
      !edgeVertexFrom.allocate(edgeUseCount) || !edgeVertexTo.allocate(edgeUseCount) ||
      !edgePointFrom.allocate(edgeUseCount) || !edgePointTo.allocate(edgeUseCount) ||
      !vertexFragments.allocate(vertexOccurrenceCount) || !vertexIds.allocate(vertexOccurrenceCount) ||
      !vertexPositions.allocate(vertexOccurrenceCount)) {
    return false;
  }
  emitOriginalEdgesKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, fragmentCount, loopCount, loopVertexCount, build.devFaces.get(), build.devFaceLoopOffsets.get(),
      build.devLoopVertexOffsets.get(), build.devLoopVertexIds.get(),
      reinterpret_cast<const double3 *>(build.devLoopVertices.get()), sideEdgeOffsets.get(), edgeFragmentIds.get(),
      edgeSideIds.get(), edgeVertexFrom.get(), edgeVertexTo.get(), edgePointFrom.get(), edgePointTo.get(),
      fragmentFlags.get(), deviceError.get());
  emitSideVerticesKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, fragmentCount, loopCount, loopVertexCount, build.devFaces.get(), build.devFaceLoopOffsets.get(),
      build.devLoopVertexOffsets.get(), build.devLoopVertexIds.get(),
      reinterpret_cast<const double3 *>(build.devLoopVertices.get()), sideVertexOffsets.get(), vertexFragments.get(),
      vertexIds.get(), vertexPositions.get(), fragmentFlags.get(), deviceError.get());
  if (!rvdHost::checkLaunch("launch fragment edge emission") || !checkError(deviceError, stream, "edge emission")) {
    return false;
  }
  sideEdgeCounts.reset();
  sideEdgeOffsets.reset();
  sideVertexCounts.reset();
  sideVertexOffsets.reset();
  cudaUtils::CudaBuffer<uint32_t> fragmentVertexCounts, fragmentVertexOffsets;
  if (!fragmentVertexCounts.allocate(fragmentCount) || !fragmentVertexOffsets.allocate(size_t(fragmentCount) + 1u) ||
      !rvdHost::zero(
          fragmentVertexCounts.get(), size_t(fragmentCount) * sizeof(uint32_t), stream,
          "clear fragment vertex counts")) {
    return false;
  }
  countFragmentVerticesKernel<<<rvdHost::blockCount(vertexOccurrenceCount), rvdHost::BlockSize, 0, stream>>>(
      vertexOccurrenceCount, vertexFragments.get(), fragmentVertexCounts.get());
  if (!rvdHost::checkLaunch("launch fragment vertex count") ||
      !scanUint32(fragmentVertexCounts.get(), fragmentVertexOffsets.get(), fragmentCount, scanScratch, stream)) {
    return false;
  }
  cudaUtils::CudaBuffer<uint64_t> vertexXKeysIn, vertexXKeysOut;
  cudaUtils::CudaBuffer<uint32_t> vertexIndicesIn, vertexIndicesOut;
  cudaUtils::CudaBuffer<uint32_t> fragmentKeysIn, fragmentKeysOut;
  cudaUtils::CudaBuffer<uint32_t> sortedVertexOccurrences;
  cudaUtils::CudaBuffer<uint8_t> sortScratch;
  if (!vertexXKeysIn.allocate(vertexOccurrenceCount) || !vertexXKeysOut.allocate(vertexOccurrenceCount) ||
      !vertexIndicesIn.allocate(vertexOccurrenceCount) || !vertexIndicesOut.allocate(vertexOccurrenceCount) ||
      !fragmentKeysIn.allocate(vertexOccurrenceCount) || !fragmentKeysOut.allocate(vertexOccurrenceCount) ||
      !sortedVertexOccurrences.allocate(vertexOccurrenceCount)) {
    return false;
  }
  computeVertexXKeysKernel<<<rvdHost::blockCount(vertexOccurrenceCount), rvdHost::BlockSize, 0, stream>>>(
      vertexOccurrenceCount, vertexPositions.get(), vertexXKeysIn.get(), vertexIndicesIn.get());
  if (!rvdHost::checkLaunch("launch vertex x key computation") ||
      !rvdHost::sortPairs(
          vertexXKeysIn.get(), vertexXKeysOut.get(), vertexIndicesIn.get(), vertexIndicesOut.get(),
          int(vertexOccurrenceCount), sortScratch, stream)) {
    return false;
  }
  gatherUint32KeysKernel<<<rvdHost::blockCount(vertexOccurrenceCount), rvdHost::BlockSize, 0, stream>>>(
      vertexOccurrenceCount, vertexIndicesOut.get(), vertexFragments.get(), fragmentKeysIn.get());
  if (!rvdHost::checkLaunch("launch vertex fragment key gather") ||
      !rvdHost::sortPairs(
          fragmentKeysIn.get(), fragmentKeysOut.get(), vertexIndicesOut.get(), sortedVertexOccurrences.get(),
          int(vertexOccurrenceCount), sortScratch, stream)) {
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> splitCounts, splitOffsets;
  if (!splitCounts.allocate(edgeUseCount) || !splitOffsets.allocate(size_t(edgeUseCount) + 1u)) {
    return false;
  }
  countEdgeSplitsKernel<<<rvdHost::blockCount(edgeUseCount), rvdHost::BlockSize, 0, stream>>>(
      edgeUseCount, fragmentCount, edgeFragmentIds.get(), edgeVertexFrom.get(), edgeVertexTo.get(), edgePointFrom.get(),
      edgePointTo.get(), fragmentVertexOffsets.get(), sortedVertexOccurrences.get(), vertexIds.get(),
      vertexPositions.get(), splitCounts.get(), deviceError.get());
  if (!rvdHost::checkLaunch("launch edge split count") ||
      !scanUint32(splitCounts.get(), splitOffsets.get(), edgeUseCount, scanScratch, stream) ||
      !checkError(deviceError, stream, "edge split count")) {
    return false;
  }
  uint32_t splitPairCount = 0u;
  if (!rvdHost::readAt(splitPairCount, splitOffsets.get(), edgeUseCount, stream, "read edge split count")) {
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> edgeSplitOffsets, uniqueCounts;
  cudaUtils::CudaBuffer<uint32_t> tempVertexIds;
  cudaUtils::CudaBuffer<double3> tempPositions;
  if (!edgeSplitOffsets.allocate(size_t(edgeUseCount) + 1u) || !uniqueCounts.allocate(edgeUseCount) ||
      !tempVertexIds.allocate(splitPairCount) || !tempPositions.allocate(splitPairCount) ||
      !rvdHost::zero(
          edgeSplitOffsets.get(), size_t(edgeUseCount + 1u) * sizeof(uint32_t), stream, "clear edge split offsets") ||
      !rvdHost::zero(
          uniqueCounts.get(), size_t(edgeUseCount) * sizeof(uint32_t), stream, "clear unique split counts")) {
    return false;
  }
  if (splitPairCount > 0u) {
    if (splitPairCount > uint32_t(std::numeric_limits<int>::max())) return false;
    cudaUtils::CudaBuffer<uint32_t> splitEdgeIds, splitVertexIds;
    cudaUtils::CudaBuffer<double3> splitPositions;
    cudaUtils::CudaBuffer<double> splitParameters;
    if (!splitEdgeIds.allocate(splitPairCount) || !splitVertexIds.allocate(splitPairCount) ||
        !splitPositions.allocate(splitPairCount) || !splitParameters.allocate(splitPairCount)) {
      return false;
    }
    emitEdgeSplitsKernel<<<rvdHost::blockCount(edgeUseCount), rvdHost::BlockSize, 0, stream>>>(
        edgeUseCount, fragmentCount, edgeFragmentIds.get(), edgeVertexFrom.get(), edgeVertexTo.get(),
        edgePointFrom.get(), edgePointTo.get(), fragmentVertexOffsets.get(), sortedVertexOccurrences.get(),
        vertexIds.get(), vertexPositions.get(), splitOffsets.get(), splitEdgeIds.get(), splitVertexIds.get(),
        splitPositions.get(), splitParameters.get(), deviceError.get());
    if (!rvdHost::checkLaunch("launch edge split emission") ||
        !checkError(deviceError, stream, "edge split emission")) {
      return false;
    }
    cudaUtils::CudaBuffer<uint64_t> tKeysIn, tKeysOut;
    cudaUtils::CudaBuffer<uint32_t> pairIn, pairOut, pairSorted;
    if (!tKeysIn.allocate(splitPairCount) || !tKeysOut.allocate(splitPairCount) || !pairIn.allocate(splitPairCount) ||
        !pairOut.allocate(splitPairCount) || !pairSorted.allocate(splitPairCount)) {
      return false;
    }
    computeSplitParameterKeysKernel<<<rvdHost::blockCount(splitPairCount), rvdHost::BlockSize, 0, stream>>>(
        splitPairCount, splitParameters.get(), tKeysIn.get(), pairIn.get());
    if (!rvdHost::checkLaunch("launch split parameter keys") ||
        !rvdHost::sortPairs(
            tKeysIn.get(), tKeysOut.get(), pairIn.get(), pairOut.get(), int(splitPairCount), sortScratch, stream)) {
      return false;
    }
    cudaUtils::CudaBuffer<uint32_t> edgeKeysIn, edgeKeysOut;
    if (!edgeKeysIn.allocate(splitPairCount) || !edgeKeysOut.allocate(splitPairCount)) return false;
    gatherUint32KeysKernel<<<rvdHost::blockCount(splitPairCount), rvdHost::BlockSize, 0, stream>>>(
        splitPairCount, pairOut.get(), splitEdgeIds.get(), edgeKeysIn.get());
    if (!rvdHost::checkLaunch("launch split edge key gather") ||
        !rvdHost::sortPairs(
            edgeKeysIn.get(), edgeKeysOut.get(), pairOut.get(), pairSorted.get(), int(splitPairCount), sortScratch,
            stream)) {
      return false;
    }
    cudaUtils::CudaBuffer<uint32_t> sortedEdgeIds, edgeSplitCounts;
    if (!sortedEdgeIds.allocate(splitPairCount) || !edgeSplitCounts.allocate(edgeUseCount) ||
        !rvdHost::zero(
            edgeSplitCounts.get(), size_t(edgeUseCount) * sizeof(uint32_t), stream, "clear edge split counts")) {
      return false;
    }
    gatherUint32KeysKernel<<<rvdHost::blockCount(splitPairCount), rvdHost::BlockSize, 0, stream>>>(
        splitPairCount, pairSorted.get(), splitEdgeIds.get(), sortedEdgeIds.get());
    countSortedEdgeIdsKernel<<<rvdHost::blockCount(splitPairCount), rvdHost::BlockSize, 0, stream>>>(
        splitPairCount, sortedEdgeIds.get(), edgeSplitCounts.get());
    if (!rvdHost::checkLaunch("launch sorted split edge count") ||
        !scanUint32(edgeSplitCounts.get(), edgeSplitOffsets.get(), edgeUseCount, scanScratch, stream)) {
      return false;
    }
    compactEdgeSplitsKernel<<<rvdHost::blockCount(edgeUseCount), rvdHost::BlockSize, 0, stream>>>(
        edgeUseCount, edgeSplitOffsets.get(), pairSorted.get(), splitVertexIds.get(), splitPositions.get(),
        uniqueCounts.get(), tempVertexIds.get(), tempPositions.get());
    if (!rvdHost::checkLaunch("launch edge split compaction")) return false;
  }
  vertexFragments.reset();
  vertexIds.reset();
  vertexPositions.reset();
  vertexXKeysIn.reset();
  vertexXKeysOut.reset();
  vertexIndicesIn.reset();
  vertexIndicesOut.reset();
  fragmentKeysIn.reset();
  fragmentKeysOut.reset();
  sortedVertexOccurrences.reset();
  splitCounts.reset();
  splitOffsets.reset();
  cudaUtils::CudaBuffer<uint32_t> atomicCounts, atomicOffsets;
  if (!atomicCounts.allocate(edgeUseCount) || !atomicOffsets.allocate(size_t(edgeUseCount) + 1u)) {
    return false;
  }
  countAtomicEdgesKernel<<<rvdHost::blockCount(edgeUseCount), rvdHost::BlockSize, 0, stream>>>(
      edgeUseCount, edgeVertexFrom.get(), edgeVertexTo.get(), uniqueCounts.get(), atomicCounts.get());
  if (!rvdHost::checkLaunch("launch atomic edge count") ||
      !scanUint32(atomicCounts.get(), atomicOffsets.get(), edgeUseCount, scanScratch, stream)) {
    return false;
  }
  uint32_t atomicEdgeCount = 0u;
  if (!rvdHost::readAt(atomicEdgeCount, atomicOffsets.get(), edgeUseCount, stream, "read atomic edge count")) {
    return false;
  }
  if (atomicEdgeCount == 0u || atomicEdgeCount > uint32_t(std::numeric_limits<int>::max())) {
    std::cerr << "[RVDFragmentPartition] invalid atomic edge count" << std::endl;
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> atomicSideIds;
  cudaUtils::CudaBuffer<uint32_t> atomicVertexFrom, atomicVertexTo;
  cudaUtils::CudaBuffer<int32_t> atomicDirections;
  cudaUtils::CudaBuffer<double3> atomicPointFrom, atomicPointTo;
  if (!atomicSideIds.allocate(atomicEdgeCount) || !atomicVertexFrom.allocate(atomicEdgeCount) ||
      !atomicVertexTo.allocate(atomicEdgeCount) || !atomicDirections.allocate(atomicEdgeCount) ||
      !atomicPointFrom.allocate(atomicEdgeCount) || !atomicPointTo.allocate(atomicEdgeCount)) {
    return false;
  }
  emitAtomicEdgesKernel<<<rvdHost::blockCount(edgeUseCount), rvdHost::BlockSize, 0, stream>>>(
      edgeUseCount, edgeFragmentIds.get(), edgeSideIds.get(), edgeVertexFrom.get(), edgeVertexTo.get(),
      edgePointFrom.get(), edgePointTo.get(), edgeSplitOffsets.get(), uniqueCounts.get(), tempVertexIds.get(),
      tempPositions.get(), atomicOffsets.get(), atomicSideIds.get(), atomicVertexFrom.get(), atomicVertexTo.get(),
      atomicDirections.get(), atomicPointFrom.get(), atomicPointTo.get());
  edgeFragmentIds.reset();
  edgeSideIds.reset();
  edgeVertexFrom.reset();
  edgeVertexTo.reset();
  edgePointFrom.reset();
  edgePointTo.reset();
  edgeSplitOffsets.reset();
  uniqueCounts.reset();
  tempVertexIds.reset();
  tempPositions.reset();
  atomicCounts.reset();
  atomicOffsets.reset();
  cudaUtils::CudaBuffer<uint64_t> angleKeys, edgeKeys;
  cudaUtils::CudaBuffer<uint32_t> fragmentKeys;
  if (!angleKeys.allocate(atomicEdgeCount) || !edgeKeys.allocate(atomicEdgeCount) ||
      !fragmentKeys.allocate(atomicEdgeCount)) {
    return false;
  }
  computeAtomicKeysKernel<<<rvdHost::blockCount(atomicEdgeCount), rvdHost::BlockSize, 0, stream>>>(
      atomicEdgeCount, atomicSideIds.get(), atomicVertexFrom.get(), atomicVertexTo.get(), atomicPointFrom.get(),
      atomicPointTo.get(), build.devFaces.get(), angleKeys.get(), edgeKeys.get(), fragmentKeys.get(),
      deviceError.get());
  if (!rvdHost::checkLaunch("launch atomic edge keys") || !checkError(deviceError, stream, "atomic edge keys")) {
    return false;
  }
  cudaUtils::CudaBuffer<uint64_t> key64In, key64Out;
  cudaUtils::CudaBuffer<uint32_t> key32In, key32Out;
  cudaUtils::CudaBuffer<uint32_t> indexIn, indexA, indexB, sortedOccurrences;
  if (!key64In.allocate(atomicEdgeCount) || !key64Out.allocate(atomicEdgeCount) || !key32In.allocate(atomicEdgeCount) ||
      !key32Out.allocate(atomicEdgeCount) || !indexIn.allocate(atomicEdgeCount) || !indexA.allocate(atomicEdgeCount) ||
      !indexB.allocate(atomicEdgeCount) || !sortedOccurrences.allocate(atomicEdgeCount)) {
    return false;
  }
  initializeIndicesKernel<<<rvdHost::blockCount(atomicEdgeCount), rvdHost::BlockSize, 0, stream>>>(
      atomicEdgeCount, indexIn.get());
  if (!rvdHost::checkLaunch("launch atomic index initialization") ||
      !rvdHost::sortPairs(
          angleKeys.get(), key64Out.get(), indexIn.get(), indexA.get(), int(atomicEdgeCount), sortScratch, stream)) {
    return false;
  }
  gatherUint64KeysKernel<<<rvdHost::blockCount(atomicEdgeCount), rvdHost::BlockSize, 0, stream>>>(
      atomicEdgeCount, indexA.get(), edgeKeys.get(), key64In.get());
  if (!rvdHost::checkLaunch("launch atomic edge key gather") ||
      !rvdHost::sortPairs(
          key64In.get(), key64Out.get(), indexA.get(), indexB.get(), int(atomicEdgeCount), sortScratch, stream)) {
    return false;
  }
  gatherUint32KeysKernel<<<rvdHost::blockCount(atomicEdgeCount), rvdHost::BlockSize, 0, stream>>>(
      atomicEdgeCount, indexB.get(), fragmentKeys.get(), key32In.get());
  if (!rvdHost::checkLaunch("launch atomic fragment key gather") ||
      !rvdHost::sortPairs(
          key32In.get(), key32Out.get(), indexB.get(), sortedOccurrences.get(), int(atomicEdgeCount), sortScratch,
          stream)) {
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> groupFlags, groupOffsets;
  cudaUtils::CudaBuffer<uint32_t> sideLabels;
  if (!groupFlags.allocate(atomicEdgeCount) || !groupOffsets.allocate(size_t(atomicEdgeCount) + 1u) ||
      !sideLabels.allocate(sideCount)) {
    return false;
  }
  markAtomicGroupStartsKernel<<<rvdHost::blockCount(atomicEdgeCount), rvdHost::BlockSize, 0, stream>>>(
      atomicEdgeCount, sortedOccurrences.get(), edgeKeys.get(), fragmentKeys.get(), groupFlags.get());
  if (!rvdHost::checkLaunch("launch atomic group marking") ||
      !scanUint32(groupFlags.get(), groupOffsets.get(), atomicEdgeCount, scanScratch, stream)) {
    return false;
  }
  uint32_t groupCount = 0u;
  if (!rvdHost::readAt(groupCount, groupOffsets.get(), atomicEdgeCount, stream, "read atomic group count")) {
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> groupStarts;
  if (!groupStarts.allocate(groupCount)) return false;
  if (groupCount > 0u) {
    scatterFlaggedKernel<<<rvdHost::blockCount(atomicEdgeCount), rvdHost::BlockSize, 0, stream>>>(
        atomicEdgeCount, groupFlags.get(), groupOffsets.get(), groupStarts.get());
  }
  initializeLabelsKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      sideCount, sideLabels.get());
  if (!rvdHost::checkLaunch("launch side label initialization")) return false;
  if (groupCount > 0u) {
    pairSectorsKernel<<<rvdHost::blockCount(groupCount), rvdHost::BlockSize, 0, stream>>>(
        groupCount, atomicEdgeCount, groupStarts.get(), sortedOccurrences.get(), angleKeys.get(), atomicSideIds.get(),
        atomicDirections.get(), sideLabels.get(), deviceError.get());
  }
  compressShellLabelsKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, build.devFaces.get(), fragmentFlags.get(), sideLabels.get(), deviceError.get());
  if (!rvdHost::checkLaunch("launch shell label compression") ||
      !checkError(deviceError, stream, "edge sector pairing")) {
    return false;
  }
  atomicSideIds.reset();
  atomicVertexFrom.reset();
  atomicVertexTo.reset();
  atomicPointFrom.reset();
  atomicPointTo.reset();
  atomicDirections.reset();
  angleKeys.reset();
  edgeKeys.reset();
  fragmentKeys.reset();
  key64In.reset();
  key64Out.reset();
  key32In.reset();
  key32Out.reset();
  indexIn.reset();
  indexA.reset();
  indexB.reset();
  sortedOccurrences.reset();
  groupFlags.reset();
  groupOffsets.reset();
  groupStarts.reset();
  cudaUtils::CudaBuffer<double> shellVolumes, shellAbsVolumes;
  cudaUtils::CudaBuffer<double3> shellMoments, shellSamplePoints;
  cudaUtils::CudaBuffer<uint32_t> shellFragmentIds, shellSampleOwners;
  if (!shellVolumes.allocate(sideCount) || !shellAbsVolumes.allocate(sideCount) || !shellMoments.allocate(sideCount) ||
      !shellSamplePoints.allocate(sideCount) || !shellFragmentIds.allocate(sideCount) ||
      !shellSampleOwners.allocate(sideCount) ||
      !rvdHost::zero(shellVolumes.get(), size_t(sideCount) * sizeof(double), stream, "clear shell volumes") ||
      !rvdHost::zero(shellAbsVolumes.get(), size_t(sideCount) * sizeof(double), stream, "clear shell abs volumes") ||
      !rvdHost::zero(shellMoments.get(), size_t(sideCount) * sizeof(double3), stream, "clear shell moments") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(shellFragmentIds.get(), 0xFF, size_t(sideCount) * sizeof(uint32_t), stream),
          "initialize shell fragments") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(shellSampleOwners.get(), 0xFF, size_t(sideCount) * sizeof(uint32_t), stream),
          "initialize shell sample owners")) {
    return false;
  }
  accumulateShellsKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, fragmentCount, build.devFaces.get(), build.devFragments.get(), sideLabels.get(), shellVolumes.get(),
      shellAbsVolumes.get(), shellMoments.get(), shellFragmentIds.get(), shellSampleOwners.get(),
      shellSamplePoints.get(), fragmentFlags.get(), deviceError.get());
  validateShellsKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      sideCount, sideLabels.get(), shellVolumes.get(), shellAbsVolumes.get(), shellMoments.get(),
      shellFragmentIds.get(), deviceError.get());
  if (!rvdHost::checkLaunch("launch shell accumulation") || !checkError(deviceError, stream, "shell accumulation")) {
    return false;
  }
  shellAbsVolumes.reset();
  shellSampleOwners.reset();
  cudaUtils::CudaBuffer<uint32_t> positiveFlags, negativeFlags;
  cudaUtils::CudaBuffer<uint32_t> positiveSideOffsets, negativeOffsets;
  if (!positiveFlags.allocate(sideCount) || !negativeFlags.allocate(sideCount) ||
      !positiveSideOffsets.allocate(size_t(sideCount) + 1u) || !negativeOffsets.allocate(size_t(sideCount) + 1u)) {
    return false;
  }
  markShellSignFlagsKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      sideCount, sideLabels.get(), shellVolumes.get(), shellFragmentIds.get(), positiveFlags.get(),
      negativeFlags.get());
  if (!rvdHost::checkLaunch("launch shell sign flags") ||
      !scanUint32(positiveFlags.get(), positiveSideOffsets.get(), sideCount, scanScratch, stream) ||
      !scanUint32(negativeFlags.get(), negativeOffsets.get(), sideCount, scanScratch, stream)) {
    return false;
  }
  uint32_t positiveCount = 0u, negativeCount = 0u;
  if (!rvdHost::readAt(positiveCount, positiveSideOffsets.get(), sideCount, stream, "read positive shell count") ||
      !rvdHost::readAt(negativeCount, negativeOffsets.get(), sideCount, stream, "read negative shell count")) {
    return false;
  }
  if (positiveCount == 0u || positiveCount > uint32_t(std::numeric_limits<int>::max())) {
    std::cerr << "[RVDFragmentPartition] no positive outer shells" << std::endl;
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> positiveShellIds, negativeShells;
  if (!positiveShellIds.allocate(positiveCount) || (negativeCount > 0u && !negativeShells.allocate(negativeCount))) {
    return false;
  }
  scatterFlaggedKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      sideCount, positiveFlags.get(), positiveSideOffsets.get(), positiveShellIds.get());
  if (negativeCount > 0u) {
    scatterFlaggedKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
        sideCount, negativeFlags.get(), negativeOffsets.get(), negativeShells.get());
  }
  if (!rvdHost::checkLaunch("launch shell sign scatter")) return false;
  cudaUtils::CudaBuffer<uint32_t> positiveKeysIn, positiveKeysOut, positiveShellsSorted;
  cudaUtils::CudaBuffer<uint32_t> fragmentPositiveCounts, componentOffsets;
  if (!positiveKeysIn.allocate(positiveCount) || !positiveKeysOut.allocate(positiveCount) ||
      !positiveShellsSorted.allocate(positiveCount) || !fragmentPositiveCounts.allocate(fragmentCount) ||
      !componentOffsets.allocate(size_t(fragmentCount) + 1u) ||
      !rvdHost::zero(
          fragmentPositiveCounts.get(), size_t(fragmentCount) * sizeof(uint32_t), stream,
          "clear fragment positive counts")) {
    return false;
  }
  gatherPositiveFragmentKeysKernel<<<rvdHost::blockCount(positiveCount), rvdHost::BlockSize, 0, stream>>>(
      positiveCount, positiveShellIds.get(), shellFragmentIds.get(), positiveKeysIn.get());
  if (!rvdHost::checkLaunch("launch positive fragment key gather") ||
      !rvdHost::sortPairs(
          positiveKeysIn.get(), positiveKeysOut.get(), positiveShellIds.get(), positiveShellsSorted.get(),
          int(positiveCount), sortScratch, stream)) {
    return false;
  }
  countFragmentPositivesKernel<<<rvdHost::blockCount(positiveCount), rvdHost::BlockSize, 0, stream>>>(
      positiveCount, positiveShellsSorted.get(), shellFragmentIds.get(), fragmentPositiveCounts.get());
  if (!rvdHost::checkLaunch("launch fragment positive count") ||
      !scanUint32(fragmentPositiveCounts.get(), componentOffsets.get(), fragmentCount, scanScratch, stream)) {
    return false;
  }
  uint32_t componentCount = 0u;
  if (!rvdHost::readAt(componentCount, componentOffsets.get(), fragmentCount, stream, "read component count")) {
    return false;
  }
  if (componentCount != positiveCount || componentCount == 0u ||
      componentCount > uint32_t(std::numeric_limits<int>::max())) {
    std::cerr << "[RVDFragmentPartition] component count mismatch" << std::endl;
    return false;
  }
  cudaUtils::CudaBuffer<uint32_t> unmarkedFlags, unmarkedOffsets;
  if (!unmarkedFlags.allocate(fragmentCount) || !unmarkedOffsets.allocate(size_t(fragmentCount) + 1u)) return false;
  markUnmarkedFlagsKernel<<<rvdHost::blockCount(fragmentCount), rvdHost::BlockSize, 0, stream>>>(
      fragmentCount, fragmentFlags.get(), unmarkedFlags.get());
  if (!rvdHost::checkLaunch("launch unmarked fragment flags") ||
      !scanUint32(unmarkedFlags.get(), unmarkedOffsets.get(), fragmentCount, scanScratch, stream)) {
    return false;
  }
  uint32_t unmarkedCount = 0u;
  if (!rvdHost::readAt(unmarkedCount, unmarkedOffsets.get(), fragmentCount, stream, "read unmarked fragment count"))
    return false;
  const uint64_t finalFragmentCount64 = uint64_t(componentCount) + unmarkedCount;
  if (finalFragmentCount64 > uint32_t(std::numeric_limits<int>::max())) return false;
  const uint32_t finalFragmentCount = uint32_t(finalFragmentCount64);
  cudaUtils::CudaBuffer<uint32_t> negativeParents;
  if (!negativeParents.allocate(sideCount) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(negativeParents.get(), 0xFF, size_t(sideCount) * sizeof(uint32_t), stream),
          "initialize negative parents")) {
    return false;
  }
  if (negativeCount > 0u) {
    const uint64_t triangleCapacity64 = uint64_t(loopVertexCount) * 2u;
    if (triangleCapacity64 > UINT32_MAX) return false;
    const uint32_t triangleCapacity = uint32_t(triangleCapacity64);
    cudaUtils::CudaBuffer<uint32_t> triangulationWork, triangleCount;
    cudaUtils::CudaBuffer<double3> triangleA, triangleB, triangleC;
    cudaUtils::CudaBuffer<uint32_t> triangleShellIds;
    cudaUtils::CudaBuffer<uint32_t> containmentFlags;
    if (!containmentFlags.allocate(fragmentCount) ||
        !rvdHost::zero(
            containmentFlags.get(), size_t(fragmentCount) * sizeof(uint32_t), stream,
            "clear fragment containment flags")) {
      return false;
    }
    markFragmentContainmentKernel<<<rvdHost::blockCount(negativeCount), rvdHost::BlockSize, 0, stream>>>(
        negativeCount, negativeShells.get(), shellFragmentIds.get(), containmentFlags.get());
    if (!rvdHost::checkLaunch("launch fragment containment flags")) return false;
    if (!triangulationWork.allocate(loopVertexCount) || !triangleCount.allocate(1u) ||
        !triangleA.allocate(triangleCapacity) || !triangleB.allocate(triangleCapacity) ||
        !triangleC.allocate(triangleCapacity) || !triangleShellIds.allocate(triangleCapacity) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(triangleCount.get(), 0, sizeof(uint32_t), stream), "clear triangle count")) {
      return false;
    }
    triangulateFaceLoopsKernel<<<rvdHost::blockCount(faceCount), rvdHost::BlockSize, 0, stream>>>(
        faceCount, build.devFaces.get(), build.devFaceLoopOffsets.get(), build.devLoopVertexOffsets.get(),
        reinterpret_cast<const double3 *>(build.devLoopVertices.get()), sideLabels.get(), positiveFlags.get(),
        containmentFlags.get(), triangulationWork.get(), triangleCount.get(), triangleCapacity, triangleA.get(),
        triangleB.get(), triangleC.get(), triangleShellIds.get(), deviceError.get());
    if (!rvdHost::checkLaunch("launch shell surface triangulation") ||
        !checkError(deviceError, stream, "shell triangulation")) {
      return false;
    }
    uint32_t totalTriangles = 0u;
    if (!rvdHost::readAt(totalTriangles, triangleCount.get(), 0, stream, "read shell triangle count")) {
      return false;
    }
    if (totalTriangles > triangleCapacity) return false;
    cudaUtils::CudaBuffer<uint32_t> shellTriangleCounts, shellTriangleOffsets;
    if (!shellTriangleCounts.allocate(sideCount) || !shellTriangleOffsets.allocate(size_t(sideCount) + 1u) ||
        !rvdHost::zero(
            shellTriangleCounts.get(), size_t(sideCount) * sizeof(uint32_t), stream, "clear shell triangle counts")) {
      return false;
    }
    if (totalTriangles > 0u) {
      countTrianglesPerShellKernel<<<rvdHost::blockCount(totalTriangles), rvdHost::BlockSize, 0, stream>>>(
          totalTriangles, triangleShellIds.get(), shellTriangleCounts.get());
    }
    if (!rvdHost::checkLaunch("launch shell triangle count") ||
        !scanUint32(shellTriangleCounts.get(), shellTriangleOffsets.get(), sideCount, scanScratch, stream)) {
      return false;
    }
    cudaUtils::CudaBuffer<double3> sortedTriangleA, sortedTriangleB, sortedTriangleC;
    cudaUtils::CudaBuffer<uint32_t> triangleCursor;
    if (!sortedTriangleA.allocate(totalTriangles) || !sortedTriangleB.allocate(totalTriangles) ||
        !sortedTriangleC.allocate(totalTriangles) || !triangleCursor.allocate(sideCount)) {
      return false;
    }
    initTriangleCursorKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
        sideCount, shellTriangleOffsets.get(), triangleCursor.get());
    if (!rvdHost::checkLaunch("launch triangle cursor initialization")) return false;
    if (totalTriangles > 0u) {
      scatterTrianglesKernel<<<rvdHost::blockCount(totalTriangles), rvdHost::BlockSize, 0, stream>>>(
          totalTriangles, triangleShellIds.get(), triangleA.get(), triangleB.get(), triangleC.get(),
          triangleCursor.get(), sortedTriangleA.get(), sortedTriangleB.get(), sortedTriangleC.get());
      if (!rvdHost::checkLaunch("launch shell triangle scatter")) return false;
    }
    containmentKernel<<<negativeCount, 256, 0, stream>>>(
        negativeCount, negativeShells.get(), shellSamplePoints.get(), shellFragmentIds.get(), shellVolumes.get(),
        positiveShellsSorted.get(), componentOffsets.get(), shellTriangleOffsets.get(), sortedTriangleA.get(),
        sortedTriangleB.get(), sortedTriangleC.get(), negativeParents.get(), deviceError.get());
    if (!rvdHost::checkLaunch("launch shell containment") || !checkError(deviceError, stream, "shell containment")) {
      return false;
    }
  }
  cudaUtils::CudaBuffer<uint32_t> shellComponentIds;
  cudaUtils::CudaBuffer<uint32_t> componentProvisionalIds;
  cudaUtils::CudaBuffer<double> componentVolumes;
  cudaUtils::CudaBuffer<double3> componentMoments;
  cudaUtils::CudaBuffer<FragmentGpu> finalFragments;
  if (!shellComponentIds.allocate(sideCount) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(shellComponentIds.get(), 0xFF, size_t(sideCount) * sizeof(uint32_t), stream),
          "initialize shell component ids") ||
      !componentProvisionalIds.allocate(componentCount) || !componentVolumes.allocate(componentCount) ||
      !componentMoments.allocate(componentCount) || !finalFragments.allocate(finalFragmentCount)) {
    return false;
  }
  assignPositiveComponentsKernel<<<rvdHost::blockCount(componentCount), rvdHost::BlockSize, 0, stream>>>(
      componentCount, positiveShellsSorted.get(), shellFragmentIds.get(), shellVolumes.get(), shellMoments.get(),
      shellComponentIds.get(), componentProvisionalIds.get(), componentVolumes.get(), componentMoments.get(),
      deviceError.get());
  if (!rvdHost::checkLaunch("launch positive component assignment") ||
      !checkError(deviceError, stream, "positive component assignment")) {
    return false;
  }
  if (negativeCount > 0u) {
    assignNegativeComponentsKernel<<<rvdHost::blockCount(negativeCount), rvdHost::BlockSize, 0, stream>>>(
        negativeCount, negativeShells.get(), negativeParents.get(), shellComponentIds.get(), deviceError.get());
    accumulateNegativeComponentsKernel<<<rvdHost::blockCount(negativeCount), rvdHost::BlockSize, 0, stream>>>(
        negativeCount, negativeShells.get(), shellComponentIds.get(), shellVolumes.get(), shellMoments.get(),
        componentVolumes.get(), componentMoments.get());
    if (!rvdHost::checkLaunch("launch negative component accumulation") ||
        !checkError(deviceError, stream, "negative component assignment")) {
      return false;
    }
  }
  buildFinalFragmentsKernel<<<rvdHost::blockCount(componentCount), rvdHost::BlockSize, 0, stream>>>(
      componentCount, componentProvisionalIds.get(), componentVolumes.get(), componentMoments.get(),
      build.devFragments.get(), finalFragments.get(), deviceError.get());
  emitUnmarkedFragmentsKernel<<<rvdHost::blockCount(fragmentCount), rvdHost::BlockSize, 0, stream>>>(
      fragmentCount, unmarkedFlags.get(), unmarkedOffsets.get(), componentCount, build.devFragments.get(),
      finalFragments.get());
  validateFragmentConservationKernel<<<rvdHost::blockCount(fragmentCount), rvdHost::BlockSize, 0, stream>>>(
      fragmentCount, fragmentFlags.get(), build.devFragments.get(), componentOffsets.get(), componentVolumes.get(),
      componentMoments.get(), baseDomain.devBaseMoments.get(), baseDomain.invBaseVolumeScale, deviceError.get());
  if (!rvdHost::checkLaunch("launch final fragment construction") ||
      !checkError(deviceError, stream, "component conservation")) {
    return false;
  }
  shellVolumes.reset();
  shellMoments.reset();
  shellSamplePoints.reset();
  shellFragmentIds.reset();
  cudaUtils::CudaBuffer<uint32_t> sideToFinalFragment;
  if (!sideToFinalFragment.allocate(sideCount)) return false;
  buildSideToFinalFragmentKernel<<<rvdHost::blockCount(sideCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, build.devFaces.get(), fragmentFlags.get(), unmarkedOffsets.get(), componentCount, sideLabels.get(),
      shellComponentIds.get(), sideToFinalFragment.get(), deviceError.get());
  remapFaceFragmentsKernel<<<rvdHost::blockCount(faceCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, sideToFinalFragment.get(), build.devFaces.get(), deviceError.get());
  if (!rvdHost::checkLaunch("launch face fragment remap") || !checkError(deviceError, stream, "face fragment remap")) {
    return false;
  }
  shellComponentIds.reset();
  sideLabels.reset();
  sideToFinalFragment.reset();
  build.devFragments = std::move(finalFragments);
  build.devFragmentCount = finalFragmentCount;
  return true;
}
} // namespace voronoi
