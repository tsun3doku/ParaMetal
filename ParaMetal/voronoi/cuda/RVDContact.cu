#include "RVDContact.cuh"
#include "../../cuda/SpatialHash.cuh"
#include "RVDHostUtils.cuh"
#include "../../cuda/RobustPredicates.cuh"
#include "../../cuda/CudaBuffer.cuh"

#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cuda_runtime.h>
#include <iostream>
#include <limits>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>

namespace voronoi {

constexpr double NumericalTolerance = 256.0 * DBL_EPSILON;

struct DeviceContactRegion {
  double3 centroid;
  double3 normal;
  double3 u;
  double3 v;
  double3 boundsMin;
  double3 boundsMax;
  uint32_t vertexOffset;
  uint32_t vertexCount;
  uint32_t faceId;
  uint32_t fragmentId;
  uint32_t modelIndex;
};

static __device__ inline void reportContactRegionError(
    uint32_t *error,
    uint32_t regionId) {
  atomicAdd(&error[0], 1u);
  atomicMin(&error[1], regionId);
}

static __global__ void buildContactRegionsKernel(
    const SurfaceRegionOutput *regions,
    uint32_t regionCount,
    const double3 *vertices,
    uint32_t vertexCount,
    uint32_t originalBaseRegionCount,
    const uint32_t *oldFaceToNew,
    uint32_t oldFaceCount,
    const FragmentFaceGpu *faces,
    uint32_t faceCount,
    const uint32_t *fragmentOwnerModelIds,
    uint32_t fragmentCount,
    DeviceContactRegion *descriptors,
    uint32_t *validFlags,
    uint32_t *error) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount) return;
  validFlags[regionId] = 0u;
  const SurfaceRegionOutput &region = regions[regionId];
  if (region.isDomain != 0u) return;
  if (!(region.area > 0.0) || !isfinite(region.area) ||
      !isfinite(region.moment.x) || !isfinite(region.moment.y) ||
      !isfinite(region.moment.z) || !isfinite(region.normal.x) ||
      !isfinite(region.normal.y) || !isfinite(region.normal.z)) {
    reportContactRegionError(error, regionId);
    return;
  }
  const double normalLength = cudaMath::length3(region.normal);
  if (!(normalLength > 0.0) || !isfinite(normalLength)) {
    reportContactRegionError(error, regionId);
    return;
  }
  if (region.firstVertex > vertexCount ||
      region.vertexCount < 3u ||
      region.vertexCount > vertexCount - region.firstVertex) {
    reportContactRegionError(error, regionId);
    return;
  }
  const uint64_t oldFace64 = uint64_t(originalBaseRegionCount) + regionId;
  if (oldFace64 >= oldFaceCount) {
    reportContactRegionError(error, regionId);
    return;
  }
  const uint32_t oldFace = uint32_t(oldFace64);
  const uint32_t finalFace = oldFaceToNew[oldFace];
  if (finalFace >= faceCount) {
    reportContactRegionError(error, regionId);
    return;
  }
  const FragmentFaceGpu &face = faces[finalFace];
  uint32_t solidFragment = InvalidId;
  uint32_t ownerMatches = 0u;
  const uint32_t sides[2] = {face.fragmentA, face.fragmentB};
  for (int side = 0; side < 2; ++side) {
    const uint32_t fragment = sides[side];
    if (fragment == InvalidId) continue;
    if (fragment >= fragmentCount) {
      reportContactRegionError(error, regionId);
      return;
    }
    if (fragmentOwnerModelIds[fragment] != region.runtimeModelId) continue;
    solidFragment = fragment;
    ++ownerMatches;
  }
  if (ownerMatches != 1u) {
    reportContactRegionError(error, regionId);
    return;
  }

  const double3 centroid = cudaMath::mul3(region.moment, 1.0 / region.area);
  if (!isfinite(centroid.x) || !isfinite(centroid.y) ||
      !isfinite(centroid.z)) {
    reportContactRegionError(error, regionId);
    return;
  }
  const double3 normal = cudaMath::mul3(region.normal, 1.0 / normalLength);
  const double3 u = rvdHost::makeBasisU(normal);
  const double3 v = cudaMath::cross3(normal, u);
  double3 boundsMin = make_double3(DBL_MAX, DBL_MAX, DBL_MAX);
  double3 boundsMax = make_double3(-DBL_MAX, -DBL_MAX, -DBL_MAX);
  for (uint32_t k = 0u; k < region.vertexCount; ++k) {
    const double3 point = vertices[region.firstVertex + k];
    if (!isfinite(point.x) || !isfinite(point.y) || !isfinite(point.z)) {
      reportContactRegionError(error, regionId);
      return;
    }
    boundsMin = make_double3(
        fmin(boundsMin.x, point.x),
        fmin(boundsMin.y, point.y),
        fmin(boundsMin.z, point.z));
    boundsMax = make_double3(
        fmax(boundsMax.x, point.x),
        fmax(boundsMax.y, point.y),
        fmax(boundsMax.z, point.z));
  }

  DeviceContactRegion descriptor{};
  descriptor.centroid = centroid;
  descriptor.normal = normal;
  descriptor.u = u;
  descriptor.v = v;
  descriptor.boundsMin = boundsMin;
  descriptor.boundsMax = boundsMax;
  descriptor.vertexOffset = region.firstVertex;
  descriptor.vertexCount = region.vertexCount;
  descriptor.faceId = finalFace;
  descriptor.fragmentId = solidFragment;
  descriptor.modelIndex = region.modelIndex;
  descriptors[regionId] = descriptor;
  validFlags[regionId] = 1u;
}

static __global__ void scatterContactRegionsKernel(
    uint32_t regionCount,
    const DeviceContactRegion *regions,
    const uint32_t *validFlags,
    const uint32_t *offsets,
    DeviceContactRegion *compactRegions) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount || validFlags[regionId] == 0u) return;
  compactRegions[offsets[regionId]] = regions[regionId];
}

struct RawCandidateOverlap {
  double projectionScale;
  double area;
  uint32_t vertexCount;
  uint32_t sourceScratchOffset;
};

struct CompactContactOverlap {
  uint32_t faceA;
  uint32_t fragmentA;
  uint32_t regionA;
  uint32_t faceB;
  uint32_t fragmentB;
  uint32_t regionB;
  double projectionScale;
  double area;
  uint32_t vertexOffset;
  uint32_t vertexCount;
};

struct ContactOverlapGeometry {
  uint32_t vertexCount;
  double projectionScale;
};

struct HalfPlane2D {
  double a;
  double b;
  double c;
};

constexpr int MaxLocalVertices = 32;
constexpr int MaxPieces = 64;
constexpr uint32_t MortarChunkSize = 1024;

struct LocalPolygon {
  int count;
  double2 v[MaxLocalVertices];
};

struct RegionCandidateIndex {
  const uint32_t *sortedRegionIds;
  const uint32_t *sortedCandData;
  uint32_t instanceCount;
};

enum SubtractionStatus {
  SubtractionSuccess = 0,
  SubtractionPieceCapacity = 1,
  SubtractionVertexCapacity = 2,
};

enum ContactUnresolvedReason : uint32_t {
  ContactResolved = 0,
  ContactInitialClipCapacity = 1,
  ContactPenetrationClipCapacity = 2,
  ContactRangeClipCapacity = 3,
  ContactNonFiniteArea = 4,
  ContactMortarVertexCapacity = 5,
  ContactMortarProjection = 6,
  ContactMortarNonFiniteArea = 7,
  ContactMortarPieceCapacity = 8,
};

static __device__ inline void recordContactError(
    uint64_t *errorRecord,
    uint32_t index,
    uint32_t reason) {
  atomicMin(errorRecord, (uint64_t(index) << 32) | uint64_t(reason));
}

static __device__ inline double2 projectToFrame(
    const double3 &point,
    const DeviceContactRegion &frame) {
  const double3 delta = make_double3(
      point.x - frame.centroid.x,
      point.y - frame.centroid.y,
      point.z - frame.centroid.z);
  return make_double2(
      delta.x * frame.u.x + delta.y * frame.u.y + delta.z * frame.u.z,
      delta.x * frame.v.x + delta.y * frame.v.y + delta.z * frame.v.z);
}

static __device__ inline double3 unprojectToWorld(
    const double2 &local,
    const DeviceContactRegion &frame) {
  return make_double3(
      frame.centroid.x + local.x * frame.u.x + local.y * frame.v.x,
      frame.centroid.y + local.x * frame.u.y + local.y * frame.v.y,
      frame.centroid.z + local.x * frame.u.z + local.y * frame.v.z);
}

static __device__ inline bool projectAlongNormal(
    const double3 &point,
    const double3 &projNormal,
    const DeviceContactRegion &dstFrame,
    double2 &projected) {
  const double denom =
      dstFrame.normal.x * projNormal.x +
      dstFrame.normal.y * projNormal.y +
      dstFrame.normal.z * projNormal.z;
  if (!(fabs(denom) > NumericalTolerance)) {
    return false;
  }
  const double3 cDiff = make_double3(
      dstFrame.centroid.x - point.x,
      dstFrame.centroid.y - point.y,
      dstFrame.centroid.z - point.z);
  const double t = (cDiff.x * dstFrame.normal.x +
                    cDiff.y * dstFrame.normal.y +
                    cDiff.z * dstFrame.normal.z) / denom;
  const double3 pDst = make_double3(
      point.x + t * projNormal.x,
      point.y + t * projNormal.y,
      point.z + t * projNormal.z);
  projected = projectToFrame(pDst, dstFrame);
  return true;
}

static __device__ inline double regionExtent(const DeviceContactRegion &region) {
  const double dx = region.boundsMax.x - region.boundsMin.x;
  const double dy = region.boundsMax.y - region.boundsMin.y;
  const double dz = region.boundsMax.z - region.boundsMin.z;
  return sqrt(dx * dx + dy * dy + dz * dz);
}

struct FrameGapPlane {
  double offset;
  double u;
  double v;
};

static __device__ inline FrameGapPlane frameGapPlane(
    const DeviceContactRegion &frame,
    const DeviceContactRegion &source,
    double denom) {
  const double3 delta = make_double3(
      source.centroid.x - frame.centroid.x,
      source.centroid.y - frame.centroid.y,
      source.centroid.z - frame.centroid.z);
  FrameGapPlane plane;
  plane.offset =
      (source.normal.x * delta.x +
       source.normal.y * delta.y +
       source.normal.z * delta.z) / denom;
  plane.u =
      -(source.normal.x * frame.u.x +
        source.normal.y * frame.u.y +
        source.normal.z * frame.u.z) / denom;
  plane.v =
      -(source.normal.x * frame.v.x +
        source.normal.y * frame.v.y +
        source.normal.z * frame.v.z) / denom;
  return plane;
}

template <typename PointAccessor>
static __device__ inline void polygonAreaTerms(
    const PointAccessor &point,
    int count,
    double &signedDoubleArea,
    double &absoluteDoubleArea) {
  signedDoubleArea = 0.0;
  absoluteDoubleArea = 0.0;
  if (count < 3) return;

  const double2 origin = point(0);
  double compensation = 0.0;
  for (int i = 1; i + 1 < count; ++i) {
    const double2 pointA = point(i);
    const double2 pointB = point(i + 1);
    const double ax = pointA.x - origin.x;
    const double ay = pointA.y - origin.y;
    const double bx = pointB.x - origin.x;
    const double by = pointB.y - origin.y;
    const double crossTerm = ax * by - bx * ay;
    const double adjusted = crossTerm - compensation;
    const double nextArea = signedDoubleArea + adjusted;
    compensation = (nextArea - signedDoubleArea) - adjusted;
    signedDoubleArea = nextArea;
    absoluteDoubleArea += fabs(crossTerm);
  }
}

static __device__ inline double projectedPolygonSignedDoubleArea(
    const DeviceContactRegion &polygon,
    const DeviceContactRegion &frame,
    const double3 *vertices) {
  double signedDoubleArea = 0.0;
  double absoluteDoubleArea = 0.0;
  polygonAreaTerms(
      [&](int index) {
        return projectToFrame(vertices[polygon.vertexOffset + index], frame);
      },
      int(polygon.vertexCount), signedDoubleArea, absoluteDoubleArea);
  return signedDoubleArea;
}

static __device__ inline void evaluatePolygon2DArea(
    const double2 *v,
    int count,
    double &signedDoubleArea,
    double &absoluteDoubleArea) {
  polygonAreaTerms(
      [&](int index) { return v[index]; },
      count, signedDoubleArea, absoluteDoubleArea);
}

static __device__ inline void ensurePolygonCCW(double2 *v, int count) {
  if (count < 3) return;
  double signedDoubleArea = 0.0;
  double absoluteDoubleArea = 0.0;
  evaluatePolygon2DArea(v, count, signedDoubleArea, absoluteDoubleArea);
  if (signedDoubleArea < 0.0) {
    for (int i = 0; i < count / 2; ++i) {
      double2 tmp = v[i];
      v[i] = v[count - 1 - i];
      v[count - 1 - i] = tmp;
    }
  }
}

static __device__ inline bool withinMergeTolerance(
    const double2 &lhs,
    const double2 &rhs,
    double mergeTolerance) {
  return fabs(lhs.x - rhs.x) <= mergeTolerance &&
         fabs(lhs.y - rhs.y) <= mergeTolerance;
}

static __device__ inline int clipHalfPlane(
    const double2 *input,
    int inputCount,
    HalfPlane2D plane,
    double2 *output,
    uint32_t capacity,
    double mergeTolerance) {
  if (inputCount < 3) return 0;
  int outputCount = 0;
  const auto append = [&](const double2 &point) -> bool {
    if (outputCount > 0 &&
        withinMergeTolerance(point, output[outputCount - 1], mergeTolerance)) {
      return true;
    }
    if (uint32_t(outputCount) >= capacity) return false;
    output[outputCount++] = point;
    return true;
  };
  double2 previous = input[inputCount - 1];
  double previousDistance = plane.a * previous.x + plane.b * previous.y + plane.c;
  for (int i = 0; i < inputCount; ++i) {
    const double2 current = input[i];
    const double currentDistance = plane.a * current.x + plane.b * current.y + plane.c;
    if ((previousDistance < 0.0 && currentDistance > 0.0) ||
        (previousDistance > 0.0 && currentDistance < 0.0)) {
      const double t = previousDistance / (previousDistance - currentDistance);
      const double2 intersection = make_double2(
          previous.x + t * (current.x - previous.x),
          previous.y + t * (current.y - previous.y));
      if (!append(intersection)) return -1;
    }
    if (currentDistance >= 0.0 && !append(current)) return -1;
    previous = current;
    previousDistance = currentDistance;
  }
  while (outputCount > 1 &&
         withinMergeTolerance(output[outputCount - 1], output[0], mergeTolerance)) {
    --outputCount;
  }
  return outputCount;
}

static __device__ inline uint32_t binarySearchLower(
    const uint32_t *array, uint32_t size, uint32_t key) {
  uint32_t l = 0, r = size;
  while (l < r) {
    uint32_t m = l + (r - l) / 2;
    if (array[m] < key) l = m + 1;
    else r = m;
  }
  return l;
}

static __device__ inline uint32_t binarySearchUpper(
    const uint32_t *array, uint32_t size, uint32_t key) {
  uint32_t l = 0, r = size;
  while (l < r) {
    uint32_t m = l + (r - l) / 2;
    if (array[m] <= key) l = m + 1;
    else r = m;
  }
  return l;
}

static __global__ void buildContactAabbsKernel(
    const DeviceContactRegion *regions,
    uint32_t regionCount,
    spatialHash::Aabb *aabbs) {
  const uint32_t region = blockIdx.x * blockDim.x + threadIdx.x;
  if (region >= regionCount) return;
  spatialHash::Aabb aabb;
  aabb.min = regions[region].boundsMin;
  aabb.max = regions[region].boundsMax;
  aabb.group = regions[region].modelIndex;
  aabbs[region] = aabb;
}

static __device__ inline bool convexOverlapInContactRange(
    const DeviceContactRegion &a,
    const DeviceContactRegion &b,
    const double3 *vertices,
    double contactRange,
    double penetrationTolerance,
    double2 *scratch,
    uint32_t capacity,
    double &area,
    double2* &outSource,
    uint32_t &unresolvedReason,
    ContactOverlapGeometry &geometry) {
  area = 0.0;
  outSource = nullptr;
  unresolvedReason = ContactResolved;
  geometry = ContactOverlapGeometry{};
  const double normalDot =
      a.normal.x * b.normal.x + a.normal.y * b.normal.y + a.normal.z * b.normal.z;
  if (normalDot > -0.2) return false;
  double3 mortarNormal = make_double3(
      a.normal.x - b.normal.x,
      a.normal.y - b.normal.y,
      a.normal.z - b.normal.z);
  const double mortarLength = sqrt(
      mortarNormal.x * mortarNormal.x + mortarNormal.y * mortarNormal.y +
      mortarNormal.z * mortarNormal.z);
  if (!(mortarLength > 0.0) || !isfinite(mortarLength)) return false;
  mortarNormal.x /= mortarLength;
  mortarNormal.y /= mortarLength;
  mortarNormal.z /= mortarLength;

  const double mergeTolerance = NumericalTolerance * regionExtent(a);
  int count = int(a.vertexCount);
  const double signedA = projectedPolygonSignedDoubleArea(a, a, vertices);
  for (uint32_t i = 0; i < a.vertexCount; ++i) {
    const uint32_t source = signedA >= 0.0 ? i : (a.vertexCount - i) % a.vertexCount;
    scratch[i] = projectToFrame(vertices[a.vertexOffset + source], a);
  }

  const double signedB = projectedPolygonSignedDoubleArea(b, a, vertices);
  const bool bCounterClockwise = signedB >= 0.0;
  double2 *source = scratch;
  double2 *destination = scratch + capacity;
  for (uint32_t edge = 0; edge < b.vertexCount; ++edge) {
    const uint32_t ia = bCounterClockwise ? edge : (b.vertexCount - edge) % b.vertexCount;
    const uint32_t ib = bCounterClockwise ? (edge + 1) % b.vertexCount : (b.vertexCount - edge - 1) % b.vertexCount;
    const double2 p0 = projectToFrame(vertices[b.vertexOffset + ia], a);
    const double2 p1 = projectToFrame(vertices[b.vertexOffset + ib], a);
    const double lineA = p0.y - p1.y;
    const double lineB = p1.x - p0.x;
    const double lineC = p1.y * p0.x - p1.x * p0.y;
    const int clipped = clipHalfPlane(
        source, count, HalfPlane2D{lineA, lineB, lineC}, destination, capacity,
        mergeTolerance);
    if (clipped < 0) {
      unresolvedReason = ContactInitialClipCapacity;
      geometry.vertexCount = uint32_t(count);
      return false;
    }
    if (clipped < 3) return false;
    count = clipped;
    double2 *temporary = source;
    source = destination;
    destination = temporary;
  }

  const FrameGapPlane gap = frameGapPlane(a, b, normalDot);
  int clipped = clipHalfPlane(
      source, count, HalfPlane2D{gap.u, gap.v, gap.offset + penetrationTolerance},
      destination, capacity, mergeTolerance);
  if (clipped < 0) {
    unresolvedReason = ContactPenetrationClipCapacity;
    geometry.vertexCount = uint32_t(count);
    return false;
  }
  if (clipped < 3) return false;
  count = clipped;
  double2 *temporary = source;
  source = destination;
  destination = temporary;
  clipped = clipHalfPlane(
      source, count, HalfPlane2D{-gap.u, -gap.v, contactRange - gap.offset},
      destination, capacity, mergeTolerance);
  if (clipped < 0) {
    unresolvedReason = ContactRangeClipCapacity;
    geometry.vertexCount = uint32_t(count);
    return false;
  }
  if (clipped < 3) return false;
  count = clipped;
  source = destination;

  double signedDoubleArea = 0.0;
  double absoluteDoubleArea = 0.0;
  evaluatePolygon2DArea(source, count, signedDoubleArea, absoluteDoubleArea);

  const double localArea = 0.5 * fabs(signedDoubleArea);
  geometry.vertexCount = uint32_t(count);
  geometry.projectionScale = fabs(a.normal.x * mortarNormal.x + a.normal.y * mortarNormal.y + a.normal.z * mortarNormal.z);
  area = localArea * geometry.projectionScale;
  outSource = source;
  if (!isfinite(area) || !isfinite(absoluteDoubleArea) ||
      !isfinite(geometry.projectionScale)) {
    unresolvedReason = ContactNonFiniteArea;
    return false;
  }
  return area > 0.0 &&
         localArea > NumericalTolerance * (0.5 * absoluteDoubleArea);
}

static __global__ void countPairScratchCapacitiesKernel(
    const uint64_t *pairKeys,
    uint32_t pairCount,
    const DeviceContactRegion *regions,
    uint32_t *capacities,
    uint32_t *overflow) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pairCount) return;
  const uint32_t regionA = uint32_t(pairKeys[index] >> 32);
  const uint32_t regionB = uint32_t(pairKeys[index]);
  const uint64_t capacity =
      uint64_t(regions[regionA].vertexCount) +
      uint64_t(regions[regionB].vertexCount) + 4;
  if (capacity > UINT32_MAX) {
    atomicExch(overflow, 1u);
    capacities[index] = 0;
    return;
  }
  capacities[index] = uint32_t(capacity);
}

static __global__ void clipContactCandidatesKernel(
    const uint64_t *pairKeys,
    uint32_t pairCount,
    const DeviceContactRegion *regions,
    const double3 *vertices,
    const uint32_t *scratchOffsets,
    double2 *scratch,
    double contactRange,
    double penetrationTolerance,
    RawCandidateOverlap *rawCandidates,
    uint32_t *valid,
    uint64_t *errorRecord) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pairCount) return;
  valid[index] = 0;

  const uint32_t regionA = uint32_t(pairKeys[index] >> 32);
  const uint32_t regionB = uint32_t(pairKeys[index]);
  const DeviceContactRegion &a = regions[regionA];
  const DeviceContactRegion &b = regions[regionB];
  if (a.faceId == b.faceId) {
    return;
  }

  const uint32_t offset = 2u * scratchOffsets[index];
  const uint32_t capacity = scratchOffsets[index + 1] - scratchOffsets[index];
  double area = 0.0;
  double2 *outSource = nullptr;
  uint32_t unresolvedReason = ContactResolved;
  ContactOverlapGeometry geometry{};
  if (!convexOverlapInContactRange(
          a, b, vertices, contactRange, penetrationTolerance,
          scratch + offset, capacity, area,
          outSource, unresolvedReason, geometry)) {
    if (unresolvedReason != ContactResolved) {
      recordContactError(errorRecord, index, unresolvedReason);
    }
    return;
  }

  if (geometry.vertexCount > uint32_t(MaxLocalVertices)) return;
  rawCandidates[index].projectionScale = geometry.projectionScale;
  rawCandidates[index].area = area;
  rawCandidates[index].vertexCount = geometry.vertexCount;
  rawCandidates[index].sourceScratchOffset = uint32_t(outSource - scratch);
  valid[index] = 1;
}

static __global__ void gatherAcceptedVertexCountsKernel(
    uint32_t pairCount,
    const uint32_t *valid,
    const uint32_t *compactOffsets,
    const RawCandidateOverlap *rawCandidates,
    uint32_t *acceptedVertexCounts) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pairCount) return;
  if (valid[index] == 0) return;
  const uint32_t outIdx = compactOffsets[index];
  acceptedVertexCounts[outIdx] = rawCandidates[index].vertexCount;
}

static __global__ void compactAcceptedOverlapsKernel(
    const uint64_t *pairKeys,
    uint32_t pairCount,
    const DeviceContactRegion *regions,
    const RawCandidateOverlap *rawCandidates,
    const double2 *scratch,
    const uint32_t *valid,
    const uint32_t *compactOffsets,
    const uint32_t *acceptedVertexOffsets,
    CompactContactOverlap *compactOverlaps,
    double2 *compactVertices) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pairCount) return;
  if (valid[index] == 0) return;

  const uint32_t outIdx = compactOffsets[index];
  const RawCandidateOverlap &raw = rawCandidates[index];
  const uint32_t regionA = uint32_t(pairKeys[index] >> 32);
  const uint32_t regionB = uint32_t(pairKeys[index]);
  const DeviceContactRegion &a = regions[regionA];
  const DeviceContactRegion &b = regions[regionB];

  CompactContactOverlap compact{};
  compact.faceA = a.faceId;
  compact.fragmentA = a.fragmentId;
  compact.regionA = regionA;
  compact.faceB = b.faceId;
  compact.fragmentB = b.fragmentId;
  compact.regionB = regionB;
  compact.projectionScale = raw.projectionScale;
  compact.area = raw.area;
  compact.vertexOffset = acceptedVertexOffsets[outIdx];
  compact.vertexCount = raw.vertexCount;

  const double2 *srcVertices = scratch + raw.sourceScratchOffset;
  double2 *dstVertices = compactVertices + compact.vertexOffset;
  for (uint32_t v = 0; v < raw.vertexCount; ++v) {
    dstVertices[v] = srcVertices[v];
  }
  compactOverlaps[outIdx] = compact;
}

static __device__ inline SubtractionStatus subtractConvexObstacle(
    const double2 *obsVertices,
    int obsCount,
    LocalPolygon *piecesIn,
    int numPiecesIn,
    LocalPolygon *piecesOut,
    int &numPiecesOut,
    double mergeTolerance) {
  if (obsCount > MaxLocalVertices) return SubtractionVertexCapacity;

  double2 obs[MaxLocalVertices];
  for (int i = 0; i < obsCount; ++i) obs[i] = obsVertices[i];
  ensurePolygonCCW(obs, obsCount);

  numPiecesOut = 0;
  for (int p = 0; p < numPiecesIn; ++p) {
    LocalPolygon currentInside = piecesIn[p];
    for (int e = 0; e < obsCount && currentInside.count >= 3; ++e) {
      int nextE = (e + 1 == obsCount) ? 0 : e + 1;
      double lineA = obs[e].y - obs[nextE].y;
      double lineB = obs[nextE].x - obs[e].x;
      double lineC = obs[nextE].y * obs[e].x - obs[nextE].x * obs[e].y;

      double2 outPoly[MaxLocalVertices];
      int outCount = clipHalfPlane(
          currentInside.v, currentInside.count, HalfPlane2D{-lineA, -lineB, -lineC},
          outPoly, MaxLocalVertices, mergeTolerance);
      if (outCount < 0) return SubtractionVertexCapacity;
      if (outCount >= 3) {
        bool allCollinear = true;
        for (int i = 2; i < outCount; ++i) {
          const cudaRobust::Orient2DResult orient =
              cudaRobust::orient2dFilteredDouble(outPoly[0], outPoly[1], outPoly[i]);
          if (orient.sign != 0) {
            allCollinear = false;
            break;
          }
        }
        if (!allCollinear) {
          double pieceDoubleArea = 0.0;
          double absoluteSum = 0.0;
          evaluatePolygon2DArea(outPoly, outCount, pieceDoubleArea, absoluteSum);
          const double roundoffBound = NumericalTolerance * absoluteSum;
          if (fabs(pieceDoubleArea) > roundoffBound) {
            if (numPiecesOut >= MaxPieces) return SubtractionPieceCapacity;
            piecesOut[numPiecesOut].count = outCount;
            for (int i = 0; i < outCount; ++i) {
              piecesOut[numPiecesOut].v[i] = outPoly[i];
            }
            numPiecesOut++;
          }
        }
      }

      double2 nextInside[MaxLocalVertices];
      int inCount = clipHalfPlane(
          currentInside.v, currentInside.count, HalfPlane2D{lineA, lineB, lineC},
          nextInside, MaxLocalVertices, mergeTolerance);
      if (inCount < 0) return SubtractionVertexCapacity;
      currentInside.count = inCount;
      for (int i = 0; i < inCount; ++i) currentInside.v[i] = nextInside[i];
    }
  }
  return SubtractionSuccess;
}

static __global__ void emitCandidateInstancesKernel(
    const CompactContactOverlap *compactOverlaps,
    uint32_t acceptedCount,
    uint32_t *instanceRegionIds,
    uint32_t *instanceCandData) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= acceptedCount) return;
  const CompactContactOverlap &cand = compactOverlaps[k];
  instanceRegionIds[2 * k] = cand.regionA;
  instanceCandData[2 * k] = k;
  instanceRegionIds[2 * k + 1] = cand.regionB;
  instanceCandData[2 * k + 1] = k;
}

static __device__ inline bool applySubtractionStatus(
    SubtractionStatus status,
    uint64_t *errorRecord,
    uint32_t index) {
  switch (status) {
    case SubtractionSuccess:
      return true;
    case SubtractionPieceCapacity:
      recordContactError(errorRecord, index, ContactMortarPieceCapacity);
      return false;
    case SubtractionVertexCapacity:
      recordContactError(errorRecord, index, ContactMortarVertexCapacity);
      return false;
  }
  return false;
}

static __device__ inline bool subtractFaceCompetitors(
    uint32_t start,
    uint32_t end,
    uint32_t candidateIndex,
    uint32_t candidateRegion,
    uint32_t otherRegion,
    const CompactContactOverlap *compactOverlaps,
    const double2 *compactVertices,
    const DeviceContactRegion *regions,
    const RegionCandidateIndex &sortedCandidates,
    const DeviceContactRegion &targetFrame,
    const DeviceContactRegion &subtractFrame,
    const FrameGapPlane &candidatePlane,
    double targetExtent,
    double targetMergeTolerance,
    double subtractMergeTolerance,
    bool reprojectObstacles,
    double numerical,
    LocalPolygon *&currentPieces,
    LocalPolygon *&nextPieces,
    int &numCurrentPieces,
    uint64_t *errorRecord,
    uint32_t k) {
  for (uint32_t i = start; i < end; ++i) {
    if (numCurrentPieces == 0) break;
    const uint32_t compIndex = sortedCandidates.sortedCandData[i];
    if (compIndex == candidateIndex) continue;
    const CompactContactOverlap &comp = compactOverlaps[compIndex];
    const bool compOnCandidateRegion = comp.regionA == candidateRegion;
    const uint32_t partnerRegion =
        compOnCandidateRegion ? comp.regionB : comp.regionA;
    const DeviceContactRegion &partner = regions[partnerRegion];

    const double denomComp =
        targetFrame.normal.x * partner.normal.x +
        targetFrame.normal.y * partner.normal.y +
        targetFrame.normal.z * partner.normal.z;
    if (!(fabs(denomComp) > NumericalTolerance)) {
      recordContactError(errorRecord, k, ContactMortarProjection);
      return false;
    }
    const FrameGapPlane compPlane = frameGapPlane(targetFrame, partner, denomComp);
    const double lineA = candidatePlane.u - compPlane.u;
    const double lineB = candidatePlane.v - compPlane.v;
    const double lineC = candidatePlane.offset - compPlane.offset;
    const bool coincident =
        (fabs(lineA) + fabs(lineB)) * targetExtent + fabs(lineC) <= numerical;
    if (coincident) {
      if (partnerRegion > otherRegion) continue;
    }

    const DeviceContactRegion &compFrame = regions[comp.regionA];
    double2 compPoly[MaxLocalVertices];
    for (uint32_t v = 0; v < comp.vertexCount; ++v) {
      const double2 localV = compactVertices[comp.vertexOffset + v];
      const double3 p3d = unprojectToWorld(localV, compFrame);
      if (!projectAlongNormal(p3d, compFrame.normal, targetFrame, compPoly[v])) {
        recordContactError(errorRecord, k, ContactMortarProjection);
        return false;
      }
    }

    double2 obsPoly[MaxLocalVertices];
    int obsCount = 0;
    if (coincident) {
      for (uint32_t v = 0; v < comp.vertexCount; ++v) obsPoly[v] = compPoly[v];
      obsCount = int(comp.vertexCount);
    } else {
      obsCount = clipHalfPlane(
          compPoly, int(comp.vertexCount), HalfPlane2D{lineA, lineB, lineC},
          obsPoly, MaxLocalVertices, targetMergeTolerance);
      if (obsCount < 0) {
        recordContactError(errorRecord, k, ContactMortarVertexCapacity);
        return false;
      }
    }
    if (obsCount < 3) continue;

    double2 reprojected[MaxLocalVertices];
    const double2 *obstacle = obsPoly;
    if (reprojectObstacles) {
      for (int v = 0; v < obsCount; ++v) {
        const double3 p3d = unprojectToWorld(obsPoly[v], targetFrame);
        if (!projectAlongNormal(
                p3d, subtractFrame.normal, subtractFrame, reprojected[v])) {
          recordContactError(errorRecord, k, ContactMortarProjection);
          return false;
        }
      }
      obstacle = reprojected;
    }

    int numNextPieces = 0;
    const SubtractionStatus status = subtractConvexObstacle(
        obstacle, obsCount, currentPieces, numCurrentPieces,
        nextPieces, numNextPieces, subtractMergeTolerance);
    if (!applySubtractionStatus(status, errorRecord, k)) return false;
    LocalPolygon *temporaryPieces = currentPieces;
    currentPieces = nextPieces;
    nextPieces = temporaryPieces;
    numCurrentPieces = numNextPieces;
  }
  return true;
}

static __global__ void resolveMortarCouplingsKernel(
    const CompactContactOverlap *compactOverlaps,
    const double2 *compactVertices,
    uint32_t chunkOffset,
    uint32_t chunkCount,
    const DeviceContactRegion *regions,
    RegionCandidateIndex candidateIndex,
    double numerical,
    LocalPolygon *mortarScratch,
    double *resolvedAreas,
    uint32_t *resolvedValid,
    uint64_t *errorRecord) {
  const uint32_t localK = blockIdx.x * blockDim.x + threadIdx.x;
  if (localK >= chunkCount) return;
  const uint32_t k = chunkOffset + localK;
  resolvedValid[k] = 0;
  resolvedAreas[k] = 0.0;

  const CompactContactOverlap &cand = compactOverlaps[k];

  const uint32_t startA = binarySearchLower(
      candidateIndex.sortedRegionIds, candidateIndex.instanceCount, cand.regionA);
  const uint32_t endA = binarySearchUpper(
      candidateIndex.sortedRegionIds, candidateIndex.instanceCount, cand.regionA);
  const uint32_t countA = endA - startA;

  const uint32_t startB = binarySearchLower(
      candidateIndex.sortedRegionIds, candidateIndex.instanceCount, cand.regionB);
  const uint32_t endB = binarySearchUpper(
      candidateIndex.sortedRegionIds, candidateIndex.instanceCount, cand.regionB);
  const uint32_t countB = endB - startB;

  if (countA <= 1 && countB <= 1) {
    resolvedAreas[k] = cand.area;
    resolvedValid[k] = (cand.area > 0.0) ? 1 : 0;
    return;
  }

  const DeviceContactRegion &regA = regions[cand.regionA];
  const DeviceContactRegion &regB = regions[cand.regionB];
  const double denomAB =
      regA.normal.x * regB.normal.x +
      regA.normal.y * regB.normal.y +
      regA.normal.z * regB.normal.z;
  const FrameGapPlane candidatePlaneA = frameGapPlane(regA, regB, denomAB);
  const FrameGapPlane candidatePlaneB = frameGapPlane(regB, regA, denomAB);

  const double extentA = regionExtent(regA);
  const double extentB = regionExtent(regB);
  const double mergeToleranceA = NumericalTolerance * extentA;
  const double mergeToleranceB = NumericalTolerance * extentB;

  LocalPolygon *piecesBufA = mortarScratch + size_t(localK) * (2 * MaxPieces);
  LocalPolygon *piecesBufB = piecesBufA + MaxPieces;
  LocalPolygon *currentPieces = piecesBufA;
  LocalPolygon *nextPieces = piecesBufB;

  int numCurrentPieces = 1;
  currentPieces[0].count = int(cand.vertexCount);
  for (int v = 0; v < currentPieces[0].count; ++v) {
    currentPieces[0].v[v] = compactVertices[cand.vertexOffset + v];
  }

  if (!subtractFaceCompetitors(
          startA, endA, k, cand.regionA, cand.regionB,
          compactOverlaps, compactVertices, regions, candidateIndex,
          regA, regA, candidatePlaneA, extentA, mergeToleranceA,
          mergeToleranceA, false, numerical, currentPieces, nextPieces,
          numCurrentPieces, errorRecord, k)) {
    return;
  }
  if (!subtractFaceCompetitors(
          startB, endB, k, cand.regionB, cand.regionA,
          compactOverlaps, compactVertices, regions, candidateIndex,
          regB, regA, candidatePlaneB, extentB, mergeToleranceB,
          mergeToleranceA, true, numerical, currentPieces, nextPieces,
          numCurrentPieces, errorRecord, k)) {
    return;
  }

  double netDoubleArea = 0.0;
  double netCompensation = 0.0;
  double absoluteDoubleArea = 0.0;
  for (int p = 0; p < numCurrentPieces; ++p) {
    const LocalPolygon &piece = currentPieces[p];
    double pieceDoubleArea = 0.0;
    double pieceAbsoluteSum = 0.0;
    evaluatePolygon2DArea(piece.v, piece.count, pieceDoubleArea, pieceAbsoluteSum);
    absoluteDoubleArea += pieceAbsoluteSum;
    const double adjusted = fabs(pieceDoubleArea) - netCompensation;
    const double nextArea = netDoubleArea + adjusted;
    netCompensation = (nextArea - netDoubleArea) - adjusted;
    netDoubleArea = nextArea;
  }
  const double localArea = 0.5 * netDoubleArea;
  const double finalMortarArea = localArea * cand.projectionScale;
  if (!isfinite(finalMortarArea) || !isfinite(absoluteDoubleArea)) {
    recordContactError(errorRecord, k, ContactMortarNonFiniteArea);
    return;
  }
  if (absoluteDoubleArea > 0.0 &&
      localArea <= NumericalTolerance * (0.5 * absoluteDoubleArea)) {
    return;
  }
  resolvedAreas[k] = finalMortarArea;
  resolvedValid[k] = (finalMortarArea > 0.0) ? 1 : 0;
}

static __global__ void emitFinalCouplingsKernel(
    const CompactContactOverlap *compactOverlaps,
    const double *resolvedAreas,
    const uint32_t *resolvedValid,
    const uint32_t *resolvedOffsets,
    uint32_t overlapCount,
    uint32_t *outFaceA,
    uint32_t *outFragmentA,
    uint32_t *outFaceB,
    uint32_t *outFragmentB,
    double *outAreas) {
  const uint32_t k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= overlapCount) return;
  if (resolvedValid[k] == 0) return;

  const uint32_t outIdx = resolvedOffsets[k];
  const CompactContactOverlap &cand = compactOverlaps[k];
  outFaceA[outIdx] = cand.faceA;
  outFragmentA[outIdx] = cand.fragmentA;
  outFaceB[outIdx] = cand.faceB;
  outFragmentB[outIdx] = cand.fragmentB;
  outAreas[outIdx] = resolvedAreas[k];
}

static __device__ inline uint32_t contactFaceSide(
    const FragmentFaceGpu &face,
    uint32_t fragment) {
  if (face.fragmentA == fragment) return 0u;
  if (face.fragmentB == fragment) return 1u;
  return InvalidId;
}

static __global__ void validateContactIncidenceKernel(
    uint32_t couplingCount,
    const uint32_t *faceA,
    const uint32_t *fragmentA,
    const uint32_t *faceB,
    const uint32_t *fragmentB,
    const double *areas,
    const FragmentFaceGpu *faces,
    uint32_t faceCount,
    double *coverage,
    uint32_t *error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= couplingCount) return;
  const uint32_t couplingFaceA = faceA[index];
  const uint32_t couplingFaceB = faceB[index];
  const double couplingArea = areas[index];
  if (couplingFaceA >= faceCount || couplingFaceB >= faceCount ||
      couplingFaceA == couplingFaceB ||
      !(couplingArea > 0.0) || !isfinite(couplingArea)) {
    reportContactRegionError(error, index);
    return;
  }
  const uint32_t sideA =
      contactFaceSide(faces[couplingFaceA], fragmentA[index]);
  const uint32_t sideB =
      contactFaceSide(faces[couplingFaceB], fragmentB[index]);
  if (sideA == InvalidId || sideB == InvalidId) {
    reportContactRegionError(error, index);
    return;
  }
  atomicAdd(&coverage[couplingFaceA * 2u + sideA], couplingArea);
  atomicAdd(&coverage[couplingFaceB * 2u + sideB], couplingArea);
}

static __global__ void validateContactCoverageKernel(
    uint32_t faceCount,
    const FragmentFaceGpu *faces,
    const double *coverage,
    double relativeTolerance,
    uint32_t *error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= faceCount * 2u) return;
  const double covered = coverage[index];
  if (covered <= 0.0) return;
  const uint32_t face = index / 2u;
  const uint32_t side = index - face * 2u;
  const double area = faces[face].area;
  if (!(area > 0.0) || !isfinite(area) ||
      covered > area * (1.0 + relativeTolerance)) {
    reportContactRegionError(error, face);
  }
}

static const char *contactReasonName(uint32_t reason) {
  switch (reason) {
    case ContactResolved: return "resolved";
    case ContactInitialClipCapacity: return "initial clip capacity";
    case ContactPenetrationClipCapacity: return "penetration clip capacity";
    case ContactRangeClipCapacity: return "range clip capacity";
    case ContactNonFiniteArea: return "non-finite area";
    case ContactMortarVertexCapacity: return "mortar vertex capacity";
    case ContactMortarProjection: return "mortar projection";
    case ContactMortarNonFiniteArea: return "mortar non-finite area";
    case ContactMortarPieceCapacity: return "mortar piece capacity";
  }
  return "unknown";
}

static bool reportContactError(const cudaUtils::CudaBuffer<uint64_t> &errorRecord, cudaStream_t stream, const char *stage) {
  uint64_t record = 0;
  if (!rvdHost::readAt(record, errorRecord.get(), 0, stream, "read contact error")) {
    return true;
  }
  if (record == UINT64_MAX) return false;
  std::cerr << "[RVDContact] unresolved " << stage << " " << uint32_t(record >> 32) << ": " << contactReasonName(uint32_t(record)) << std::endl;
  return true;
}

static uint64_t contactTotal(const uint32_t *counts, size_t count, cudaStream_t stream) {
  return thrust::reduce(
      thrust::cuda::par.on(stream),
      thrust::device_ptr<const uint32_t>(counts),
      thrust::device_ptr<const uint32_t>(counts) + count,
      uint64_t(0),
      thrust::plus<uint64_t>());
}

static bool contactIndexRangeFits(uint64_t total, const char *label) {
  if (total < uint64_t(std::numeric_limits<int>::max())) return true;
  std::cerr << "[RVDContact] " << label << " " << total
            << " exceeds supported index range" << std::endl;
  return false;
}

static bool checkedExclusiveSum(
    const uint32_t *counts,
    uint32_t *offsets,
    uint32_t count,
    cudaUtils::CudaBuffer<uint8_t> &scratch,
    cudaStream_t stream,
    const char *label) {
  if (!contactIndexRangeFits(contactTotal(counts, count, stream), label)) {
    return false;
  }
  return rvdHost::exclusiveSum(
      counts, offsets, int(count) + 1, scratch, stream);
}

static bool clearIndexedError(
    uint32_t *error,
    cudaStream_t stream,
    const char *label) {
  return cudaUtils::cudaCheck(
             cudaMemsetAsync(error, 0, sizeof(uint32_t), stream), label) &&
         cudaUtils::cudaCheck(
             cudaMemsetAsync(error + 1, 0xFF, sizeof(uint32_t), stream), label);
}

static bool readIndexedError(
    uint32_t (&host)[2],
    const uint32_t *device,
    cudaStream_t stream,
    const char *label) {
  return rvdHost::copyToHostAsync(host, device, 2, stream, label) &&
         rvdHost::synchronize(stream, label);
}

static double computeDryContactGapTolerance(const BaseCellDomain &baseDomain) {
  float coordScale = glm::length(baseDomain.domainMax - baseDomain.domainMin);
  if (!(coordScale > 0.0f) || !std::isfinite(coordScale)) coordScale = 1.0f;
  return std::max(
      64.0 * double(FLT_EPSILON) * double(coordScale),
      256.0 * DBL_EPSILON * double(coordScale));
}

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
    cudaStream_t stream) {
  outFaceA.reset();
  outFragmentA.reset();
  outFaceB.reset();
  outFragmentB.reset();
  outAreas.reset();
  outCount = 0;
  if (surfacePartition.regionCount == 0u) return true;
  if (!(contactRange > 0.0) || !std::isfinite(contactRange)) {
    std::cerr << "[RVDContact] invalid contactRange=" << contactRange << std::endl;
    return false;
  }

  const double numerical = computeDryContactGapTolerance(baseDomain);
  const double tolerance = std::max(contactRange, numerical);

  const uint32_t compactRegionCount = surfacePartition.regionCount;
  if (surfacePartition.outputs.size() != compactRegionCount ||
      surfacePartition.vertices.size() < surfacePartition.vertexCount) {
    std::cerr << "[RVDContact] device surface regions are incomplete" << std::endl;
    return false;
  }
  cudaUtils::CudaBuffer<DeviceContactRegion> deviceRegions;
  cudaUtils::CudaBuffer<uint32_t> regionValidFlags;
  cudaUtils::CudaBuffer<uint32_t> regionValidOffsets;
  cudaUtils::CudaBuffer<uint32_t> regionError;
  if (!deviceRegions.allocate(compactRegionCount) ||
      !regionValidFlags.allocate(compactRegionCount) ||
      !regionValidOffsets.allocate(size_t(compactRegionCount) + 1u) ||
      !regionError.allocate(2u) ||
      !clearIndexedError(regionError.get(), stream, "clear contact region error")) {
    return false;
  }
  if (compactRegionCount > 0u) {
    buildContactRegionsKernel<<<
        rvdHost::blockCount(compactRegionCount), rvdHost::BlockSize, 0, stream>>>(
        surfacePartition.outputs.get(), compactRegionCount,
        surfacePartition.vertices.get(), surfacePartition.vertexCount,
        originalBaseRegionCount, oldFaceToNew, oldFaceCount,
        compactFaces, compactFaceCount, fragmentOwnerModelIds, fragmentCount,
        deviceRegions.get(), regionValidFlags.get(), regionError.get());
  }
  uint32_t hostRegionError[2] = {0u, InvalidId};
  if (!rvdHost::checkLaunch("launch contact region construction") ||
      !readIndexedError(hostRegionError, regionError.get(), stream, "read contact region error")) {
    return false;
  }
  if (hostRegionError[0] != 0u) {
    std::cerr << "[RVDContact] invalid surface region=" << hostRegionError[1]
              << std::endl;
    return false;
  }
  cudaUtils::CudaBuffer<uint8_t> regionScanScratch;
  if (compactRegionCount > 0u &&
      !rvdHost::exclusiveSum(
          regionValidFlags.get(), regionValidOffsets.get(),
          int(compactRegionCount), regionScanScratch, stream)) {
    return false;
  }
  uint32_t validRegionCount = 0u;
  if (compactRegionCount > 0u &&
      !rvdHost::readLastExclusiveScanTotal(
          regionValidFlags.get(), regionValidOffsets.get(),
          compactRegionCount, stream, validRegionCount,
          "read valid contact region count")) {
    return false;
  }
  if (validRegionCount == 0u) return true;
  cudaUtils::CudaBuffer<DeviceContactRegion> compactRegions;
  if (!compactRegions.allocate(validRegionCount)) return false;
  scatterContactRegionsKernel<<<
      rvdHost::blockCount(compactRegionCount), rvdHost::BlockSize, 0, stream>>>(
      compactRegionCount, deviceRegions.get(), regionValidFlags.get(),
      regionValidOffsets.get(), compactRegions.get());
  if (!rvdHost::checkLaunch("launch scatterContactRegionsKernel")) return false;
  deviceRegions = std::move(compactRegions);
  cudaUtils::CudaBuffer<uint64_t> devicePairKeys;
  uint32_t uniquePairCount = 0;
  {
    cudaUtils::CudaBuffer<spatialHash::Aabb> deviceAabbs;
    if (!deviceAabbs.allocate(validRegionCount)) return false;
    buildContactAabbsKernel<<<
        rvdHost::blockCount(validRegionCount), rvdHost::BlockSize, 0, stream>>>(
        deviceRegions.get(), validRegionCount, deviceAabbs.get());
    if (!rvdHost::checkLaunch("launch buildContactAabbsKernel")) return false;
    if (!spatialHash::buildPairs(
            deviceAabbs.get(), validRegionCount, tolerance, true,
            devicePairKeys, uniquePairCount, stream)) {
      return false;
    }
  }
  if (uniquePairCount == 0) return true;

  cudaUtils::CudaBuffer<uint32_t> deviceOverflow;
  cudaUtils::CudaBuffer<uint64_t> deviceContactError;
  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!deviceOverflow.allocate(1) || !deviceContactError.allocate(1)) {
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> deviceScratchCapacities;
  cudaUtils::CudaBuffer<uint32_t> deviceScratchOffsets;
  if (!deviceScratchCapacities.allocate(size_t(uniquePairCount) + 1) ||
      !deviceScratchOffsets.allocate(size_t(uniquePairCount) + 1) ||
      !rvdHost::zero(deviceScratchCapacities.get() + uniquePairCount, sizeof(uint32_t), stream, "clear contact scratch capacity tail") ||
      !rvdHost::zero(deviceOverflow.get(), sizeof(uint32_t), stream, "clear contact scratch overflow")) {
    return false;
  }
  countPairScratchCapacitiesKernel<<<
      rvdHost::blockCount(uniquePairCount), rvdHost::BlockSize, 0, stream>>>(
      devicePairKeys.get(), uniquePairCount, deviceRegions.get(),
      deviceScratchCapacities.get(), deviceOverflow.get());
  if (!rvdHost::checkLaunch("launch countPairScratchCapacitiesKernel")) return false;
  if (!checkedExclusiveSum(
          deviceScratchCapacities.get(), deviceScratchOffsets.get(),
          uniquePairCount, scanScratch, stream, "contact scratch units")) {
    return false;
  }
  uint32_t scratchOverflow = 0, scratchUnits = 0;
  if (!rvdHost::copyToHostAsync(&scratchOverflow, deviceOverflow.get(), 1, stream,"read contact scratch overflow") ||
      !rvdHost::copyToHostAsync(&scratchUnits, deviceScratchOffsets.get() + uniquePairCount, 1, stream,"read contact scratch units") ||
      !rvdHost::synchronize(stream, "read contact scratch layout")) {
    return false;
  }
  if (scratchOverflow != 0) {
    std::cerr << "[RVDContact] contact scratch capacity overflow" << std::endl;
    return false;
  }

  cudaUtils::CudaBuffer<double2> deviceScratch;
  cudaUtils::CudaBuffer<RawCandidateOverlap> deviceRawCandidates;
  cudaUtils::CudaBuffer<uint32_t> deviceCandidateValid;
  cudaUtils::CudaBuffer<uint32_t> deviceCompactOffsets;
  const size_t scratchElementCount = size_t(scratchUnits) * 2;
  if (!deviceScratch.allocate(scratchElementCount) ||
      !deviceRawCandidates.allocate(uniquePairCount) ||
      !deviceCandidateValid.allocate(size_t(uniquePairCount) + 1) ||
      !deviceCompactOffsets.allocate(size_t(uniquePairCount) + 1) ||
      !rvdHost::zero(deviceCandidateValid.get() + uniquePairCount, sizeof(uint32_t), stream, "clear candidate valid tail") ||
      !rvdHost::fill(deviceContactError.get(), 0xFF, sizeof(uint64_t), stream, "clear contact candidate error")) {
    return false;
  }
  clipContactCandidatesKernel<<<
      rvdHost::blockCount(uniquePairCount, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      devicePairKeys.get(), uniquePairCount, deviceRegions.get(),
      surfacePartition.vertices.get(), deviceScratchOffsets.get(), deviceScratch.get(),
      contactRange, numerical, deviceRawCandidates.get(),
      deviceCandidateValid.get(), deviceContactError.get());
  if (!rvdHost::checkLaunch("launch clipContactCandidatesKernel")) return false;
  if (reportContactError(deviceContactError, stream, "contact candidate")) {
    return false;
  }

  if (!rvdHost::exclusiveSum(deviceCandidateValid.get(), deviceCompactOffsets.get(), int(uniquePairCount + 1), scanScratch, stream)) {
    return false;
  }

  uint32_t acceptedOverlapCount = 0;
  if (!rvdHost::readAt(acceptedOverlapCount, deviceCompactOffsets.get(), uniquePairCount, stream, "read accepted overlap count")) {
    return false;
  }

  if (acceptedOverlapCount == 0) return true;

  // gather candidate vertex counts
  cudaUtils::CudaBuffer<uint32_t> deviceAcceptedVertexCounts;
  cudaUtils::CudaBuffer<uint32_t> deviceAcceptedVertexOffsets;
  if (!deviceAcceptedVertexCounts.allocate(acceptedOverlapCount + 1) ||
      !deviceAcceptedVertexOffsets.allocate(acceptedOverlapCount + 1) ||
      !rvdHost::zero(
          deviceAcceptedVertexCounts.get() + acceptedOverlapCount, sizeof(uint32_t), stream,
          "clear accepted vertex count tail")) {
    return false;
  }
  gatherAcceptedVertexCountsKernel<<<
      rvdHost::blockCount(uniquePairCount, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      uniquePairCount, deviceCandidateValid.get(),
      deviceCompactOffsets.get(), deviceRawCandidates.get(),
      deviceAcceptedVertexCounts.get());
  if (!rvdHost::checkLaunch("launch gatherAcceptedVertexCountsKernel")) return false;
  if (!checkedExclusiveSum(
          deviceAcceptedVertexCounts.get(), deviceAcceptedVertexOffsets.get(),
          acceptedOverlapCount, scanScratch, stream, "contact vertices")) {
    return false;
  }

  uint32_t totalCompactVertices = 0;
  if (!rvdHost::readAt(
          totalCompactVertices, deviceAcceptedVertexOffsets.get(), acceptedOverlapCount,
          stream, "read total compact vertices")) {
    return false;
  }

  cudaUtils::CudaBuffer<CompactContactOverlap> deviceCompactOverlaps;
  cudaUtils::CudaBuffer<double2> deviceCompactVertices;
  if (!deviceCompactOverlaps.allocate(acceptedOverlapCount) ||
      !deviceCompactVertices.allocate(totalCompactVertices)) {
    return false;
  }

  compactAcceptedOverlapsKernel<<<
      rvdHost::blockCount(uniquePairCount, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      devicePairKeys.get(), uniquePairCount, deviceRegions.get(),
      deviceRawCandidates.get(), deviceScratch.get(),
      deviceCandidateValid.get(), deviceCompactOffsets.get(),
      deviceAcceptedVertexOffsets.get(),
      deviceCompactOverlaps.get(), deviceCompactVertices.get());
  if (!rvdHost::checkLaunch("launch compactAcceptedOverlapsKernel")) return false;

  if (!contactIndexRangeFits(
          uint64_t(acceptedOverlapCount) * 2u, "contact face instances")) {
    return false;
  }
  const uint32_t instanceCount = acceptedOverlapCount * 2;
  cudaUtils::CudaBuffer<uint32_t> deviceInstanceRegionIds;
  cudaUtils::CudaBuffer<uint32_t> deviceInstanceCandData;
  cudaUtils::CudaBuffer<uint32_t> deviceSortedRegionIds;
  cudaUtils::CudaBuffer<uint32_t> deviceSortedCandData;

  if (!deviceInstanceRegionIds.allocate(instanceCount) ||
      !deviceInstanceCandData.allocate(instanceCount) ||
      !deviceSortedRegionIds.allocate(instanceCount) ||
      !deviceSortedCandData.allocate(instanceCount)) {
    return false;
  }

  emitCandidateInstancesKernel<<<
      rvdHost::blockCount(acceptedOverlapCount, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      deviceCompactOverlaps.get(), acceptedOverlapCount,
      deviceInstanceRegionIds.get(), deviceInstanceCandData.get());
  if (!rvdHost::checkLaunch("launch emitCandidateInstancesKernel")) return false;

  if (!rvdHost::sortPairs(
          deviceInstanceRegionIds.get(), deviceSortedRegionIds.get(),
          deviceInstanceCandData.get(), deviceSortedCandData.get(),
          int(instanceCount), scanScratch, stream)) {
    return false;
  }

  // resolve mortar couplings
  cudaUtils::CudaBuffer<double> deviceResolvedAreas;
  cudaUtils::CudaBuffer<uint32_t> deviceResolvedValid;
  cudaUtils::CudaBuffer<uint32_t> deviceResolvedOffsets;
  if (!deviceResolvedAreas.allocate(acceptedOverlapCount) ||
      !deviceResolvedValid.allocate(acceptedOverlapCount + 1) ||
      !deviceResolvedOffsets.allocate(acceptedOverlapCount + 1) ||
      !rvdHost::zero(
          deviceResolvedValid.get() + acceptedOverlapCount, sizeof(uint32_t), stream,
          "clear resolved valid tail") ||
      !rvdHost::fill(deviceContactError.get(), 0xFF, sizeof(uint64_t), stream, "clear contact mortar error")) {
    return false;
  }

  const uint32_t scratchCandidateCount = std::min(acceptedOverlapCount, MortarChunkSize);
  cudaUtils::CudaBuffer<LocalPolygon> deviceMortarScratch;
  if (!deviceMortarScratch.allocate(size_t(scratchCandidateCount) * (2 * MaxPieces))) {
    return false;
  }

  const RegionCandidateIndex candidateIndex{
      deviceSortedRegionIds.get(), deviceSortedCandData.get(), instanceCount};
  for (uint32_t chunkOffset = 0; chunkOffset < acceptedOverlapCount; chunkOffset += MortarChunkSize) {
    const uint32_t chunkCount = std::min(MortarChunkSize, acceptedOverlapCount - chunkOffset);
    resolveMortarCouplingsKernel<<<
        rvdHost::blockCount(chunkCount, rvdHost::BlockSize),
        rvdHost::BlockSize, 0, stream>>>(
        deviceCompactOverlaps.get(), deviceCompactVertices.get(),
        chunkOffset, chunkCount,
        deviceRegions.get(), candidateIndex, numerical,
        deviceMortarScratch.get(),
        deviceResolvedAreas.get(), deviceResolvedValid.get(),
        deviceContactError.get());
    if (!rvdHost::checkLaunch("launch resolveMortarCouplingsKernel")) return false;
  }
  if (reportContactError(deviceContactError, stream, "contact mortar")) {
    return false;
  }

  if (!rvdHost::exclusiveSum(
          deviceResolvedValid.get(), deviceResolvedOffsets.get(),
          int(acceptedOverlapCount + 1), scanScratch, stream)) {
    return false;
  }

  uint32_t finalCouplingCount = 0;
  if (!rvdHost::readAt(finalCouplingCount, deviceResolvedOffsets.get(), acceptedOverlapCount, stream, "read final coupling count")) {
    return false;
  }

  if (finalCouplingCount == 0) return true;

  if (!outFaceA.allocate(finalCouplingCount) ||
      !outFragmentA.allocate(finalCouplingCount) ||
      !outFaceB.allocate(finalCouplingCount) ||
      !outFragmentB.allocate(finalCouplingCount) ||
      !outAreas.allocate(finalCouplingCount)) {
    return false;
  }
  emitFinalCouplingsKernel<<<
      rvdHost::blockCount(acceptedOverlapCount, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      deviceCompactOverlaps.get(), deviceResolvedAreas.get(),
      deviceResolvedValid.get(), deviceResolvedOffsets.get(),
      acceptedOverlapCount, outFaceA.get(), outFragmentA.get(),
      outFaceB.get(), outFragmentB.get(), outAreas.get());
  if (!rvdHost::checkLaunch("launch emitFinalCouplingsKernel")) return false;
  outCount = finalCouplingCount;

  cudaUtils::CudaBuffer<double> coverage;
  cudaUtils::CudaBuffer<uint32_t> validationError;
  if (!coverage.allocate(size_t(compactFaceCount) * 2u) ||
      !validationError.allocate(2u) ||
      !rvdHost::zero(
          coverage.get(), size_t(compactFaceCount) * 2u * sizeof(double), stream,
          "clear contact coverage") ||
      !clearIndexedError(validationError.get(), stream, "clear contact validation error")) {
    return false;
  }
  validateContactIncidenceKernel<<<
      rvdHost::blockCount(finalCouplingCount, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      finalCouplingCount, outFaceA.get(), outFragmentA.get(), outFaceB.get(),
      outFragmentB.get(), outAreas.get(), compactFaces, compactFaceCount,
      coverage.get(), validationError.get());
  validateContactCoverageKernel<<<
      rvdHost::blockCount(compactFaceCount * 2u, rvdHost::BlockSize),
      rvdHost::BlockSize, 0, stream>>>(
      compactFaceCount, compactFaces, coverage.get(), 0.01,
      validationError.get());
  uint32_t hostValidationError[2] = {0u, InvalidId};
  if (!rvdHost::checkLaunch("launch contact validation") ||
      !readIndexedError(hostValidationError, validationError.get(), stream, "read contact validation error")) {
    return false;
  }
  if (hostValidationError[0] != 0u) {
    std::cerr << "[RVDContact] contact validation failed id="
              << hostValidationError[1] << std::endl;
    return false;
  }

  return true;
}

} // namespace voronoi