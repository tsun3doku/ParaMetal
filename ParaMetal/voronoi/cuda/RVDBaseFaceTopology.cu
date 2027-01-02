#include "RVDBaseFaceTopology.hpp"
#include "ConvexCell.cuh"
#include "RVDHostUtils.cuh"

#include <thrust/sort.h>
#include <thrust/execution_policy.h>
#include <thrust/device_ptr.h>

#include <cfloat>
#include <cmath>
#include <iostream>

namespace voronoi {

namespace {

using rvdHost::blockCount;

__device__ inline void reportTopologyError(
    RvdPackedError *packedError,
    BaseFaceTopologyError error,
    uint32_t cell) {
  rvdReportError(packedError, uint32_t(error), cell);
}

__global__ void classifyAndVerifyBasePlanesKernel(
    DeviceBaseCells baseCells,
    const uint32_t *cellPlaneOffsets,
    uint32_t cellCount,
    double invBaseAreaScale,
    uint32_t *faceFlags,
    uint32_t *reciprocalSlots,
    RvdPackedError *packedError) {
  const uint32_t cellA = blockIdx.x * blockDim.x + threadIdx.x;
  if (cellA >= cellCount) return;

  const BaseCellArrays cellStateA = resolveBaseCell(baseCells, cellA);
  const uint32_t countA = cellStateA.planeCount;
  const uint32_t offsetA = cellPlaneOffsets[cellA];

  for (uint32_t localPlaneA = 0; localPlaneA < countA; ++localPlaneA) {
    const uint32_t slotA = offsetA + localPlaneA;
    faceFlags[slotA] = 0;
    reciprocalSlots[slotA] = InvalidId;

    const int tagA = cellStateA.planeNeighborIds[localPlaneA];
    const double canonicalAreaA = double(cellStateA.planeAreas[localPlaneA]);
    const double areaA = canonicalAreaA * invBaseAreaScale;

    if (!isfinite(areaA) || areaA < 0.0) {
      reportTopologyError(packedError, BaseFaceTopologyError::NonFiniteArea, cellA);
      return;
    }

    if (tagA < 0) {
      const int domainFace = rvdDevice::domainFaceFromTag(tagA);
      if (domainFace < 0 || domainFace >= 6) {
        reportTopologyError(packedError, BaseFaceTopologyError::InvalidDomainFace, cellA);
        return;
      }

      if (areaA > 0.0) {
        faceFlags[slotA] = 1;
        reciprocalSlots[slotA] = InvalidId;
      }
      continue;
    }

    const uint32_t cellB = uint32_t(tagA);
    if (cellB >= cellCount || cellB == cellA) {
      reportTopologyError(packedError, BaseFaceTopologyError::InvalidNeighborCell, cellA);
      return;
    }

    const BaseCellArrays cellStateB = resolveBaseCell(baseCells, cellB);
    const uint32_t countB = cellStateB.planeCount;
    const uint32_t offsetB = cellPlaneOffsets[cellB];
    const double4 planeA = cellStateA.planes[localPlaneA];

    uint32_t localPlaneB = InvalidId;
    for (uint32_t p = 0; p < countB; ++p) {
      if (cellStateB.planeNeighborIds[p] == int(cellA)) {
        localPlaneB = p;
        break;
      }
    }

    if (localPlaneB == InvalidId) {
      if (areaA == 0.0) continue;
      reportTopologyError(packedError, BaseFaceTopologyError::MissingReciprocal, cellA);
      return;
    }

    const double canonicalAreaB = double(cellStateB.planeAreas[localPlaneB]);
    const double areaB = canonicalAreaB * invBaseAreaScale;
    const double4 planeB = cellStateB.planes[localPlaneB];

    if (!isfinite(areaB) || areaB < 0.0) {
      reportTopologyError(packedError, BaseFaceTopologyError::NonFiniteReciprocalArea, cellA);
      return;
    }

    const bool activeA = areaA > 0.0;
    const bool activeB = areaB > 0.0;

    if (!activeA && !activeB) continue;

    if (activeA != activeB) {
      reportTopologyError(packedError, BaseFaceTopologyError::NonReciprocalActivity, cellA);
      return;
    }

    const double lengthA = sqrt(
        planeA.x * planeA.x + planeA.y * planeA.y + planeA.z * planeA.z);
    const double lengthB = sqrt(
        planeB.x * planeB.x + planeB.y * planeB.y + planeB.z * planeB.z);
    if (!(lengthA > 0.0) || !(lengthB > 0.0) ||
        !isfinite(lengthA) || !isfinite(lengthB)) {
      reportTopologyError(packedError, BaseFaceTopologyError::InvalidFaceMeasure, cellA);
      return;
    }
    const double dotN =
        (planeA.x * planeB.x + planeA.y * planeB.y + planeA.z * planeB.z) /
        (lengthA * lengthB);
    if (dotN > -0.9999) {
      reportTopologyError(packedError, BaseFaceTopologyError::NormalNotAntiparallel, cellA);
      return;
    }

    const double offsetSum = planeA.w / lengthA + planeB.w / lengthB;
    const double offsetTol = 1e-8 * double(cudaGeometry::CanonicalDomainSize);
    if (fabs(offsetSum) > offsetTol) {
      reportTopologyError(packedError, BaseFaceTopologyError::OffsetMismatch, cellA);
      return;
    }

    const uint32_t slotB = offsetB + localPlaneB;
    if (cellA < cellB) {
      faceFlags[slotA] = 1;
      reciprocalSlots[slotA] = slotB;
    }
  }
}

__global__ void emitBaseFacesKernel(
    DeviceBaseCells baseCells,
    const uint32_t *cellPlaneOffsets,
    const uint32_t *faceFlags,
    const uint32_t *faceOffsets,
    const uint32_t *reciprocalSlots,
    uint32_t cellCount,
    BaseFace *outBaseFaces) {
  const uint32_t cellA = blockIdx.x * blockDim.x + threadIdx.x;
  if (cellA >= cellCount) return;

  const BaseCellArrays cellStateA = resolveBaseCell(baseCells, cellA);
  const uint32_t countA = cellStateA.planeCount;
  const uint32_t offsetA = cellPlaneOffsets[cellA];

  for (uint32_t localPlaneA = 0; localPlaneA < countA; ++localPlaneA) {
    const uint32_t slotA = offsetA + localPlaneA;
    if (faceFlags[slotA] != 1) continue;

    const uint32_t dstIdx = faceOffsets[slotA];
    const uint32_t slotB = reciprocalSlots[slotA];
    const int tagA = cellStateA.planeNeighborIds[localPlaneA];
    const uint32_t cellB = (tagA >= 0) ? uint32_t(tagA) : InvalidId;
    const int domainIndex = rvdDevice::domainFaceFromTag(tagA);
    const uint32_t domainFace = (domainIndex >= 0) ? uint32_t(domainIndex) : InvalidId;

    BaseFace face{};
    face.cellA = cellA;
    face.cellB = cellB;
    face.slotA = slotA;
    face.slotB = slotB;
    face.domainFace = domainFace;
    outBaseFaces[dstIdx] = face;
  }
}

__global__ void buildBaseFaceMeasuresKernel(
    const BaseFace *baseFaces,
    uint32_t faceCount,
    DeviceBaseCells baseCells,
    const uint32_t *cellPlaneOffsets,
    const uint32_t *faceVertexOffsets,
    const double3 *faceVertices,
    BaseFaceMeasure *outMeasures,
    RvdPackedError *packedError) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId >= faceCount) return;

  BaseFaceMeasure measure{};
  const BaseFace &face = baseFaces[faceId];
  const BaseCellArrays cellA = resolveBaseCell(baseCells, face.cellA);
  const uint32_t lpA = face.slotA - cellPlaneOffsets[face.cellA];
  const uint32_t begin = faceVertexOffsets[faceId];
  const uint32_t end = faceVertexOffsets[faceId + 1u];
  const uint32_t count = end - begin;
  if (count < 3u) {
    outMeasures[faceId] = measure;
    reportTopologyError(packedError, BaseFaceTopologyError::InvalidFaceMeasure, faceId);
    return;
  }

  const double4 facePlane = cellA.planes[lpA];
  const double normalLength = sqrt(
      double(facePlane.x) * double(facePlane.x) +
      double(facePlane.y) * double(facePlane.y) +
      double(facePlane.z) * double(facePlane.z));
  if (!(normalLength > 0.0) || !isfinite(normalLength)) {
    outMeasures[faceId] = measure;
    reportTopologyError(packedError, BaseFaceTopologyError::InvalidFaceMeasure, faceId);
    return;
  }
  const double3 outward = make_double3(
      -double(facePlane.x) / normalLength,
      -double(facePlane.y) / normalLength,
      -double(facePlane.z) / normalLength);

  const double3 reference = faceVertices[begin];
  double3 areaVector = make_double3(0.0, 0.0, 0.0);
  double3 relativeMoment = make_double3(0.0, 0.0, 0.0);
  double absoluteArea = 0.0;
  for (uint32_t i = 0u; i < count; ++i) {
    const double3 a = cudaMath::sub3(faceVertices[begin + i], reference);
    const double3 b = cudaMath::sub3(
        faceVertices[begin + ((i + 1u) % count)], reference);
    const double3 spanned = cudaMath::cross3(a, b);
    const double projected = cudaMath::dot3(spanned, outward);
    areaVector = cudaMath::add3(
        areaVector, cudaMath::mul3(spanned, 0.5));
    relativeMoment = cudaMath::add3(
        relativeMoment,
        cudaMath::mul3(cudaMath::add3(a, b), projected / 6.0));
    absoluteArea += fabs(projected) * 0.5;
  }
  const double area = cudaMath::dot3(areaVector, outward);
  const double3 moment = cudaMath::add3(
      cudaMath::mul3(reference, area), relativeMoment);
  if (!(area > 0.0) || !isfinite(area) ||
      !isfinite(moment.x) || !isfinite(moment.y) ||
      !isfinite(moment.z) || !isfinite(absoluteArea)) {
    outMeasures[faceId] = measure;
    reportTopologyError(packedError, BaseFaceTopologyError::InvalidFaceMeasure, faceId);
    return;
  }

  measure.area = area;
  measure.areaError = 256.0 * DBL_EPSILON * absoluteArea;
  measure.moment = moment;
  measure.normal = outward;
  measure.valid = 1u;
  outMeasures[faceId] = measure;
}

__global__ void countBaseFacePolygonVerticesKernel(
    const BaseFace *baseFaces,
    uint32_t faceCount,
    DeviceBaseCells baseCells,
    const uint32_t *cellPlaneOffsets,
    uint32_t *vertexCounts) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId > faceCount) return;
  if (faceId == faceCount) {
    vertexCounts[faceId] = 0u;
    return;
  }

  const BaseFace &face = baseFaces[faceId];
  const BaseCellArrays cell = resolveBaseCell(baseCells, face.cellA);
  const uint32_t localPlane = face.slotA - cellPlaneOffsets[face.cellA];

  uint32_t count = 0;
  for (uint32_t v = 0; v < cell.vertexCount; ++v) {
    const uint3 triplet = cell.vertices[v];
    if (triplet.x == localPlane || triplet.y == localPlane || triplet.z == localPlane) {
      ++count;
    }
  }
  vertexCounts[faceId] = count;
}

__device__ inline bool vertexOnPlane(
    uint3 triplet,
    uint32_t localPlane) {
  return triplet.x == localPlane ||
         triplet.y == localPlane ||
         triplet.z == localPlane;
}

constexpr uint32_t MaxFaceLoopVertices = RVDOverflowVertexCount;

__device__ inline bool buildFaceLoop(
    const BaseCellArrays &cell,
    uint32_t localPlane,
    uint32_t cellVertexOffset,
    const uint32_t *cellVertexIds,
    uint32_t *loop,
    uint32_t capacity,
    uint32_t &count) {
  count = 0u;
  if (cell.planeCount == 0u ||
      cell.planeCount > RVDOverflowPlaneCount ||
      localPlane >= cell.planeCount ||
      capacity == 0u) {
    return false;
  }
  uint32_t boundaryNext[RVDOverflowPlaneCount];
  for (uint32_t p = 0u; p < cell.planeCount; ++p) {
    boundaryNext[p] = 0u;
  }

  int startVertex = -1;
  uint32_t lowestId = InvalidId;
  uint32_t faceVertexCount = 0u;
  for (int v = 0; v < cell.vertexCount; ++v) {
    const uint3 triplet = cell.vertices[v];
    if (!vertexOnPlane(triplet, localPlane)) continue;
    if (triplet.x >= cell.planeCount || triplet.y >= cell.planeCount ||
        triplet.z >= cell.planeCount ||
        triplet.x == triplet.y || triplet.x == triplet.z ||
        triplet.y == triplet.z) {
      return false;
    }
    const uint32_t id = cellVertexIds[cellVertexOffset + uint32_t(v)];
    if (id < lowestId) {
      lowestId = id;
      startVertex = v;
    }
    ++faceVertexCount;
    const uint32_t planes[3] = {triplet.x, triplet.y, triplet.z};
    for (uint32_t k = 0u; k < 3u; ++k) {
      const uint32_t edge = planes[k];
      if (edge == localPlane) continue;
      if (!rvdDevice::registerFaceEdge(
              boundaryNext[edge], uint32_t(v))) {
        return false;
      }
    }
  }
  if (faceVertexCount < 3u || faceVertexCount > capacity || startVertex < 0) {
    return false;
  }

  rvdDevice::ConvexCell view{};
  view.planes = const_cast<double4 *>(cell.planes);
  view.boundaryNext = boundaryNext;
  view.planeCount = int(cell.planeCount);

  const uint3 startTriplet = cell.vertices[startVertex];
  const uint32_t startEdge = startTriplet.x != localPlane
      ? startTriplet.x
      : (startTriplet.y != localPlane ? startTriplet.y : startTriplet.z);
  if (startEdge == InvalidId || startEdge == localPlane) return false;
  int currentVertex = rvdDevice::findFaceEdgeNeighbor(
      view, startEdge, startVertex);
  if (currentVertex < 0) return false;

  const double3 reference = view.vertexPosition(startTriplet);
  double3 previousRelative = make_double3(0.0, 0.0, 0.0);
  double3 areaVector = make_double3(0.0, 0.0, 0.0);
  loop[0] = lowestId;
  count = 1u;
  uint32_t incomingEdge = startEdge;
  while (currentVertex != startVertex) {
    if (count >= capacity || count >= faceVertexCount) return false;
    const uint32_t id = cellVertexIds[cellVertexOffset + uint32_t(currentVertex)];
    for (uint32_t i = 0u; i < count; ++i) {
      if (loop[i] == id) return false;
    }
    const double3 position = view.vertexPosition(cell.vertices[currentVertex]);
    const double3 relative = cudaMath::sub3(position, reference);
    areaVector = cudaMath::add3(
        areaVector, cudaMath::cross3(previousRelative, relative));
    previousRelative = relative;
    loop[count++] = id;

    const uint3 currentTriplet = cell.vertices[currentVertex];
    const uint32_t outgoingEdge = rvdDevice::otherFacePlane(
        currentTriplet, localPlane, incomingEdge);
    if (outgoingEdge == InvalidId || outgoingEdge == localPlane) return false;
    const int nextVertex = rvdDevice::findFaceEdgeNeighbor(
        view, outgoingEdge, currentVertex);
    if (nextVertex < 0) return false;
    incomingEdge = outgoingEdge;
    currentVertex = nextVertex;
  }
  if (count != faceVertexCount) return false;

  const double4 facePlane = cell.planes[localPlane];
  const double3 outward =
      make_double3(-facePlane.x, -facePlane.y, -facePlane.z);
  const double signedArea = cudaMath::dot3(areaVector, outward);
  if (!isfinite(signedArea) || !(fabs(signedArea) > 0.0)) return false;
  if (signedArea < 0.0) {
    for (uint32_t i = 1u, j = count - 1u; i < j; ++i, --j) {
      const uint32_t temp = loop[i];
      loop[i] = loop[j];
      loop[j] = temp;
    }
  }
  return true;
}
__global__ void emitBaseFacePolygonVerticesKernel(
    const BaseFace *baseFaces,
    uint32_t faceCount,
    DeviceBaseCells baseCells,
    const uint32_t *cellPlaneOffsets,
    const uint32_t *cellVertexOffsets,
    const uint32_t *cellVertexIds,
    const double3 *uniqueVertexPositions,
    const uint32_t *faceVertexOffsets,
    double3 *outVertices,
    uint32_t *outVertexIds,
    RvdPackedError *packedError) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId >= faceCount) return;

  const BaseFace &face = baseFaces[faceId];
  const BaseCellArrays cell = resolveBaseCell(baseCells, face.cellA);
  const uint32_t localPlane = face.slotA - cellPlaneOffsets[face.cellA];
  const uint32_t cellVOffset = cellVertexOffsets[face.cellA];

  uint32_t loopA[MaxFaceLoopVertices];
  uint32_t countA = 0u;
  if (!buildFaceLoop(
          cell, localPlane, cellVOffset, cellVertexIds,
          loopA, MaxFaceLoopVertices, countA)) {
    reportTopologyError(
        packedError, BaseFaceTopologyError::FaceEdgeMismatch, faceId);
    return;
  }
  if (countA < 3u) {
    reportTopologyError(
        packedError, BaseFaceTopologyError::FaceVertexCountMismatch, faceId);
    return;
  }

  if (face.cellB != InvalidId) {
    const BaseCellArrays cellB = resolveBaseCell(baseCells, face.cellB);
    const uint32_t planeB = face.slotB - cellPlaneOffsets[face.cellB];
    const uint32_t offsetB = cellVertexOffsets[face.cellB];
    uint32_t loopB[MaxFaceLoopVertices];
    uint32_t countB = 0u;
    if (!buildFaceLoop(
            cellB, planeB, offsetB, cellVertexIds,
            loopB, MaxFaceLoopVertices, countB)) {
      reportTopologyError(
          packedError, BaseFaceTopologyError::FaceEdgeMismatch, faceId);
      return;
    }
    if (countA != countB) {
      reportTopologyError(
          packedError, BaseFaceTopologyError::FaceVertexCountMismatch, faceId);
      return;
    }
    if (loopA[0] != loopB[0]) {
      reportTopologyError(
          packedError, BaseFaceTopologyError::FaceVertexMembershipMismatch, faceId);
      return;
    }
    for (uint32_t i = 1u; i < countA; ++i) {
      if (loopA[i] != loopB[countA - i]) {
        reportTopologyError(
            packedError, BaseFaceTopologyError::FaceEdgeMismatch, faceId);
        return;
      }
    }
  }

  const uint32_t dstBegin = faceVertexOffsets[faceId];
  const uint32_t expectedCount = faceVertexOffsets[faceId + 1u] - dstBegin;
  if (countA != expectedCount) {
    reportTopologyError(
        packedError, BaseFaceTopologyError::FaceVertexCountMismatch, faceId);
    return;
  }
  for (uint32_t i = 0u; i < countA; ++i) {
    const uint32_t id = loopA[i];
    outVertices[dstBegin + i] = uniqueVertexPositions[id];
    outVertexIds[dstBegin + i] = id;
  }
}

struct ClassifiedFaces {
  cudaUtils::CudaBuffer<uint32_t> flags;
  cudaUtils::CudaBuffer<uint32_t> offsets;
  cudaUtils::CudaBuffer<uint32_t> reciprocalSlots;
  uint32_t totalFaces = 0;
};

bool classifyBasePlanes(
    const BaseCellDomain &baseDomain,
    ClassifiedFaces &classified,
    cudaStream_t stream) {
  const uint32_t cellCount = baseDomain.count;
  const uint32_t totalPlanes = baseDomain.totalPlanes;

  cudaUtils::CudaBuffer<RvdPackedError> packedError;
  if (!classified.flags.allocate(size_t(totalPlanes) + 1) ||
      !classified.offsets.allocate(size_t(totalPlanes) + 1) ||
      !classified.reciprocalSlots.allocate(totalPlanes) ||
      !packedError.allocate(1)) {
    return false;
  }

  if (!rvdHost::zero(
          classified.flags.get() + totalPlanes, sizeof(uint32_t), stream,
          "clear face flag tail") ||
      !rvdHost::zero(
          packedError.get(), sizeof(RvdPackedError), stream,
          "clear topology error")) {
    return false;
  }

  const uint32_t blocks = blockCount(cellCount);
  classifyAndVerifyBasePlanesKernel<<<blocks, rvdHost::BlockSize, 0, stream>>>(
      baseDomain.deviceView(),
      baseDomain.devCellPlaneOffsets.get(),
      cellCount,
      baseDomain.invBaseAreaScale,
      classified.flags.get(),
      classified.reciprocalSlots.get(),
      packedError.get());

  if (!rvdHost::checkLaunch("launch classifyAndVerifyBasePlanesKernel")) {
    return false;
  }

  RvdPackedError hostError = 0;
  if (!rvdHost::readPackedError(packedError, stream, hostError)) return false;
  if (hostError != 0) {
    const uint32_t errorCode = rvdErrorCode(hostError);
    const uint32_t errorCell = rvdErrorId(hostError);
    std::cerr << "[RVD-Topology-GPU] Topological defect detected: "
              << baseFaceTopologyErrorName(errorCode) << " (code=" << errorCode
              << ") on cell " << errorCell << std::endl;
    return false;
  }

  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!rvdHost::exclusiveSum(
          classified.flags.get(),
          classified.offsets.get(),
          int(totalPlanes + 1),
          scanScratch,
          stream)) {
    return false;
  }

  if (!rvdHost::readAt(
          classified.totalFaces,
          classified.offsets.get(),
          totalPlanes,
          stream,
          "read total base faces")) {
    return false;
  }
  return true;
}

bool emitBaseFaces(
    const BaseCellDomain &baseDomain,
    const ClassifiedFaces &classified,
    BaseFaceTopology &faceTopology,
    cudaStream_t stream) {
  if (classified.totalFaces == 0) return true;

  const uint32_t blocks = blockCount(baseDomain.count);
  emitBaseFacesKernel<<<blocks, rvdHost::BlockSize, 0, stream>>>(
      baseDomain.deviceView(),
      baseDomain.devCellPlaneOffsets.get(),
      classified.flags.get(),
      classified.offsets.get(),
      classified.reciprocalSlots.get(),
      baseDomain.count,
      faceTopology.devBaseFaces.get());
  return rvdHost::checkLaunch("launch emitBaseFacesKernel");
}

bool measureBaseFaces(
    const BaseCellDomain &baseDomain,
    BaseFaceTopology &faceTopology,
    cudaStream_t stream) {
  if (faceTopology.totalBaseFaces == 0) return true;

  cudaUtils::CudaBuffer<RvdPackedError> packedError;
  if (!packedError.allocate(1u) ||
      !rvdHost::zero(
          packedError.get(), sizeof(RvdPackedError), stream,
          "clear base face measure error")) {
    return false;
  }

  const uint32_t blocks = blockCount(faceTopology.totalBaseFaces);
  buildBaseFaceMeasuresKernel<<<blocks, rvdHost::BlockSize, 0, stream>>>(
      faceTopology.devBaseFaces.get(),
      faceTopology.totalBaseFaces,
      baseDomain.deviceView(),
      baseDomain.devCellPlaneOffsets.get(),
      faceTopology.devFaceVertexOffsets.get(),
      faceTopology.devFaceVertices.get(),
      faceTopology.devMeasures.get(),
      packedError.get());
  if (!rvdHost::checkLaunch("launch buildBaseFaceMeasuresKernel")) {
    return false;
  }

  RvdPackedError hostError = 0;
  if (!rvdHost::readPackedError(packedError, stream, hostError)) return false;
  if (hostError != 0) {
    const uint32_t errorCode = rvdErrorCode(hostError);
    const uint32_t errorFace = rvdErrorId(hostError);
    std::cerr << "[RVD-Topology-GPU] Face measure defect: "
              << baseFaceTopologyErrorName(errorCode) << " (code=" << errorCode
              << ") on face " << errorFace << std::endl;
    return false;
  }
  return true;
}

struct VertexKey {
  int k0;
  int k1;
  int k2;
  int k3;

  __host__ __device__ bool operator<(const VertexKey &o) const {
    if (k0 != o.k0) return k0 < o.k0;
    if (k1 != o.k1) return k1 < o.k1;
    if (k2 != o.k2) return k2 < o.k2;
    return k3 < o.k3;
  }
  __host__ __device__ bool operator==(const VertexKey &o) const {
    return k0 == o.k0 && k1 == o.k1 && k2 == o.k2 && k3 == o.k3;
  }
  __host__ __device__ bool operator!=(const VertexKey &o) const {
    return !(*this == o);
  }
};

__device__ __host__ inline void sort4(int &a, int &b, int &c, int &d) {
  if (a > b) { int t = a; a = b; b = t; }
  if (c > d) { int t = c; c = d; d = t; }
  if (a > c) { int t = a; a = c; c = t; }
  if (b > d) { int t = b; b = d; d = t; }
  if (b > c) { int t = b; b = c; c = t; }
}

__global__ void countCellVerticesKernel(
    DeviceBaseCells baseCells,
    uint32_t cellCount,
    uint32_t *vertexCounts) {
  const uint32_t cellId = blockIdx.x * blockDim.x + threadIdx.x;
  if (cellId > cellCount) return;
  if (cellId == cellCount) {
    vertexCounts[cellId] = 0;
    return;
  }
  const BaseCellArrays cell = resolveBaseCell(baseCells, cellId);
  vertexCounts[cellId] = cell.vertexCount;
}

__global__ void extractCellVertexKeysKernel(
    DeviceBaseCells baseCells,
    uint32_t cellCount,
    const uint32_t *cellVertexOffsets,
    double invBaseScale,
    double3 domainMin,
    VertexKey *outKeys,
    uint32_t *outIndices,
    double3 *outPositions) {
  const uint32_t cellId = blockIdx.x * blockDim.x + threadIdx.x;
  if (cellId >= cellCount) return;

  const BaseCellArrays cell = resolveBaseCell(baseCells, cellId);
  const uint32_t offset = cellVertexOffsets[cellId];

  rvdDevice::ConvexCell view{};
  view.planes = const_cast<double4 *>(cell.planes);
  view.planeCount = int(cell.planeCount);

  for (uint32_t v = 0; v < cell.vertexCount; ++v) {
    const uint3 triplet = cell.vertices[v];
    int e0 = int(cellId);
    int e1 = cell.planeNeighborIds[triplet.x];
    int e2 = cell.planeNeighborIds[triplet.y];
    int e3 = cell.planeNeighborIds[triplet.z];
    sort4(e0, e1, e2, e3);

    const uint32_t idx = offset + v;
    VertexKey key;
    key.k0 = e0; key.k1 = e1; key.k2 = e2; key.k3 = e3;
    outKeys[idx] = key;
    outIndices[idx] = idx;
    outPositions[idx] = cudaGeometry::canonicalToWorld(
        view.vertexPosition(triplet), domainMin, invBaseScale);
  }
}

__global__ void markVertexRunEndsKernel(
    const VertexKey *keys,
    uint32_t totalVertices,
    uint32_t *flags) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i > totalVertices) return;
  if (i == totalVertices) {
    flags[i] = 0;
    return;
  }
  flags[i] = (i + 1 == totalVertices || keys[i] != keys[i + 1]) ? 1u : 0u;
}

__global__ void recordUniquePositionsKernel(
    const uint32_t *flags,
    const uint32_t *canonicalIds,
    const uint32_t *instanceIndices,
    const double3 *initialPositions,
    uint32_t totalVertices,
    double3 *uniquePositions) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= totalVertices) return;
  if (flags[i] == 1u) {
    const uint32_t id = canonicalIds[i];
    const uint32_t instIdx = instanceIndices[i];
    uniquePositions[id] = initialPositions[instIdx];
  }
}

__global__ void assignCanonicalVerticesKernel(
    const uint32_t *canonicalIds,
    const uint32_t *instanceIndices,
    uint32_t totalVertices,
    uint32_t *cellVertexIds) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= totalVertices) return;

  const uint32_t id = canonicalIds[i];
  const uint32_t instIdx = instanceIndices[i];
  cellVertexIds[instIdx] = id;
}

bool buildCanonicalCellVertices(
    const BaseCellDomain &baseDomain,
    cudaUtils::CudaBuffer<uint32_t> &cellVertexOffsets,
    cudaUtils::CudaBuffer<uint32_t> &cellVertexIds,
    cudaUtils::CudaBuffer<double3> &uniqueVertexPositions,
    cudaStream_t stream) {
  const uint32_t cellCount = baseDomain.count;
  if (cellCount == 0) return true;

  cudaUtils::CudaBuffer<uint32_t> devCellVertexCounts;
  if (!devCellVertexCounts.allocate(size_t(cellCount) + 1) ||
      !cellVertexOffsets.allocate(size_t(cellCount) + 1)) {
    return false;
  }

  const uint32_t countBlocks = blockCount(cellCount + 1);
  countCellVerticesKernel<<<countBlocks, rvdHost::BlockSize, 0, stream>>>(
      baseDomain.deviceView(), cellCount, devCellVertexCounts.get());
  if (!rvdHost::checkLaunch("launch countCellVerticesKernel")) return false;

  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!rvdHost::exclusiveSum(
          devCellVertexCounts.get(),
          cellVertexOffsets.get(),
          int(cellCount + 1),
          scanScratch,
          stream)) {
    return false;
  }

  uint32_t totalCellVertices = 0;
  if (!rvdHost::readAt(
          totalCellVertices,
          cellVertexOffsets.get(),
          cellCount,
          stream,
          "read total cell vertices")) {
    return false;
  }
  if (totalCellVertices == 0) return true;

  if (!cellVertexIds.allocate(totalCellVertices)) {
    return false;
  }

  cudaUtils::CudaBuffer<VertexKey> devKeys;
  cudaUtils::CudaBuffer<uint32_t> devInstanceIndices;
  cudaUtils::CudaBuffer<double3> devInitialPositions;
  if (!devKeys.allocate(totalCellVertices) ||
      !devInstanceIndices.allocate(totalCellVertices) ||
      !devInitialPositions.allocate(totalCellVertices)) {
    return false;
  }

  const uint32_t extractBlocks = blockCount(cellCount);
  extractCellVertexKeysKernel<<<extractBlocks, rvdHost::BlockSize, 0, stream>>>(
      baseDomain.deviceView(),
      cellCount,
      cellVertexOffsets.get(),
      baseDomain.invBaseScale,
      make_double3(
          baseDomain.domainMin.x,
          baseDomain.domainMin.y,
          baseDomain.domainMin.z),
      devKeys.get(),
      devInstanceIndices.get(),
      devInitialPositions.get());
  if (!rvdHost::checkLaunch("launch extractCellVertexKeysKernel")) return false;

  thrust::sort_by_key(
      thrust::cuda::par.on(stream),
      thrust::device_ptr<VertexKey>(devKeys.get()),
      thrust::device_ptr<VertexKey>(devKeys.get()) + totalCellVertices,
      thrust::device_ptr<uint32_t>(devInstanceIndices.get()));

  cudaUtils::CudaBuffer<uint32_t> devFlags;
  cudaUtils::CudaBuffer<uint32_t> devScannedIds;
  if (!devFlags.allocate(size_t(totalCellVertices) + 1) ||
      !devScannedIds.allocate(size_t(totalCellVertices) + 1)) {
    return false;
  }

  const uint32_t markBlocks = blockCount(totalCellVertices + 1);
  markVertexRunEndsKernel<<<markBlocks, rvdHost::BlockSize, 0, stream>>>(
      devKeys.get(), totalCellVertices, devFlags.get());
  if (!rvdHost::checkLaunch("launch markVertexRunEndsKernel")) return false;

  if (!rvdHost::exclusiveSum(
          devFlags.get(),
          devScannedIds.get(),
          int(totalCellVertices + 1),
          scanScratch,
          stream)) {
    return false;
  }

  uint32_t totalUniqueVertices = 0;
  if (!rvdHost::readAt(
          totalUniqueVertices,
          devScannedIds.get(),
          totalCellVertices,
          stream,
          "read total unique cell vertices")) {
    return false;
  }
  if (totalUniqueVertices == 0) return true;

  cudaUtils::CudaBuffer<double3> devUniquePositions;
  if (!devUniquePositions.allocate(totalUniqueVertices)) return false;

  const uint32_t vertexBlocks = blockCount(totalCellVertices);
  recordUniquePositionsKernel<<<vertexBlocks, rvdHost::BlockSize, 0, stream>>>(
      devFlags.get(),
      devScannedIds.get(),
      devInstanceIndices.get(),
      devInitialPositions.get(),
      totalCellVertices,
      devUniquePositions.get());
  if (!rvdHost::checkLaunch("launch recordUniquePositionsKernel")) return false;

  assignCanonicalVerticesKernel<<<vertexBlocks, rvdHost::BlockSize, 0, stream>>>(
      devScannedIds.get(),
      devInstanceIndices.get(),
      totalCellVertices,
      cellVertexIds.get());
  if (!rvdHost::checkLaunch("launch assignCanonicalVerticesKernel")) return false;
  uniqueVertexPositions = std::move(devUniquePositions);
  return true;
}

bool collectFacePolygons(
    const BaseCellDomain &baseDomain,
    BaseFaceTopology &faceTopology,
    const cudaUtils::CudaBuffer<uint32_t> &cellVertexOffsets,
    const cudaUtils::CudaBuffer<uint32_t> &cellVertexIds,
    const cudaUtils::CudaBuffer<double3> &uniqueVertexPositions,
    cudaStream_t stream) {
  const uint32_t faceCount = faceTopology.totalBaseFaces;
  if (faceCount == 0) return true;

  cudaUtils::CudaBuffer<uint32_t> vertexCounts;
  if (!vertexCounts.allocate(size_t(faceCount) + 1) ||
      !faceTopology.devFaceVertexOffsets.allocate(size_t(faceCount) + 1)) {
    return false;
  }

  const uint32_t blocks = blockCount(faceCount + 1);
  countBaseFacePolygonVerticesKernel<<<blocks, rvdHost::BlockSize, 0, stream>>>(
      faceTopology.devBaseFaces.get(),
      faceCount,
      baseDomain.deviceView(),
      baseDomain.devCellPlaneOffsets.get(),
      vertexCounts.get());
  if (!rvdHost::checkLaunch("launch countBaseFacePolygonVerticesKernel")) {
    return false;
  }

  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!rvdHost::exclusiveSum(
          vertexCounts.get(),
          faceTopology.devFaceVertexOffsets.get(),
          int(faceCount + 1),
          scanScratch,
          stream)) {
    return false;
  }

  uint32_t totalVertices = 0;
  if (!rvdHost::readAt(
          totalVertices,
          faceTopology.devFaceVertexOffsets.get(),
          faceCount,
          stream,
          "read total face vertices")) {
    return false;
  }
  if (totalVertices == 0u) {
    std::cerr << "[RVD-Topology-GPU] active base faces have no polygon vertices"
              << std::endl;
    return false;
  }

  if (!faceTopology.devFaceVertices.allocate(totalVertices) ||
      !faceTopology.devFaceVertexIds.allocate(totalVertices)) return false;

  cudaUtils::CudaBuffer<RvdPackedError> packedError;
  if (!packedError.allocate(1u) ||
      !rvdHost::zero(
          packedError.get(), sizeof(RvdPackedError), stream,
          "clear face polygon error")) {
    return false;
  }

  const uint32_t faceBlocks = blockCount(faceCount);
  emitBaseFacePolygonVerticesKernel<<<faceBlocks, rvdHost::BlockSize, 0, stream>>>(
      faceTopology.devBaseFaces.get(),
      faceCount,
      baseDomain.deviceView(),
      baseDomain.devCellPlaneOffsets.get(),
      cellVertexOffsets.get(),
      cellVertexIds.get(),
      uniqueVertexPositions.get(),
      faceTopology.devFaceVertexOffsets.get(),
      faceTopology.devFaceVertices.get(),
      faceTopology.devFaceVertexIds.get(),
      packedError.get());
  if (!rvdHost::checkLaunch("launch emitBaseFacePolygonVerticesKernel")) {
    return false;
  }

  RvdPackedError hostError = 0;
  if (!rvdHost::readPackedError(packedError, stream, hostError)) return false;
  if (hostError != 0) {
    const uint32_t errorCode = rvdErrorCode(hostError);
    const uint32_t errorFace = rvdErrorId(hostError);
    std::cerr << "[RVD-Topology-GPU] Face connectivity defect: "
              << baseFaceTopologyErrorName(errorCode) << " (code=" << errorCode
              << ") on face " << errorFace << std::endl;
    return false;
  }
  return true;
}

} // namespace

bool buildBaseFaces(
    const BaseCellDomain &baseDomain,
    BaseFaceTopology &faceTopology,
    cudaStream_t stream) {
  const uint32_t cellCount = baseDomain.count;
  const uint32_t totalPlanes = baseDomain.totalPlanes;
  if (cellCount == 0 || totalPlanes == 0) {
    faceTopology.totalBaseFaces = 0;
    return true;
  }

  ClassifiedFaces classified;
  if (!classifyBasePlanes(baseDomain, classified, stream)) return false;

  faceTopology.totalBaseFaces = classified.totalFaces;
  if (!faceTopology.devBaseFaces.allocate(classified.totalFaces) ||
      !faceTopology.devMeasures.allocate(classified.totalFaces)) {
    return false;
  }

  if (!emitBaseFaces(baseDomain, classified, faceTopology, stream)) {
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> cellVertexOffsets;
  cudaUtils::CudaBuffer<uint32_t> cellVertexIds;
  cudaUtils::CudaBuffer<double3> uniqueVertexPositions;
  return buildCanonicalCellVertices(
             baseDomain, cellVertexOffsets, cellVertexIds,
             uniqueVertexPositions, stream) &&
         collectFacePolygons(
             baseDomain, faceTopology, cellVertexOffsets, cellVertexIds,
             uniqueVertexPositions, stream) &&
         measureBaseFaces(baseDomain, faceTopology, stream);
}

} // namespace voronoi
