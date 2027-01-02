#include "RVDFaceCut.cuh"
#include "RVDHostUtils.cuh"

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/sort.h>

namespace voronoi {

static __device__ inline int faceCutKeyCompare(
    const RestrictedVertexIndices &a, const RestrictedVertexIndices &b) {
  if (a.runtimeModelId != b.runtimeModelId)
    return a.runtimeModelId < b.runtimeModelId ? -1 : 1;
  if (a.cadVertexId != b.cadVertexId)
    return a.cadVertexId < b.cadVertexId ? -1 : 1;
  if (a.cadEdgeVertexA != b.cadEdgeVertexA)
    return a.cadEdgeVertexA < b.cadEdgeVertexA ? -1 : 1;
  if (a.cadEdgeVertexB != b.cadEdgeVertexB)
    return a.cadEdgeVertexB < b.cadEdgeVertexB ? -1 : 1;
  if (a.cadTriangleId != b.cadTriangleId)
    return a.cadTriangleId < b.cadTriangleId ? -1 : 1;
  for (int i = 0; i < 4; ++i) {
    if (a.baseSites[i] != b.baseSites[i])
      return a.baseSites[i] < b.baseSites[i] ? -1 : 1;
  }
  return 0;
}

struct VertexIndexLess {
  const RestrictedVertexIndices *keys;
  __device__ bool operator()(uint32_t a, uint32_t b) const {
    const int cmp = faceCutKeyCompare(keys[a], keys[b]);
    return cmp < 0 || (cmp == 0 && a < b);
  }
};

static __global__ void assignSegmentIdsKernel(FaceBoundarySegment *segments, uint32_t segmentCount, uint32_t offset) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < segmentCount) segments[i].segmentId = offset + i;
}

static __global__ void initializeVertexIndicesKernel(
    uint32_t count, uint32_t *indices) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) indices[i] = i;
}

static __global__ void markFaceCutRunsKernel(const RestrictedVertexIndices *keys, const uint32_t *indices, uint32_t count, uint32_t *flags) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  flags[i] = (i == 0 ||
              faceCutKeyCompare(keys[indices[i]], keys[indices[i - 1u]]) != 0)
      ? 1u : 0u;
}

static __global__ void writeCanonicalCuts(
    const uint32_t *indices,
    const uint32_t *inclusiveRunIds,
    uint32_t canonicalBase,
    uint32_t count,
    uint32_t *vertexIds) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const uint32_t localId = inclusiveRunIds[i] - 1u;
  vertexIds[indices[i]] = RvdCadVertexIdBit | (canonicalBase + localId);
}

static __global__ void verifyRunIds(
    const RestrictedVertexIndices *keys,
    const uint32_t *indices,
    const uint32_t *inclusiveRunIds,
    uint32_t count,
    RvdPackedError *packedError) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0 || i >= count) return;
  const bool sameKey = faceCutKeyCompare(keys[indices[i]], keys[indices[i - 1u]]) == 0;
  const bool sameId = inclusiveRunIds[i] == inclusiveRunIds[i - 1u];
  if (sameKey != sameId) {
    rvdReportErrorOnce(packedError, uint32_t(RVDRestrictionError::InvalidFaceCutCanonicalization), indices[i]);
  }
}

static __global__ void resolveSegmentCanonicalIdsKernel(
    FaceBoundarySegment *segments,
    uint32_t segmentCount,
    uint32_t vertexCount,
    const uint32_t *vertexIds,
    RvdPackedError *packedError) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= segmentCount) return;
  FaceBoundarySegment &segment = segments[i];
  if (segment.vertexA >= vertexCount || segment.vertexB >= vertexCount) {
    rvdReportErrorOnce(packedError, uint32_t(RVDRestrictionError::InvalidFaceCutCanonicalization), i);
    return;
  }
  segment.canonicalA = vertexIds[segment.vertexA];
  segment.canonicalB = vertexIds[segment.vertexB];
}

static __global__ void verifyFaceCuts(const FaceBoundarySegment *segments, uint32_t count, uint32_t offset, RvdPackedError *packedError) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const FaceBoundarySegment &segment = segments[i];
  const bool valid =
      segment.canonicalA != InvalidId &&
      segment.canonicalB != InvalidId &&
      segment.canonicalA != segment.canonicalB &&
      segment.runtimeModelId != InvalidId &&
      segment.triangleId != InvalidId &&
      isfinite(segment.a.x) && isfinite(segment.a.y) &&
      isfinite(segment.a.z) && isfinite(segment.b.x) &&
      isfinite(segment.b.y) && isfinite(segment.b.z);
  if (!valid) {
    rvdReportErrorOnce(packedError,
        uint32_t(RVDRestrictionError::InvalidFaceCutCanonicalization),
        offset + i);
  }
}

bool canonicalizeFaceCutVertices(
    std::vector<ModelRestriction> &models,
    ModelRestriction *domainRestriction,
    cudaStream_t stream) {
  constexpr uint32_t BlockSize = 256;
  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  uint32_t segmentIdOffset = 0u;
  uint32_t canonicalBase = 0u;

  const auto canonicalizeModel = [&](ModelRestriction &model) -> bool {
    const size_t segmentCount = model.devFaceSegments.size();
    const size_t vertexCount = model.devRestrictedVertexKeys.size();
    if (segmentCount == 0 && vertexCount == 0) return true;
    if (segmentCount > 0 && vertexCount == 0) return false;
    if (segmentCount > size_t(UINT32_MAX) - segmentIdOffset) return false;
    if (vertexCount > size_t(RvdGeneratedVertexIdBit)) return false;

    cudaUtils::CudaBuffer<RvdPackedError> validationError;
    if (!validationError.allocate(1u) ||
        !rvdHost::zero(validationError.get(), sizeof(RvdPackedError), stream,
                       "clear face cut validation error")) {
      return false;
    }
    const uint32_t segmentCount32 = uint32_t(segmentCount);
    const uint32_t vertexCount32 = uint32_t(vertexCount);
    if (segmentCount32 > 0u) {
      assignSegmentIdsKernel<<<
          rvdHost::blockCount(segmentCount32, BlockSize), BlockSize, 0, stream>>>(
          model.devFaceSegments.get(), segmentCount32, segmentIdOffset);
      if (!rvdHost::checkLaunch("launch assignSegmentIdsKernel")) return false;
      segmentIdOffset += segmentCount32;
    }

    if (vertexCount32 > 0u) {
      cudaUtils::CudaBuffer<uint32_t> indices, flags, inclusiveRunIds;
      if (!indices.allocate(vertexCount32) ||
          !flags.allocate(vertexCount32) ||
          !inclusiveRunIds.allocate(vertexCount32)) {
        return false;
      }
      initializeVertexIndicesKernel<<<
          rvdHost::blockCount(vertexCount32, BlockSize), BlockSize, 0, stream>>>(
          vertexCount32, indices.get());
      if (!rvdHost::checkLaunch("launch initializeVertexIndicesKernel")) return false;

      const RestrictedVertexIndices *keys = model.devRestrictedVertexKeys.get();
      thrust::sort(
          thrust::cuda::par.on(stream),
          thrust::device_ptr<uint32_t>(indices.get()),
          thrust::device_ptr<uint32_t>(indices.get()) + vertexCount32,
          VertexIndexLess{keys});

      markFaceCutRunsKernel<<<
          rvdHost::blockCount(vertexCount32, BlockSize), BlockSize, 0, stream>>>(
          keys, indices.get(), vertexCount32, flags.get());
      if (!rvdHost::checkLaunch("launch markFaceCutRunsKernel")) return false;

      if (!rvdHost::inclusiveSum(
              flags.get(), inclusiveRunIds.get(), int(vertexCount32),
              scanScratch, stream)) {
        return false;
      }
      uint32_t uniqueCount = 0u;
      if (!rvdHost::readAt(
              uniqueCount, inclusiveRunIds.get(), vertexCount32 - 1u, stream,
              "read canonical vertex count")) {
        return false;
      }
      if (uint64_t(canonicalBase) + uniqueCount > RvdGeneratedVertexIdBit) return false;
      if (!model.devRestrictedVertexIds.allocate(vertexCount32)) return false;

      writeCanonicalCuts<<<
          rvdHost::blockCount(vertexCount32, BlockSize), BlockSize, 0, stream>>>(
          indices.get(), inclusiveRunIds.get(), canonicalBase, vertexCount32,
          model.devRestrictedVertexIds.get());
      verifyRunIds<<<
          rvdHost::blockCount(vertexCount32, BlockSize), BlockSize, 0, stream>>>(
          keys, indices.get(), inclusiveRunIds.get(), vertexCount32,
          validationError.get());
      if (!rvdHost::checkLaunch("launch write canonical vertex ids")) return false;
      canonicalBase += uniqueCount;

      if (segmentCount32 > 0u) {
        resolveSegmentCanonicalIdsKernel<<<
            rvdHost::blockCount(segmentCount32, BlockSize), BlockSize, 0, stream>>>(
            model.devFaceSegments.get(), segmentCount32, vertexCount32,
            model.devRestrictedVertexIds.get(), validationError.get());
        if (!rvdHost::checkLaunch("launch resolveSegmentCanonicalIdsKernel")) return false;
      }
    }
    if (segmentCount32 > 0u) {
      verifyFaceCuts<<<
          rvdHost::blockCount(segmentCount32, BlockSize), BlockSize, 0, stream>>>(
          model.devFaceSegments.get(), segmentCount32, 0, validationError.get());
      if (!rvdHost::checkLaunch("launch verifyFaceCuts")) return false;
    }

    RvdPackedError hostValidationError = 0;
    if (!rvdHost::readPackedError(validationError, stream, hostValidationError)) return false;
    if (hostValidationError != 0) {
      std::cerr << "[RVD] face cut validation failed code="
                << rvdErrorCode(hostValidationError)
                << " segment=" << rvdErrorId(hostValidationError) << std::endl;
      return false;
    }
    model.devRestrictedVertexKeys.reset();
    return true;
  };

  for (ModelRestriction &model : models) {
    if (!canonicalizeModel(model)) return false;
  }
  if (domainRestriction != nullptr && !canonicalizeModel(*domainRestriction)) {
    return false;
  }
  return true;
}

} // namespace voronoi
