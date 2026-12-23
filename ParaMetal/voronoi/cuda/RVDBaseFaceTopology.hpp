#pragma once

#include "RVD.hpp"
#include "RVDBaseCells.cuh"
#include "../../cuda/CudaBuffer.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace voronoi {

struct BaseFace {
  uint32_t cellA = InvalidId;      // min(cellA, cellB)
  uint32_t cellB = InvalidId;      // max(cellA, cellB), or InvalidId for domain faces
  uint32_t slotA = InvalidId;      // Plane slot on cellA
  uint32_t slotB = InvalidId;      // Plane slot on cellB (InvalidId for domain faces)
  uint32_t domainFace = InvalidId; // 0..5 for domain boundary
};

struct BaseFaceMeasure {
  double area = 0.0;
  double areaError = 0.0;
  double3 moment = make_double3(0.0, 0.0, 0.0);
  double3 normal = make_double3(0.0, 0.0, 0.0);
  uint32_t valid = 0;
};

struct FaceRegion {
  BaseFaceMeasure measure;
  uint32_t materialA = InvalidId;
  uint32_t materialB = InvalidId;
};

enum class BaseFaceTopologyError : uint32_t {
  None = 0,
  NonFiniteArea,
  InvalidDomainFace,
  InvalidNeighborCell,
  MissingReciprocal,
  NonFiniteReciprocalArea,
  NonReciprocalActivity,
  FaceVertexCountMismatch,
  FaceVertexMembershipMismatch,
  FaceEdgeMismatch,
  InvalidFaceMeasure,
  NormalNotAntiparallel,
  OffsetMismatch,
};

inline const char *baseFaceTopologyErrorName(uint32_t code) {
  switch (BaseFaceTopologyError(code)) {
  case BaseFaceTopologyError::None: return "None";
  case BaseFaceTopologyError::NonFiniteArea: return "NonFiniteArea";
  case BaseFaceTopologyError::InvalidDomainFace: return "InvalidDomainFace";
  case BaseFaceTopologyError::InvalidNeighborCell: return "InvalidNeighborCell";
  case BaseFaceTopologyError::MissingReciprocal: return "MissingReciprocal";
  case BaseFaceTopologyError::NonFiniteReciprocalArea: return "NonFiniteReciprocalArea";
  case BaseFaceTopologyError::NonReciprocalActivity: return "NonReciprocalActivity";
  case BaseFaceTopologyError::FaceVertexCountMismatch: return "FaceVertexCountMismatch";
  case BaseFaceTopologyError::FaceVertexMembershipMismatch: return "FaceVertexMembershipMismatch";
  case BaseFaceTopologyError::FaceEdgeMismatch: return "FaceEdgeMismatch";
  case BaseFaceTopologyError::InvalidFaceMeasure: return "InvalidFaceMeasure";
  case BaseFaceTopologyError::NormalNotAntiparallel: return "NormalNotAntiparallel";
  case BaseFaceTopologyError::OffsetMismatch: return "OffsetMismatch";
  default: return "Unknown";
  }
}

struct BaseFaceTopology {
  uint32_t totalBaseFaces = 0;

  cudaUtils::CudaBuffer<BaseFace> devBaseFaces;
  cudaUtils::CudaBuffer<BaseFaceMeasure> devMeasures;
  cudaUtils::CudaBuffer<uint32_t> devFaceVertexOffsets;
  cudaUtils::CudaBuffer<double3> devFaceVertices;
  cudaUtils::CudaBuffer<uint32_t> devFaceVertexIds;
  cudaUtils::CudaBuffer<uint32_t> devRegionOffsets;
  cudaUtils::CudaBuffer<FaceRegion> devRegions;
  cudaUtils::CudaBuffer<uint32_t> devRegionFace;
  cudaUtils::CudaBuffer<uint32_t> devFaceLoopOffsets;
  cudaUtils::CudaBuffer<uint32_t> devLoopVertexOffsets;
  cudaUtils::CudaBuffer<double3> devLoopVertices;
  cudaUtils::CudaBuffer<uint32_t> devLoopVertexIds;
  uint32_t loopCount = 0u;
  uint32_t loopVertexCount = 0u;
};

bool buildBaseFaces(
    const BaseCellDomain &baseDomain,
    BaseFaceTopology &faceTopology,
    cudaStream_t stream = nullptr);

} // namespace voronoi
