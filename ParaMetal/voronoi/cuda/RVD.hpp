#pragma once

#include "../VoronoiConfig.hpp"
#include "../VoronoiGpuStructs.hpp"
#include "RVDGpuStructs.cuh"

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

#include "../../cuda/CudaBuffer.cuh"
#include <glm/glm.hpp>

class VulkanDevice;

namespace voronoi {

class KNNNeighbors;

constexpr uint32_t RVDRetryPlaneCount = 128;
constexpr uint32_t RVDRetryVertexCount = 128;
constexpr uint32_t RVDRetryTriangleCount = 4096;

constexpr uint32_t RVDOverflowPlaneCount = 512;
constexpr uint32_t RVDOverflowVertexCount = 512;

struct RVDConfig {
  uint32_t baseChunkSize = 8192;

  uint32_t lloydIterations = DefaultLloydIterations;
  float lloydDamping = DefaultLloydDamping;
  float lloydVolumeThresholdFraction = DefaultLloydVolumeThresholdFraction;
  float contactRange = DefaultContactRange;
};

struct ModelGeometry {
  uint32_t runtimeModelId = 0;
  const std::vector<glm::vec3> *positions = nullptr;
  const std::vector<uint32_t> *indices = nullptr;
  uint32_t voxelResolution = 128;
  const std::vector<glm::vec3> *intrinsicSurfacePositions = nullptr;
  const std::vector<uint32_t> *intrinsicLocationTypes = nullptr;
  const std::vector<uint32_t> *intrinsicElementIds = nullptr;
  const std::vector<glm::vec3> *intrinsicBaryCoords = nullptr;
};

struct RVDInput {
  const std::vector<glm::vec4> *seeds = nullptr;
  KNNNeighbors *seedSpatialIndex = nullptr;
  const ModelGeometry *domainGeometry = nullptr;
  const std::vector<ModelGeometry> *embeddedGeometries = nullptr;
};

inline constexpr uint32_t InvalidId = 0xffffffffu;
inline constexpr uint32_t UnresolvedMaterial = 0xfffffffeu;
inline constexpr uint32_t ExteriorRegionId = 0xfffffffdu;

struct RestrictedSurface {
  uint32_t cellId = 0;
  uint32_t firstVertex = 0;
  uint32_t vertexCount = 0;
  uint32_t triangleId = InvalidId;
};

enum class FaceType : uint8_t {
  Shared = 0,
  DomainBoundary = 1,
  MaterialBoundary = 2
};

enum class RVDGeometryStatus : uint32_t {
  Success,
  InvalidIndex,
  NonFiniteVertex,
  DegenerateTriangle,
  DuplicateTriangle,
  OpenBoundary,
  NonManifoldEdge,
  InconsistentOrientation,
  SelfIntersection,
  InvalidWinding
};

inline const char *rvdGeometryStatusName(RVDGeometryStatus status) {
  switch (status) {
  case RVDGeometryStatus::Success:
    return "Success";
  case RVDGeometryStatus::InvalidIndex:
    return "InvalidIndex";
  case RVDGeometryStatus::NonFiniteVertex:
    return "NonFiniteVertex";
  case RVDGeometryStatus::DegenerateTriangle:
    return "DegenerateTriangle";
  case RVDGeometryStatus::DuplicateTriangle:
    return "DuplicateTriangle";
  case RVDGeometryStatus::OpenBoundary:
    return "OpenBoundary";
  case RVDGeometryStatus::NonManifoldEdge:
    return "NonManifoldEdge";
  case RVDGeometryStatus::InconsistentOrientation:
    return "InconsistentOrientation";
  case RVDGeometryStatus::SelfIntersection:
    return "SelfIntersection";
  case RVDGeometryStatus::InvalidWinding:
    return "InvalidWinding";
  }
  return "Unknown";
}

struct RVDResult {
  std::vector<glm::vec4> seedPositions;
  cudaUtils::CudaBuffer<VoronoiSurfaceVertex> surfaceVertices;
  uint32_t domainSurfaceVertexCount = 0;
  std::vector<uint32_t> embeddedSurfaceVertexCounts;
  cudaUtils::CudaBuffer<uint32_t> cellNeighborOffsets;
  cudaUtils::CudaBuffer<uint32_t> cellNeighbors;
  RVDGeometryStatus geometryStatus = RVDGeometryStatus::Success;
};

class RVD {
public:
  RVD();
  ~RVD();

  RVD(const RVD &) = delete;
  RVD &operator=(const RVD &) = delete;

  bool initialize(VulkanDevice &vulkanDevice);
  bool build(const RVDInput &input, const RVDConfig &config, RVDResult &result);
  void cleanup();

  const uint32_t *fragmentOwnerModelIdsCuda() const;
  const glm::dvec3 *fragmentCentroidsCuda() const;
  const double *fragmentVolumesCuda() const;
  const uint32_t *faceFragmentACuda() const;
  const uint32_t *faceFragmentBCuda() const;
  const double *faceAreasCuda() const;
  const glm::dvec3 *faceAreaVectorsCuda() const;
  const glm::dvec3 *faceMomentsCuda() const;
  const uint8_t *faceTypesCuda() const;
  const uint32_t *faceBoundaryElementsCuda() const;
  const uint32_t *faceLoopOffsetsCuda() const;
  const uint32_t *loopVertexOffsetsCuda() const;
  const glm::dvec3 *loopVerticesCuda() const;
  const uint32_t *cellFragmentOffsetsCuda() const;
  const uint32_t *cellFragmentsCuda() const;
  const uint8_t *cellFullyOccupiedCuda() const;
  const uint32_t *fragmentFaceOffsetsCuda() const;
  const uint32_t *fragmentFaceSidesCuda() const;
  const uint32_t *boundaryFaceIndicesCuda() const;

  const uint32_t *contactCouplingFaceACuda() const;
  const uint32_t *contactCouplingFragmentACuda() const;
  const uint32_t *contactCouplingFaceBCuda() const;
  const uint32_t *contactCouplingFragmentBCuda() const;
  const double *contactCouplingAreasCuda() const;

  const uint32_t *fragmentToSpaceIndexCuda() const;
  const uint32_t *spaceToFragmentIndexCuda() const;
  const uint32_t *surfaceIncidenceVertexOffsetsCuda() const;
  const uint32_t *surfaceIncidenceVertexFragmentsCuda() const;
  const std::vector<uint32_t> &surfaceIncidenceRuntimeModelIds() const;
  const std::vector<uint32_t> &surfaceIncidenceVertexCounts() const;
  uint32_t fragmentCountCuda() const;
  uint32_t faceCountCuda() const;
  uint32_t loopCountCuda() const;
  uint32_t loopVertexCountCuda() const;
  uint32_t boundaryFaceCountCuda() const;
  uint32_t contactCouplingCountCuda() const;
  uint32_t spaceFragmentCountCuda() const;
  uint32_t seedCountCuda() const;
private:
  class Implementation;
  std::unique_ptr<Implementation> implementation;
};

} // namespace voronoi
