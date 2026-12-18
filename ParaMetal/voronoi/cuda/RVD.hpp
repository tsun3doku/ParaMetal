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
constexpr uint32_t RVDRetryTriangleCount = 768;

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
};

struct RVDInput {
  const std::vector<glm::vec4> *seeds = nullptr;
  KNNNeighbors *seedSpatialIndex = nullptr;
  const std::array<glm::vec3, 8> *domainCorners = nullptr;
  const std::vector<ModelGeometry> *geometries = nullptr;

  uint8_t *outDevSolidMask = nullptr;
  glm::vec3 solidMaskGridMin{};
  glm::ivec3 solidMaskGridDim{};
  float solidMaskCellSize = 0.0f;
};

inline constexpr uint32_t InvalidId = 0xffffffffu;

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

struct FragmentFace {
  uint32_t fragmentA = InvalidId;
  uint32_t fragmentB = InvalidId;
  double areaA = 0.0;
  glm::dvec3 areaVectorA{0.0};
  glm::dvec3 momentA{0.0};
  double areaB = 0.0;
  glm::dvec3 areaVectorB{0.0};
  glm::dvec3 momentB{0.0};
  FaceType type = FaceType::Shared;
  uint32_t domainFace = InvalidId;
};

struct RVDResult {
  std::vector<glm::vec4> seedPositions;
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

  const uint32_t *fragmentCellIdsCuda() const;
  const uint32_t *fragmentOwnerModelIdsCuda() const;
  const glm::dvec3 *fragmentCentroidsCuda() const;
  const double *fragmentVolumesCuda() const;
  const uint32_t *faceFragmentACuda() const;
  const uint32_t *faceFragmentBCuda() const;
  const double *faceAreasACuda() const;
  const double *faceAreasBCuda() const;
  const glm::dvec3 *faceAreaVectorsACuda() const;
  const glm::dvec3 *faceAreaVectorsBCuda() const;
  const glm::dvec3 *faceMomentsACuda() const;
  const glm::dvec3 *faceMomentsBCuda() const;
  const uint8_t *faceTypesCuda() const;
  const uint32_t *faceDomainFacesCuda() const;
  const uint32_t *faceLoopOffsetsCuda() const;
  const uint32_t *loopVertexOffsetsCuda() const;
  const glm::dvec3 *loopVerticesCuda() const;
  const uint32_t *cellFragmentOffsetsCuda() const;
  const uint32_t *cellFragmentsCuda() const;
  const uint32_t *boundaryFaceIndicesCuda() const;

  const uint32_t *contactCouplingFaceACuda() const;
  const uint32_t *contactCouplingFragmentACuda() const;
  const uint32_t *contactCouplingFaceBCuda() const;
  const uint32_t *contactCouplingFragmentBCuda() const;
  const double *contactCouplingAreasCuda() const;

  const uint32_t *fragmentToSpaceIndexCuda() const;
  const uint32_t *spaceToFragmentIndexCuda() const;
  const uint32_t *seedToSpaceIndexCuda() const;

  uint32_t fragmentCountCuda() const;
  uint32_t faceCountCuda() const;
  uint32_t loopCountCuda() const;
  uint32_t loopVertexCountCuda() const;
  uint32_t boundaryFaceCountCuda() const;
  uint32_t contactCouplingCountCuda() const;
  uint32_t spaceFragmentCountCuda() const;
  uint32_t seedCountCuda() const;
  bool hasUniqueSeedToSpaceMapping() const;

private:
  class Implementation;
  std::unique_ptr<Implementation> implementation;
};

} // namespace voronoi
