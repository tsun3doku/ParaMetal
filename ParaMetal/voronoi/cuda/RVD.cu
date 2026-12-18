#include "RVD.hpp"
#include "RVDBaseCells.cuh"
#include "RVDBaseFaceTopology.hpp"
#include "RVDRestriction.cuh"
#include "RVDFaceCut.cuh"

#include "RVDFragments.cuh"
#include "RVDBaseFacePartition.cuh"
#include "RVDModelGeometry.cuh"
#include "RVDSurfacePartition.hpp"
#include "RVDContact.cuh"
#include "RVDLloyd.cuh"
#include "RVDAgglomeration.cuh"
#include "KNNNeighbors.hpp"
#include "RVDHostUtils.cuh"
#include "../../cuda/CudaBuffer.cuh"
#include "../../cuda/CudaMath.cuh"

#include "../../cuda/CudaVulkanDevice.hpp"
#include "../../vulkan/VulkanDevice.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <string>
#include <utility>

#include <vector>

namespace voronoi {

namespace {

__global__ void markSpaceFragmentsKernel(
    uint32_t fragmentCount,
    const uint32_t *ownerModelIds,
    uint32_t *flags) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  flags[fragment] = ownerModelIds[fragment] == InvalidId ? 1u : 0u;
}

__global__ void scatterSpaceFragmentsKernel(
    uint32_t fragmentCount,
    const uint32_t *flags,
    const uint32_t *offsets,
    uint32_t *fragmentToSpaceIndex,
    uint32_t *spaceToFragmentIndex) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  if (flags[fragment] == 0u) {
    fragmentToSpaceIndex[fragment] = InvalidId;
    return;
  }
  const uint32_t space = offsets[fragment];
  fragmentToSpaceIndex[fragment] = space;
  spaceToFragmentIndex[space] = fragment;
}

__global__ void emitSeedSpaceMappingKernel(
    uint32_t seedCount,
    const uint32_t *cellFragmentOffsets,
    const uint32_t *cellFragments,
    const uint32_t *ownerModelIds,
    const uint32_t *fragmentToSpaceIndex,
    uint32_t *seedToSpaceIndex,
    uint32_t *multipleCount) {
  const uint32_t seed = blockIdx.x * blockDim.x + threadIdx.x;
  if (seed >= seedCount) return;
  uint32_t space = InvalidId;
  uint32_t count = 0u;
  for (uint32_t entry = cellFragmentOffsets[seed]; entry < cellFragmentOffsets[seed + 1u]; ++entry) {
    const uint32_t fragment = cellFragments[entry];
    if (ownerModelIds[fragment] != InvalidId) continue;
    ++count;
    if (count == 1u) space = fragmentToSpaceIndex[fragment];
  }
  if (count > 1u) atomicAdd(multipleCount, 1u);
  seedToSpaceIndex[seed] = space;
}

__global__ void markBoundaryFacesKernel(
    uint32_t faceCount,
    const uint8_t *faceTypes,
    uint32_t *flags) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  flags[face] = faceTypes[face] == uint8_t(FaceType::DomainBoundary) ? 1u : 0u;
}

__global__ void scatterBoundaryFacesKernel(
    uint32_t faceCount,
    const uint32_t *flags,
    const uint32_t *offsets,
    uint32_t *boundaryFaceIndices) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  if (flags[face] == 0u) return;
  boundaryFaceIndices[offsets[face]] = face;
}

enum TopologyErrorCategory : uint32_t {
  TopologyErrorFragment = 0u,
  TopologyErrorFace = 1u,
  TopologyErrorLoop = 2u,
  TopologyErrorBoundary = 3u,
  TopologyErrorCellCsr = 4u,
  TopologyErrorSeedMapping = 5u,
  TopologyErrorLoopOffset = 6u,
  TopologyErrorFaceLoop = 7u,
};

__device__ inline void reportTopologyError(
    unsigned long long *invalid,
    uint32_t category,
    uint32_t id) {
  atomicAdd(&invalid[0], 1ull);
  const unsigned long long packed =
      (static_cast<unsigned long long>(category) << 32u) | id;
  atomicMin(&invalid[1], packed);
}

__global__ void validateLoopOffsetsKernel(
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    const uint32_t *faceLoopOffsets,
    const uint32_t *loopVertexOffsets,
    unsigned long long *invalid) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t limit = faceCount > loopCount ? faceCount : loopCount;
  if (index > limit) return;
  if (faceCount > 0u && index <= faceCount) {
    const uint32_t value = faceLoopOffsets[index];
    if (value > loopCount ||
        (index == 0u && value != 0u) ||
        (index > 0u && value < faceLoopOffsets[index - 1u]) ||
        (index == faceCount && value != loopCount)) {
      reportTopologyError(invalid, TopologyErrorLoopOffset, index);
    }
  }
  if (loopCount > 0u && index <= loopCount) {
    const uint32_t value = loopVertexOffsets[index];
    if (value > loopVertexCount ||
        (index == 0u && value != 0u) ||
        (index > 0u && value < loopVertexOffsets[index - 1u]) ||
        (index == loopCount && value != loopVertexCount)) {
      reportTopologyError(invalid, TopologyErrorLoopOffset, index);
    }
    if (index < loopCount &&
        loopVertexOffsets[index + 1u] < loopVertexOffsets[index] + 3u) {
      reportTopologyError(invalid, TopologyErrorLoopOffset, index);
    }
  }
}

__global__ void validatePublishedFaceLoopsKernel(
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    const uint32_t *faceLoopOffsets,
    const uint32_t *loopVertexOffsets,
    const double3 *loopVertices,
    const double *faceAreasA,
    const double3 *faceAreaVectorsA,
    const double3 *faceMomentsA,
    unsigned long long *invalid) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;

  const double area = faceAreasA[face];
  if (!(area > 0.0) || !isfinite(area)) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
    return;
  }
  const double3 normal = cudaMath::mul3(faceAreaVectorsA[face], 1.0 / area);
  const double3 centroid = cudaMath::mul3(faceMomentsA[face], 1.0 / area);
  const uint32_t loopBegin = faceLoopOffsets[face];
  const uint32_t loopEnd = faceLoopOffsets[face + 1u];
  if (loopBegin > loopEnd || loopEnd > loopCount) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
    return;
  }

  double3 loopAreaVector = cudaMath::zero3();
  double3 loopMoment = cudaMath::zero3();
  double3 boundsMin = make_double3(1.0e300, 1.0e300, 1.0e300);
  double3 boundsMax = make_double3(-1.0e300, -1.0e300, -1.0e300);
  bool any = false;
  for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
    const uint32_t begin = loopVertexOffsets[loop];
    const uint32_t end = loopVertexOffsets[loop + 1u];
    if (begin > end || end > loopVertexCount || end - begin < 3u) {
      reportTopologyError(invalid, TopologyErrorFaceLoop, face);
      return;
    }
    for (uint32_t vertex = begin; vertex < end; ++vertex) {
      const double3 current = cudaMath::sub3(loopVertices[vertex], centroid);
      const double3 next = cudaMath::sub3(
          loopVertices[vertex + 1u < end ? vertex + 1u : begin], centroid);
      const double3 spanned = cudaMath::cross3(current, next);
      loopAreaVector = cudaMath::add3(
          loopAreaVector, cudaMath::mul3(spanned, 0.5));
      loopMoment = cudaMath::add3(
          loopMoment,
          cudaMath::mul3(
              cudaMath::add3(current, next),
              cudaMath::dot3(spanned, normal) / 6.0));
      boundsMin = make_double3(
          fmin(boundsMin.x, current.x),
          fmin(boundsMin.y, current.y),
          fmin(boundsMin.z, current.z));
      boundsMax = make_double3(
          fmax(boundsMax.x, current.x),
          fmax(boundsMax.y, current.y),
          fmax(boundsMax.z, current.z));
    }
    any = true;
  }
  if (!any) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
    return;
  }

  const double extent = cudaMath::length3(cudaMath::sub3(boundsMax, boundsMin));
  const double centroidLength = cudaMath::length3(centroid);
  const double lengthTolerance = 1.0e-9 * extent + 1.0e-12 * centroidLength;
  const double areaTolerance = 1.0e-9 * area + extent * lengthTolerance;
  const double centroidTolerance = 1.0e-6 * extent + 1.0e-11 * centroidLength;
  if (!(cudaMath::length3(
            cudaMath::sub3(loopAreaVector, faceAreaVectorsA[face])) <= areaTolerance)) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
    return;
  }
  const double loopArea = cudaMath::dot3(loopAreaVector, normal);
  if (!(loopArea > 0.0) || !isfinite(loopArea)) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
    return;
  }
  const double3 loopCentroid = cudaMath::add3(
      centroid, cudaMath::mul3(loopMoment, 1.0 / loopArea));
  if (!(cudaMath::length3(cudaMath::sub3(loopCentroid, centroid)) <= centroidTolerance)) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
  }
}

__global__ void validatePublishedFragmentsKernel(
    uint32_t fragmentCount,
    uint32_t seedCount,
    const uint32_t *cellIds,
    const double3 *centroids,
    const double *volumes,
    unsigned long long *invalid) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const double volume = volumes[fragment];
  const double3 centroid = centroids[fragment];
  if (cellIds[fragment] >= seedCount ||
      !(volume > 0.0) || !isfinite(volume) ||
      !isfinite(centroid.x) || !isfinite(centroid.y) || !isfinite(centroid.z)) {
    reportTopologyError(invalid, TopologyErrorFragment, fragment);
  }
}

__global__ void validatePublishedFacesKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    const uint32_t *fragmentA,
    const uint32_t *fragmentB,
    const double *areasA,
    const double *areasB,
    const double3 *areaVectorsA,
    const double3 *areaVectorsB,
    const double3 *momentsA,
    const double3 *momentsB,
    const uint8_t *types,
    unsigned long long *invalid) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  const uint32_t a = fragmentA[face];
  const uint32_t b = fragmentB[face];
  const double areaA = areasA[face];
  const double areaB = areasB[face];
  const double3 vectorA = areaVectorsA[face];
  const double3 vectorB = areaVectorsB[face];
  const double3 momentA = momentsA[face];
  const double3 momentB = momentsB[face];
  const uint8_t type = types[face];
  const bool hasA = a != InvalidId && a < fragmentCount;
  const bool hasB = b != InvalidId && b < fragmentCount;
  const bool finite =
      isfinite(areaA) && isfinite(areaB) &&
      isfinite(vectorA.x) && isfinite(vectorA.y) && isfinite(vectorA.z) &&
      isfinite(vectorB.x) && isfinite(vectorB.y) && isfinite(vectorB.z) &&
      isfinite(momentA.x) && isfinite(momentA.y) && isfinite(momentA.z) &&
      isfinite(momentB.x) && isfinite(momentB.y) && isfinite(momentB.z);
  bool valid = hasA && finite && areaA > 0.0;
  if (type == uint8_t(FaceType::Shared)) {
    valid = valid && hasB && a != b && areaB > 0.0;
    if (valid) {
      const double scale = fmax(areaA, areaB);
      const double areaTolerance = 1.0e-9 * scale + 1.0e-30;
      const double vectorTolerance = 1.0e-9 * scale + 1.0e-30;
      const double momentScale =
          fmax(cudaMath::length3(momentA), cudaMath::length3(momentB));
      const double momentTolerance = 1.0e-8 * momentScale + 1.0e-30;
      valid = fabs(areaA - areaB) <= areaTolerance &&
              cudaMath::length3(cudaMath::add3(vectorA, vectorB)) <= vectorTolerance &&
              cudaMath::length3(cudaMath::sub3(momentA, momentB)) <= momentTolerance;
    }
  } else if (type == uint8_t(FaceType::DomainBoundary) ||
             type == uint8_t(FaceType::MaterialBoundary)) {
    valid = valid && !hasB && b == InvalidId;
  } else {
    valid = false;
  }
  if (!valid) reportTopologyError(invalid, TopologyErrorFace, face);
}

__global__ void validatePublishedBoundaryFacesKernel(
    uint32_t boundaryCount,
    uint32_t faceCount,
    const uint32_t *boundaryFaceIndices,
    const uint8_t *faceTypes,
    unsigned long long *invalid) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= boundaryCount) return;
  const uint32_t face = boundaryFaceIndices[index];
  if (face >= faceCount ||
      faceTypes[face] != uint8_t(FaceType::DomainBoundary) ||
      (index > 0u && face <= boundaryFaceIndices[index - 1u])) {
    reportTopologyError(invalid, TopologyErrorBoundary, index);
  }
}

__global__ void validateCellFragmentCsrKernel(
    uint32_t seedCount,
    uint32_t fragmentCount,
    uint32_t membershipCount,
    const uint32_t *cellFragmentOffsets,
    const uint32_t *cellFragments,
    uint32_t *seenFragments,
    unsigned long long *invalid) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index > seedCount) return;
  const uint32_t value = cellFragmentOffsets[index];
  if (value > membershipCount ||
      (index == 0u && value != 0u) ||
      (index > 0u && value < cellFragmentOffsets[index - 1u]) ||
      (index == seedCount && value != membershipCount)) {
    reportTopologyError(invalid, TopologyErrorCellCsr, index);
    return;
  }
  if (index == seedCount) return;
  for (uint32_t entry = cellFragmentOffsets[index];
       entry < cellFragmentOffsets[index + 1u]; ++entry) {
    const uint32_t fragment = cellFragments[entry];
    if (fragment >= fragmentCount) {
      reportTopologyError(invalid, TopologyErrorCellCsr, index);
      return;
    }
    atomicOr(&seenFragments[fragment], 1u);
  }
}

__global__ void validateCellFragmentCoverageKernel(
    uint32_t fragmentCount,
    const uint32_t *seenFragments,
    unsigned long long *invalid) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  if (seenFragments[fragment] == 0u) {
    reportTopologyError(invalid, TopologyErrorCellCsr, fragment);
  }
}

__global__ void validateSeedMappingKernel(
    uint32_t seedCount,
    uint32_t spaceCount,
    uint32_t fragmentCount,
    const uint32_t *seedToSpace,
    const uint32_t *spaceToFragment,
    const uint32_t *fragmentToSpace,
    unsigned long long *invalid) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t limit = seedCount > spaceCount ? seedCount : spaceCount;
  if (index >= limit) return;
  if (index < spaceCount) {
    const uint32_t fragment = spaceToFragment[index];
    if (fragment >= fragmentCount || fragmentToSpace[fragment] != index) {
      reportTopologyError(invalid, TopologyErrorSeedMapping, index);
    }
  }
  if (index < seedCount) {
    const uint32_t space = seedToSpace[index];
    if (space != InvalidId && space >= spaceCount) {
      reportTopologyError(invalid, TopologyErrorSeedMapping, index);
    }
  }
}

} // namespace

class RVD::Implementation {
public:
  ~Implementation() { cleanup(); }

  bool initialize(VulkanDevice &vulkanDevice) {
    cleanup();

    cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0) {
      std::cerr << "[RVD] Vulkan physical device has no matching CUDA UUID" << std::endl;
      return false;
    }

    if (!cudaUtils::cudaCheck(cudaSetDevice(cudaDevice), "select CUDA device") ||
        !cudaUtils::cudaCheck(
            cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
            "create stream")) {
      cleanup();
      return false;
    }

    initialized = true;
    return true;
  }

  void cleanup() {
    if (cudaDevice >= 0) {
      cudaSetDevice(cudaDevice);
    }
    clearGpuTopology();
    if (stream) {
      cudaStreamDestroy(stream);
    }
    stream = nullptr;
    cudaDevice = -1;
    initialized = false;
  }

  bool build(const RVDInput &input, const RVDConfig &config, RVDResult &result) {
    result = {};
    RVDBuildScratch candidate;

    if (!initialized ||
        !cudaUtils::cudaCheck(cudaSetDevice(cudaDevice), "select RVD CUDA device")) {
      return false;
    }
    clearGpuTopology();
    const cudaError_t pendingError = cudaGetLastError();
    if (pendingError != cudaSuccess) {
      std::cerr << "[RVD] unexpected pending CUDA error before build: "
                << cudaGetErrorString(pendingError) << std::endl;
      return false;
    }

    std::string validationReason;
    if (!validateInput(input, validationReason)) {
      std::cerr << "[RVD] input validation failed: " << validationReason << std::endl;
      return false;
    }
    if (!(config.contactRange > 0.0f) ||
        !std::isfinite(config.contactRange)) {
      std::cerr << "[RVD] invalid contactRange=" << config.contactRange
                << std::endl;
      return false;
    }


    auto stage = [&](auto &&fn) -> bool {
      const bool ok = fn();
      const cudaError_t error = cudaStreamSynchronize(stream);
      return ok && error == cudaSuccess;
    };

    std::vector<cudaGeometry::DeviceModelGeometry> geometries;
    if (!stage([&] {
          return cudaGeometry::uploadGeometries(input, geometries, stream);
        })) {
      return false;
    }


    std::vector<glm::vec4> relaxedSeeds = *input.seeds;
    RVDInput effectiveInput = input;
    effectiveInput.seeds = &relaxedSeeds;

    BaseCellDomain baseDomain;
    bool baseDomainReady = false;

    if (!stage([&] {
          BaseCellDomain lloydDomain;
          uint32_t lastMovedCount = 1;
          for (uint32_t iteration = 0; iteration < config.lloydIterations; ++iteration) {
            if (iteration > 0 &&
                !effectiveInput.seedSpatialIndex->buildSpatialIndex(relaxedSeeds)) {
              std::cerr << "[RVD] Lloyd spatial index rebuild failed" << std::endl;
              return false;
            }

            lloydDomain = {};
            if (!prepareBaseDomain(effectiveInput, lloydDomain) ||
                !buildBaseCells(effectiveInput, config, lloydDomain, stream)) {
              std::cerr << "[RVD] Lloyd base cell build failed" << std::endl;
              return false;
            }
            if (lloydDomain.count != relaxedSeeds.size()) {
              std::cerr << "[RVD] Lloyd base cell count mismatch" << std::endl;
              return false;
            }
            const glm::vec3 domainSize = lloydDomain.domainMax - lloydDomain.domainMin;
            const double meanSpacing = std::cbrt(
                double(domainSize.x) * double(domainSize.y) * double(domainSize.z) /
                double(lloydDomain.count));
            const double lloydConvergenceTolerance = 1e-4 * meanSpacing;

            uint32_t movedCount = 0;
            double maxDisplacement = 0.0;
            if (!updateLloydSeeds(
                    effectiveInput,
                    config,
                    lloydDomain,
                    relaxedSeeds,
                    movedCount,
                    maxDisplacement,
                    stream)) {
              std::cerr << "[RVD] Lloyd seed update failed" << std::endl;
              return false;
            }
            lastMovedCount = movedCount;
            if (maxDisplacement <= lloydConvergenceTolerance) {
              break;
            }
          }

          if (config.lloydIterations > 0) {
            if (lastMovedCount == 0 && lloydDomain.count == relaxedSeeds.size()) {
              baseDomain = std::move(lloydDomain);
              baseDomainReady = true;
            } else if (!effectiveInput.seedSpatialIndex->buildSpatialIndex(relaxedSeeds)) {
              std::cerr << "[RVD] Lloyd final spatial index rebuild failed" << std::endl;
              return false;
            }
          }
          return true;
        })) {
      return false;
    }

    if (!baseDomainReady) {
      if (!stage([&] {
            return prepareBaseDomain(effectiveInput, baseDomain) &&
                buildBaseCells(effectiveInput, config, baseDomain, stream);
          })) {
        return false;
      }
    }

    BaseFaceTopology faceTopology;
    if (!stage([&] {
          return buildCellPlaneOffsets(baseDomain, stream) &&
              buildBaseFaces(baseDomain, faceTopology, stream);
        })) {
      return false;
    }

    std::vector<ModelRestriction> models;
    if (!stage([&] {
          if (!restrictModels(effectiveInput, config, geometries, baseDomain, models)) {
            return false;
          }
          if (!canonicalizeFaceCutVertices(models, stream)) {
            std::cerr << "[RVD] face cut canonicalization failed" << std::endl;
            return false;
          }
          return true;
        })) {
      return false;
    }


    std::vector<cudaGeometry::DeviceModelGeometryView> geometryViews;
    geometryViews.reserve(geometries.size());
    for (const cudaGeometry::DeviceModelGeometry &geometry : geometries) {
      geometryViews.push_back(geometry.view());
    }

    if (!stage([&] {
          return buildFacePartitionsGPU(
              baseDomain, faceTopology, geometryViews, models, stream);
        })) {
      std::cerr << "[RVD] face partition failed" << std::endl;
      return false;
    }
    for (auto &model : models) {
      model.devFaceSegments.reset();
      model.devFaceSegmentOffsets.reset();
    }

    SurfacePartitionDevice surfacePartition;
    if (!stage([&] {
          return buildSurfacePartition(
              models,
              geometryViews,
              baseDomain,
              surfacePartition,
              stream);
        })) {
      std::cerr << "[RVD] surface adjacency construction failed" << std::endl;
      return false;
    }
    for (auto &model : models) {
      model.devSurfaces.reset();
      model.devSurfaceNormals.reset();
      model.devRestrictedVertices.reset();
    }
    geometryViews.clear();
    geometries.clear();

    uint32_t totalBaseFragmentFaces = 0;
    if (!stage([&] {
          return buildFragmentsAndFaces(
              effectiveInput,
              baseDomain,
              faceTopology,
              models,
              surfacePartition,
              totalBaseFragmentFaces,
              candidate,
              stream);
        })) {
      std::cerr << "[RVD] cell/material fragment assembly failed" << std::endl;
      return false;
    }

    models.clear();
    faceTopology = {};
    baseDomain.devBaseStates.reset();
    baseDomain.devOverflowStates.reset();
    baseDomain.devOverflowSlots.reset();
    baseDomain.devCellPlaneOffsets.reset();

    const uint32_t originalBaseRegionCount = totalBaseFragmentFaces;

    cudaUtils::CudaBuffer<FragmentFaceGpu> fragmentFacesScratch;
    if (!stage([&] {
          if (!agglomerateFragments(
                  baseDomain,
                  totalBaseFragmentFaces,
                  candidate.devFragments.get(),
                  candidate.devFragmentCount,
                  candidate.devFaces.get(),
                  candidate.devFaceCount,
                  candidate,
                  fragmentFacesScratch,
                  outFaceFragmentA,
                  outFaceFragmentB,
                  outFaceAreasA,
                  outFaceAreasB,
                  outFaceAreaVectorsA,
                  outFaceAreaVectorsB,
                  outFaceMomentsA,
                  outFaceMomentsB,
                  outFaceTypes,
                  outFaceDomainFaces,
                  outFaceCount,
                  outFragmentCellIds,
                  outFragmentOwnerModelIds,
                  outFragmentCentroids,
                  outFragmentVolumes,
                  outFragmentCount,
                  outFaceLoopOffsets,
                  outLoopVertexOffsets,
                  outLoopVertices,
                  outLoopCount,
                  outLoopVertexCount,
                  outCellFragmentOffsets,
                  outCellFragments,
                  outCellMembershipCount,
                  stream)) {
            std::cerr << "[RVD] fragment agglomeration failed" << std::endl;
            clearGpuTopology();
            return false;
          }
          return true;
        })) {
      std::cerr << "[RVD] geometric topology validation failed" << std::endl;
      clearGpuTopology();
      return false;
    }
    candidate.devFragments.reset();
    candidate.devFaces.reset();
    candidate.devFaceLoopOffsets.reset();
    candidate.devLoopVertexOffsets.reset();
    candidate.devLoopVertices.reset();
    baseDomain.devBaseMoments.reset();

    if (!stage([&] {
          return buildContactCouplings(
              surfacePartition,
              originalBaseRegionCount,
              candidate.devOldFaceToNew.get(),
              candidate.devFaceCount,
              fragmentFacesScratch.get(),
              outFaceCount,
              outFragmentOwnerModelIds.get(),
              outFragmentCount,
              baseDomain,
              double(config.contactRange),
              outContactCouplingFaceA,
              outContactCouplingFragmentA,
              outContactCouplingFaceB,
              outContactCouplingFragmentB,
              outContactCouplingAreas,
              outContactCount,
              stream);
        })) {
      std::cerr << "[RVD] contact coupling construction failed" << std::endl;
      clearGpuTopology();
      return false;
    }
    candidate.devOldFaceToNew.reset();
    surfacePartition = {};
    baseDomain = {};
    fragmentFacesScratch.reset();

    if (!finalizeTopology(uint32_t(relaxedSeeds.size()))) {
      std::cerr << "[RVD] failed to publish final CUDA topology" << std::endl;
      clearGpuTopology();
      return false;
    }
    result.seedPositions = std::move(relaxedSeeds);
    return true;
  }

private:
  friend class RVD;

  void clearGpuTopology() {
    outFragmentCellIds.reset();
    outFragmentOwnerModelIds.reset();
    outFragmentCentroids.reset();
    outFragmentVolumes.reset();
    outFaceFragmentA.reset();
    outFaceFragmentB.reset();
    outFaceAreasA.reset();
    outFaceAreasB.reset();
    outFaceAreaVectorsA.reset();
    outFaceAreaVectorsB.reset();
    outFaceMomentsA.reset();
    outFaceMomentsB.reset();
    outFaceTypes.reset();
    outFaceDomainFaces.reset();
    outFaceLoopOffsets.reset();
    outLoopVertexOffsets.reset();
    outLoopVertices.reset();
    outCellFragmentOffsets.reset();
    outCellFragments.reset();
    outBoundaryFaceIndices.reset();
    outContactCouplingFaceA.reset();
    outContactCouplingFragmentA.reset();
    outContactCouplingFaceB.reset();
    outContactCouplingFragmentB.reset();
    outContactCouplingAreas.reset();
    outFragmentToSpaceIndex.reset();
    outSpaceToFragmentIndex.reset();
    outSeedToSpaceIndex.reset();
    outFragmentCount = 0;
    outFaceCount = 0;
    outLoopCount = 0;
    outLoopVertexCount = 0;
    outBoundaryCount = 0;
    outCellMembershipCount = 0;
    outContactCount = 0;
    outSpaceFragmentCount = 0;
    outSeedCount = 0;
    outHasUniqueSeedToSpaceMapping = false;
  }

  bool publishDerivedTopology(uint32_t seedCount) {
    cudaUtils::CudaBuffer<uint8_t> scratch;

    if (outFaceCount > 0u) {
      cudaUtils::CudaBuffer<uint32_t> flags, offsets;
      if (!flags.allocate(outFaceCount) ||
          !offsets.allocate(size_t(outFaceCount) + 1u)) {
        return false;
      }
      markBoundaryFacesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outFaceTypes.get(), flags.get());
      if (!rvdHost::checkLaunch("launch markBoundaryFacesKernel") ||
          !rvdHost::exclusiveSum(
              flags.get(), offsets.get(), int(outFaceCount), scratch, stream)) {
        return false;
      }
      uint32_t boundaryCount = 0;
      if (!rvdHost::readLastExclusiveScanTotal(
              flags.get(), offsets.get(), outFaceCount, stream, boundaryCount,
              "read boundary face count")) {
        return false;
      }
      if (!outBoundaryFaceIndices.allocate(boundaryCount)) return false;
      if (boundaryCount > 0u) {
        scatterBoundaryFacesKernel<<<
            rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
            outFaceCount, flags.get(), offsets.get(),
            outBoundaryFaceIndices.get());
        if (!rvdHost::checkLaunch("launch scatterBoundaryFacesKernel")) {
          return false;
        }
      }
      outBoundaryCount = boundaryCount;
    }

    if (outFragmentCount == 0u || seedCount == 0u) return true;

    if (outCellFragmentOffsets.size() != size_t(seedCount) + 1u ||
        outCellFragments.size() != outCellMembershipCount) {
      std::cerr << "[RVD] cell fragment membership table is inconsistent"
                << std::endl;
      return false;
    }

    cudaUtils::CudaBuffer<uint32_t> flags, offsets;
    if (!flags.allocate(outFragmentCount) ||
        !offsets.allocate(size_t(outFragmentCount) + 1u)) {
      return false;
    }
    markSpaceFragmentsKernel<<<
        rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
        outFragmentCount, outFragmentOwnerModelIds.get(), flags.get());
    if (!rvdHost::checkLaunch("launch markSpaceFragmentsKernel") ||
        !rvdHost::exclusiveSum(
            flags.get(), offsets.get(), int(outFragmentCount), scratch, stream)) {
      return false;
    }
    uint32_t spaceFragmentCount = 0;
    if (!rvdHost::readLastExclusiveScanTotal(
            flags.get(), offsets.get(), outFragmentCount, stream,
            spaceFragmentCount, "read space fragment count")) {
      return false;
    }
    if (!outFragmentToSpaceIndex.allocate(outFragmentCount) ||
        !outSpaceToFragmentIndex.allocate(spaceFragmentCount)) {
      return false;
    }
    scatterSpaceFragmentsKernel<<<
        rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
        outFragmentCount, flags.get(), offsets.get(),
        outFragmentToSpaceIndex.get(), outSpaceToFragmentIndex.get());
    if (!rvdHost::checkLaunch("launch scatterSpaceFragmentsKernel")) {
      return false;
    }

    cudaUtils::CudaBuffer<uint32_t> multipleCount;
    if (!outSeedToSpaceIndex.allocate(seedCount) ||
        !multipleCount.allocate(1) ||
        !rvdHost::zero(
            multipleCount.get(), sizeof(uint32_t), stream,
            "clear seed space multiple count")) {
      return false;
    }
    emitSeedSpaceMappingKernel<<<
        rvdHost::blockCount(seedCount), rvdHost::BlockSize, 0, stream>>>(
        seedCount, outCellFragmentOffsets.get(), outCellFragments.get(),
        outFragmentOwnerModelIds.get(), outFragmentToSpaceIndex.get(),
        outSeedToSpaceIndex.get(), multipleCount.get());
    if (!rvdHost::checkLaunch("launch emitSeedSpaceMappingKernel")) {
      return false;
    }
    uint32_t multiple = 0;
    if (!rvdHost::readAt(
            multiple, multipleCount.get(), 0, stream,
            "read seed space multiple count")) {
      return false;
    }
    outHasUniqueSeedToSpaceMapping = multiple == 0u;
    outSpaceFragmentCount = spaceFragmentCount;
    outSeedCount = seedCount;
    return true;
  }

  bool validatePublishedTopology(uint32_t seedCount) {
    if (outSeedCount != seedCount) {
      std::cerr << "[RVD] published seed count mismatch " << outSeedCount
                << "/" << seedCount << std::endl;
      return false;
    }
    cudaUtils::CudaBuffer<unsigned long long> invalid;
    const unsigned long long initial[2] = {0ull, ~0ull};
    if (!invalid.allocate(2u) || !invalid.uploadAsync(initial, 2u, stream)) {
      return false;
    }

    if (outFaceCount > 0u || outLoopCount > 0u) {
      const uint32_t maxLoopOrFace = std::max(outFaceCount, outLoopCount);
      validateLoopOffsetsKernel<<<
          rvdHost::blockCount(maxLoopOrFace + 1u), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outLoopCount, outLoopVertexCount,
          outFaceLoopOffsets.get(), outLoopVertexOffsets.get(), invalid.get());
      if (!rvdHost::checkLaunch("launch loop offset validation")) return false;
    }

    if (outFaceCount > 0u) {
      validatePublishedFaceLoopsKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outLoopCount, outLoopVertexCount,
          outFaceLoopOffsets.get(), outLoopVertexOffsets.get(),
          reinterpret_cast<const double3 *>(outLoopVertices.get()),
          outFaceAreasA.get(),
          reinterpret_cast<const double3 *>(outFaceAreaVectorsA.get()),
          reinterpret_cast<const double3 *>(outFaceMomentsA.get()),
          invalid.get());
      validatePublishedFacesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outFragmentCount,
          outFaceFragmentA.get(), outFaceFragmentB.get(),
          outFaceAreasA.get(), outFaceAreasB.get(),
          reinterpret_cast<const double3 *>(outFaceAreaVectorsA.get()),
          reinterpret_cast<const double3 *>(outFaceAreaVectorsB.get()),
          reinterpret_cast<const double3 *>(outFaceMomentsA.get()),
          reinterpret_cast<const double3 *>(outFaceMomentsB.get()),
          outFaceTypes.get(), invalid.get());
    }
    if (outFragmentCount > 0u) {
      validatePublishedFragmentsKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, seedCount,
          outFragmentCellIds.get(),
          reinterpret_cast<const double3 *>(outFragmentCentroids.get()),
          outFragmentVolumes.get(), invalid.get());
    }
    if (outBoundaryCount > 0u) {
      validatePublishedBoundaryFacesKernel<<<
          rvdHost::blockCount(outBoundaryCount), rvdHost::BlockSize, 0, stream>>>(
          outBoundaryCount, outFaceCount,
          outBoundaryFaceIndices.get(), outFaceTypes.get(), invalid.get());
    }


    cudaUtils::CudaBuffer<uint32_t> seenFragments;
    if (seedCount > 0u && outFragmentCount > 0u) {
      if (!seenFragments.allocate(outFragmentCount) ||
          !rvdHost::zero(
              seenFragments.get(), size_t(outFragmentCount) * sizeof(uint32_t), stream,
              "clear CSR coverage")) {
        return false;
      }
      validateCellFragmentCsrKernel<<<
          rvdHost::blockCount(seedCount + 1u), rvdHost::BlockSize, 0, stream>>>(
          seedCount, outFragmentCount, outCellMembershipCount,
          outCellFragmentOffsets.get(), outCellFragments.get(),
          seenFragments.get(), invalid.get());
      validateCellFragmentCoverageKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, seenFragments.get(), invalid.get());
    }

    if (seedCount > 0u || outSpaceFragmentCount > 0u) {
      const uint32_t limit =
          seedCount > outSpaceFragmentCount ? seedCount : outSpaceFragmentCount;
      validateSeedMappingKernel<<<
          rvdHost::blockCount(limit), rvdHost::BlockSize, 0, stream>>>(
          seedCount, outSpaceFragmentCount, outFragmentCount,
          outSeedToSpaceIndex.get(), outSpaceToFragmentIndex.get(),
          outFragmentToSpaceIndex.get(), invalid.get());
    }

    unsigned long long hostInvalid[2] = {0ull, ~0ull};
    if (!rvdHost::checkLaunch("launch published topology validation") ||
        !invalid.downloadAsync(hostInvalid, 2u, stream) ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync topology validation")) {
      return false;
    }
    if (hostInvalid[0] != 0u) {
      const uint32_t category = uint32_t(hostInvalid[1] >> 32u);
      const uint32_t id = uint32_t(hostInvalid[1] & 0xffffffffu);
      const char *name = "unknown";
      switch (category) {
        case TopologyErrorFragment: name = "fragment"; break;
        case TopologyErrorFace: name = "face"; break;
        case TopologyErrorLoopOffset: name = "loop-offset"; break;
        case TopologyErrorFaceLoop: name = "face-loop"; break;
        case TopologyErrorBoundary: name = "boundary"; break;
        case TopologyErrorCellCsr: name = "cell-csr"; break;
        case TopologyErrorSeedMapping: name = "seed-mapping"; break;
        default: break;
      }
      std::cerr << "[RVD] published topology validation failed category="
                << name << " id=" << id << " count=" << hostInvalid[0]
                << std::endl;
      return false;
    }
    return true;
  }

  bool finalizeTopology(uint32_t seedCount) {
    const uint32_t faceCount = outFaceCount;
    if (outLoopCount > 0u && outLoopVertexOffsets.size() < size_t(outLoopCount) + 1u) {
      return false;
    }
    if (faceCount > 0u && outFaceLoopOffsets.size() < size_t(faceCount) + 1u) {
      return false;
    }

    uint32_t faceLoopTotal = 0u;
    uint32_t loopVertexTotal = 0u;
    if (faceCount > 0u &&
        !rvdHost::readAt(
            faceLoopTotal, outFaceLoopOffsets.get(), faceCount, stream,
            "read final face loop total")) {
      return false;
    }
    if (outLoopCount > 0u &&
        !rvdHost::readAt(
            loopVertexTotal, outLoopVertexOffsets.get(), outLoopCount, stream,
            "read final loop vertex total")) {
      return false;
    }
    if (faceLoopTotal != outLoopCount || loopVertexTotal != outLoopVertexCount) {
      std::cerr << "[RVD] final loop table mismatch faces=" << faceCount
                << " loops=" << faceLoopTotal << "/" << outLoopCount
                << " vertices=" << loopVertexTotal << "/" << outLoopVertexCount
                << std::endl;
      return false;
    }
    if (!cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "publish RVD CUDA topology")) {
      clearGpuTopology();
      return false;
    }

    if (!publishDerivedTopology(seedCount)) {
      clearGpuTopology();
      return false;
    }
    if (!validatePublishedTopology(seedCount)) {
      clearGpuTopology();
      return false;
    }
    return cudaUtils::cudaCheck(
        cudaStreamSynchronize(stream), "publish RVD derived topology");
  }

  static bool validateInput(const RVDInput &input, std::string &reason) {
    if (!input.seeds || !input.seedSpatialIndex || !input.domainCorners ||
        !input.geometries || input.geometries->empty()) {
      reason = "missing input collection";
      return false;
    }

    const size_t seedCount = input.seeds->size();
    if (seedCount == 0 || seedCount > std::numeric_limits<uint32_t>::max()) {
      reason = "invalid seed count";
      return false;
    }

    if (input.seedSpatialIndex->seedCount() != seedCount) {
      reason = "seed spatial index has the wrong seed count";
      return false;
    }

    for (size_t seed = 0; seed < seedCount; ++seed) {
      const glm::vec4 point = (*input.seeds)[seed];
      if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
          !std::isfinite(point.z) || !std::isfinite(point.w)) {
        reason = "non-finite seed";
        return false;
      }
    }
    return true;
  }

  bool restrictModels(
      const RVDInput &input,
      const RVDConfig &config,
      const std::vector<cudaGeometry::DeviceModelGeometry> &geometries,
      const BaseCellDomain &baseDomain,
      std::vector<ModelRestriction> &models) {
    models.resize(geometries.size());

    for (size_t g = 0; g < models.size(); ++g) {
      if (!restrictModelGeometry(
              input, config, geometries[g], baseDomain, models[g], stream)) {
        return false;
      }
    }
    return true;
  }

  int cudaDevice = -1;
  cudaStream_t stream = nullptr;
  bool initialized = false;

  cudaUtils::CudaBuffer<uint32_t> outFragmentCellIds;
  cudaUtils::CudaBuffer<uint32_t> outFragmentOwnerModelIds;
  cudaUtils::CudaBuffer<glm::dvec3> outFragmentCentroids;
  cudaUtils::CudaBuffer<double> outFragmentVolumes;
  cudaUtils::CudaBuffer<uint32_t> outFaceFragmentA;
  cudaUtils::CudaBuffer<uint32_t> outFaceFragmentB;
  cudaUtils::CudaBuffer<double> outFaceAreasA;
  cudaUtils::CudaBuffer<double> outFaceAreasB;
  cudaUtils::CudaBuffer<glm::dvec3> outFaceAreaVectorsA;
  cudaUtils::CudaBuffer<glm::dvec3> outFaceAreaVectorsB;
  cudaUtils::CudaBuffer<glm::dvec3> outFaceMomentsA;
  cudaUtils::CudaBuffer<glm::dvec3> outFaceMomentsB;
  cudaUtils::CudaBuffer<uint8_t> outFaceTypes;
  cudaUtils::CudaBuffer<uint32_t> outFaceDomainFaces;
  cudaUtils::CudaBuffer<uint32_t> outFaceLoopOffsets;
  cudaUtils::CudaBuffer<uint32_t> outLoopVertexOffsets;
  cudaUtils::CudaBuffer<glm::dvec3> outLoopVertices;
  cudaUtils::CudaBuffer<uint32_t> outCellFragmentOffsets;
  cudaUtils::CudaBuffer<uint32_t> outCellFragments;
  cudaUtils::CudaBuffer<uint32_t> outBoundaryFaceIndices;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFaceA;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFragmentA;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFaceB;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFragmentB;
  cudaUtils::CudaBuffer<double> outContactCouplingAreas;
  cudaUtils::CudaBuffer<uint32_t> outFragmentToSpaceIndex;
  cudaUtils::CudaBuffer<uint32_t> outSpaceToFragmentIndex;
  cudaUtils::CudaBuffer<uint32_t> outSeedToSpaceIndex;

  uint32_t outFragmentCount = 0;
  uint32_t outFaceCount = 0;
  uint32_t outLoopCount = 0;
  uint32_t outLoopVertexCount = 0;
  uint32_t outBoundaryCount = 0;
  uint32_t outCellMembershipCount = 0;
  uint32_t outContactCount = 0;
  uint32_t outSpaceFragmentCount = 0;
  uint32_t outSeedCount = 0;
  bool outHasUniqueSeedToSpaceMapping = false;
};

RVD::RVD() : implementation(std::make_unique<Implementation>()) {}
RVD::~RVD() = default;

bool RVD::initialize(VulkanDevice &vulkanDevice) {
  return implementation->initialize(vulkanDevice);
}

bool RVD::build(const RVDInput &input, const RVDConfig &config, RVDResult &result) {
  return implementation->build(input, config, result);
}

void RVD::cleanup() {
  implementation->cleanup();
}

const uint32_t *RVD::fragmentCellIdsCuda() const {
  return implementation->outFragmentCellIds.get();
}

const uint32_t *RVD::fragmentOwnerModelIdsCuda() const {
  return implementation->outFragmentOwnerModelIds.get();
}

const glm::dvec3 *RVD::fragmentCentroidsCuda() const {
  return implementation->outFragmentCentroids.get();
}

const double *RVD::fragmentVolumesCuda() const {
  return implementation->outFragmentVolumes.get();
}

const uint32_t *RVD::faceFragmentACuda() const {
  return implementation->outFaceFragmentA.get();
}

const uint32_t *RVD::faceFragmentBCuda() const {
  return implementation->outFaceFragmentB.get();
}

const double *RVD::faceAreasACuda() const {
  return implementation->outFaceAreasA.get();
}

const double *RVD::faceAreasBCuda() const {
  return implementation->outFaceAreasB.get();
}

const glm::dvec3 *RVD::faceAreaVectorsACuda() const {
  return implementation->outFaceAreaVectorsA.get();
}

const glm::dvec3 *RVD::faceAreaVectorsBCuda() const {
  return implementation->outFaceAreaVectorsB.get();
}

const glm::dvec3 *RVD::faceMomentsACuda() const {
  return implementation->outFaceMomentsA.get();
}

const glm::dvec3 *RVD::faceMomentsBCuda() const {
  return implementation->outFaceMomentsB.get();
}

const uint8_t *RVD::faceTypesCuda() const {
  return implementation->outFaceTypes.get();
}

const uint32_t *RVD::faceDomainFacesCuda() const {
  return implementation->outFaceDomainFaces.get();
}

const uint32_t *RVD::faceLoopOffsetsCuda() const {
  return implementation->outFaceLoopOffsets.get();
}

const uint32_t *RVD::loopVertexOffsetsCuda() const {
  return implementation->outLoopVertexOffsets.get();
}

const glm::dvec3 *RVD::loopVerticesCuda() const {
  return implementation->outLoopVertices.get();
}

const uint32_t *RVD::cellFragmentOffsetsCuda() const {
  return implementation->outCellFragmentOffsets.get();
}

const uint32_t *RVD::cellFragmentsCuda() const {
  return implementation->outCellFragments.get();
}

const uint32_t *RVD::boundaryFaceIndicesCuda() const {
  return implementation->outBoundaryFaceIndices.get();
}

const uint32_t *RVD::contactCouplingFaceACuda() const {
  return implementation->outContactCouplingFaceA.get();
}

const uint32_t *RVD::contactCouplingFragmentACuda() const {
  return implementation->outContactCouplingFragmentA.get();
}

const uint32_t *RVD::contactCouplingFaceBCuda() const {
  return implementation->outContactCouplingFaceB.get();
}

const uint32_t *RVD::contactCouplingFragmentBCuda() const {
  return implementation->outContactCouplingFragmentB.get();
}

const double *RVD::contactCouplingAreasCuda() const {
  return implementation->outContactCouplingAreas.get();
}

const uint32_t *RVD::fragmentToSpaceIndexCuda() const {
  return implementation->outFragmentToSpaceIndex.get();
}

const uint32_t *RVD::spaceToFragmentIndexCuda() const {
  return implementation->outSpaceToFragmentIndex.get();
}

const uint32_t *RVD::seedToSpaceIndexCuda() const {
  return implementation->outSeedToSpaceIndex.get();
}

uint32_t RVD::fragmentCountCuda() const {
  return implementation->outFragmentCount;
}

uint32_t RVD::faceCountCuda() const {
  return implementation->outFaceCount;
}

uint32_t RVD::loopCountCuda() const {
  return implementation->outLoopCount;
}

uint32_t RVD::loopVertexCountCuda() const {
  return implementation->outLoopVertexCount;
}

uint32_t RVD::boundaryFaceCountCuda() const {
  return implementation->outBoundaryCount;
}

uint32_t RVD::contactCouplingCountCuda() const {
  return implementation->outContactCount;
}

uint32_t RVD::spaceFragmentCountCuda() const {
  return implementation->outSpaceFragmentCount;
}

uint32_t RVD::seedCountCuda() const {
  return implementation->outSeedCount;
}

bool RVD::hasUniqueSeedToSpaceMapping() const {
  return implementation->outHasUniqueSeedToSpaceMapping;
}

} // namespace voronoi
