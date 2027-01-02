#include "RVD.hpp"
#include "RVDBaseCells.cuh"
#include "RVDBaseFaceTopology.hpp"
#include "RVDRestriction.cuh"
#include "RVDFaceCut.cuh"

#include "RVDFragments.cuh"
#include "RVDBaseFacePartition.cuh"
#include "RVDModelGeometry.cuh"
#include "RVDSurfacePartition.cuh"
#include "RVDSurfacePartition.hpp"
#include "RVDSurfaceGeometry.cuh"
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

__global__ void countFragmentFaceSidesKernel(
    uint32_t faceCount,
    const uint32_t *faceFragmentA,
    const uint32_t *faceFragmentB,
    uint32_t fragmentCount,
    uint32_t *counts) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  const uint32_t a = faceFragmentA[face];
  const uint32_t b = faceFragmentB[face];
  if (a < fragmentCount) atomicAdd(&counts[a], 1u);
  if (b < fragmentCount) atomicAdd(&counts[b], 1u);
}

__global__ void initializeFragmentFaceCursorKernel(
    uint32_t fragmentCount,
    const uint32_t *offsets,
    uint32_t *cursor) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment < fragmentCount) cursor[fragment] = offsets[fragment];
}

__global__ void scatterFragmentFaceSidesKernel(
    uint32_t faceCount,
    const uint32_t *faceFragmentA,
    const uint32_t *faceFragmentB,
    uint32_t fragmentCount,
    uint32_t *cursor,
    uint32_t *faceSides) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  const uint32_t a = faceFragmentA[face];
  if (a < fragmentCount) {
    const uint32_t slot = atomicAdd(&cursor[a], 1u);
    faceSides[slot] = face * 2u;
  }
  const uint32_t b = faceFragmentB[face];
  if (b < fragmentCount) {
    const uint32_t slot = atomicAdd(&cursor[b], 1u);
    faceSides[slot] = face * 2u + 1u;
  }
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
  TopologyErrorSpaceMapping = 5u,
  TopologyErrorLoopOffset = 6u,
  TopologyErrorFaceLoop = 7u,
  TopologyErrorFragmentFace = 8u,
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
    const double *faceAreas,
    const double3 *faceAreaVectors,
    const double3 *faceMoments,
    unsigned long long *invalid) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;

  const double area = faceAreas[face];
  if (!(area > 0.0) || !isfinite(area)) {
    reportTopologyError(invalid, TopologyErrorFaceLoop, face);
    return;
  }
  const double3 normal = cudaMath::mul3(faceAreaVectors[face], 1.0 / area);
  const double3 centroid = cudaMath::mul3(faceMoments[face], 1.0 / area);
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
            cudaMath::sub3(loopAreaVector, faceAreaVectors[face])) <= areaTolerance)) {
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
    const uint32_t *ownerModelIds,
    const double3 *centroids,
    const double *volumes,
    unsigned long long *invalid) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const double volume = volumes[fragment];
  const double3 centroid = centroids[fragment];
  if (!(volume > 0.0) || !isfinite(volume) ||
      !isfinite(centroid.x) || !isfinite(centroid.y) || !isfinite(centroid.z) ||
      ownerModelIds[fragment] == ExteriorRegionId ||
      ownerModelIds[fragment] == UnresolvedMaterial) {
    reportTopologyError(invalid, TopologyErrorFragment, fragment);
  }
}

__global__ void validatePublishedFacesKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    const uint32_t *fragmentA,
    const uint32_t *fragmentB,
    const double *areas,
    const double3 *areaVectors,
    const double3 *moments,
    const uint8_t *types,
    const uint32_t *boundaryElements,
    uint32_t domainElementCount,
    unsigned long long *invalid) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  const uint32_t a = fragmentA[face];
  const uint32_t b = fragmentB[face];
  const double area = areas[face];
  const double3 vector = areaVectors[face];
  const double3 moment = moments[face];
  const uint8_t type = types[face];
  const uint32_t boundaryElement = boundaryElements[face];
  const bool hasA = a != InvalidId && a < fragmentCount;
  const bool hasB = b != InvalidId && b < fragmentCount;
  const bool finite =
      isfinite(area) &&
      isfinite(vector.x) && isfinite(vector.y) && isfinite(vector.z) &&
      isfinite(moment.x) && isfinite(moment.y) && isfinite(moment.z);
  bool valid = hasA && finite && area > 0.0;
  if (type == uint8_t(FaceType::Shared)) {
    valid = valid && hasB && a != b && boundaryElement == InvalidId;
  } else if (type == uint8_t(FaceType::DomainBoundary)) {
    valid = valid && !hasB && b == InvalidId &&
        boundaryElement != InvalidId && boundaryElement < domainElementCount;
  } else if (type == uint8_t(FaceType::MaterialBoundary)) {
    valid = valid && !hasB && b == InvalidId && boundaryElement == InvalidId;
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
  if (index == seedCount) {
    if (cellFragmentOffsets[index] != membershipCount) {
      reportTopologyError(invalid, TopologyErrorCellCsr, index);
    }
    return;
  }
  const uint32_t begin = cellFragmentOffsets[index];
  const uint32_t end = cellFragmentOffsets[index + 1u];
  if (begin > end || end > membershipCount ||
      (index == 0u && begin != 0u) ||
      (index > 0u && begin < cellFragmentOffsets[index - 1u])) {
    reportTopologyError(invalid, TopologyErrorCellCsr, index);
    return;
  }
  for (uint32_t entry = begin; entry < end; ++entry) {
    const uint32_t fragment = cellFragments[entry];
    if (fragment >= fragmentCount) {
      reportTopologyError(invalid, TopologyErrorCellCsr, index);
      return;
    }
    if (entry > begin && cellFragments[entry - 1u] >= fragment) {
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

__global__ void validateSpaceMappingKernel(
    uint32_t spaceCount,
    uint32_t fragmentCount,
    const uint32_t *spaceToFragment,
    const uint32_t *fragmentToSpace,
    const uint32_t *fragmentOwnerModelIds,
    unsigned long long *invalid) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t limit = spaceCount > fragmentCount ? spaceCount : fragmentCount;
  if (index >= limit) return;
  if (index < spaceCount) {
    const uint32_t fragment = spaceToFragment[index];
    if (fragment >= fragmentCount || fragmentToSpace[fragment] != index) {
      reportTopologyError(invalid, TopologyErrorSpaceMapping, index);
    }
  }
  if (index < fragmentCount) {
    const uint32_t space = fragmentToSpace[index];
    if (fragmentOwnerModelIds[index] == InvalidId) {
      if (space >= spaceCount || spaceToFragment[space] != index) {
        reportTopologyError(invalid, TopologyErrorSpaceMapping, index);
      }
    } else if (space != InvalidId) {
      reportTopologyError(invalid, TopologyErrorSpaceMapping, index);
    }
  }
}

__global__ void validateFragmentFaceOffsetsKernel(
    uint32_t fragmentCount,
    uint32_t sideCount,
    const uint32_t *fragmentFaceOffsets,
    unsigned long long *invalid) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index > fragmentCount) return;
  const uint32_t value = fragmentFaceOffsets[index];
  if (value > sideCount ||
      (index == 0u && value != 0u) ||
      (index > 0u && value < fragmentFaceOffsets[index - 1u]) ||
      (index == fragmentCount && value != sideCount)) {
    reportTopologyError(invalid, TopologyErrorFragmentFace, index);
  }
}

__global__ void validateFragmentFaceSidesKernel(
    uint32_t sideCount,
    uint32_t faceCount,
    uint32_t fragmentCount,
    const uint32_t *fragmentFaceSides,
    const uint32_t *faceFragmentA,
    const uint32_t *faceFragmentB,
    uint32_t *seenSides,
    unsigned long long *invalid) {
  const uint32_t entry = blockIdx.x * blockDim.x + threadIdx.x;
  if (entry >= sideCount) return;
  const uint32_t sideId = fragmentFaceSides[entry];
  const uint32_t face = sideId >> 1u;
  if (face >= faceCount) {
    reportTopologyError(invalid, TopologyErrorFragmentFace, entry);
    return;
  }
  const uint32_t owner = (sideId & 1u) == 0u ? faceFragmentA[face] : faceFragmentB[face];
  if (owner >= fragmentCount) {
    reportTopologyError(invalid, TopologyErrorFragmentFace, entry);
    return;
  }
  if (atomicOr(&seenSides[sideId], 1u) != 0u) {
    reportTopologyError(invalid, TopologyErrorFragmentFace, entry);
  }
}

__global__ void validateFragmentFaceCsrKernel(
    uint32_t fragmentCount,
    uint32_t faceCount,
    uint32_t sideCount,
    const uint32_t *fragmentFaceOffsets,
    const uint32_t *fragmentFaceSides,
    const uint32_t *faceFragmentA,
    const uint32_t *faceFragmentB,
    unsigned long long *invalid) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const uint32_t begin = fragmentFaceOffsets[fragment];
  const uint32_t end = fragmentFaceOffsets[fragment + 1u];
  if (begin > end || end > sideCount) {
    reportTopologyError(invalid, TopologyErrorFragmentFace, fragment);
    return;
  }
  for (uint32_t entry = begin; entry < end; ++entry) {
    const uint32_t sideId = fragmentFaceSides[entry];
    const uint32_t face = sideId >> 1u;
    if (face >= faceCount) {
      reportTopologyError(invalid, TopologyErrorFragmentFace, entry);
      return;
    }
    const uint32_t owner = (sideId & 1u) == 0u ? faceFragmentA[face] : faceFragmentB[face];
    if (owner != fragment) {
      reportTopologyError(invalid, TopologyErrorFragmentFace, entry);
      return;
    }
  }
}

__global__ void validateFragmentFaceCoverageKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    const uint32_t *faceFragmentA,
    const uint32_t *faceFragmentB,
    const uint32_t *seenSides,
    unsigned long long *invalid) {
  const uint32_t sideId = blockIdx.x * blockDim.x + threadIdx.x;
  if (sideId >= 2u * faceCount) return;
  const uint32_t face = sideId >> 1u;
  const uint32_t owner = (sideId & 1u) == 0u ? faceFragmentA[face] : faceFragmentB[face];
  const bool expected = owner < fragmentCount;
  if (expected != (seenSides[sideId] != 0u)) {
    reportTopologyError(invalid, TopologyErrorFragmentFace, sideId);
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

    cudaGeometry::DeviceModelGeometry domainGeometry;
    outDomainElementCount = 0u;
    std::vector<uint32_t> domainTriangleComponents;
    uint32_t domainComponentCount = 0u;
    std::vector<int32_t> domainComponentSigns;
    if (!stage([&] {
          ModelGeometry domainSource = *input.domainGeometry;
          domainSource.runtimeModelId = ExteriorRegionId;
          if (!cudaGeometry::uploadDomainGeometry(
                  domainSource, domainGeometry, result.geometryStatus, stream)) {
            return false;
          }
          if (!cudaGeometry::buildGeometryComponents(
                  *input.domainGeometry->indices,
                  domainTriangleComponents,
                  domainComponentCount)) {
            std::cerr << "[RVD] failed to construct domain components" << std::endl;
            return false;
          }
          if (!cudaGeometry::computeGeometryComponentVolumeSigns(
                  *input.domainGeometry->positions,
                  *input.domainGeometry->indices,
                  domainTriangleComponents,
                  domainComponentCount,
                  domainComponentSigns)) {
            std::cerr << "[RVD] failed to classify domain component orientation" << std::endl;
            return false;
          }
          if (!cudaGeometry::uploadTriangleComponents(
                  domainGeometry, domainTriangleComponents,
                  domainComponentCount, stream)) {
            return false;
          }
          outDomainElementCount = uint32_t(domainGeometry.triangles.size());
          return true;
        })) {
      return false;
    }

    if (!stage([&] {
          for (const ModelGeometry &source : *input.embeddedGeometries) {
            if (source.runtimeModelId == InvalidId ||
                source.runtimeModelId == UnresolvedMaterial ||
                source.runtimeModelId == ExteriorRegionId) {
              std::cerr << "[RVD] embedded geometry uses a reserved model id"
                        << std::endl;
              return false;
            }
            if (source.positions == nullptr || source.indices == nullptr) {
              std::cerr << "[RVD] embedded geometry descriptor is incomplete model="
                        << source.runtimeModelId << std::endl;
              return false;
            }
            const std::vector<glm::vec3> &positions = *source.positions;
            const std::vector<uint32_t> &indices = *source.indices;
            if (indices.size() % 3u != 0u) {
              std::cerr << "[RVD] embedded geometry indices are invalid model="
                        << source.runtimeModelId << std::endl;
              return false;
            }
            std::vector<glm::vec4> samplePoints;
            samplePoints.reserve(positions.size() + indices.size() / 3u);
            for (const glm::vec3 &position : positions) {
              samplePoints.emplace_back(position.x, position.y, position.z, 1.0f);
            }
            for (size_t t = 0u; t < indices.size() / 3u; ++t) {
              const uint32_t i0 = indices[t * 3u];
              const uint32_t i1 = indices[t * 3u + 1u];
              const uint32_t i2 = indices[t * 3u + 2u];
              if (i0 >= positions.size() || i1 >= positions.size() ||
                  i2 >= positions.size()) {
                std::cerr << "[RVD] embedded geometry index out of range model="
                          << source.runtimeModelId << std::endl;
                return false;
              }
              const glm::vec3 centroid =
                  (positions[i0] + positions[i1] + positions[i2]) / 3.0f;
              const glm::vec3 midpoint01 = (positions[i0] + positions[i1]) * 0.5f;
              const glm::vec3 midpoint12 = (positions[i1] + positions[i2]) * 0.5f;
              const glm::vec3 midpoint20 = (positions[i2] + positions[i0]) * 0.5f;
              samplePoints.emplace_back(
                  centroid.x, centroid.y, centroid.z, 1.0f);
              samplePoints.emplace_back(
                  midpoint01.x, midpoint01.y, midpoint01.z, 1.0f);
              samplePoints.emplace_back(
                  midpoint12.x, midpoint12.y, midpoint12.z, 1.0f);
              samplePoints.emplace_back(
                  midpoint20.x, midpoint20.y, midpoint20.z, 1.0f);
            }
            if (samplePoints.empty()) continue;
            std::vector<uint32_t> classifications;
            if (!cudaGeometry::classifyGeometryPoints(
                    domainGeometry, samplePoints, classifications, stream)) {
              std::cerr << "[RVD] failed to classify embedded geometry against domain model="
                        << source.runtimeModelId << std::endl;
              return false;
            }
            for (size_t i = 0u; i < classifications.size(); ++i) {
              if (classifications[i] != cudaGeometry::PointInside) {
                std::cerr << "[RVD] embedded geometry model="
                          << source.runtimeModelId
                          << " is not contained inside the domain (sample="
                          << i << " class=" << classifications[i] << ")"
                          << std::endl;
                return false;
              }
            }
          }
          return true;
        })) {
      return false;
    }

    std::vector<glm::vec4> compactedSeeds;
    if (!stage([&] {
          std::vector<uint32_t> seedClasses;
          if (!cudaGeometry::classifyGeometryPoints(
                  domainGeometry, *input.seeds, seedClasses, stream)) {
            std::cerr << "[RVD] failed to classify seeds against domain" << std::endl;
            return false;
          }
          compactedSeeds.reserve(input.seeds->size());
          for (size_t i = 0u; i < input.seeds->size(); ++i) {
            const uint32_t classification = seedClasses[i];
            if (classification == cudaGeometry::PointInside) {
              compactedSeeds.push_back((*input.seeds)[i]);
            } else if (classification == cudaGeometry::PointOutside) {
              continue;
            } else {
              std::cerr << "[RVD] seed " << i
                        << " is not strictly inside the domain (class="
                        << classification << ")" << std::endl;
              return false;
            }
          }
          if (compactedSeeds.empty()) {
            std::cerr << "[RVD] no seeds lie strictly inside the domain" << std::endl;
            return false;
          }
          if (compactedSeeds.size() < 4u) {
            std::cerr << "[RVD] domain requires at least 4 seeds strictly inside (retained="
                      << compactedSeeds.size() << ")" << std::endl;
            return false;
          }
          if (domainComponentCount > 1u) {
            std::vector<double> windings;
            if (!cudaGeometry::computeGeometryPointComponentWindings(
                    domainGeometry, compactedSeeds, windings, stream)) {
              std::cerr << "[RVD] failed to classify domain component occupancy" << std::endl;
              return false;
            }
            std::vector<uint8_t> covered(domainComponentCount, 0u);
            for (size_t seed = 0u; seed < compactedSeeds.size(); ++seed) {
              for (uint32_t component = 0u; component < domainComponentCount; ++component) {
                const double winding =
                    windings[seed * size_t(domainComponentCount) + component];
                const int32_t sign = component < domainComponentSigns.size()
                    ? domainComponentSigns[component] : 0;
                if (sign > 0 && winding > 0.5) covered[component] = 1u;
                else if (sign < 0 && winding < -0.5) covered[component] = 1u;
                else if (sign == 0 && fabs(winding) > 0.5) covered[component] = 1u;
              }
            }
            bool hasPositiveComponent = false;
            for (uint32_t component = 0u; component < domainComponentCount; ++component) {
              const int32_t sign = component < domainComponentSigns.size()
                  ? domainComponentSigns[component] : 0;
              if (sign > 0) hasPositiveComponent = true;
            }
            for (uint32_t component = 0u; component < domainComponentCount; ++component) {
              const int32_t sign = component < domainComponentSigns.size()
                  ? domainComponentSigns[component] : 0;
              if (hasPositiveComponent && sign <= 0) continue;
              if (covered[component] == 0u) {
                std::cerr << "[RVD] disconnected domain component " << component
                          << " contains no retained seed" << std::endl;
                return false;
              }
            }
          }
          return true;
        })) {
      return false;
    }

    if (!stage([&] {
          return input.seedSpatialIndex->buildSpatialIndex(compactedSeeds);
        })) {
      std::cerr << "[RVD] KNN buildSpatialIndex failed" << std::endl;
      return false;
    }

    std::vector<cudaGeometry::DeviceModelGeometry> geometries;
    if (!stage([&] {
          return cudaGeometry::uploadGeometries(
              input, geometries, result.geometryStatus, stream);
        })) {
      return false;
    }

    std::vector<glm::vec4> relaxedSeeds = compactedSeeds;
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
            const double meanSpacing = std::cbrt(double(domainSize.x) * double(domainSize.y) * double(domainSize.z) / double(lloydDomain.count));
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
            if (lastMovedCount == 0 &&
                lloydDomain.count == relaxedSeeds.size()) {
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

    if (!stage([&] {
          const uint32_t initial = RvdGeneratedVertexIdBit;
          return baseDomain.devGeneratedVertexCursor.allocate(1u) &&
              cudaUtils::cudaCheck(
                  cudaMemcpyAsync(baseDomain.devGeneratedVertexCursor.get(), &initial,
                                  sizeof(uint32_t), cudaMemcpyHostToDevice, stream),
                  "initialize generated vertex cursor");
        })) {
      return false;
    }

    BaseFaceTopology faceTopology;
    if (!stage([&] {
          return buildCellPlaneOffsets(baseDomain, stream) &&
              buildBaseFaces(baseDomain, faceTopology, stream);
        })) {
      return false;
    }

    std::vector<ModelRestriction> models;
    ModelRestriction domainRestriction;
    if (!stage([&] {
          if (!restrictModelGeometry(
                  effectiveInput, config, domainGeometry, baseDomain,
                  domainRestriction, stream)) {
            std::cerr << "[RVD] domain restriction failed" << std::endl;
            return false;
          }
          const bool restricted =
              restrictModels(effectiveInput, config, geometries, baseDomain, models);
          baseDomain.devBounds.reset();
          return restricted;
        })) {
      return false;
    }
    if (!stage([&] {
          if (!canonicalizeFaceCutVertices(models, &domainRestriction, stream)) {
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
    const cudaGeometry::DeviceModelGeometryView domainView = domainGeometry.view();

    if (!stage([&] {
          return buildFacePartitionsGPU(
              baseDomain, faceTopology, geometryViews, models,
              domainView, domainRestriction, stream);
        })) {
      std::cerr << "[RVD] face partition failed" << std::endl;
      return false;
    }
    for (auto &model : models) {
      model.devFaceSegments.reset();
      model.devFaceSegmentOffsets.reset();
    }
    domainRestriction.devFaceSegments.reset();
    domainRestriction.devFaceSegmentOffsets.reset();

    SurfacePartitionDevice surfacePartition;
    if (!stage([&] {
          return buildSurfacePartition(
              models,
              geometryViews,
              domainRestriction,
              domainView,
              baseDomain,
              surfacePartition,
              stream);
        })) {
      std::cerr << "[RVD] surface adjacency construction failed" << std::endl;
      return false;
    }
    std::vector<IntrinsicRegionIncidence> regionIncidences;
    if (!stage([&] {
          return resolveIntrinsicSurfaceRegions(
              geometries, surfacePartition, regionIncidences, stream);
        })) {
      std::cerr << "[RVD] intrinsic surface incidence resolution failed" << std::endl;
      clearGpuTopology();
      return false;
    }
    for (auto &model : models) {
      model.devSurfaces.reset();
      model.devSurfaceNormals.reset();
      model.devRestrictedVertices.reset();
    }
    domainRestriction.devSurfaces.reset();
    domainRestriction.devSurfaceNormals.reset();
    domainRestriction.devRestrictedVertices.reset();
    domainRestriction.devRestrictedVertexKeys.reset();
    geometryViews.clear();
    geometries.clear();

    uint32_t totalBaseFragmentFaces = 0;
    if (!stage([&] {
          return buildFragmentsAndFaces(
              effectiveInput,
              baseDomain,
              faceTopology,
              models,
              domainRestriction,
              surfacePartition,
              totalBaseFragmentFaces,
              candidate,
              stream);
        })) {
      std::cerr << "[RVD] cell/material fragment assembly failed" << std::endl;
      return false;
    }

    if (!stage([&] {
          return buildCellNeighborCSR(
              faceTopology,
              baseDomain.count,
              result.cellNeighborOffsets,
              result.cellNeighbors,
              stream);
        })) {
      std::cerr << "[RVD] display neighbor adjacency failed" << std::endl;
      clearGpuTopology();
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
    cudaUtils::CudaBuffer<uint32_t> surfaceRegionFinalFragments;
    if (!stage([&] {
          if (!agglomerateFragments(
                  baseDomain,
                  domainRestriction.devMoments.get(),
                  totalBaseFragmentFaces, candidate,
                  fragmentFacesScratch,
                  outFaceFragmentA,
                  outFaceFragmentB,
                  outFaceAreas, outFaceAreaVectors, outFaceMoments, outFaceTypes,
                  outFaceBoundaryElements,
                  outFaceCount,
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
                  outCellFullyOccupied,
                  outCellMembershipCount,
                  surfaceRegionFinalFragments,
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
    if (!stage([&] {
          std::vector<uint32_t> runtimeModelIds;
          runtimeModelIds.reserve(input.embeddedGeometries->size());
          for (const ModelGeometry &geometry : *input.embeddedGeometries) {
            runtimeModelIds.push_back(geometry.runtimeModelId);
          }
          return finalizeSurfaceIncidence(
              regionIncidences,
              surfaceRegionFinalFragments,
              surfacePartition.regionCount,
              outFragmentCount,
              runtimeModelIds,
              outSurfaceIncidence,
              stream);
        })) {
      std::cerr << "[RVD] final surface incidence resolution failed" << std::endl;
      clearGpuTopology();
      return false;
    }
    surfaceRegionFinalFragments.reset();
    regionIncidences.clear();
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
    const SurfaceGeometryStatus displaySurfaceStatus = buildSurfaceVertexGeometry(
        surfacePartition,
        uint32_t(input.embeddedGeometries != nullptr ? input.embeddedGeometries->size() : 0u),
        result.surfaceVertices,
        result.domainSurfaceVertexCount,
        result.embeddedSurfaceVertexCounts,
        stream);
    const cudaError_t displaySurfaceSync = cudaStreamSynchronize(stream);
    if (displaySurfaceSync != cudaSuccess ||
        displaySurfaceStatus == SurfaceGeometryStatus::CudaFailure) {
      std::cerr << "[RVD] display surface geometry failed"
                << (displaySurfaceSync != cudaSuccess
                        ? ": "
                        : " (CUDA failure)")
                << (displaySurfaceSync != cudaSuccess
                        ? cudaGetErrorString(displaySurfaceSync)
                        : "")
                << std::endl;
      clearGpuTopology();
      return false;
    }
    if (displaySurfaceStatus == SurfaceGeometryStatus::GeometryRejected) {
      std::cerr << "[RVD] display surface geometry rejected; continuing without display surface"
                << std::endl;
      result.surfaceVertices.reset();
      result.domainSurfaceVertexCount = 0u;
      result.embeddedSurfaceVertexCounts.clear();
    } else {
      uint64_t resultVertexTotal = result.domainSurfaceVertexCount;
      for (uint32_t count : result.embeddedSurfaceVertexCounts) {
        resultVertexTotal += uint64_t(count);
      }
      if (resultVertexTotal != uint64_t(result.surfaceVertices.size()) ||
          resultVertexTotal > uint64_t(std::numeric_limits<uint32_t>::max())) {
        std::cerr << "[RVD] display surface vertex counts are inconsistent; clearing display surface"
                  << std::endl;
        result.surfaceVertices.reset();
        result.domainSurfaceVertexCount = 0u;
        result.embeddedSurfaceVertexCounts.clear();
      }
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
    outFragmentOwnerModelIds.reset();
    outFragmentCentroids.reset();
    outFragmentVolumes.reset();
    outFaceFragmentA.reset();
    outFaceFragmentB.reset();
    outFaceAreas.reset();
    outFaceAreaVectors.reset();
    outFaceMoments.reset();
    outFaceTypes.reset();
    outFaceBoundaryElements.reset();
    outFaceLoopOffsets.reset();
    outLoopVertexOffsets.reset();
    outLoopVertices.reset();
    outCellFragmentOffsets.reset();
    outCellFragments.reset();
    outCellFullyOccupied.reset();
    outFragmentFaceOffsets.reset();
    outFragmentFaceSides.reset();
    outBoundaryFaceIndices.reset();
    outContactCouplingFaceA.reset();
    outContactCouplingFragmentA.reset();
    outContactCouplingFaceB.reset();
    outContactCouplingFragmentB.reset();
    outContactCouplingAreas.reset();
    outFragmentToSpaceIndex.reset();
    outSpaceToFragmentIndex.reset();
    outSurfaceIncidence.runtimeModelIds.clear();
    outSurfaceIncidence.vertexCounts.clear();
    outSurfaceIncidence.vertexOffsets.reset();
    outSurfaceIncidence.vertexFragments.reset();
    outFragmentCount = 0;
    outFaceCount = 0;
    outLoopCount = 0;
    outLoopVertexCount = 0;
    outBoundaryCount = 0;
    outCellMembershipCount = 0;
    outContactCount = 0;
    outSpaceFragmentCount = 0;
    outSeedCount = 0;
    outDomainElementCount = 0;
  }

  bool publishDerivedTopology(uint32_t seedCount) {
    cudaUtils::CudaBuffer<uint8_t> scratch;

    uint32_t boundaryCount = 0u;
    uint32_t sideCount = 0u;
    uint32_t spaceFragmentCount = 0u;
    cudaUtils::CudaBuffer<uint32_t> boundaryFlags, boundaryOffsets;
    cudaUtils::CudaBuffer<uint32_t> sideCounts, sideOffsets;
    cudaUtils::CudaBuffer<uint32_t> spaceFlags, spaceOffsets;

    if (outFaceCount > 0u) {
      if (!boundaryFlags.allocate(outFaceCount) ||
          !boundaryOffsets.allocate(size_t(outFaceCount) + 1u)) {
        return false;
      }
      markBoundaryFacesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outFaceTypes.get(), boundaryFlags.get());
      if (!rvdHost::checkLaunch("launch markBoundaryFacesKernel") ||
          !rvdHost::exclusiveSum(
              boundaryFlags.get(), boundaryOffsets.get(), int(outFaceCount), scratch, stream)) {
        return false;
      }
    }

    if (outFragmentCount > 0u && outFaceCount > 0u) {
      if (!sideCounts.allocate(outFragmentCount) ||
          !sideOffsets.allocate(size_t(outFragmentCount) + 1u) ||
          !rvdHost::zero(sideCounts.get(), size_t(outFragmentCount) * sizeof(uint32_t), stream,
                         "clear fragment face side counts")) {
        return false;
      }
      countFragmentFaceSidesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outFaceFragmentA.get(), outFaceFragmentB.get(),
          outFragmentCount, sideCounts.get());
      if (!rvdHost::checkLaunch("launch countFragmentFaceSidesKernel") ||
          !rvdHost::inclusiveSum(sideCounts.get(), sideOffsets.get() + 1u, int(outFragmentCount), scratch, stream) ||
          !cudaUtils::cudaCheck(cudaMemsetAsync(sideOffsets.get(), 0, sizeof(uint32_t), stream),
                                "initialize fragment face offsets")) {
        return false;
      }
    }

    if (outCellFragmentOffsets.size() != size_t(seedCount) + 1u ||
        outCellFragments.size() != outCellMembershipCount) {
      std::cerr << "[RVD] cell fragment membership table is inconsistent"
                << std::endl;
      return false;
    }

    if (outFragmentCount > 0u) {
      if (!spaceFlags.allocate(outFragmentCount) ||
          !spaceOffsets.allocate(size_t(outFragmentCount) + 1u)) {
        return false;
      }
      markSpaceFragmentsKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, outFragmentOwnerModelIds.get(), spaceFlags.get());
      if (!rvdHost::checkLaunch("launch markSpaceFragmentsKernel") ||
          !rvdHost::exclusiveSum(
              spaceFlags.get(), spaceOffsets.get(), int(outFragmentCount), scratch, stream)) {
        return false;
      }
    }

    uint32_t *countReadback = nullptr;
    if (!cudaUtils::cudaCheck(cudaHostAlloc(
            reinterpret_cast<void **>(&countReadback), 5u * sizeof(uint32_t),
            cudaHostAllocPortable), "allocate topology count readback")) return false;
    std::fill(countReadback, countReadback + 5u, 0u);
    bool countCopiesQueued = true;
    if (outFaceCount > 0u) {
      countCopiesQueued = cudaUtils::cudaCheck(cudaMemcpyAsync(countReadback + 0u,
                boundaryFlags.get() + outFaceCount - 1u, sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream), "read boundary face flag") &&
          cudaUtils::cudaCheck(cudaMemcpyAsync(countReadback + 1u,
                boundaryOffsets.get() + outFaceCount - 1u, sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream), "read boundary face offset");
    }
    if (countCopiesQueued && outFragmentCount > 0u && outFaceCount > 0u) {
      countCopiesQueued = cudaUtils::cudaCheck(cudaMemcpyAsync(countReadback + 2u,
            sideOffsets.get() + outFragmentCount, sizeof(uint32_t),
            cudaMemcpyDeviceToHost, stream), "read fragment face side count");
    }
    if (countCopiesQueued && outFragmentCount > 0u) {
      countCopiesQueued = cudaUtils::cudaCheck(cudaMemcpyAsync(countReadback + 3u,
                spaceOffsets.get() + outFragmentCount - 1u, sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream), "read space fragment offset") &&
          cudaUtils::cudaCheck(cudaMemcpyAsync(countReadback + 4u,
                spaceFlags.get() + outFragmentCount - 1u, sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream), "read space fragment flag");
    }
    if (!countCopiesQueued) {
      cudaFreeHost(countReadback);
      return false;
    }
    if (!cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync topology counts")) {
      cudaFreeHost(countReadback);
      return false;
    }
    if (outFaceCount > 0u) boundaryCount = countReadback[1] + countReadback[0];
    if (outFragmentCount > 0u) {
      sideCount = countReadback[2];
      spaceFragmentCount = countReadback[3] + countReadback[4];
    }
    cudaFreeHost(countReadback);

    if (!outBoundaryFaceIndices.allocate(boundaryCount)) return false;
    if (boundaryCount > 0u) {
      scatterBoundaryFacesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, boundaryFlags.get(), boundaryOffsets.get(),
          outBoundaryFaceIndices.get());
      if (!rvdHost::checkLaunch("launch scatterBoundaryFacesKernel")) return false;
    }
    outBoundaryCount = boundaryCount;

    if (outFragmentCount > 0u && outFaceCount > 0u) {
      cudaUtils::CudaBuffer<uint32_t> cursor;
      if (!outFragmentFaceSides.allocate(sideCount) || !cursor.allocate(outFragmentCount)) return false;
      initializeFragmentFaceCursorKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, sideOffsets.get(), cursor.get());
      scatterFragmentFaceSidesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outFaceFragmentA.get(), outFaceFragmentB.get(),
          outFragmentCount, cursor.get(), outFragmentFaceSides.get());
      if (!rvdHost::checkLaunch("launch scatterFragmentFaceSidesKernel")) return false;
      outFragmentFaceOffsets = std::move(sideOffsets);
    }

    if (outFragmentCount == 0u || seedCount == 0u) return true;

    if (!outFragmentToSpaceIndex.allocate(outFragmentCount) ||
        !outSpaceToFragmentIndex.allocate(spaceFragmentCount)) {
      return false;
    }
    scatterSpaceFragmentsKernel<<<
        rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
        outFragmentCount, spaceFlags.get(), spaceOffsets.get(),
        outFragmentToSpaceIndex.get(), outSpaceToFragmentIndex.get());
    if (!rvdHost::checkLaunch("launch scatterSpaceFragmentsKernel")) {
      return false;
    }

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
    if (outFaceCount > std::numeric_limits<uint32_t>::max() / 2u) return false;
    const size_t seenCapacity = std::max(
        size_t(2u) * outFaceCount, size_t(outFragmentCount));
    cudaUtils::CudaBuffer<uint32_t> seen;
    if (seenCapacity > 0u && !seen.allocate(seenCapacity)) return false;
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
          outFaceAreas.get(),
          reinterpret_cast<const double3 *>(outFaceAreaVectors.get()),
          reinterpret_cast<const double3 *>(outFaceMoments.get()),
          invalid.get());
      validatePublishedFacesKernel<<<
          rvdHost::blockCount(outFaceCount), rvdHost::BlockSize, 0, stream>>>(
          outFaceCount, outFragmentCount,
          outFaceFragmentA.get(), outFaceFragmentB.get(),
          outFaceAreas.get(),
          reinterpret_cast<const double3 *>(outFaceAreaVectors.get()),
          reinterpret_cast<const double3 *>(outFaceMoments.get()),
          outFaceTypes.get(), outFaceBoundaryElements.get(),
          outDomainElementCount, invalid.get());
    }
    if (outFragmentCount > 0u) {
      validatePublishedFragmentsKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, outFragmentOwnerModelIds.get(),
          reinterpret_cast<const double3 *>(outFragmentCentroids.get()),
          outFragmentVolumes.get(), invalid.get());
    }
    if (outBoundaryCount > 0u) {
      validatePublishedBoundaryFacesKernel<<<
          rvdHost::blockCount(outBoundaryCount), rvdHost::BlockSize, 0, stream>>>(
          outBoundaryCount, outFaceCount,
          outBoundaryFaceIndices.get(), outFaceTypes.get(), invalid.get());
    }

    if (outFragmentCount > 0u) {
      if (outFragmentFaceOffsets.size() != size_t(outFragmentCount) + 1u ||
          outFaceCount > std::numeric_limits<uint32_t>::max() / 2u ||
          outFragmentFaceSides.size() >
              size_t(std::numeric_limits<uint32_t>::max()) ||
          outFragmentFaceSides.size() > size_t(2u) * outFaceCount) {
        std::cerr << "[RVD] published fragment face table is inconsistent"
                  << std::endl;
        return false;
      }
      const uint32_t fragmentFaceSideCount =
          uint32_t(outFragmentFaceSides.size());
      if (!rvdHost::zero(
              seen.get(), size_t(2u) * outFaceCount * sizeof(uint32_t),
              stream, "clear fragment face validation")) {
        return false;
      }
      validateFragmentFaceOffsetsKernel<<<
          rvdHost::blockCount(outFragmentCount + 1u), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, fragmentFaceSideCount,
          outFragmentFaceOffsets.get(), invalid.get());
      if (fragmentFaceSideCount > 0u) {
        validateFragmentFaceSidesKernel<<<
            rvdHost::blockCount(fragmentFaceSideCount), rvdHost::BlockSize, 0, stream>>>(
            fragmentFaceSideCount, outFaceCount, outFragmentCount,
            outFragmentFaceSides.get(), outFaceFragmentA.get(),
            outFaceFragmentB.get(), seen.get(), invalid.get());
      }
      validateFragmentFaceCsrKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, outFaceCount, fragmentFaceSideCount,
          outFragmentFaceOffsets.get(), outFragmentFaceSides.get(),
          outFaceFragmentA.get(), outFaceFragmentB.get(), invalid.get());
      if (outFaceCount > 0u) {
        validateFragmentFaceCoverageKernel<<<
            rvdHost::blockCount(2u * outFaceCount), rvdHost::BlockSize, 0, stream>>>(
            outFaceCount, outFragmentCount, outFaceFragmentA.get(),
            outFaceFragmentB.get(), seen.get(), invalid.get());
      }
    }

    if (seedCount > 0u && outFragmentCount > 0u) {
      const size_t fragmentCapacity = size_t(outFragmentCount);
      if (!rvdHost::zero(
              seen.get(), fragmentCapacity * sizeof(uint32_t), stream,
              "clear CSR coverage")) {
        return false;
      }
      validateCellFragmentCsrKernel<<<
          rvdHost::blockCount(seedCount + 1u), rvdHost::BlockSize, 0, stream>>>(
          seedCount, outFragmentCount, outCellMembershipCount,
          outCellFragmentOffsets.get(), outCellFragments.get(),
          seen.get(), invalid.get());
      validateCellFragmentCoverageKernel<<<
          rvdHost::blockCount(outFragmentCount), rvdHost::BlockSize, 0, stream>>>(
          outFragmentCount, seen.get(), invalid.get());
    }

    if (outSpaceFragmentCount > 0u || outFragmentCount > 0u) {
      const uint32_t maxCount =
          outSpaceFragmentCount > outFragmentCount
              ? outSpaceFragmentCount : outFragmentCount;
      validateSpaceMappingKernel<<<
          rvdHost::blockCount(maxCount), rvdHost::BlockSize, 0, stream>>>(
          outSpaceFragmentCount, outFragmentCount,
          outSpaceToFragmentIndex.get(), outFragmentToSpaceIndex.get(),
          outFragmentOwnerModelIds.get(), invalid.get());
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
        case TopologyErrorSpaceMapping: name = "space-mapping"; break;
        case TopologyErrorFragmentFace: name = "fragment-face"; break;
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
    if ((outLoopCount > 0u && outLoopVertexOffsets.size() != size_t(outLoopCount) + 1u) ||
        (outFaceCount > 0u && outFaceLoopOffsets.size() != size_t(outFaceCount) + 1u)) {
      return false;
    }
    return publishDerivedTopology(seedCount) &&
           validatePublishedTopology(seedCount);
  }

  static bool validateInput(const RVDInput &input, std::string &reason) {
    if (!input.seeds || !input.seedSpatialIndex || !input.domainGeometry ||
        !input.embeddedGeometries || input.domainGeometry->positions == nullptr ||
        input.domainGeometry->indices == nullptr) {
      reason = "missing input collection";
      return false;
    }

    const size_t seedCount = input.seeds->size();
    if (seedCount == 0 || seedCount > std::numeric_limits<uint32_t>::max()) {
      reason = "invalid seed count";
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

  cudaUtils::CudaBuffer<uint32_t> outFragmentOwnerModelIds;
  cudaUtils::CudaBuffer<glm::dvec3> outFragmentCentroids;
  cudaUtils::CudaBuffer<double> outFragmentVolumes;
  cudaUtils::CudaBuffer<uint32_t> outFaceFragmentA;
  cudaUtils::CudaBuffer<uint32_t> outFaceFragmentB;
  cudaUtils::CudaBuffer<double> outFaceAreas;
    cudaUtils::CudaBuffer<glm::dvec3> outFaceAreaVectors;
    cudaUtils::CudaBuffer<glm::dvec3> outFaceMoments;
    cudaUtils::CudaBuffer<uint8_t> outFaceTypes;
  cudaUtils::CudaBuffer<uint32_t> outFaceBoundaryElements;
  cudaUtils::CudaBuffer<uint32_t> outFaceLoopOffsets;
  cudaUtils::CudaBuffer<uint32_t> outLoopVertexOffsets;
  cudaUtils::CudaBuffer<glm::dvec3> outLoopVertices;
  cudaUtils::CudaBuffer<uint32_t> outCellFragmentOffsets;
  cudaUtils::CudaBuffer<uint32_t> outCellFragments;
  cudaUtils::CudaBuffer<uint8_t> outCellFullyOccupied;
  cudaUtils::CudaBuffer<uint32_t> outFragmentFaceOffsets;
  cudaUtils::CudaBuffer<uint32_t> outFragmentFaceSides;
  cudaUtils::CudaBuffer<uint32_t> outBoundaryFaceIndices;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFaceA;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFragmentA;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFaceB;
  cudaUtils::CudaBuffer<uint32_t> outContactCouplingFragmentB;
  cudaUtils::CudaBuffer<double> outContactCouplingAreas;
  cudaUtils::CudaBuffer<uint32_t> outFragmentToSpaceIndex;
  cudaUtils::CudaBuffer<uint32_t> outSpaceToFragmentIndex;
  SurfaceIncidenceDevice outSurfaceIncidence;
  uint32_t outFragmentCount = 0;
  uint32_t outFaceCount = 0;
  uint32_t outLoopCount = 0;
  uint32_t outLoopVertexCount = 0;
  uint32_t outBoundaryCount = 0;
  uint32_t outCellMembershipCount = 0;
  uint32_t outContactCount = 0;
  uint32_t outSpaceFragmentCount = 0;
  uint32_t outSeedCount = 0;
  uint32_t outDomainElementCount = 0;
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

const double *RVD::faceAreasCuda() const {
  return implementation->outFaceAreas.get();
}

const glm::dvec3 *RVD::faceAreaVectorsCuda() const {
  return implementation->outFaceAreaVectors.get();
}

const glm::dvec3 *RVD::faceMomentsCuda() const {
  return implementation->outFaceMoments.get();
}

const uint8_t *RVD::faceTypesCuda() const {
  return implementation->outFaceTypes.get();
}

const uint32_t *RVD::faceBoundaryElementsCuda() const {
  return implementation->outFaceBoundaryElements.get();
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

const uint8_t *RVD::cellFullyOccupiedCuda() const {
  return implementation->outCellFullyOccupied.get();
}

const uint32_t *RVD::fragmentFaceOffsetsCuda() const {
  return implementation->outFragmentFaceOffsets.get();
}

const uint32_t *RVD::fragmentFaceSidesCuda() const {
  return implementation->outFragmentFaceSides.get();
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

const uint32_t *RVD::surfaceIncidenceVertexOffsetsCuda() const {
  return implementation->outSurfaceIncidence.vertexOffsets.get();
}

const uint32_t *RVD::surfaceIncidenceVertexFragmentsCuda() const {
  return implementation->outSurfaceIncidence.vertexFragments.get();
}

const std::vector<uint32_t> &RVD::surfaceIncidenceRuntimeModelIds() const {
  return implementation->outSurfaceIncidence.runtimeModelIds;
}

const std::vector<uint32_t> &RVD::surfaceIncidenceVertexCounts() const {
  return implementation->outSurfaceIncidence.vertexCounts;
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

} // namespace voronoi

