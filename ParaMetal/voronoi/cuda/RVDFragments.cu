#include "RVDFragments.cuh"
#include "RVDFragmentPartition.cuh"
#include "RVDBaseFacePartition.cuh"
#include "KNNNeighbors.hpp"
#include "RVDHostUtils.cuh"
#include "../../cuda/CudaMath.cuh"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace voronoi {

namespace {

__global__ void validateBaseMomentsKernel(
    uint32_t cellCount,
    const double4 *baseMoments,
    RvdPackedError *packedError) {
  const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= cellCount) return;
  const double4 raw = baseMoments[cell];
  if (!(raw.w > 0.0) || !isfinite(raw.w) || !isfinite(raw.x) || !isfinite(raw.y) || !isfinite(raw.z)) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::InvalidIndex), cell);
  }
}

__device__ inline bool buildSurfaceLoop(
    const SurfaceRegionOutput &region,
    const double3 *vertices,
    const uint32_t *vertexIds,
    double3 *output,
    uint32_t *outputIds,
    uint32_t capacity,
    uint32_t &keptCount,
    double &twiceArea) {
  if (region.vertexCount < 3u) return false;
  const uint32_t begin = region.firstVertex;
  uint32_t end = begin + region.vertexCount;
  double3 boundsMin = make_double3(1.0e300, 1.0e300, 1.0e300);
  double3 boundsMax = make_double3(-1.0e300, -1.0e300, -1.0e300);
  for (uint32_t v = begin; v < end; ++v) {
    const double3 p = vertices[v];
    boundsMin = make_double3(fmin(boundsMin.x, p.x), fmin(boundsMin.y, p.y), fmin(boundsMin.z, p.z));
    boundsMax = make_double3(fmax(boundsMax.x, p.x), fmax(boundsMax.y, p.y), fmax(boundsMax.z, p.z));
  }
  const double extent = cudaMath::length3(cudaMath::sub3(boundsMax, boundsMin));
  if (!(extent > 0.0) || !isfinite(extent)) return false;
  const double tolerance = 64.0 * DBL_EPSILON * extent;
  const double toleranceSquared = tolerance * tolerance;

  const double3 first = vertices[begin];
  while (end > begin + 1u && cudaMath::lengthSquared3(cudaMath::sub3(vertices[end - 1u], first)) <= toleranceSquared) {
    --end;
  }

  uint32_t count = 0u;
  double twice = 0.0;
  double3 previous = first;
  for (uint32_t v = begin; v < end; ++v) {
    const double3 point = vertices[v];
    if (count > 0u && cudaMath::lengthSquared3(cudaMath::sub3(point, previous)) <= toleranceSquared) {
      continue;
    }
    if (count > 0u) {
      twice += cudaMath::dot3(cudaMath::cross3(cudaMath::sub3(previous, first), cudaMath::sub3(point, first)), region.normal);
    }
    if (output != nullptr) {
      if (count >= capacity) return false;
      output[count] = point;
      if (outputIds != nullptr && vertexIds != nullptr) outputIds[count] = vertexIds[v];
    }
    previous = point;
    ++count;
  }
  keptCount = count;
  twiceArea = twice;
  return count >= 3u && isfinite(twice) && twice != 0.0;
}

__global__ void countSurfaceLoopVerticesKernel(
    uint32_t regionCount,
    const SurfaceRegionOutput *regions,
    const double3 *vertices,
    uint32_t *counts,
    uint32_t *error) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount) return;
  uint32_t kept = 0u;
  double area = 0.0;
  if (!buildSurfaceLoop(regions[regionId], vertices, nullptr, nullptr, nullptr, 0u, kept, area)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], regionId);
    return;
  }
  counts[regionId] = kept;
}

__global__ void appendSurfaceFaceLoopOffsetsKernel(
    uint32_t surfaceFaceCount,
    uint32_t baseFaceCount,
    uint32_t baseLoopCount,
    uint32_t *offsets) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index > surfaceFaceCount) return;
  offsets[baseFaceCount + index] = baseLoopCount + index;
}

__global__ void offsetSurfaceLoopOffsetsKernel(
    uint32_t count,
    uint32_t base,
    uint32_t *offsets) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  offsets[index] += base;
}

__global__ void emitSurfaceLoopVerticesKernel(
    uint32_t regionCount,
    const SurfaceRegionOutput *regions,
    const double3 *vertices,
    const uint32_t *vertexIds,
    const uint32_t *offsets,
    double3 *output,
    uint32_t *outputIds,
    uint32_t *error) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount) return;
  const SurfaceRegionOutput &region = regions[regionId];
  const uint32_t base = offsets[regionId];
  const uint32_t capacity = offsets[regionId + 1u] - base;
  double3 *dst = output + base;
  uint32_t *dstIds = outputIds + base;
  uint32_t kept = 0u;
  double area = 0.0;
  if (!buildSurfaceLoop(region, vertices, vertexIds, dst, dstIds, capacity, kept, area)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], regionId);
    return;
  }
  if (kept != capacity) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], regionId);
    return;
  }
  if (area < 0.0) {
    for (uint32_t i = 0u; i < kept / 2u; ++i) {
      const double3 tmp = dst[i];
      dst[i] = dst[kept - 1u - i];
      dst[kept - 1u - i] = tmp;
      const uint32_t tmpId = dstIds[i];
      dstIds[i] = dstIds[kept - 1u - i];
      dstIds[kept - 1u - i] = tmpId;
    }
  }
}

__global__ void markSpaceBoundariesBaseKernel(
    uint32_t regionCount,
    uint32_t cellCount,
    uint32_t baseFaceCount,
    const uint32_t *regionFace,
    const BaseFace *faces,
    const FaceRegion *regions,
    uint32_t *hasSpaceBoundary,
    uint32_t *error) {
  const uint32_t region = blockIdx.x * blockDim.x + threadIdx.x;
  if (region >= regionCount) return;
  const uint32_t faceIndex = regionFace[region];
  if (faceIndex >= baseFaceCount) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], region);
    return;
  }
  const BaseFace &face = faces[faceIndex];
  if ((face.cellA != InvalidId && face.cellA >= cellCount) ||
      (face.cellB != InvalidId && face.cellB >= cellCount)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], region);
    return;
  }
  const FaceRegion &partition = regions[region];
  if (face.cellA != InvalidId && partition.materialA == InvalidId) {
    atomicOr(&hasSpaceBoundary[face.cellA], 1u);
  }
  if (face.cellB != InvalidId && partition.materialB == InvalidId) {
    atomicOr(&hasSpaceBoundary[face.cellB], 1u);
  }
}

__global__ void markSpaceBoundariesSurfaceKernel(
    uint32_t regionCount,
    uint32_t cellCount,
    const SurfaceRegionOutput *regions,
    uint32_t *hasSpaceBoundary,
    uint32_t *error) {
  const uint32_t region = blockIdx.x * blockDim.x + threadIdx.x;
  if (region >= regionCount) return;
  const SurfaceRegionOutput &output = regions[region];
  if (output.cellId >= cellCount) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], region);
    return;
  }
  if (output.contactFacing == 0u && output.outsideMaterialId == InvalidId) {
    atomicOr(&hasSpaceBoundary[output.cellId], 1u);
  }
}

__global__ void markActivePhasesKernel(
    uint32_t cellCount,
    uint32_t modelCount,
    uint32_t phaseCount,
    const double4 *domainMoments,
    const double4 *const *moments,
    uint32_t *flags,
    uint32_t *error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= cellCount * phaseCount) return;
  const uint32_t cell = index / phaseCount;
  const uint32_t phase = index - cell * phaseCount;
  if (phase < modelCount) {
    const double4 raw = moments[phase][cell];
    if (!isfinite(raw.w) || !isfinite(raw.x) || !isfinite(raw.y) || !isfinite(raw.z)) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      flags[index] = 0u;
      return;
    }
    flags[index] = raw.w > 0.0 ? 1u : 0u;
  } else {
    const double4 domainRaw = domainMoments[cell];
    if (!isfinite(domainRaw.w) || !isfinite(domainRaw.x) ||
        !isfinite(domainRaw.y) || !isfinite(domainRaw.z)) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      flags[index] = 0u;
      return;
    }
    double4 fluidRaw = domainRaw;
    double absSum = fabs(domainRaw.w);
    for (uint32_t m = 0u; m < modelCount; ++m) {
      const double4 solidRaw = moments[m][cell];
      if (!isfinite(solidRaw.w) || !isfinite(solidRaw.x) ||
          !isfinite(solidRaw.y) || !isfinite(solidRaw.z)) {
        atomicAdd(&error[0], 1u);
        atomicMin(&error[1], cell);
        flags[index] = 0u;
        return;
      }
      fluidRaw.x -= solidRaw.x;
      fluidRaw.y -= solidRaw.y;
      fluidRaw.z -= solidRaw.z;
      fluidRaw.w -= solidRaw.w;
      absSum += fabs(solidRaw.w);
    }
    if (!(domainRaw.w > 0.0)) {
      flags[index] = 0u;
      return;
    }
    const double tolerance = 512.0 * DBL_EPSILON * absSum;
    if (fluidRaw.w < -tolerance) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      flags[index] = 0u;
      return;
    }
    flags[index] = fluidRaw.w > tolerance ? 1u : 0u;
  }
}

__global__ void emitFragmentsKernel(
    uint32_t cellCount,
    uint32_t modelCount,
    uint32_t phaseCount,
    const double4 *domainMoments,
    const uint8_t *domainCoverage,
    const double4 *const *moments,
    const uint8_t *const *coverage,
    const float4 *seeds,
    const uint32_t *modelRuntimeIds,
    const uint32_t *offsets,
    FragmentGpu *fragments,
    uint32_t *fragmentByCellPhase,
    double invBaseVolumeScale,
    double invBaseMomentScale,
    uint32_t *error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= cellCount * phaseCount) return;
  const uint32_t slot = offsets[index];
  if (slot == offsets[index + 1u]) {
    fragmentByCellPhase[index] = InvalidId;
    return;
  }
  const uint32_t cell = index / phaseCount;
  const uint32_t phase = index - cell * phaseCount;
  const float4 rawSeed = seeds[cell];
  const double3 seed = make_double3(rawSeed.x, rawSeed.y, rawSeed.z);

  FragmentGpu fragment{};
  fragment.cellId = cell;
  if (phase < modelCount) {
    const double4 raw = moments[phase][cell];
    if (raw.w <= 0.0) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      fragmentByCellPhase[index] = InvalidId;
      return;
    }
    const double volume = raw.w * invBaseVolumeScale;
    const double3 relativeMoment = make_double3(raw.x * invBaseMomentScale, raw.y * invBaseMomentScale, raw.z * invBaseMomentScale);
    const double3 moment = cudaMath::add3(cudaMath::mul3(seed, volume), relativeMoment);
    if (!(volume > 0.0) || !isfinite(volume) || !isfinite(moment.x) || !isfinite(moment.y) || !isfinite(moment.z)) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      fragmentByCellPhase[index] = InvalidId;
      return;
    }
    fragment.ownerModelId = modelRuntimeIds[phase];
    fragment.volume = volume;
    fragment.centroid = cudaMath::mul3(moment, 1.0 / volume);
  } else {
    double4 raw = domainMoments[cell];
    for (uint32_t m = 0u; m < modelCount; ++m) {
      const double4 solidRaw = moments[m][cell];
      raw.x -= solidRaw.x;
      raw.y -= solidRaw.y;
      raw.z -= solidRaw.z;
      raw.w -= solidRaw.w;
    }
    if (!(raw.w > 0.0) || !isfinite(raw.w) ||
        !isfinite(raw.x) || !isfinite(raw.y) || !isfinite(raw.z)) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      fragmentByCellPhase[index] = InvalidId;
      return;
    }
    const double volume = raw.w * invBaseVolumeScale;
    const double3 relativeMoment = make_double3(
        raw.x * invBaseMomentScale, raw.y * invBaseMomentScale,
        raw.z * invBaseMomentScale);
    const double3 moment = cudaMath::add3(cudaMath::mul3(seed, volume), relativeMoment);
    if (!(volume > 0.0) || !isfinite(volume) ||
        !isfinite(moment.x) || !isfinite(moment.y) || !isfinite(moment.z)) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], cell);
      fragmentByCellPhase[index] = InvalidId;
      return;
    }
    fragment.ownerModelId = InvalidId;
    fragment.volume = volume;
    fragment.centroid = cudaMath::mul3(moment, 1.0 / volume);
  }
  if (domainCoverage != nullptr && coverage != nullptr &&
      domainCoverage[cell] == uint8_t(RVDCellCoverage::Full)) {
    if (phase < modelCount) {
      if (coverage[phase][cell] == uint8_t(RVDCellCoverage::Full)) {
        bool othersEmpty = true;
        for (uint32_t m = 0u; m < modelCount; ++m) {
          if (m != phase &&
              coverage[m][cell] != uint8_t(RVDCellCoverage::Empty)) {
            othersEmpty = false;
            break;
          }
        }
        fragment.fillsBaseCell = othersEmpty ? 1u : 0u;
      }
    } else {
      bool allEmpty = true;
      for (uint32_t m = 0u; m < modelCount; ++m) {
        if (coverage[m][cell] != uint8_t(RVDCellCoverage::Empty)) {
          allEmpty = false;
          break;
        }
      }
      fragment.fillsBaseCell = allEmpty ? 1u : 0u;
    }
  }
  fragments[slot] = fragment;
  fragmentByCellPhase[index] = slot;
}

__device__ inline uint32_t materialSlotDevice(
    uint32_t material,
    const uint32_t *modelRuntimeIds,
    uint32_t modelCount) {
  if (material == InvalidId) return modelCount;
  for (uint32_t model = 0u; model < modelCount; ++model) {
    if (modelRuntimeIds[model] == material) return model;
  }
  return InvalidId;
}

__device__ inline uint32_t fragmentForDevice(
    uint32_t cell,
    uint32_t cellCount,
    uint32_t material,
    const uint32_t *phaseMap,
    uint32_t phaseCount,
    const uint32_t *modelRuntimeIds,
    uint32_t modelCount) {
  if (cell == InvalidId || cell >= cellCount) return InvalidId;
  const uint32_t slot = materialSlotDevice(material, modelRuntimeIds, modelCount);
  if (slot == InvalidId) return InvalidId;
  return phaseMap[size_t(cell) * phaseCount + slot];
}

__global__ void emitBaseFragmentFacesKernel(
    uint32_t regionCount,
    uint32_t cellCount,
    uint32_t baseFaceCount,
    const uint32_t *regionFace,
    const BaseFace *baseFaces,
    const FaceRegion *regions,
    const uint32_t *phaseMap,
    uint32_t phaseCount,
    const uint32_t *modelRuntimeIds,
    uint32_t modelCount,
    FragmentFaceGpu *faces,
    uint32_t *error) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount) return;
  const uint32_t faceIndex = regionFace[regionId];
  if (faceIndex >= baseFaceCount) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], regionId);
    return;
  }
  const BaseFace &baseFace = baseFaces[faceIndex];
  const FaceRegion &region = regions[regionId];
  const bool discard =
      baseFace.cellB == InvalidId ||
      region.materialA == ExteriorRegionId ||
      region.materialB == ExteriorRegionId ||
      region.materialA == UnresolvedMaterial ||
      region.materialB == UnresolvedMaterial;
  if (discard) {
    FragmentFaceGpu face{};
    face.fragmentA = InvalidId;
    face.fragmentB = InvalidId;
    face.type = uint8_t(FaceType::Shared);
    face.domainFace = InvalidId;
    faces[regionId] = face;
    return;
  }
  const double area = region.measure.area;
  const double3 normal = region.measure.normal;
  if (region.measure.valid == 0u || !(area > 0.0) || !isfinite(area) ||
      !isfinite(normal.x) || !isfinite(normal.y) || !isfinite(normal.z) ||
      !isfinite(region.measure.moment.x) ||
      !isfinite(region.measure.moment.y) ||
      !isfinite(region.measure.moment.z)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], regionId);
    return;
  }

  const uint32_t fragmentA = fragmentForDevice(
      baseFace.cellA, cellCount, region.materialA, phaseMap, phaseCount,
      modelRuntimeIds, modelCount);
  const uint32_t fragmentB = fragmentForDevice(
      baseFace.cellB, cellCount, region.materialB, phaseMap, phaseCount,
      modelRuntimeIds, modelCount);
  if (fragmentA == InvalidId || fragmentB == InvalidId || fragmentA == fragmentB) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], regionId);
    return;
  }

  FragmentFaceGpu face{};
  face.fragmentA = fragmentA;
  face.fragmentB = fragmentB;
  face.area = area;
  face.areaVector = cudaMath::mul3(normal, area);
  face.moment = region.measure.moment;
  face.domainFace = InvalidId;
  face.type = uint8_t(FaceType::Shared);
  faces[regionId] = face;
}

__global__ void emitSurfaceFragmentFacesKernel(
    uint32_t regionCount,
    uint32_t baseRegionCount,
    uint32_t cellCount,
    const SurfaceRegionOutput *regions,
    const uint32_t *phaseMap,
    uint32_t phaseCount,
    const uint32_t *modelRuntimeIds,
    uint32_t modelCount,
    FragmentFaceGpu *faces,
    uint32_t *error) {
  const uint32_t regionId = blockIdx.x * blockDim.x + threadIdx.x;
  if (regionId >= regionCount) return;
  const SurfaceRegionOutput &region = regions[regionId];
  if (!(region.area > 0.0) || !isfinite(region.area) ||
      !isfinite(region.normal.x) || !isfinite(region.normal.y) ||
      !isfinite(region.normal.z) || !isfinite(region.moment.x) ||
      !isfinite(region.moment.y) || !isfinite(region.moment.z)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], baseRegionCount + regionId);
    return;
  }

  FragmentFaceGpu face{};
  if (region.isDomain != 0u) {
    const uint32_t fluid = fragmentForDevice(
        region.cellId, cellCount, InvalidId, phaseMap, phaseCount,
        modelRuntimeIds, modelCount);
    if (fluid == InvalidId || region.sourceTriangleId == InvalidId) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], baseRegionCount + regionId);
      return;
    }
    face.fragmentA = fluid;
    face.fragmentB = InvalidId;
    face.area = region.area;
    face.areaVector = cudaMath::mul3(region.normal, region.area);
    face.moment = region.moment;
    face.domainFace = region.sourceTriangleId;
    face.type = uint8_t(FaceType::DomainBoundary);
    faces[baseRegionCount + regionId] = face;
    return;
  }
  const uint32_t solid = fragmentForDevice(region.cellId, cellCount, region.runtimeModelId, phaseMap, phaseCount, modelRuntimeIds, modelCount);
  if (solid == InvalidId) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], baseRegionCount + regionId);
    return;
  }

  face.fragmentA = solid;
  face.area = region.area;
  face.areaVector = cudaMath::mul3(region.normal, region.area);
  face.moment = region.moment;
  face.domainFace = InvalidId;
  if (region.contactFacing != 0u) {
    face.fragmentB = InvalidId;
    face.type = uint8_t(FaceType::MaterialBoundary);
  } else {
    const uint32_t outside = fragmentForDevice(region.cellId, cellCount, region.outsideMaterialId, phaseMap, phaseCount, modelRuntimeIds, modelCount);
    if (outside == InvalidId || outside == solid) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], baseRegionCount + regionId);
      return;
    }
    face.fragmentB = outside;
    face.type = uint8_t(FaceType::Shared);
  }
  faces[baseRegionCount + regionId] = face;
}

__global__ void accumulateSpaceBoundaryKernel(
    uint32_t faceCount,
    uint32_t fragmentCount,
    uint32_t cellCount,
    const FragmentFaceGpu *faces,
    const FragmentGpu *fragments,
    const float4 *seeds,
    double *volumes,
    double3 *moments,
    uint32_t *incidentCounts,
    uint32_t *error) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId >= faceCount) return;
  const FragmentFaceGpu &face = faces[faceId];
  for (int side = 0; side < 2; ++side) {
    const uint32_t fragmentId = side == 0 ? face.fragmentA : face.fragmentB;
    if (fragmentId == InvalidId) continue;
    if (fragmentId >= fragmentCount) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], faceId);
      return;
    }
    atomicAdd(&incidentCounts[fragmentId], 1u);
    const FragmentGpu &fragment = fragments[fragmentId];
    if (fragment.ownerModelId != InvalidId) continue;
    const double area = face.area;
    const double3 areaVector = side == 0 ? face.areaVector : cudaMath::mul3(face.areaVector, -1.0);
    const double3 moment = face.moment;
    if (!(area > 0.0) || !isfinite(area) || fragment.cellId >= cellCount) {
      atomicAdd(&error[0], 1u);
      atomicMin(&error[1], faceId);
      return;
    }
    const float4 rawSeed = seeds[fragment.cellId];
    const double3 seed = make_double3(rawSeed.x, rawSeed.y, rawSeed.z);
    const double3 centroid = cudaMath::mul3(moment, 1.0 / area);
    const double3 relative = cudaMath::sub3(centroid, seed);
    const double pyramidVolume = cudaMath::dot3(relative, areaVector) / 3.0;
    atomicAdd(&volumes[fragmentId], pyramidVolume);
    atomicAdd(&moments[fragmentId].x, pyramidVolume * 0.75 * relative.x);
    atomicAdd(&moments[fragmentId].y, pyramidVolume * 0.75 * relative.y);
    atomicAdd(&moments[fragmentId].z, pyramidVolume * 0.75 * relative.z);
  }
}

__global__ void validateSpaceFragmentsKernel(
    uint32_t fragmentCount,
    uint32_t cellCount,
    const FragmentGpu *fragments,
    const float4 *seeds,
    const double *volumes,
    const double3 *moments,
    const uint32_t *incidentCounts,
    const double4 *baseMoments,
    double invBaseVolumeScale,
    uint32_t *error) {
  const uint32_t fragmentId = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragmentId >= fragmentCount) return;
  if (incidentCounts[fragmentId] == 0u) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], fragmentId);
    return;
  }
  const FragmentGpu &fragment = fragments[fragmentId];
  if (fragment.ownerModelId != InvalidId) return;
  if (fragment.cellId >= cellCount) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], fragmentId);
    return;
  }
  const double expectedVolume = fragment.volume;
  const double integratedVolume = volumes[fragmentId];
  if (!(expectedVolume > 0.0) || !isfinite(expectedVolume) ||
      !(integratedVolume > 0.0) || !isfinite(integratedVolume)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], fragmentId);
    return;
  }
  const double baseVolume = baseMoments[fragment.cellId].w * invBaseVolumeScale / 6.0;
  const double lengthScale = cbrt(fmax(baseVolume, 1.0e-30));
  const double volumeTolerance = fmax(
      1.0e-5 * expectedVolume,
      256.0 * DBL_EPSILON * baseVolume);
  if (fabs(integratedVolume - expectedVolume) > volumeTolerance) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], fragmentId);
    return;
  }
  const float4 rawSeed = seeds[fragment.cellId];
  const double3 seed = make_double3(rawSeed.x, rawSeed.y, rawSeed.z);
  const double3 expectedMoment = cudaMath::mul3(
      cudaMath::sub3(fragment.centroid, seed), expectedVolume);
  const double3 momentTolerance = make_double3(
      (1.0e-5 * expectedVolume + 256.0 * DBL_EPSILON * baseVolume) * lengthScale,
      (1.0e-5 * expectedVolume + 256.0 * DBL_EPSILON * baseVolume) * lengthScale,
      (1.0e-5 * expectedVolume + 256.0 * DBL_EPSILON * baseVolume) * lengthScale);
  const double3 integratedMoment = moments[fragmentId];
  if (!isfinite(integratedMoment.x) || !isfinite(integratedMoment.y) ||
      !isfinite(integratedMoment.z) ||
      fabs(integratedMoment.x - expectedMoment.x) > momentTolerance.x ||
      fabs(integratedMoment.y - expectedMoment.y) > momentTolerance.y ||
      fabs(integratedMoment.z - expectedMoment.z) > momentTolerance.z) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], fragmentId);
  }
}

} // namespace

struct VerifySolidModel {
  uint32_t runtimeModelId;
  const double *restrictedPlaneAreas;
};

__global__ void verifySolidAreas(
    uint32_t faceCount,
    uint32_t totalPlanes,
    const BaseFace *baseFaces,
    const BaseFaceMeasure *baseMeasures,
    const uint32_t *regionOffsets,
    const FaceRegion *faceRegions,
    uint32_t modelCount,
    const VerifySolidModel *models,
    const double *domainRestrictedPlaneAreas,
    RvdPackedError *packedError) {
  const uint32_t faceId = blockIdx.x * blockDim.x + threadIdx.x;
  if (faceId >= faceCount) return;

  const BaseFace &face = baseFaces[faceId];
  const uint32_t slots[2] = {face.slotA, face.slotB};
  const uint32_t cells[2] = {face.cellA, face.cellB};
  const uint32_t regionBegin = regionOffsets[faceId];
  const uint32_t regionEnd = regionOffsets[faceId + 1];
  const BaseFaceMeasure &baseMeasure = baseMeasures[faceId];
  const double tolerance = 1.0e-4 * fmax(baseMeasure.area, 1.0e-30);

  for (int side = 0; side < 2; ++side) {
    const uint32_t slot = slots[side];
    const uint32_t cell = cells[side];
    if (slot == InvalidId || cell == InvalidId) continue;
    if (slot >= totalPlanes) {
      rvdReportErrorOnce(packedError, uint32_t(RVDStatus::InvalidIndex), faceId);
      return;
    }

    for (uint32_t m = 0; m < modelCount; ++m) {
      const uint32_t materialId = models[m].runtimeModelId;
      double partitionSolid = 0.0;
      for (uint32_t regionId = regionBegin; regionId < regionEnd; ++regionId) {
        const FaceRegion &region = faceRegions[regionId];
        const uint32_t material = side == 0 ? region.materialA : region.materialB;
        if (material != materialId) continue;
        partitionSolid += region.measure.area;
      }

      const double rawRestricted = models[m].restrictedPlaneAreas[slot];
      const double delta = partitionSolid - rawRestricted;
      if (fabs(delta) > tolerance) {
        rvdReportErrorOnce(packedError, uint32_t(FacePartitionError::AreaConservation), faceId);
        return;
      }
    }

    if (domainRestrictedPlaneAreas != nullptr) {
      double partitionInside = 0.0;
      for (uint32_t regionId = regionBegin; regionId < regionEnd; ++regionId) {
        const FaceRegion &region = faceRegions[regionId];
        const uint32_t material = side == 0 ? region.materialA : region.materialB;
        if (material == UnresolvedMaterial) {
          rvdReportErrorOnce(packedError, uint32_t(RVDStatus::InvalidIndex), faceId);
          return;
        }
        if (material == ExteriorRegionId) continue;
        partitionInside += region.measure.area;
      }
      const double domainRestricted = domainRestrictedPlaneAreas[slot];
      if (!isfinite(domainRestricted) ||
          fabs(partitionInside - domainRestricted) > tolerance) {
        rvdReportErrorOnce(packedError, uint32_t(FacePartitionError::AreaConservation), faceId);
        return;
      }
    }
  }
}

bool verifySolidAreas(
    const BaseFaceTopology &faceTopology,
    const BaseCellDomain &baseDomain,
    const std::vector<ModelRestriction> &models,
    const ModelRestriction &domainRestriction,
    cudaStream_t stream) {
  const uint32_t totalPlanes = baseDomain.totalPlanes;
  const uint32_t faceCount = faceTopology.totalBaseFaces;
  if (totalPlanes == 0 || faceCount == 0) return true;
  if (domainRestriction.devRestrictedPlaneAreas.size() < totalPlanes) return false;

  std::vector<VerifySolidModel> hostModels(models.size());
  for (size_t m = 0; m < models.size(); ++m) {
    if (models[m].devRestrictedPlaneAreas.size() < totalPlanes) return false;
    hostModels[m].runtimeModelId = models[m].runtimeModelId;
    hostModels[m].restrictedPlaneAreas = models[m].devRestrictedPlaneAreas.get();
  }

  cudaUtils::CudaBuffer<VerifySolidModel> devModels;
  cudaUtils::CudaBuffer<RvdPackedError> devPackedError;
  if ((models.size() > 0u &&
       (!devModels.allocate(models.size()) ||
        !devModels.uploadAsync(hostModels.data(), models.size(), stream))) ||
      !devPackedError.allocate(1) ||
      !rvdHost::zero(devPackedError.get(), sizeof(RvdPackedError), stream, "clear solid area error")) {
    return false;
  }

  constexpr uint32_t BlockSize = 256;
  verifySolidAreas<<<
      rvdHost::blockCount(faceCount, BlockSize), BlockSize, 0, stream>>>(
      faceCount,
      totalPlanes,
      faceTopology.devBaseFaces.get(),
      faceTopology.devMeasures.get(),
      faceTopology.devRegionOffsets.get(),
      faceTopology.devRegions.get(),
      uint32_t(models.size()),
      devModels.get(),
      domainRestriction.devRestrictedPlaneAreas.get(),
      devPackedError.get());

  if (!rvdHost::checkLaunch("launch verifySolidAreas")) return false;

  RvdPackedError hostError = 0;
  if (!rvdHost::readPackedError(devPackedError, stream, hostError)) return false;
  if (hostError != 0) {
    std::cerr << "[RVD] face area mismatch face=" << rvdErrorId(hostError) << std::endl;
    return false;
  }
  return true;
}

static bool buildDeviceFragments(
    const RVDInput &input,
    const BaseCellDomain &baseDomain,
    const BaseFaceTopology &faceTopology,
    const std::vector<ModelRestriction> &models,
    const ModelRestriction &domainRestriction,
    const SurfacePartitionDevice &surfacePartition,
    const uint32_t *deviceModelIds,
    cudaUtils::CudaBuffer<uint32_t> &devicePhaseMap,
    cudaUtils::CudaBuffer<FragmentGpu> &deviceFragments,
    uint32_t &deviceFragmentCount,
    cudaStream_t stream) {
  (void)faceTopology;
  (void)surfacePartition;
  const uint32_t cellCount = baseDomain.count;
  const uint32_t modelCount = uint32_t(models.size());
  const uint32_t phaseCount = modelCount + 1u;
  if (cellCount == 0u || input.seedSpatialIndex == nullptr ||
      input.seedSpatialIndex->seedCount() != cellCount ||
      uint64_t(cellCount) * phaseCount > UINT32_MAX) {
    return false;
  }
  const uint32_t totalPhases = cellCount * phaseCount;
  if (totalPhases > uint32_t(std::numeric_limits<int>::max())) return false;
  if (domainRestriction.devMoments.size() < cellCount ||
      domainRestriction.devCellCoverage.size() < cellCount) return false;

  std::vector<const double4 *> hostMoments(modelCount);
  std::vector<const uint8_t *> hostCoverage(modelCount);
  for (uint32_t model = 0u; model < modelCount; ++model) {
    if (models[model].devMoments.size() < cellCount ||
        models[model].devCellCoverage.size() < cellCount) return false;
    hostMoments[model] = models[model].devMoments.get();
    hostCoverage[model] = models[model].devCellCoverage.get();
  }

  cudaUtils::CudaBuffer<const double4 *> deviceMoments;
  cudaUtils::CudaBuffer<const uint8_t *> deviceCoverage;
  cudaUtils::CudaBuffer<uint32_t> flags;
  cudaUtils::CudaBuffer<uint32_t> offsets;
  cudaUtils::CudaBuffer<uint32_t> phaseMap;
  cudaUtils::CudaBuffer<uint32_t> error;
  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!deviceMoments.allocate(modelCount) ||
      !deviceCoverage.allocate(modelCount) ||
      (modelCount > 0u &&
       (!deviceMoments.uploadAsync(hostMoments.data(), modelCount, stream) ||
        !deviceCoverage.uploadAsync(hostCoverage.data(), modelCount, stream))) ||
      !flags.allocate(totalPhases) ||
      !offsets.allocate(size_t(totalPhases) + 1u) ||
      !phaseMap.allocate(totalPhases) ||
      !error.allocate(2u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
          "clear fragment error count") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(error.get() + 1, 0xFF, sizeof(uint32_t), stream),
          "clear fragment error index")) {
    return false;
  }

  const DeviceKnn knn = input.seedSpatialIndex->deviceKnn();
  markActivePhasesKernel<<<
      rvdHost::blockCount(totalPhases), rvdHost::BlockSize, 0, stream>>>(
      cellCount, modelCount, phaseCount,
      domainRestriction.devMoments.get(), deviceMoments.get(),
      flags.get(), error.get());
  if (!rvdHost::checkLaunch("launch fragment phase marking") ||
      !rvdHost::inclusiveSum(flags.get(), offsets.get() + 1u, int(totalPhases), scanScratch, stream) ||
      !cudaUtils::cudaCheck(cudaMemsetAsync(offsets.get(), 0, sizeof(uint32_t), stream), "initialize fragment offsets")) {
    return false;
  }
  uint32_t hostFragmentCount = 0u;
  if (!rvdHost::readAt(hostFragmentCount, offsets.get(), totalPhases, stream, "read fragment count")) {
    return false;
  }
  if (!deviceFragments.allocate(hostFragmentCount)) return false;
  emitFragmentsKernel<<<
      rvdHost::blockCount(totalPhases), rvdHost::BlockSize, 0, stream>>>(
      cellCount, modelCount, phaseCount,
      domainRestriction.devMoments.get(), domainRestriction.devCellCoverage.get(),
      deviceMoments.get(), deviceCoverage.get(), knn.seeds,
      deviceModelIds, offsets.get(), deviceFragments.get(), phaseMap.get(),
      baseDomain.invBaseVolumeScale, baseDomain.invBaseMomentScale,
      error.get());
  if (!rvdHost::checkLaunch("launch fragment emission")) return false;
  uint32_t hostError[2] = {0u, InvalidId};
  if (!cudaUtils::cudaCheck(
          cudaMemcpyAsync(hostError, error.get(), 2u * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream),
          "read fragment error") ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync fragments")) {
    return false;
  }
  if (hostError[0] != 0u) {
    std::cerr << "[RVDTopology] invalid fragment cell=" << hostError[1] << std::endl;
    return false;
  }

  devicePhaseMap = std::move(phaseMap);
  deviceFragmentCount = hostFragmentCount;
  return true;
}

bool buildFragmentsAndFaces(
    const RVDInput &input,
    const BaseCellDomain &baseDomain,
    const BaseFaceTopology &faceTopology,
    const std::vector<ModelRestriction> &models,
    const ModelRestriction &domainRestriction,
    const SurfacePartitionDevice &surfacePartition,
    uint32_t &totalBaseFragmentFaces,
    RVDBuildScratch &result,
    cudaStream_t stream) {
  if (input.seeds == nullptr || input.seeds->size() != baseDomain.count) {
    return false;
  }

  const uint32_t cellCount = baseDomain.count;
  const uint32_t modelCount = uint32_t(models.size());
  const uint32_t phaseCount = modelCount + 1u;
  if (uint64_t(cellCount) * phaseCount > UINT32_MAX) return false;

  totalBaseFragmentFaces = 0;

  if (baseDomain.devBaseMoments.size() < cellCount ||
      domainRestriction.devMoments.size() < cellCount) {
    std::cerr << "[RVDTopology] base-cell moments are incomplete" << std::endl;
    return false;
  }
  if (cellCount > 0u) {
    cudaUtils::CudaBuffer<RvdPackedError> packedError;
    RvdPackedError hostError = 0;
    if (!packedError.allocate(1u) ||
        !rvdHost::zero(
            packedError.get(), sizeof(RvdPackedError), stream,
            "clear base moment error")) {
      return false;
    }
    validateBaseMomentsKernel<<<
        rvdHost::blockCount(cellCount), rvdHost::BlockSize, 0, stream>>>(
        cellCount, baseDomain.devBaseMoments.get(), packedError.get());
    if (!rvdHost::checkLaunch("launch base moment validation") ||
        !rvdHost::readPackedError(packedError, stream, hostError)) {
      return false;
    }
    if (hostError != 0) {
      std::cerr << "[RVDTopology] invalid base volume/moment cell=" << rvdErrorId(hostError) << std::endl;
      return false;
    }
  }

  for (uint32_t model = 0; model < modelCount; ++model) {
    if (models[model].runtimeModelId == InvalidId ||
        models[model].devMoments.size() < cellCount) {
      std::cerr << "[RVDTopology] invalid restricted moments model=" << model << " modelId=" << models[model].runtimeModelId << std::endl;
      return false;
    }
    for (uint32_t previous = 0; previous < model; ++previous) {
      if (models[previous].runtimeModelId == models[model].runtimeModelId) {
        std::cerr << "[RVDTopology] duplicate runtime model ID=" << models[model].runtimeModelId << std::endl;
        return false;
      }
    }
  }

  std::vector<uint32_t> hostModelIds(modelCount);
  for (uint32_t model = 0u; model < modelCount; ++model) {
    hostModelIds[model] = models[model].runtimeModelId;
  }
  cudaUtils::CudaBuffer<uint32_t> deviceModelIds;
  if (!deviceModelIds.allocate(modelCount) ||
      (modelCount > 0u &&
       !deviceModelIds.uploadAsync(hostModelIds.data(), modelCount, stream))) {
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> fragmentByCellPhase;
  if (!buildDeviceFragments(
          input, baseDomain, faceTopology, models, domainRestriction,
          surfacePartition, deviceModelIds.get(), fragmentByCellPhase,
          result.devFragments, result.devFragmentCount, stream)) {
    return false;
  }

  const uint32_t baseRegionCount = uint32_t(faceTopology.devRegions.size());
  const uint32_t surfaceFaceCount = surfacePartition.regionCount;
  const uint32_t baseLoopFaceCount =
      faceTopology.devFaceLoopOffsets.size() > 0u
          ? uint32_t(faceTopology.devFaceLoopOffsets.size()) - 1u
          : 0u;
  if (baseRegionCount != uint32_t(faceTopology.devRegionFace.size()) ||
      baseRegionCount != baseLoopFaceCount ||
      faceTopology.devBaseFaces.size() < faceTopology.totalBaseFaces ||
      faceTopology.devRegions.size() < baseRegionCount) {
    std::cerr << "[RVDTopology] device face inputs are inconsistent" << std::endl;
    return false;
  }
  if (!verifySolidAreas(
          faceTopology, baseDomain, models, domainRestriction, stream)) {
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> faceError;
  if (!faceError.allocate(2u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(faceError.get(), 0, sizeof(uint32_t), stream),
          "clear face error count") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(faceError.get() + 1, 0xFF, sizeof(uint32_t), stream),
          "clear face error index")) {
    return false;
  }

  const uint32_t totalFaceCount = baseRegionCount + surfaceFaceCount;
  if (!result.devFaces.allocate(totalFaceCount)) return false;
  if (baseRegionCount > 0u) {
    emitBaseFragmentFacesKernel<<<
        rvdHost::blockCount(baseRegionCount), rvdHost::BlockSize, 0, stream>>>(
        baseRegionCount, cellCount, faceTopology.totalBaseFaces,
        faceTopology.devRegionFace.get(),
        faceTopology.devBaseFaces.get(), faceTopology.devRegions.get(),
        fragmentByCellPhase.get(), phaseCount,
        deviceModelIds.get(), modelCount, result.devFaces.get(), faceError.get());
  }
  if (surfaceFaceCount > 0u) {
    emitSurfaceFragmentFacesKernel<<<
        rvdHost::blockCount(surfaceFaceCount), rvdHost::BlockSize, 0, stream>>>(
        surfaceFaceCount, baseRegionCount, cellCount,
        surfacePartition.outputs.get(),
        fragmentByCellPhase.get(), phaseCount,
        deviceModelIds.get(), modelCount, result.devFaces.get(), faceError.get());
  }
  uint32_t hostFaceError[2] = {0u, InvalidId};
  if (!rvdHost::checkLaunch("launch fragment face emission") ||
      !cudaUtils::cudaCheck(
          cudaMemcpyAsync(hostFaceError, faceError.get(), 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
          "read face error") ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync face emission")) {
    return false;
  }
  if (hostFaceError[0] != 0u) {
    std::cerr << "[RVDTopology] invalid fragment face=" << hostFaceError[1] << std::endl;
    return false;
  }

  totalBaseFragmentFaces = baseRegionCount;
  result.devFaceCount = totalFaceCount;
  cudaUtils::CudaBuffer<double> spaceVolumes;
  cudaUtils::CudaBuffer<double3> spaceMoments;
  cudaUtils::CudaBuffer<uint32_t> incidentCounts;
  cudaUtils::CudaBuffer<uint32_t> spaceError;
  const uint32_t fragmentCount = result.devFragmentCount;
  if (fragmentCount > 0u && result.devFaceCount > 0u) {
    if (!spaceVolumes.allocate(fragmentCount) ||
        !spaceMoments.allocate(fragmentCount) ||
        !incidentCounts.allocate(fragmentCount) ||
        !spaceError.allocate(2u) ||
        !rvdHost::zero(
            spaceVolumes.get(), size_t(fragmentCount) * sizeof(double), stream,
            "clear space volumes") ||
        !rvdHost::zero(
            spaceMoments.get(), size_t(fragmentCount) * sizeof(double3), stream,
            "clear space moments") ||
        !rvdHost::zero(
            incidentCounts.get(), size_t(fragmentCount) * sizeof(uint32_t), stream,
            "clear incident counts") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(spaceError.get(), 0, sizeof(uint32_t), stream),
            "clear space error count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(spaceError.get() + 1, 0xFF, sizeof(uint32_t), stream),
            "clear space error index")) {
      return false;
    }
    const DeviceKnn knn = input.seedSpatialIndex->deviceKnn();
    accumulateSpaceBoundaryKernel<<<
        rvdHost::blockCount(result.devFaceCount), rvdHost::BlockSize, 0, stream>>>(
        result.devFaceCount, fragmentCount, cellCount,
        result.devFaces.get(), result.devFragments.get(), knn.seeds,
        spaceVolumes.get(), spaceMoments.get(), incidentCounts.get(),
        spaceError.get());
    validateSpaceFragmentsKernel<<<
        rvdHost::blockCount(fragmentCount), rvdHost::BlockSize, 0, stream>>>(
        fragmentCount, cellCount, result.devFragments.get(), knn.seeds,
        spaceVolumes.get(), spaceMoments.get(), incidentCounts.get(),
        baseDomain.devBaseMoments.get(), baseDomain.invBaseVolumeScale,
        spaceError.get());
    uint32_t hostSpaceError[2] = {0u, InvalidId};
    if (!rvdHost::checkLaunch("launch space finalization") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(hostSpaceError, spaceError.get(), 2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read space error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync space finalization")) {
      return false;
    }
    if (hostSpaceError[0] != 0u) {
      std::cerr << "[RVDTopology] invalid space fragment=" << hostSpaceError[1] << std::endl;
      return false;
    }
  }

  const uint32_t baseFaceCount = faceTopology.devFaceLoopOffsets.size() > 0u  ? uint32_t(faceTopology.devFaceLoopOffsets.size()) - 1u : 0u;
  const uint32_t baseLoopCount = faceTopology.loopCount;
  const uint32_t baseVertexCount = faceTopology.loopVertexCount;
  const uint32_t surfaceLoopFaceCount = surfacePartition.regionCount;
  if (baseFaceCount != baseRegionCount ||
      result.devFaceCount != baseFaceCount + surfaceLoopFaceCount ||
      surfacePartition.outputs.size() != surfaceLoopFaceCount ||
      surfacePartition.vertices.size() < surfacePartition.vertexCount ||
      (baseFaceCount > 0u &&
       faceTopology.devFaceLoopOffsets.size() < size_t(baseFaceCount) + 1u) ||
      (baseLoopCount > 0u &&
       faceTopology.devLoopVertexOffsets.size() < size_t(baseLoopCount) + 1u) ||
      faceTopology.devLoopVertices.size() < baseVertexCount ||
      faceTopology.devLoopVertexIds.size() < baseVertexCount ||
      surfacePartition.vertexIds.size() < surfacePartition.vertexCount) {
    std::cerr << "[RVDTopology] surface loop table is inconsistent" << std::endl;
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> surfaceLoopCounts;
  cudaUtils::CudaBuffer<uint32_t> surfaceLoopOffsets;
  cudaUtils::CudaBuffer<uint32_t> surfaceLoopError;
  cudaUtils::CudaBuffer<double3> surfaceLoopVertices;
  cudaUtils::CudaBuffer<uint32_t> surfaceLoopVertexIds;
  cudaUtils::CudaBuffer<uint8_t> surfaceScanScratch;
  uint32_t surfaceVertexCount = 0u;
  if (surfaceLoopFaceCount > 0u) {
    if (!surfaceLoopCounts.allocate(surfaceLoopFaceCount) ||
        !surfaceLoopOffsets.allocate(size_t(surfaceLoopFaceCount) + 1u) ||
        !surfaceLoopError.allocate(2u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(surfaceLoopError.get(), 0, sizeof(uint32_t), stream),
            "clear surface loop error count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(surfaceLoopError.get() + 1, 0xFF, sizeof(uint32_t), stream),
            "clear surface loop error index")) {
      return false;
    }
    countSurfaceLoopVerticesKernel<<<
        rvdHost::blockCount(surfaceLoopFaceCount), rvdHost::BlockSize, 0, stream>>>(
        surfaceLoopFaceCount, surfacePartition.outputs.get(),
        surfacePartition.vertices.get(), surfaceLoopCounts.get(),
        surfaceLoopError.get());
    if (!rvdHost::checkLaunch("launch count surface loops")) return false;
    uint32_t hostError[2] = {0u, InvalidId};
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(hostError, surfaceLoopError.get(), 2u * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read surface loop error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync surface loop count")) {
      return false;
    }
    if (hostError[0] != 0u) {
      std::cerr << "[RVDTopology] invalid CAD surface loop region=" << hostError[1] << std::endl;
      return false;
    }
    if (!rvdHost::inclusiveSum(
            surfaceLoopCounts.get(), surfaceLoopOffsets.get() + 1u,
            int(surfaceLoopFaceCount), surfaceScanScratch, stream) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(surfaceLoopOffsets.get(), 0, sizeof(uint32_t), stream),
            "initialize surface loop offset") ||
        !rvdHost::readAt(
            surfaceVertexCount, surfaceLoopOffsets.get(), surfaceLoopFaceCount, stream,
            "read surface loop vertex total")) {
      return false;
    }
    if (!surfaceLoopVertices.allocate(surfaceVertexCount) ||
        !surfaceLoopVertexIds.allocate(surfaceVertexCount)) return false;
    emitSurfaceLoopVerticesKernel<<<
        rvdHost::blockCount(surfaceLoopFaceCount), rvdHost::BlockSize, 0, stream>>>(
        surfaceLoopFaceCount, surfacePartition.outputs.get(),
        surfacePartition.vertices.get(), surfacePartition.vertexIds.get(),
        surfaceLoopOffsets.get(), surfaceLoopVertices.get(),
        surfaceLoopVertexIds.get(), surfaceLoopError.get());
    offsetSurfaceLoopOffsetsKernel<<<
        rvdHost::blockCount(surfaceLoopFaceCount + 1u), rvdHost::BlockSize, 0, stream>>>(
        surfaceLoopFaceCount + 1u, baseVertexCount, surfaceLoopOffsets.get());
    if (!rvdHost::checkLaunch("launch surface loop emission") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(hostError, surfaceLoopError.get(), 2u * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read surface loop emission error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync surface loop emission")) {
      return false;
    }
    if (hostError[0] != 0u) {
      std::cerr << "[RVDTopology] invalid CAD surface loop region=" << hostError[1] << std::endl;
      return false;
    }
  }

  const uint32_t totalLoopFaceCount = baseFaceCount + surfaceLoopFaceCount;
  const uint32_t combinedLoopCount = baseLoopCount + surfaceLoopFaceCount;
  const uint32_t combinedVertexCount = baseVertexCount + surfaceVertexCount;
  if (!result.devFaceLoopOffsets.allocate(size_t(totalLoopFaceCount) + 1u) ||
      !result.devLoopVertexOffsets.allocate(size_t(combinedLoopCount) + 1u) ||
      !result.devLoopVertices.allocate(combinedVertexCount) ||
      !result.devLoopVertexIds.allocate(combinedVertexCount) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(result.devFaceLoopOffsets.get(), 0, sizeof(uint32_t), stream),
          "clear face loop sentinel") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(result.devLoopVertexOffsets.get(), 0, sizeof(uint32_t), stream),
          "clear loop vertex sentinel")) {
    std::cerr << "[RVDTopology] failed to allocate device loop table" << std::endl;
    return false;
  }

  if ((baseFaceCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
               result.devFaceLoopOffsets.get(), faceTopology.devFaceLoopOffsets.get(),
               size_t(baseFaceCount + 1u) * sizeof(uint32_t),
               cudaMemcpyDeviceToDevice, stream),
           "copy base face loop offsets")) ||
      (baseLoopCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
               result.devLoopVertexOffsets.get(), faceTopology.devLoopVertexOffsets.get(),
               size_t(baseLoopCount + 1u) * sizeof(uint32_t),
               cudaMemcpyDeviceToDevice, stream),
           "copy base loop vertex offsets")) ||
      (baseVertexCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
               result.devLoopVertices.get(), faceTopology.devLoopVertices.get(),
               size_t(baseVertexCount) * sizeof(double3),
               cudaMemcpyDeviceToDevice, stream),
           "copy base loop vertices")) ||
      (baseVertexCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
               result.devLoopVertexIds.get(), faceTopology.devLoopVertexIds.get(),
               size_t(baseVertexCount) * sizeof(uint32_t),
               cudaMemcpyDeviceToDevice, stream),
           "copy base loop vertex ids")) ||
      (surfaceLoopFaceCount > 0u &&
       (appendSurfaceFaceLoopOffsetsKernel<<<
            rvdHost::blockCount(surfaceLoopFaceCount + 1u), rvdHost::BlockSize, 0, stream>>>(
            surfaceLoopFaceCount, baseFaceCount, baseLoopCount,
            result.devFaceLoopOffsets.get()),
        !rvdHost::checkLaunch("launch append surface face loop offsets"))) ||
      (surfaceLoopFaceCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
               result.devLoopVertexOffsets.get() + baseLoopCount,
               surfaceLoopOffsets.get(),
               (size_t(surfaceLoopFaceCount) + 1u) * sizeof(uint32_t),
               cudaMemcpyDeviceToDevice, stream),
           "append surface loop vertex offsets")) ||
      (surfaceVertexCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
               result.devLoopVertices.get() + baseVertexCount,
               surfaceLoopVertices.get(),
               size_t(surfaceVertexCount) * sizeof(double3),
               cudaMemcpyDeviceToDevice, stream),
           "append surface loop vertices")) ||
      (surfaceVertexCount > 0u &&
       !cudaUtils::cudaCheck(
           cudaMemcpyAsync(
                result.devLoopVertexIds.get() + baseVertexCount,
                surfaceLoopVertexIds.get(),
                size_t(surfaceVertexCount) * sizeof(uint32_t),
               cudaMemcpyDeviceToDevice, stream),
           "append surface loop vertex ids"))) {
    std::cerr << "[RVDTopology] failed to assemble device loop table" << std::endl;
    return false;
  }
  if (result.devFaceLoopOffsets.size() != size_t(result.devFaceCount) + 1u ||
      result.devLoopVertexOffsets.size() != size_t(combinedLoopCount) + 1u ||
      result.devLoopVertices.size() != combinedVertexCount ||
      result.devLoopVertexIds.size() != combinedVertexCount) {
    std::cerr << "[RVDTopology] final loop table invariants failed" << std::endl;
    return false;
  }

  if (!partitionDisconnectedFragments(result, totalBaseFragmentFaces, baseDomain, stream)) {
    std::cerr << "[RVDTopology] fragment partition failed" << std::endl;
    return false;
  }
  result.devLoopVertexIds.reset();

  return true;
}

} // namespace voronoi
