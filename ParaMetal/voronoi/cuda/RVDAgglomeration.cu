#include "RVDAgglomeration.cuh"
#include "RVDHostUtils.cuh"
#include "../../cuda/CudaMath.cuh"

#include <cmath>
#include <iostream>

namespace voronoi {

constexpr double DiffusionQualityLimit = 20.0;
constexpr double ConditionLimit = 1.0e5;
constexpr double SpaceVolumeFloorFraction = 0.1;

namespace {

struct DeviceFragment {
  uint32_t cellId;
  uint32_t materialId;
  uint32_t faceCount;
  double volume;
  double3 centroidMoment;
  double normalCovariance[6];
  double conditionNumber;
  double diffusionQuality;
  uint8_t needsMerge;
  uint8_t fillsBaseCell;
};

__global__ void initDeviceFragmentsKernel(
    uint32_t fragmentCount,
    const FragmentGpu *input,
    DeviceFragment *output) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  DeviceFragment result{};
  result.cellId = input[fragment].cellId;
  result.materialId = input[fragment].ownerModelId;
  result.fillsBaseCell = input[fragment].fillsBaseCell;
  result.volume = input[fragment].volume;
  result.centroidMoment = make_double3(
      input[fragment].centroid.x * result.volume,
      input[fragment].centroid.y * result.volume,
      input[fragment].centroid.z * result.volume);
  output[fragment] = result;
}

__global__ void initParentIndicesKernel(
    uint32_t fragmentCount,
    uint32_t *parent) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  parent[fragment] = fragment;
}

__global__ void fillCompactedSeedPositionsKernel(
    uint32_t compactedCount,
    const uint32_t *newToOld,
    const FragmentGpu *fragments,
    double3 *seedPositions) {
  const uint32_t compacted = blockIdx.x * blockDim.x + threadIdx.x;
  if (compacted >= compactedCount) return;
  seedPositions[compacted] = fragments[newToOld[compacted]].centroid;
}

__global__ void markCompactRootsKernel(
    uint32_t fragmentCount,
    const uint32_t *parent,
    uint32_t *flags) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  flags[fragment] = parent[fragment] == fragment ? 1u : 0u;
}

__global__ void scatterCompactedFragmentMapsKernel(
    uint32_t fragmentCount,
    const uint32_t *parent,
    const uint32_t *offsets,
    uint32_t *oldToNew,
    uint32_t *newToOld) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const uint32_t root = parent[fragment];
  const uint32_t compacted = offsets[root];
  oldToNew[fragment] = compacted;
  if (root == fragment) {
    newToOld[compacted] = fragment;
  }
}

__global__ void emitMembershipKeysKernel(
    uint32_t fragmentCount,
    const DeviceFragment *fragments,
    const uint32_t *oldToNew,
    uint64_t *keys) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  keys[fragment] =
      (static_cast<uint64_t>(fragments[fragment].cellId) << 32u) |
      oldToNew[fragment];
}

__global__ void publishMembershipKernel(
    uint32_t keyCount,
    const uint64_t *keys,
    uint32_t *cellCounts,
    uint32_t *cellFragments) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= keyCount) return;
  const uint64_t key = keys[index];
  const uint32_t cell = uint32_t(key >> 32u);
  atomicAdd(&cellCounts[cell], 1u);
  cellFragments[index] = uint32_t(key);
}

__global__ void markCellHadFullFragmentKernel(
    uint32_t fragmentCount,
    const FragmentGpu *fragments,
    uint32_t cellCount,
    uint32_t *cellHadFull) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const FragmentGpu &input = fragments[fragment];
  if (input.fillsBaseCell != 0u && input.cellId < cellCount) {
    atomicOr(cellHadFull + input.cellId, 1u);
  }
}

__global__ void finalizeCellFullyOccupiedKernel(
    uint32_t cellCount,
    const uint32_t *cellHadFull,
    const uint32_t *cellFragmentOffsets,
    uint8_t *outCellFullyOccupied) {
  const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= cellCount) return;
  const bool singleFragment =
      cellFragmentOffsets[cell + 1u] - cellFragmentOffsets[cell] == 1u;
  outCellFullyOccupied[cell] =
      (cellHadFull[cell] != 0u && singleFragment) ? 1u : 0u;
}

__global__ void computeVolumeFloorsKernel(
    uint32_t fragmentCount,
    const DeviceFragment *fragments,
    const double4 *baseMoments,
    const double4 *domainMoments,
    double invBaseVolumeScale,
    double spaceVolumeFloorFraction,
    double *volumeFloors) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const uint32_t cellId = fragments[fragment].cellId;
  const bool isSpace = fragments[fragment].materialId == InvalidId;
  const double referenceVolume =
      isSpace ? baseMoments[cellId].w / 6.0 : domainMoments[cellId].w;
  const double minimumFraction =
      isSpace ? spaceVolumeFloorFraction : 1.0e-4;
  volumeFloors[fragment] =
      minimumFraction * referenceVolume * invBaseVolumeScale;
}

__device__ inline double evaluateConditionNumberDevice(const double *B) {
  const double trB = B[0] + B[1] + B[2];
  if (!(trB > 0.0) || !isfinite(trB)) return 1e12;
  const double q = trB / 3.0;
  const double p =
      ((B[0] - q) * (B[0] - q) + (B[1] - q) * (B[1] - q) +
       (B[2] - q) * (B[2] - q) +
       2.0 * (B[3] * B[3] + B[4] * B[4] + B[5] * B[5])) / 6.0;
  if (p < 1e-14 * q * q) return 1.0;
  const double sqrtP = sqrt(p);
  const double b00 = (B[0] - q) / sqrtP;
  const double b11 = (B[1] - q) / sqrtP;
  const double b22 = (B[2] - q) / sqrtP;
  const double b01 = B[3] / sqrtP;
  const double b02 = B[4] / sqrtP;
  const double b12 = B[5] / sqrtP;
  const double detBnorm = b00 * (b11 * b22 - b12 * b12) -
                          b01 * (b01 * b22 - b12 * b02) +
                          b02 * (b01 * b12 - b11 * b02);
  const double clamped = fmax(-1.0, fmin(1.0, detBnorm * 0.5));
  const double phi = acos(clamped) / 3.0;
  constexpr double pi23 = 2.0 * 3.14159265358979323846 / 3.0;
  const double lam0 = q + 2.0 * sqrtP * cos(phi);
  const double lam1 = q + 2.0 * sqrtP * cos(phi + pi23);
  const double lam2 = q + 2.0 * sqrtP * cos(phi + 2.0 * pi23);
  const double lamMax = fmax(lam0, fmax(lam1, lam2));
  const double lamMin = fmin(lam0, fmin(lam1, lam2));
  if (lamMin <= 1e-12 * lamMax || !isfinite(lamMin)) return 1e12;
  return lamMax / lamMin;
}

static __device__ inline void accumulateWeightedNormalCovariance(
    double *covariance,
    const double3 &normal,
    double area) {
  const double invArea = 1.0 / area;
  atomicAdd(&covariance[0], normal.x * normal.x * invArea);
  atomicAdd(&covariance[1], normal.y * normal.y * invArea);
  atomicAdd(&covariance[2], normal.z * normal.z * invArea);
  atomicAdd(&covariance[3], normal.x * normal.y * invArea);
  atomicAdd(&covariance[4], normal.x * normal.z * invArea);
  atomicAdd(&covariance[5], normal.y * normal.z * invArea);
}

static __device__ inline bool computeFragmentCentroid(
    const DeviceFragment &fragment,
    double3 &centroid) {
  if (!(fragment.volume > 0.0) || !isfinite(fragment.volume)) return false;
  const double invVolume = 1.0 / fragment.volume;
  centroid = make_double3(
      fragment.centroidMoment.x * invVolume,
      fragment.centroidMoment.y * invVolume,
      fragment.centroidMoment.z * invVolume);
  return isfinite(centroid.x) && isfinite(centroid.y) && isfinite(centroid.z);
}

static __device__ inline double areaOverDistance(
    double area,
    const double3 &moment,
    const double3 &centroid) {
  if (!(area > 0.0) || !isfinite(area) ||
      !isfinite(moment.x) || !isfinite(moment.y) || !isfinite(moment.z) ||
      !isfinite(centroid.x) || !isfinite(centroid.y) ||
      !isfinite(centroid.z)) {
    return INFINITY;
  }
  const double3 faceCentroid = make_double3(
      moment.x / area,
      moment.y / area,
      moment.z / area);
  const double distance = cudaMath::length3(
      cudaMath::sub3(faceCentroid, centroid));
  if (!(distance > 0.0) || !isfinite(distance)) return INFINITY;
  return area / distance;
}

static __device__ inline double areaOverDistanceBetweenCentroids(
    double area,
    const double3 &neighborCentroid,
    const double3 &centroid) {
  if (!(area > 0.0) || !isfinite(area) ||
      !isfinite(neighborCentroid.x) || !isfinite(neighborCentroid.y) ||
      !isfinite(neighborCentroid.z) || !isfinite(centroid.x) ||
      !isfinite(centroid.y) || !isfinite(centroid.z)) {
    return INFINITY;
  }
  const double distance = cudaMath::length3(
      cudaMath::sub3(neighborCentroid, centroid));
  if (!(distance > 0.0) || !isfinite(distance)) return INFINITY;
  return area / distance;
}

static __device__ inline void accumulateSpaceFragmentFace(
    uint32_t root,
    uint32_t otherRoot,
    uint32_t numFragments,
    const FragmentFaceGpu &face,
    const DeviceFragment *fragments,
    double *devAreaOverDistance) {
  if (root >= numFragments) return;
  const DeviceFragment &fragment = fragments[root];
  if (fragment.materialId != InvalidId) return;
  double3 centroid;
  if (!computeFragmentCentroid(fragment, centroid)) return;
  double3 otherCentroid;
  if (otherRoot < numFragments && otherRoot != root &&
      fragments[otherRoot].materialId == InvalidId &&
      computeFragmentCentroid(fragments[otherRoot], otherCentroid)) {
    atomicAdd(
        &devAreaOverDistance[root],
        areaOverDistanceBetweenCentroids(face.area, otherCentroid, centroid));
    return;
  }
  atomicAdd(&devAreaOverDistance[root],
            areaOverDistance(face.area, face.moment, centroid));
}

static __device__ inline double fragmentQualityDeficit(
    double volume,
    double volumeFloor,
    uint32_t faceCount,
    double conditionNumber,
    bool isSpace,
    double diffusionQuality) {
  double volumeDeficit = 0.0;
  if (!isfinite(volume) || !isfinite(volumeFloor) || !(volumeFloor > 0.0)) {
    volumeDeficit = 1.0;
  } else if (volume < volumeFloor) {
    volumeDeficit = fmin(1.0, (volumeFloor - volume) / volumeFloor);
  }

  const double faceDeficit =
      faceCount >= 4u ? 0.0 : (4.0 - double(faceCount)) * 0.25;

  double conditionDeficit = 0.0;
  if (!isfinite(conditionNumber)) {
    conditionDeficit = 1.0;
  } else if (conditionNumber > ConditionLimit) {
    conditionDeficit = fmin(
        1.0, log(conditionNumber / ConditionLimit) / log(1.0e6));
  }

  double diffusionDeficit = 0.0;
  if (isSpace) {
    if (!isfinite(diffusionQuality)) {
      diffusionDeficit = 1.0;
    } else if (diffusionQuality > DiffusionQualityLimit) {
      diffusionDeficit = 1.0 - DiffusionQualityLimit / diffusionQuality;
    }
  }

  return volumeDeficit + faceDeficit + conditionDeficit + diffusionDeficit;
}

static __device__ inline uint32_t packCandidateScore(
    double improvement,
    double sharedArea) {
  constexpr double ScoreScale = 4096.0;
  int64_t rank = int64_t(floor(improvement * ScoreScale + 0.5));
  if (rank < -32768) rank = -32768;
  if (rank > 32767) rank = 32767;
  uint32_t areaRank = 1u;
  if (sharedArea > 0.0 && isfinite(sharedArea)) {
    areaRank = __float_as_uint(static_cast<float>(sharedArea)) >> 16;
    if (areaRank == 0u) areaRank = 1u;
    if (areaRank > 0xFFFFu) areaRank = 0xFFFFu;
  }
  return (uint32_t(rank + 32768) << 16) | areaRank;
}

__global__ void accumulateFaceStatsKernel(
    const FragmentFaceGpu *faces,
    uint32_t numFaces,
    const uint32_t *parent,
    uint32_t numFragments,
    const DeviceFragment *fragments,
    double *devCovariance,
    uint32_t *devFaceCount,
    double *devAreaOverDistance) {
  uint32_t idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= numFaces) return;

  const FragmentFaceGpu &face = faces[idx];
  uint32_t rootA = (face.fragmentA < numFragments) ? parent[face.fragmentA] : InvalidId;
  uint32_t rootB = (face.fragmentB < numFragments) ? parent[face.fragmentB] : InvalidId;

  if (rootA == rootB && rootA != InvalidId) return;

  if (rootA < numFragments && face.area > 0.0) {
    atomicAdd(&devFaceCount[rootA], 1u);
    accumulateWeightedNormalCovariance(
        &devCovariance[rootA * 6], face.areaVector, face.area);
    accumulateSpaceFragmentFace(
        rootA, rootB, numFragments, face, fragments, devAreaOverDistance);
  }
  if (rootB < numFragments && face.area > 0.0) {
    atomicAdd(&devFaceCount[rootB], 1u);
    accumulateWeightedNormalCovariance(
        &devCovariance[rootB * 6], cudaMath::mul3(face.areaVector, -1.0), face.area);
    accumulateSpaceFragmentFace(
        rootB, rootA, numFragments, face, fragments, devAreaOverDistance);
  }
}

__global__ void evaluateFragmentQualityKernel(
    DeviceFragment *fragments,
    uint32_t numFragments,
    const uint32_t *parent,
    const double *devCovariance,
    const uint32_t *devFaceCount,
    const double *devAreaOverDistance,
    const double *volumeFloors,
    uint32_t *devSliverCount) {
  uint32_t idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= numFragments) return;

  if (parent[idx] != idx) {
    fragments[idx].needsMerge = 0;
    return;
  }

  fragments[idx].faceCount = devFaceCount[idx];
  for (int k = 0; k < 6; ++k) {
    fragments[idx].normalCovariance[k] = devCovariance[idx * 6 + k];
  }
  if (fragments[idx].materialId == InvalidId) {
    const double referenceVolume =
        volumeFloors[idx] / SpaceVolumeFloorFraction;
    if (fragments[idx].volume > 0.0 && isfinite(fragments[idx].volume) &&
        referenceVolume > 0.0 && isfinite(referenceVolume)) {
      const double sumAreaOverDistance = devAreaOverDistance[idx];
      const double h = cbrt(referenceVolume);
      fragments[idx].diffusionQuality =
          (isfinite(sumAreaOverDistance) && sumAreaOverDistance >= 0.0 &&
           isfinite(h) && h > 0.0)
              ? h * h * sumAreaOverDistance / fragments[idx].volume
              : INFINITY;
    } else {
      fragments[idx].diffusionQuality = INFINITY;
    }
  }

  const double cond = evaluateConditionNumberDevice(fragments[idx].normalCovariance);
  fragments[idx].conditionNumber = cond;

  bool bad = false;
  if (!(fragments[idx].volume >= volumeFloors[idx]) || !isfinite(fragments[idx].volume)) {
    bad = true;
  } else if (fragments[idx].faceCount < 4) {
    bad = true;
  } else if (cond > ConditionLimit) {
    bad = true;
  } else if (fragments[idx].materialId == InvalidId &&
             fragments[idx].diffusionQuality > DiffusionQualityLimit) {
    bad = true;
  }

  fragments[idx].needsMerge = bad ? 1 : 0;
  if (bad) {
    atomicAdd(devSliverCount, 1u);
  }
}

__global__ void emitBaseFacePairKeysKernel(
    const FragmentFaceGpu *faces,
    uint32_t totalBaseFaces,
    const uint32_t *parent,
    const DeviceFragment *fragments,
    uint32_t numFragments,
    uint64_t *devPairKeysIn,
    uint32_t *devPairFacesIn) {
  uint32_t f = blockDim.x * blockIdx.x + threadIdx.x;
  if (f >= totalBaseFaces) return;

  const FragmentFaceGpu &face = faces[f];
  if (face.fragmentA >= numFragments || face.fragmentB >= numFragments) {
    devPairKeysIn[f] = UINT64_MAX;
    devPairFacesIn[f] = f;
    return;
  }
  uint32_t rA = parent[face.fragmentA];
  uint32_t rB = parent[face.fragmentB];
  if (rA == rB || rA >= numFragments || rB >= numFragments ||
      fragments[rA].materialId != fragments[rB].materialId ||
      (fragments[rA].needsMerge == 0 && fragments[rB].needsMerge == 0)) {
    devPairKeysIn[f] = UINT64_MAX;
    devPairFacesIn[f] = f;
    return;
  }

  uint32_t u = (rA < rB) ? rA : rB;
  uint32_t v = (rA < rB) ? rB : rA;
  devPairKeysIn[f] = (static_cast<uint64_t>(u) << 32) | static_cast<uint64_t>(v);
  devPairFacesIn[f] = f;
}

__global__ void markPairRunsKernel(
    const uint64_t *pairKeys,
    uint32_t totalBaseFaces,
    uint32_t *runFlags) {
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= totalBaseFaces) return;

  if (pairKeys[i] == UINT64_MAX) {
    runFlags[i] = 0u;
    return;
  }
  runFlags[i] = (i == 0 || pairKeys[i] != pairKeys[i - 1]) ? 1u : 0u;
}

__global__ void scatterPairOffsetsKernel(
    const uint64_t *pairKeys,
    const uint32_t *runFlags,
    const uint32_t *runOffsets,
    uint32_t totalBaseFaces,
    uint32_t numPairs,
    uint32_t *pairOffsets) {
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= totalBaseFaces) return;

  if (runFlags[i] == 1u) {
    pairOffsets[runOffsets[i]] = i;
  }
  if (pairKeys[i] == UINT64_MAX && (i == 0 || pairKeys[i - 1] != UINT64_MAX)) {
    pairOffsets[numPairs] = i;
  }
}

__global__ void evaluatePairCandidatesKernel(
    uint32_t numPairs,
    const uint32_t *pairOffsets,
    const uint64_t *pairKeys,
    const uint32_t *pairFaces,
    const FragmentFaceGpu *faces,
    const DeviceFragment *fragments,
    const uint32_t *parent,
    const uint32_t *segmentStart,
    const uint32_t *segmentEnd,
    const uint32_t *halfFaceValues,
    uint32_t numFragments,
    const double *volumeFloors,
    uint64_t *bestProposal) {
  uint32_t p = blockDim.x * blockIdx.x + threadIdx.x;
  if (p >= numPairs) return;

  uint32_t start = pairOffsets[p];
  uint32_t end = pairOffsets[p + 1];
  if (start >= end) return;

  uint64_t key = pairKeys[start];
  uint32_t u = static_cast<uint32_t>(key >> 32);
  uint32_t v = static_cast<uint32_t>(key & 0xFFFFFFFF);

  double sharedArea = 0.0;
  double sharedCov[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  uint32_t sharedFaceCount = 0u;

  for (uint32_t idx = start; idx < end; ++idx) {
    uint32_t f = pairFaces[idx];
    const FragmentFaceGpu &face = faces[f];
    if (!(face.area > 0.0) || !isfinite(face.area)) continue;
    ++sharedFaceCount;
    sharedArea += face.area;
    const double3 &n = face.areaVector;
    const double invArea = 1.0 / face.area;
    sharedCov[0] += n.x * n.x * invArea;
    sharedCov[1] += n.y * n.y * invArea;
    sharedCov[2] += n.z * n.z * invArea;
    sharedCov[3] += n.x * n.y * invArea;
    sharedCov[4] += n.x * n.z * invArea;
    sharedCov[5] += n.y * n.z * invArea;
  }

  if (sharedFaceCount == 0u) return;

  double unionCov[6];
  for (int m = 0; m < 6; ++m) {
    unionCov[m] = fragments[u].normalCovariance[m] +
                  fragments[v].normalCovariance[m] -
                  2.0 * sharedCov[m];
  }
  const double unionCond = evaluateConditionNumberDevice(unionCov);
  const double condU = fragments[u].conditionNumber;
  const double condV = fragments[v].conditionNumber;

  const bool acceptable =
      (unionCond < ConditionLimit) || (unionCond < fmin(condU, condV));
  if (!acceptable || !(sharedArea > 0.0) || !isfinite(sharedArea)) return;

  const double unionVolume = fragments[u].volume + fragments[v].volume;
  if (!(unionVolume > 0.0) || !isfinite(unionVolume)) return;
  const double unionFloor = fmax(volumeFloors[u], volumeFloors[v]);
  const uint64_t totalIncidentFaces =
      uint64_t(fragments[u].faceCount) + uint64_t(fragments[v].faceCount);
  const uint64_t sharedTwice = 2u * uint64_t(sharedFaceCount);
  const uint64_t unionFaceCount64 =
      totalIncidentFaces > sharedTwice ? totalIncidentFaces - sharedTwice : 0u;
  const uint32_t unionFaceCount =
      unionFaceCount64 > uint64_t(UINT32_MAX)
          ? UINT32_MAX
          : uint32_t(unionFaceCount64);

  const bool isSpace = fragments[u].materialId == InvalidId;
  double unionQuality = 0.0;
  double neighborWorstBefore = 0.0;
  double neighborWorstAfter = 0.0;
  if (isSpace) {
    const double invVolume = 1.0 / unionVolume;
    const double3 unionCentroid = make_double3(
        (fragments[u].centroidMoment.x + fragments[v].centroidMoment.x) *
            invVolume,
        (fragments[u].centroidMoment.y + fragments[v].centroidMoment.y) *
            invVolume,
        (fragments[u].centroidMoment.z + fragments[v].centroidMoment.z) *
            invVolume);
    double sumAreaOverDistance = 0.0;
    for (uint32_t rootIndex = 0u; rootIndex < 2u; ++rootIndex) {
      const uint32_t root = rootIndex == 0u ? u : v;
      const uint32_t segStart = segmentStart[root];
      const uint32_t segEnd = segmentEnd[root];
      for (uint32_t segment = segStart; segment < segEnd; ++segment) {
        const uint32_t value = halfFaceValues[segment];
        const uint32_t faceIndex = value >> 1;
        const FragmentFaceGpu &face = faces[faceIndex];
        const uint32_t rootA = face.fragmentA < numFragments
            ? parent[face.fragmentA]
            : InvalidId;
        const uint32_t rootB = face.fragmentB < numFragments
            ? parent[face.fragmentB]
            : InvalidId;
        if ((rootA == u && rootB == v) || (rootA == v && rootB == u)) {
          continue;
        }
        const bool sideIsU = rootA == u || rootB == u;
        const bool sideIsV = rootA == v || rootB == v;
        if (!sideIsU && !sideIsV) continue;
        const uint32_t selfRoot = sideIsU ? u : v;
        const uint32_t otherRoot = rootA == selfRoot ? rootB : rootA;
        const double area = face.area;
        if (!(area > 0.0) || !isfinite(area)) continue;
        double3 otherCentroid;
        if (otherRoot < numFragments && otherRoot != u && otherRoot != v &&
            fragments[otherRoot].materialId == InvalidId &&
            computeFragmentCentroid(fragments[otherRoot], otherCentroid)) {
          sumAreaOverDistance += areaOverDistanceBetweenCentroids(
              area, otherCentroid, unionCentroid);
          const double neighborQuality = fragments[otherRoot].diffusionQuality;
          double3 selfCentroid;
          if (isfinite(neighborQuality) &&
              computeFragmentCentroid(fragments[selfRoot], selfCentroid)) {
            const double oldDistance = cudaMath::length3(
                cudaMath::sub3(otherCentroid, selfCentroid));
            const double newDistance = cudaMath::length3(
                cudaMath::sub3(otherCentroid, unionCentroid));
            const double neighborReferenceVolume =
                volumeFloors[otherRoot] / SpaceVolumeFloorFraction;
            const double neighborVolume = fragments[otherRoot].volume;
            if (oldDistance > 0.0 && isfinite(oldDistance) &&
                newDistance > 0.0 && isfinite(newDistance) &&
                neighborReferenceVolume > 0.0 &&
                isfinite(neighborReferenceVolume) &&
                neighborVolume > 0.0 && isfinite(neighborVolume)) {
              const double neighborH = cbrt(neighborReferenceVolume);
              const double delta =
                  area * (1.0 / newDistance - 1.0 / oldDistance);
              const double neighborAfter =
                  neighborQuality +
                  neighborH * neighborH * delta / neighborVolume;
              if (isfinite(neighborAfter)) {
                neighborWorstBefore =
                    fmax(neighborWorstBefore, neighborQuality);
                neighborWorstAfter = fmax(neighborWorstAfter, neighborAfter);
              }
            }
          }
        } else {
          sumAreaOverDistance +=
              areaOverDistance(area, face.moment, unionCentroid);
        }
      }
    }
    const double unionReferenceVolume =
        unionFloor / SpaceVolumeFloorFraction;
    const double unionH = cbrt(unionReferenceVolume);
    unionQuality =
        (isfinite(sumAreaOverDistance) && sumAreaOverDistance >= 0.0 &&
         unionReferenceVolume > 0.0 && isfinite(unionReferenceVolume) &&
         isfinite(unionH) && unionH > 0.0)
            ? unionH * unionH * sumAreaOverDistance / unionVolume
            : INFINITY;
  }

  double improvement = 0.0;
  if (isSpace) {
    if (!isfinite(unionQuality)) return;
    const double qualityU = fragments[u].diffusionQuality;
    const double qualityV = fragments[v].diffusionQuality;
    const double worstQuality = fmax(qualityU, qualityV);
    const double worstBefore = fmax(worstQuality, neighborWorstBefore);
    const double worstAfter = fmax(unionQuality, neighborWorstAfter);
    if (!(worstBefore > 0.0) || !isfinite(worstAfter)) return;
    improvement = 1.0 - worstAfter / worstBefore;
    if (worstQuality > DiffusionQualityLimit) {
      if (unionQuality >= worstQuality) return;
      if (!(improvement > 0.0)) return;
    } else {
      if (unionQuality > DiffusionQualityLimit) return;
      if (neighborWorstAfter >
          fmax(neighborWorstBefore, DiffusionQualityLimit)) {
        return;
      }
    }
  } else {
    const double deficitU = fragmentQualityDeficit(
        fragments[u].volume, volumeFloors[u],
        fragments[u].faceCount, condU, false,
        fragments[u].diffusionQuality);
    const double deficitV = fragmentQualityDeficit(
        fragments[v].volume, volumeFloors[v],
        fragments[v].faceCount, condV, false,
        fragments[v].diffusionQuality);
    const double deficitUnion = fragmentQualityDeficit(
        unionVolume, unionFloor, unionFaceCount, unionCond, false, 0.0);
    improvement = deficitU + deficitV - deficitUnion;
  }
  if (!isfinite(improvement)) return;

  const uint32_t score = packCandidateScore(improvement, sharedArea);

  if (fragments[u].needsMerge != 0) {
    atomicMax(reinterpret_cast<unsigned long long *>(&bestProposal[u]), (static_cast<uint64_t>(score) << 32) | static_cast<uint64_t>(v));
  }
  if (fragments[v].needsMerge != 0) {
    atomicMax(reinterpret_cast<unsigned long long *>(&bestProposal[v]), (static_cast<uint64_t>(score) << 32) | static_cast<uint64_t>(u));
  }
}

__global__ void submitClaimsKernel(
    uint32_t numFragments,
    const DeviceFragment *fragments,
    const uint64_t *bestProposal,
    uint64_t *bestClaim) {
  uint32_t u = blockDim.x * blockIdx.x + threadIdx.x;
  if (u >= numFragments) return;

  uint64_t prop = bestProposal[u];
  if (prop == 0) return;

  uint32_t v = static_cast<uint32_t>(prop);
  uint32_t score = static_cast<uint32_t>(prop >> 32);

  atomicMax(reinterpret_cast<unsigned long long *>(&bestClaim[v]), (static_cast<uint64_t>(score) << 32) | static_cast<uint64_t>(u));
}

static __device__ inline void atomicMaxDouble(double *address, double value) {
  unsigned long long *bits = reinterpret_cast<unsigned long long *>(address);
  unsigned long long old = *bits;
  while (value > __longlong_as_double(old)) {
    const unsigned long long assumed = old;
    old = atomicCAS(bits, assumed, __double_as_longlong(value));
    if (old == assumed) break;
  }
}

__global__ void contractDisjointEdgesKernel(
    uint32_t numFragments,
    DeviceFragment *fragments,
    uint32_t *parent,
    double *volumeFloors,
    const uint64_t *bestProposal,
    const uint64_t *bestClaim,
    uint32_t *devMergesCount) {
  uint32_t u = blockDim.x * blockIdx.x + threadIdx.x;
  if (u >= numFragments) return;

  if (parent[u] != u || fragments[u].needsMerge == 0) return;

  uint64_t prop = bestProposal[u];
  if (prop == 0) return;

  uint32_t v = static_cast<uint32_t>(prop);
  if (v >= numFragments || parent[v] != v) return;

  bool accepted;
  if (fragments[v].needsMerge != 0) {
    const uint64_t proposal = bestProposal[v];
    accepted = proposal != 0u && static_cast<uint32_t>(proposal) == u && u < v;
  } else {
    const uint64_t claim = bestClaim[v];
    accepted = claim != 0u && static_cast<uint32_t>(claim) == u;
  }

  if (accepted) {
    parent[u] = v;
    atomicAdd(&fragments[v].volume, fragments[u].volume);
    atomicAdd(&fragments[v].centroidMoment.x,
              fragments[u].centroidMoment.x);
    atomicAdd(&fragments[v].centroidMoment.y,
              fragments[u].centroidMoment.y);
    atomicAdd(&fragments[v].centroidMoment.z,
              fragments[u].centroidMoment.z);
    atomicMaxDouble(&volumeFloors[v], volumeFloors[u]);
    atomicAdd(devMergesCount, 1u);
  }
}

__global__ void validateAgglomeratedGeometryKernel(
    uint32_t numFragments,
    const DeviceFragment *fragments,
    const uint32_t *parent,
    const double *devCovariance,
    const uint32_t *devFaceCount,
    RvdPackedError *packedError) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= numFragments) return;
  if (parent[index] != index) return;

  const DeviceFragment &fragment = fragments[index];
  if (!isfinite(fragment.volume)) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::NonFiniteGeometry), index);
    return;
  }
  if (!(fragment.volume > 0.0)) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::NegativeVolume), index);
    return;
  }
  if (devFaceCount[index] == 0u) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::EmptyCell), index);
    return;
  }
  for (int k = 0; k < 6; ++k) {
    if (!isfinite(devCovariance[index * 6 + k])) {
      rvdReportErrorOnce(packedError, uint32_t(RVDStatus::NonFiniteGeometry), index);
      return;
    }
  }
}

__global__ void accumulateGroupVolumeMomentsKernel(
    uint32_t numFragments,
    const FragmentGpu *fragments,
    const uint32_t *oldFragToNew,
    const double3 *seedPositions,
    double *groupVolumes,
    double3 *groupMoments,
    double3 *groupAbsMoments) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= numFragments) return;

  const uint32_t group = oldFragToNew[index];
  const FragmentGpu &fragment = fragments[index];
  const double3 seed = seedPositions[group];
  const double3 delta = make_double3(
      fragment.centroid.x - seed.x,
      fragment.centroid.y - seed.y,
      fragment.centroid.z - seed.z);
  const double volume = fragment.volume;
  const double absVolume = fabs(volume);

  atomicAdd(&groupVolumes[group], volume);
  atomicAdd(&groupMoments[group].x, volume * delta.x);
  atomicAdd(&groupMoments[group].y, volume * delta.y);
  atomicAdd(&groupMoments[group].z, volume * delta.z);
  atomicAdd(&groupAbsMoments[group].x, absVolume * fabs(delta.x));
  atomicAdd(&groupAbsMoments[group].y, absVolume * fabs(delta.y));
  atomicAdd(&groupAbsMoments[group].z, absVolume * fabs(delta.z));
}

__global__ void accumulateGroupAreaSumsKernel(
    uint32_t faceCount,
    const FragmentFaceGpu *faces,
    uint32_t numGroups,
    double3 *groupAreaSums,
    double *groupAbsAreas,
    RvdPackedError *packedError) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= faceCount) return;

  const FragmentFaceGpu &face = faces[index];
  for (int side = 0; side < 2; ++side) {
    const uint32_t fragment = side == 0 ? face.fragmentA : face.fragmentB;
    if (fragment == InvalidId) continue;
    const double area = face.area;
    const double3 areaVector = side == 0
        ? face.areaVector : cudaMath::mul3(face.areaVector, -1.0);
    if (fragment >= numGroups) {
      rvdReportErrorOnce(packedError, uint32_t(RVDStatus::InvalidIndex), index);
      continue;
    }
    if (!(area > 0.0) || !isfinite(area) ||
        !isfinite(areaVector.x) || !isfinite(areaVector.y) ||
        !isfinite(areaVector.z)) {
      rvdReportErrorOnce(packedError, uint32_t(RVDStatus::NonFiniteGeometry), index);
      continue;
    }
    atomicAdd(&groupAreaSums[fragment].x, areaVector.x);
    atomicAdd(&groupAreaSums[fragment].y, areaVector.y);
    atomicAdd(&groupAreaSums[fragment].z, areaVector.z);
    atomicAdd(&groupAbsAreas[fragment], area);
  }
}

__global__ void validateBoundaryIntegrityKernel(
    uint32_t numGroups,
    double lengthScale,
    const double *boundaryVolumes,
    const double3 *boundaryMoments,
    const double *groupVolumes,
    const double3 *groupMoments,
    const double3 *groupAbsMoments,
    const double3 *groupAreaSums,
    const double *groupAbsAreas,
    RvdPackedError *packedError) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= numGroups) return;

  constexpr double RelativeTolerance = 1.0e-6;
  constexpr double AbsoluteScale = 1.0e-12;
  const double scale2 = lengthScale * lengthScale;
  const double scale3 = scale2 * lengthScale;
  const double scale4 = scale3 * lengthScale;

  const double volume = boundaryVolumes[index];
  const double3 moment = boundaryMoments[index];
  if (!isfinite(volume) || !isfinite(moment.x) || !isfinite(moment.y) || !isfinite(moment.z)) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::NonFiniteGeometry), index);
    return;
  }
  if (!(volume > 0.0)) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::NegativeVolume), index);
    return;
  }

  const double volumeTolerance = RelativeTolerance * fmax(groupVolumes[index], 1.0e-30) + AbsoluteScale * scale3;
  if (!isfinite(groupVolumes[index]) || fabs(volume - groupVolumes[index]) > volumeTolerance) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::InconsistentBoundary), index);
    return;
  }

  const double3 momentTolerance = make_double3(
      RelativeTolerance * fmax(groupAbsMoments[index].x, 1.0e-30) + AbsoluteScale * scale4,
      RelativeTolerance * fmax(groupAbsMoments[index].y, 1.0e-30) + AbsoluteScale * scale4,
      RelativeTolerance * fmax(groupAbsMoments[index].z, 1.0e-30) + AbsoluteScale * scale4);
  const double3 expectedMoment = groupMoments[index];
  if (!isfinite(expectedMoment.x) || !isfinite(expectedMoment.y) ||
      !isfinite(expectedMoment.z) ||
      fabs(moment.x - expectedMoment.x) > momentTolerance.x ||
      fabs(moment.y - expectedMoment.y) > momentTolerance.y ||
      fabs(moment.z - expectedMoment.z) > momentTolerance.z) {
    rvdReportErrorOnce(
        packedError, uint32_t(RVDStatus::InconsistentBoundary), index);
    return;
  }

  const double3 closure = groupAreaSums[index];
  const double closureMagnitude = cudaMath::length3(closure);
  const double closureTolerance = RelativeTolerance * fmax(groupAbsAreas[index], 1.0e-30) + AbsoluteScale * scale2;
  if (!isfinite(closureMagnitude) ||  closureMagnitude > closureTolerance) {
    rvdReportErrorOnce(packedError, uint32_t(RVDStatus::InconsistentBoundary), index);
  }
}

__global__ void flattenPointersKernel(uint32_t numFragments, uint32_t *parent) {
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= numFragments) return;

  uint32_t p = parent[i];
  while (parent[p] != p) {
    p = parent[p];
  }
  parent[i] = p;
}

__global__ void markKeptFacesKernel(
    const FragmentFaceGpu *faces,
    uint32_t numFaces,
    const uint32_t *oldFragToNew,
    uint32_t numFragments,
    uint32_t *devFaceKeep) {
  uint32_t f = blockDim.x * blockIdx.x + threadIdx.x;
  if (f >= numFaces) return;

  const FragmentFaceGpu &face = faces[f];
  const uint32_t newA =
      face.fragmentA < numFragments ? oldFragToNew[face.fragmentA] : InvalidId;
  const uint32_t newB =
      face.fragmentB < numFragments ? oldFragToNew[face.fragmentB] : InvalidId;
  if (newA == InvalidId && newB == InvalidId) {
    devFaceKeep[f] = 0u;
    return;
  }
  devFaceKeep[f] = (newA == newB && newA != InvalidId) ? 0u : 1u;
}

__global__ void scatterCompactedFacesKernel(
    const FragmentFaceGpu *faces,
    uint32_t numFaces,
    const uint32_t *devFaceKeep,
    const uint32_t *devFaceOffsets,
    const uint32_t *oldFragToNew,
    uint32_t numFragments,
    FragmentFaceGpu *compactedFaces,
    uint32_t *oldFaceToNew,
    uint32_t *newFaceToOld) {
  uint32_t f = blockDim.x * blockIdx.x + threadIdx.x;
  if (f >= numFaces) return;

  if (devFaceKeep[f] == 1u) {
    const uint32_t outIdx = devFaceOffsets[f];
    FragmentFaceGpu face = faces[f];
    face.fragmentA = face.fragmentA < numFragments
        ? oldFragToNew[face.fragmentA] : InvalidId;
    face.fragmentB = face.fragmentB < numFragments
        ? oldFragToNew[face.fragmentB] : InvalidId;
    compactedFaces[outIdx] = face;
    oldFaceToNew[f] = outIdx;
    newFaceToOld[outIdx] = f;
  } else {
    oldFaceToNew[f] = InvalidId;
  }
}

__global__ void emitHalfFaceKeysKernel(
    const FragmentFaceGpu *faces,
    uint32_t numFaces,
    uint32_t numFragments,
    const uint32_t *parent,
    uint32_t *halfFaceKeys,
    uint32_t *halfFaceValues) {
  uint32_t idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= numFaces * 2) return;

  uint32_t f = idx >> 1;
  uint32_t side = idx & 1u;
  const FragmentFaceGpu &face = faces[f];

  const uint32_t rootA = face.fragmentA < numFragments
      ? (parent != nullptr ? parent[face.fragmentA] : face.fragmentA)
      : InvalidId;
  const uint32_t rootB = face.fragmentB < numFragments
      ? (parent != nullptr ? parent[face.fragmentB] : face.fragmentB)
      : InvalidId;
  const uint32_t root = side == 0u ? rootA : rootB;
  const double area = face.area;

  halfFaceKeys[idx] =
      root < numFragments && rootA != rootB && area > 0.0
          ? root : InvalidId;
  halfFaceValues[idx] = idx;
}

__global__ void markSegmentBoundsKernel(
    const uint32_t *keys,
    uint32_t totalHalfFaces,
    uint32_t numCompacted,
    uint32_t *segmentStart,
    uint32_t *segmentEnd) {
  uint32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i >= totalHalfFaces) return;

  uint32_t k = keys[i];
  if (k >= numCompacted) return;

  if (i == 0 || keys[i - 1] != k) {
    segmentStart[k] = i;
  }
  if (i == totalHalfFaces - 1 || keys[i + 1] != k) {
    segmentEnd[k] = i + 1;
  }
}

__global__ void integrateSegmentedBoundaryKernel(
    uint32_t numCompacted,
    const uint32_t *segmentStart,
    const uint32_t *segmentEnd,
    const uint32_t *halfFaceValues,
    const FragmentFaceGpu *faces,
    const double3 *seedPositions,
    double *devBoundaryVolumes,
    double3 *devBoundaryMoments) {
  uint32_t a = blockDim.x * blockIdx.x + threadIdx.x;
  if (a >= numCompacted) return;

  uint32_t start = segmentStart[a];
  uint32_t end = segmentEnd[a];
  if (start >= end) return;

  const double3 ref = seedPositions[a];
  double vol = 0.0;
  double volComp = 0.0;
  double3 mom = make_double3(0.0, 0.0, 0.0);
  double3 momComp = make_double3(0.0, 0.0, 0.0);

  for (uint32_t idx = start; idx < end; ++idx) {
    uint32_t val = halfFaceValues[idx];
    uint32_t f = val >> 1;
    uint32_t side = val & 1u;
  const FragmentFaceGpu &face = faces[f];

    double area = face.area;
    if (area <= 0.0) continue;
    const double3 areaVec = (side == 0)
        ? face.areaVector : cudaMath::mul3(face.areaVector, -1.0);
    const double3 moment = face.moment;

    double3 x_f = cudaMath::mul3(moment, 1.0 / area);
    double3 r_f = cudaMath::sub3(x_f, ref);
    double vPyr = cudaMath::dot3(r_f, areaVec) / 3.0;

    double yV = vPyr - volComp;
    double tV = vol + yV;
    volComp = (tV - vol) - yV;
    vol = tV;

    double3 dM = cudaMath::mul3(r_f, vPyr * 0.75);
    double yMx = dM.x - momComp.x;
    double tMx = mom.x + yMx;
    momComp.x = (tMx - mom.x) - yMx;
    mom.x = tMx;

    double yMy = dM.y - momComp.y;
    double tMy = mom.y + yMy;
    momComp.y = (tMy - mom.y) - yMy;
    mom.y = tMy;

    double yMz = dM.z - momComp.z;
    double tMz = mom.z + yMz;
    momComp.z = (tMz - mom.z) - yMz;
    mom.z = tMz;
  }

  devBoundaryVolumes[a] = vol;
  devBoundaryMoments[a] = mom;
}

__global__ void publishCompactedFacesKernel(
    uint32_t faceCount,
    const FragmentFaceGpu *inFaces,
    uint32_t *outFragmentA,
    uint32_t *outFragmentB,
    double *outArea,
    glm::dvec3 *outAreaVector,
    glm::dvec3 *outMoment,
    uint8_t *outTypes,
    uint32_t *outBoundaryElements) {
  const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
  if (face >= faceCount) return;
  const FragmentFaceGpu source = inFaces[face];
  outFragmentA[face] = source.fragmentA;
  outFragmentB[face] = source.fragmentB;
  outArea[face] = source.area;
  outAreaVector[face] = glm::dvec3(source.areaVector.x, source.areaVector.y, source.areaVector.z);
  outMoment[face] = glm::dvec3(source.moment.x, source.moment.y, source.moment.z);
  outTypes[face] = source.type;
  outBoundaryElements[face] = source.domainFace;
}

__global__ void remapFaceLoopCountsKernel(
    uint32_t newFaceCount,
    const uint32_t *newToOld,
    const uint32_t *oldFaceLoopOffsets,
    uint32_t *newFaceLoopCount) {
  const uint32_t newFace = blockIdx.x * blockDim.x + threadIdx.x;
  if (newFace >= newFaceCount) return;
  const uint32_t oldFace = newToOld[newFace];
  newFaceLoopCount[newFace] =
      oldFaceLoopOffsets[oldFace + 1u] - oldFaceLoopOffsets[oldFace];
}

__global__ void remapLoopVertexCountsKernel(
    uint32_t newFaceCount,
    const uint32_t *newToOld,
    const uint32_t *oldFaceLoopOffsets,
    const uint32_t *oldLoopVertexOffsets,
    const uint32_t *newFaceLoopOffsets,
    uint32_t *newLoopVertexCounts) {
  const uint32_t newFace = blockIdx.x * blockDim.x + threadIdx.x;
  if (newFace >= newFaceCount) return;
  const uint32_t oldFace = newToOld[newFace];
  const uint32_t oldLoopBase = oldFaceLoopOffsets[oldFace];
  const uint32_t newLoopBase = newFaceLoopOffsets[newFace];
  const uint32_t loopCount = newFaceLoopOffsets[newFace + 1u] - newLoopBase;
  for (uint32_t l = 0u; l < loopCount; ++l) {
    const uint32_t oldLoop = oldLoopBase + l;
    newLoopVertexCounts[newLoopBase + l] = oldLoopVertexOffsets[oldLoop + 1u] - oldLoopVertexOffsets[oldLoop];
  }
}

__global__ void remapLoopVerticesKernel(
    uint32_t newFaceCount,
    const uint32_t *newToOld,
    const uint32_t *oldFaceLoopOffsets,
    const uint32_t *oldLoopVertexOffsets,
    const glm::dvec3 *oldLoopVertices,
    const uint32_t *newFaceLoopOffsets,
    const uint32_t *newLoopVertexOffsets,
    glm::dvec3 *newLoopVertices) {
  const uint32_t newFace = blockIdx.x * blockDim.x + threadIdx.x;
  if (newFace >= newFaceCount) return;
  const uint32_t oldFace = newToOld[newFace];
  const uint32_t oldLoopBase = oldFaceLoopOffsets[oldFace];
  const uint32_t newLoopBase = newFaceLoopOffsets[newFace];
  const uint32_t loopCount = newFaceLoopOffsets[newFace + 1u] - newLoopBase;
  for (uint32_t l = 0u; l < loopCount; ++l) {
    const uint32_t oldLoop = oldLoopBase + l;
    const uint32_t newLoop = newLoopBase + l;
    const uint32_t source = oldLoopVertexOffsets[oldLoop];
    const uint32_t destination = newLoopVertexOffsets[newLoop];
    const uint32_t count = oldLoopVertexOffsets[oldLoop + 1u] - oldLoopVertexOffsets[oldLoop];
    for (uint32_t v = 0u; v < count; ++v) {
      newLoopVertices[destination + v] = oldLoopVertices[source + v];
    }
  }
}

bool publishFinalFaces(
    const FragmentFaceGpu *source,
    uint32_t faceCount,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentA,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentB,
    cudaUtils::CudaBuffer<double> &outArea,
    cudaUtils::CudaBuffer<glm::dvec3> &outAreaVector,
    cudaUtils::CudaBuffer<glm::dvec3> &outMoment,
    cudaUtils::CudaBuffer<uint8_t> &outTypes,
    cudaUtils::CudaBuffer<uint32_t> &outBoundaryElements,
    cudaStream_t stream) {
  if (!outFragmentA.allocate(faceCount) ||
      !outFragmentB.allocate(faceCount) ||
      !outArea.allocate(faceCount) ||
      !outAreaVector.allocate(faceCount) ||
      !outMoment.allocate(faceCount) ||
      !outTypes.allocate(faceCount) ||
      !outBoundaryElements.allocate(faceCount)) {
    return false;
  }
  if (faceCount == 0) return true;
  publishCompactedFacesKernel<<<
      rvdHost::blockCount(faceCount), rvdHost::BlockSize, 0, stream>>>(
      faceCount, source,
      outFragmentA.get(), outFragmentB.get(),
      outArea.get(),
      outAreaVector.get(),
      outMoment.get(),
      outTypes.get(), outBoundaryElements.get());
  return rvdHost::checkLaunch("launch publishCompactedFacesKernel");
}

__global__ void mapSurfaceRegionFinalFragmentsKernel(
    uint32_t surfaceRegionCount,
    uint32_t baseFaceCount,
    uint32_t faceCount,
    const FragmentFaceGpu *faces,
    const uint32_t *oldFragToNew,
    uint32_t oldFragmentCount,
    uint32_t *outRegionFragments) {
  const uint32_t region = blockIdx.x * blockDim.x + threadIdx.x;
  if (region >= surfaceRegionCount) return;
  uint32_t result = InvalidId;
  const uint32_t faceIndex = baseFaceCount + region;
  if (faceIndex < faceCount) {
    const uint32_t oldFragment = faces[faceIndex].fragmentA;
    if (oldFragment < oldFragmentCount) {
      result = oldFragToNew[oldFragment];
    }
  }
  outRegionFragments[region] = result;
}

__global__ void publishCompactedFragmentsKernel(
    uint32_t fragmentCount,
    const DeviceFragment *inFragments,
    const uint32_t *newToOld,
    const double *boundaryVolumes,
    const double3 *boundaryMoments,
    const double3 *seedPositions,
    uint32_t *outOwnerModelIds,
    glm::dvec3 *outCentroids,
    double *outVolumes) {
  const uint32_t fragment = blockIdx.x * blockDim.x + threadIdx.x;
  if (fragment >= fragmentCount) return;
  const uint32_t source = newToOld[fragment];
  const DeviceFragment &input = inFragments[source];
  outOwnerModelIds[fragment] = input.materialId;
  const double volume = boundaryVolumes[fragment];
  outVolumes[fragment] = volume;
  const double3 seed = seedPositions[fragment];
  const double3 moment = boundaryMoments[fragment];
  outCentroids[fragment] = glm::dvec3(
      seed.x + moment.x / volume,
      seed.y + moment.y / volume,
      seed.z + moment.z / volume);
}

bool publishFinalFragments(
    const DeviceFragment *source,
    const uint32_t *newToOld,
    const double *boundaryVolumes,
    const double3 *boundaryMoments,
    const double3 *seedPositions,
    uint32_t fragmentCount,
    cudaUtils::CudaBuffer<uint32_t> &outOwnerModelIds,
    cudaUtils::CudaBuffer<glm::dvec3> &outCentroids,
    cudaUtils::CudaBuffer<double> &outVolumes,
    cudaStream_t stream) {
  if (!outOwnerModelIds.allocate(fragmentCount) ||
      !outCentroids.allocate(fragmentCount) ||
      !outVolumes.allocate(fragmentCount)) {
    return false;
  }
  if (fragmentCount == 0) return true;
  publishCompactedFragmentsKernel<<<
      rvdHost::blockCount(fragmentCount), rvdHost::BlockSize, 0, stream>>>(
      fragmentCount, source, newToOld,
      boundaryVolumes, boundaryMoments, seedPositions,
      outOwnerModelIds.get(),
      outCentroids.get(), outVolumes.get());
  return rvdHost::checkLaunch("launch publishCompactedFragmentsKernel");
}

} // namespace

bool agglomerateFragments(
    const BaseCellDomain &baseDomain,
    const double4 *domainMoments,
    uint32_t totalBaseFragmentFaces,
    RVDBuildScratch &build,
    cudaUtils::CudaBuffer<FragmentFaceGpu> &fragmentFacesScratch,
    cudaUtils::CudaBuffer<uint32_t> &outFaceFragmentA,
    cudaUtils::CudaBuffer<uint32_t> &outFaceFragmentB,
    cudaUtils::CudaBuffer<double> &outFaceAreas,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceAreaVectors,
    cudaUtils::CudaBuffer<glm::dvec3> &outFaceMoments,
    cudaUtils::CudaBuffer<uint8_t> &outFaceTypes,
    cudaUtils::CudaBuffer<uint32_t> &outFaceBoundaryElements,
    uint32_t &outFaceCount,
    cudaUtils::CudaBuffer<uint32_t> &outFragmentOwnerModelIds,
    cudaUtils::CudaBuffer<glm::dvec3> &outFragmentCentroids,
    cudaUtils::CudaBuffer<double> &outFragmentVolumes,
    uint32_t &outFragmentCount,
    cudaUtils::CudaBuffer<uint32_t> &outFaceLoopOffsets,
    cudaUtils::CudaBuffer<uint32_t> &outLoopVertexOffsets,
    cudaUtils::CudaBuffer<glm::dvec3> &outLoopVertices,
    uint32_t &outLoopCount,
    uint32_t &outLoopVertexCount,
    cudaUtils::CudaBuffer<uint32_t> &outCellFragmentOffsets,
    cudaUtils::CudaBuffer<uint32_t> &outCellFragments,
    cudaUtils::CudaBuffer<uint8_t> &outCellFullyOccupied,
    uint32_t &outCellMembershipCount,
    cudaUtils::CudaBuffer<uint32_t> &outSurfaceRegionFinalFragments,
    cudaStream_t stream) {
  outFaceCount = 0;
  outFragmentCount = 0;
  outLoopCount = 0;
  outLoopVertexCount = 0;
  outCellMembershipCount = 0;
  outCellFullyOccupied.reset();
  outSurfaceRegionFinalFragments.reset();
  const FragmentGpu *inputFragments = build.devFragments.get();
  const FragmentFaceGpu *inputFaces = build.devFaces.get();
  const uint32_t numFragments = build.devFragmentCount;
  const uint32_t numFaces = build.devFaceCount;
  if (numFragments == 0u) return true;
  if (inputFragments == nullptr || inputFaces == nullptr) return false;

  const double4 *baseMoments = baseDomain.devBaseMoments.get();
  if (baseDomain.devBaseMoments.size() < baseDomain.count ||
      baseMoments == nullptr || domainMoments == nullptr) {
    std::cerr << "[RVDAgglomeration] base-cell moments are incomplete" << std::endl;
    return false;
  }

  cudaUtils::CudaBuffer<DeviceFragment> devFragments;
  cudaUtils::CudaBuffer<uint32_t> devCellHadFull;
  cudaUtils::CudaBuffer<double> devVolumeFloors;
  cudaUtils::CudaBuffer<uint32_t> devParent;
  cudaUtils::CudaBuffer<double> devCovariance;
  cudaUtils::CudaBuffer<uint32_t> devFaceCount;
  cudaUtils::CudaBuffer<double> devAreaOverDistance;
  cudaUtils::CudaBuffer<uint64_t> devPairKeysIn;
  cudaUtils::CudaBuffer<uint64_t> devPairKeysOut;
  cudaUtils::CudaBuffer<uint32_t> devPairFacesIn;
  cudaUtils::CudaBuffer<uint32_t> devPairFacesOut;
  cudaUtils::CudaBuffer<uint32_t> devRunFlags;
  cudaUtils::CudaBuffer<uint32_t> devRunOffsets;
  cudaUtils::CudaBuffer<uint32_t> devPairOffsets;
  cudaUtils::CudaBuffer<uint64_t> devBestProposal;
  cudaUtils::CudaBuffer<uint64_t> devBestClaim;
  cudaUtils::CudaBuffer<uint32_t> devFlags;
  cudaUtils::CudaBuffer<uint32_t> devHalfFaceKeysIn;
  cudaUtils::CudaBuffer<uint32_t> devHalfFaceKeysOut;
  cudaUtils::CudaBuffer<uint32_t> devHalfFaceValuesIn;
  cudaUtils::CudaBuffer<uint32_t> devHalfFaceValuesOut;
  cudaUtils::CudaBuffer<uint32_t> devSegmentStart;
  cudaUtils::CudaBuffer<uint32_t> devSegmentEnd;
  cudaUtils::CudaBuffer<uint8_t> scratch;

  const uint32_t pairCapacity = totalBaseFragmentFaces + 1;
  if (!devFragments.allocate(numFragments) ||
      !devCellHadFull.allocate(baseDomain.count) ||
      !rvdHost::zero(
          devCellHadFull.get(), size_t(baseDomain.count) * sizeof(uint32_t),
          stream, "clear cell full-fragment flags") ||
      !devVolumeFloors.allocate(numFragments) ||
      !devParent.allocate(numFragments) ||
      !devCovariance.allocate(numFragments * 6) ||
      !devFaceCount.allocate(numFragments) ||
      !devAreaOverDistance.allocate(numFragments) ||
      !devPairKeysIn.allocate(pairCapacity) ||
      !devPairKeysOut.allocate(pairCapacity) ||
      !devPairFacesIn.allocate(pairCapacity) ||
      !devPairFacesOut.allocate(pairCapacity) ||
      !devRunFlags.allocate(pairCapacity) ||
      !devRunOffsets.allocate(pairCapacity) ||
      !devPairOffsets.allocate(pairCapacity) ||
      !devBestProposal.allocate(numFragments) ||
      !devBestClaim.allocate(numFragments) ||
      !devFlags.allocate(2) ||
      !devHalfFaceKeysIn.allocate(size_t(numFaces) * 2u) ||
      !devHalfFaceKeysOut.allocate(size_t(numFaces) * 2u) ||
      !devHalfFaceValuesIn.allocate(size_t(numFaces) * 2u) ||
      !devHalfFaceValuesOut.allocate(size_t(numFaces) * 2u) ||
      !devSegmentStart.allocate(numFragments) ||
      !devSegmentEnd.allocate(numFragments)) {
    return false;
  }

  initDeviceFragmentsKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, inputFragments, devFragments.get());
  if (!rvdHost::checkLaunch("launch fragment initialization")) return false;
  markCellHadFullFragmentKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, inputFragments, baseDomain.count, devCellHadFull.get());
  if (!rvdHost::checkLaunch("launch cell full-fragment marking")) return false;
  computeVolumeFloorsKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, devFragments.get(), baseMoments, domainMoments,
      baseDomain.invBaseVolumeScale, SpaceVolumeFloorFraction,
      devVolumeFloors.get());
  if (!rvdHost::checkLaunch("launch compute volume floors")) return false;

  initParentIndicesKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, devParent.get());
  if (!rvdHost::checkLaunch("launch parent initialization")) return false;

  constexpr uint32_t MaxMergeIterations = 50;

  uint32_t hostRemainingSlivers = 0u;

  for (uint32_t iter = 0;; ++iter) {
    if (!rvdHost::zero(
            devCovariance.get(), numFragments * 6 * sizeof(double), stream,
            "clear face covariance") ||
        !rvdHost::zero(
            devFaceCount.get(), numFragments * sizeof(uint32_t), stream,
            "clear face counts") ||
        !rvdHost::zero(
            devAreaOverDistance.get(), numFragments * sizeof(double), stream,
            "clear area over distance") ||
        !rvdHost::zero(
            devFlags.get(), 2 * sizeof(uint32_t), stream,
            "clear merge flags")) {
      return false;
    }

    accumulateFaceStatsKernel<<<rvdHost::blockCount(numFaces), rvdHost::BlockSize, 0, stream>>>(
        inputFaces, numFaces, devParent.get(), numFragments,
        devFragments.get(), devCovariance.get(), devFaceCount.get(),
        devAreaOverDistance.get());
    if (!rvdHost::checkLaunch("launch face statistics")) return false;

    evaluateFragmentQualityKernel<<<rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
        devFragments.get(), numFragments, devParent.get(),
        devCovariance.get(), devFaceCount.get(),
        devAreaOverDistance.get(), devVolumeFloors.get(), devFlags.get());
    if (!rvdHost::checkLaunch("launch fragment quality")) return false;

    uint32_t hostSliverCount = 0;
    if (!rvdHost::readAt(hostSliverCount, devFlags.get(), 0, stream, "read merge candidate count")) {
      return false;
    }

    hostRemainingSlivers = hostSliverCount;
    if (hostSliverCount == 0 || totalBaseFragmentFaces == 0 ||
        iter == MaxMergeIterations) {
      break;
    }

    emitBaseFacePairKeysKernel<<<rvdHost::blockCount(totalBaseFragmentFaces), rvdHost::BlockSize, 0, stream>>>(
        inputFaces, totalBaseFragmentFaces, devParent.get(),
        devFragments.get(), numFragments,
        devPairKeysIn.get(), devPairFacesIn.get());
    if (!rvdHost::checkLaunch("launch base face pair keys")) return false;

    if (!rvdHost::sortPairs(devPairKeysIn.get(), devPairKeysOut.get(),
                            devPairFacesIn.get(), devPairFacesOut.get(),
                            totalBaseFragmentFaces, scratch, stream)) {
      return false;
    }

    markPairRunsKernel<<<rvdHost::blockCount(totalBaseFragmentFaces), rvdHost::BlockSize, 0, stream>>>(
        devPairKeysOut.get(), totalBaseFragmentFaces, devRunFlags.get());
    if (!rvdHost::checkLaunch("launch pair run flags") ||
        !rvdHost::zero(
            devRunFlags.get() + totalBaseFragmentFaces, sizeof(uint32_t), stream,
            "clear pair run tail")) {
      return false;
    }

    if (!rvdHost::exclusiveSum(devRunFlags.get(), devRunOffsets.get(),
                               totalBaseFragmentFaces + 1, scratch, stream)) {
      return false;
    }

    uint32_t hostNumPairs = 0;
    if (!rvdHost::readAt(
            hostNumPairs, devRunOffsets.get(), totalBaseFragmentFaces, stream,
            "read pair count")) {
      return false;
    }

    if (hostNumPairs == 0) {
      break;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                devPairOffsets.get() + hostNumPairs, &totalBaseFragmentFaces,
                sizeof(uint32_t), cudaMemcpyHostToDevice, stream),
            "write pair offset sentinel")) {
      return false;
    }

    scatterPairOffsetsKernel<<<rvdHost::blockCount(totalBaseFragmentFaces), rvdHost::BlockSize, 0, stream>>>(
        devPairKeysOut.get(), devRunFlags.get(), devRunOffsets.get(),
        totalBaseFragmentFaces, hostNumPairs, devPairOffsets.get());
    if (!rvdHost::checkLaunch("launch pair offsets") ||
        !rvdHost::zero(
            devBestProposal.get(), numFragments * sizeof(uint64_t), stream,
            "clear best proposals") ||
        !rvdHost::zero(
            devBestClaim.get(), numFragments * sizeof(uint64_t), stream,
            "clear best claims")) {
      return false;
    }

    const uint32_t adjacencyHalfFaces = numFaces * 2u;
    if (!rvdHost::zero(
            devSegmentStart.get(), numFragments * sizeof(uint32_t), stream,
            "clear agglomeration segment starts") ||
        !rvdHost::zero(
            devSegmentEnd.get(), numFragments * sizeof(uint32_t), stream,
            "clear agglomeration segment ends")) {
      return false;
    }
    if (adjacencyHalfFaces > 0u) {
      emitHalfFaceKeysKernel<<<rvdHost::blockCount(adjacencyHalfFaces), rvdHost::BlockSize, 0, stream>>>(
          inputFaces, numFaces, numFragments, devParent.get(),
          devHalfFaceKeysIn.get(), devHalfFaceValuesIn.get());
      if (!rvdHost::checkLaunch("launch agglomeration half face keys") ||
          !rvdHost::sortPairs(
              devHalfFaceKeysIn.get(), devHalfFaceKeysOut.get(),
              devHalfFaceValuesIn.get(), devHalfFaceValuesOut.get(),
              adjacencyHalfFaces, scratch, stream)) {
        return false;
      }
      markSegmentBoundsKernel<<<rvdHost::blockCount(adjacencyHalfFaces), rvdHost::BlockSize, 0, stream>>>(
          devHalfFaceKeysOut.get(), adjacencyHalfFaces, numFragments,
          devSegmentStart.get(), devSegmentEnd.get());
      if (!rvdHost::checkLaunch("launch agglomeration segment bounds")) {
        return false;
      }
    }

    evaluatePairCandidatesKernel<<<rvdHost::blockCount(hostNumPairs), rvdHost::BlockSize, 0, stream>>>(
        hostNumPairs, devPairOffsets.get(), devPairKeysOut.get(), devPairFacesOut.get(),
        inputFaces, devFragments.get(), devParent.get(),
        devSegmentStart.get(), devSegmentEnd.get(), devHalfFaceValuesOut.get(),
        numFragments, devVolumeFloors.get(), devBestProposal.get());
    if (!rvdHost::checkLaunch("launch pair candidate evaluation")) return false;

    submitClaimsKernel<<<rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
        numFragments, devFragments.get(), devBestProposal.get(), devBestClaim.get());
    if (!rvdHost::checkLaunch("launch claim submission")) return false;

    contractDisjointEdgesKernel<<<rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
        numFragments, devFragments.get(), devParent.get(), devVolumeFloors.get(),
        devBestProposal.get(), devBestClaim.get(), devFlags.get() + 1);
    if (!rvdHost::checkLaunch("launch edge contraction")) return false;

    uint32_t hostMergesCount = 0;
    if (!rvdHost::readAt(
            hostMergesCount, devFlags.get(), 1, stream,
            "read merge count")) {
      return false;
    }

    if (hostMergesCount == 0) break;

    flattenPointersKernel<<<rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
        numFragments, devParent.get());
    if (!rvdHost::checkLaunch("launch parent flattening")) return false;
  }

  cudaUtils::CudaBuffer<RvdPackedError> devQualityError;
  if (!devQualityError.allocate(1u) ||
      !rvdHost::zero(
          devQualityError.get(), sizeof(RvdPackedError), stream,
          "clear agglomeration quality error")) {
    return false;
  }
  validateAgglomeratedGeometryKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, devFragments.get(), devParent.get(),
      devCovariance.get(), devFaceCount.get(), devQualityError.get());
  RvdPackedError hostQualityError = 0;
  if (!rvdHost::checkLaunch("launch agglomeration geometry validation") ||
      !rvdHost::readPackedError(devQualityError, stream, hostQualityError)) {
    return false;
  }
  if (hostQualityError != 0) {
    std::cerr << "[RVDAgglomeration] invalid agglomerated fragment code="
              << rvdStatusName(RVDStatus(rvdErrorCode(hostQualityError)))
              << " id=" << rvdErrorId(hostQualityError) << std::endl;
    return false;
  }
  if (hostRemainingSlivers != 0u) {
    std::cerr << "[RVDAgglomeration] unresolved quality fragments remaining="
              << hostRemainingSlivers << std::endl;
  }
  if (!rvdHost::synchronize(stream, "synchronize agglomeration validation")) {
    return false;
  }
  devPairKeysIn.reset();
  devPairKeysOut.reset();
  devPairFacesIn.reset();
  devPairFacesOut.reset();
  devRunFlags.reset();
  devRunOffsets.reset();
  devPairOffsets.reset();
  devBestProposal.reset();
  devBestClaim.reset();
  devCovariance.reset();
  devFaceCount.reset();
  devAreaOverDistance.reset();
  devVolumeFloors.reset();
  devFlags.reset();

  cudaUtils::CudaBuffer<uint32_t> devRootFlags;
  cudaUtils::CudaBuffer<uint32_t> devFragmentOffsets;
  if (!devRootFlags.allocate(numFragments) ||
      !devFragmentOffsets.allocate(size_t(numFragments) + 1u)) {
    return false;
  }
  markCompactRootsKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, devParent.get(), devRootFlags.get());
  if (!rvdHost::checkLaunch("launch compact root flags") ||
      !rvdHost::inclusiveSum(
          devRootFlags.get(), devFragmentOffsets.get() + 1u,
          int(numFragments), scratch, stream) ||
      !rvdHost::zero(
          devFragmentOffsets.get(), sizeof(uint32_t), stream,
          "initialize fragment offsets")) {
    return false;
  }
  uint32_t numCompacted = 0u;
  if (!rvdHost::readAt(
          numCompacted, devFragmentOffsets.get(), numFragments, stream,
          "read compacted fragment count")) {
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> devOldFragToNew;
  cudaUtils::CudaBuffer<uint32_t> devNewToOld;
  cudaUtils::CudaBuffer<uint32_t> devFaceKeep;
  cudaUtils::CudaBuffer<uint32_t> devFaceOffsets;
  cudaUtils::CudaBuffer<uint32_t> newFaceToOld;
  auto &devOldFaceToNew = build.devOldFaceToNew;
  cudaUtils::CudaBuffer<double3> devSeedPositions;
  cudaUtils::CudaBuffer<double> devBoundaryVolumes;
  cudaUtils::CudaBuffer<double3> devBoundaryMoments;

  if (!devOldFragToNew.allocate(numFragments) ||
      !devNewToOld.allocate(numCompacted) ||
      !devFaceKeep.allocate(numFaces + 1) ||
      !devFaceOffsets.allocate(numFaces + 1) ||
      !devOldFaceToNew.allocate(numFaces) ||
      !devSeedPositions.allocate(numCompacted) ||
      !devBoundaryVolumes.allocate(numCompacted) ||
      !devBoundaryMoments.allocate(numCompacted)) {
    return false;
  }

  scatterCompactedFragmentMapsKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, devParent.get(), devFragmentOffsets.get(),
      devOldFragToNew.get(), devNewToOld.get());
  fillCompactedSeedPositionsKernel<<<
      rvdHost::blockCount(numCompacted), rvdHost::BlockSize, 0, stream>>>(
      numCompacted, devNewToOld.get(), inputFragments, devSeedPositions.get());
  if (!rvdHost::checkLaunch("launch compacted fragment maps")) {
    return false;
  }
  const uint32_t surfaceRegionCount =
      numFaces > totalBaseFragmentFaces ? numFaces - totalBaseFragmentFaces : 0u;
  if (surfaceRegionCount > 0u) {
    if (!outSurfaceRegionFinalFragments.allocate(surfaceRegionCount)) return false;
    mapSurfaceRegionFinalFragmentsKernel<<<
        rvdHost::blockCount(surfaceRegionCount), rvdHost::BlockSize, 0, stream>>>(
        surfaceRegionCount, totalBaseFragmentFaces, numFaces, inputFaces,
        devOldFragToNew.get(), numFragments, outSurfaceRegionFinalFragments.get());
    if (!rvdHost::checkLaunch("launch surface region final fragment map")) return false;
  }

  markKeptFacesKernel<<<rvdHost::blockCount(numFaces), rvdHost::BlockSize, 0, stream>>>(
      inputFaces, numFaces, devOldFragToNew.get(), numFragments,
      devFaceKeep.get());
  if (!rvdHost::checkLaunch("launch kept face marking") ||
      !rvdHost::zero(
          devFaceKeep.get() + numFaces, sizeof(uint32_t), stream,
          "clear kept face tail")) {
    return false;
  }

  if (!rvdHost::exclusiveSum(devFaceKeep.get(), devFaceOffsets.get(), numFaces + 1, scratch, stream)) {
    return false;
  }

  uint32_t totalCompactedFaces = 0;
  if (!rvdHost::readAt(
          totalCompactedFaces, devFaceOffsets.get(), numFaces, stream,
          "read compacted face count")) {
    return false;
  }
  if (totalCompactedFaces == 0u || totalCompactedFaces > numFaces) {
    std::cerr << "[RVDAgglomeration] invalid compacted face count="
              << totalCompactedFaces << " input=" << numFaces << std::endl;
    return false;
  }
  if (!fragmentFacesScratch.allocate(totalCompactedFaces) ||
      !newFaceToOld.allocate(totalCompactedFaces)) {
    return false;
  }

  scatterCompactedFacesKernel<<<rvdHost::blockCount(numFaces), rvdHost::BlockSize, 0, stream>>>(
      inputFaces, numFaces, devFaceKeep.get(), devFaceOffsets.get(),
      devOldFragToNew.get(), numFragments, fragmentFacesScratch.get(),
      devOldFaceToNew.get(), newFaceToOld.get());
  if (!rvdHost::checkLaunch("launch compacted face scatter")) return false;

  if (!publishFinalFaces(
          fragmentFacesScratch.get(), totalCompactedFaces,
          outFaceFragmentA, outFaceFragmentB,
          outFaceAreas,
          outFaceAreaVectors,
          outFaceMoments,
          outFaceTypes, outFaceBoundaryElements, stream)) {
    return false;
  }
  outFaceCount = totalCompactedFaces;

  const uint32_t totalHalfFaces = totalCompactedFaces * 2;

  if (!rvdHost::zero(
          devBoundaryVolumes.get(), numCompacted * sizeof(double), stream,
          "clear boundary volumes") ||
      !rvdHost::zero(
          devBoundaryMoments.get(), numCompacted * sizeof(double3), stream,
          "clear boundary moments")) {
    return false;
  }

  if (totalHalfFaces > 0) {
    emitHalfFaceKeysKernel<<<rvdHost::blockCount(totalHalfFaces), rvdHost::BlockSize, 0, stream>>>(
        fragmentFacesScratch.get(), totalCompactedFaces, numCompacted,
        nullptr, devHalfFaceKeysIn.get(), devHalfFaceValuesIn.get());
    if (!rvdHost::checkLaunch("launch half face keys")) return false;

    if (!rvdHost::sortPairs(devHalfFaceKeysIn.get(), devHalfFaceKeysOut.get(),
                            devHalfFaceValuesIn.get(), devHalfFaceValuesOut.get(),
                            totalHalfFaces, scratch, stream)) {
      return false;
    }

    if (!rvdHost::zero(
            devSegmentStart.get(), numCompacted * sizeof(uint32_t), stream,
            "clear segment starts") ||
        !rvdHost::zero(
            devSegmentEnd.get(), numCompacted * sizeof(uint32_t), stream,
            "clear segment ends")) {
      return false;
    }

    markSegmentBoundsKernel<<<rvdHost::blockCount(totalHalfFaces), rvdHost::BlockSize, 0, stream>>>(
        devHalfFaceKeysOut.get(), totalHalfFaces, numCompacted,
        devSegmentStart.get(), devSegmentEnd.get());
    if (!rvdHost::checkLaunch("launch segment bounds")) return false;

    integrateSegmentedBoundaryKernel<<<rvdHost::blockCount(numCompacted), rvdHost::BlockSize, 0, stream>>>(
        numCompacted, devSegmentStart.get(), devSegmentEnd.get(),
        devHalfFaceValuesOut.get(), fragmentFacesScratch.get(), devSeedPositions.get(),
        devBoundaryVolumes.get(), devBoundaryMoments.get());
    if (!rvdHost::checkLaunch("launch boundary integration")) return false;
  }

  cudaUtils::CudaBuffer<double> devGroupVolumes;
  cudaUtils::CudaBuffer<double3> devGroupMoments;
  cudaUtils::CudaBuffer<double3> devGroupAbsMoments;
  cudaUtils::CudaBuffer<double3> devGroupAreaSums;
  cudaUtils::CudaBuffer<double> devGroupAbsAreas;
  cudaUtils::CudaBuffer<RvdPackedError> devBoundaryError;
  if (!devGroupVolumes.allocate(numCompacted) ||
      !devGroupMoments.allocate(numCompacted) ||
      !devGroupAbsMoments.allocate(numCompacted) ||
      !devGroupAreaSums.allocate(numCompacted) ||
      !devGroupAbsAreas.allocate(numCompacted) ||
      !devBoundaryError.allocate(1u) ||
      !rvdHost::zero(
          devGroupVolumes.get(), numCompacted * sizeof(double), stream,
          "clear group volumes") ||
      !rvdHost::zero(
          devGroupMoments.get(), numCompacted * sizeof(double3), stream,
          "clear group moments") ||
      !rvdHost::zero(
          devGroupAbsMoments.get(), numCompacted * sizeof(double3), stream,
          "clear group absolute moments") ||
      !rvdHost::zero(
          devGroupAreaSums.get(), numCompacted * sizeof(double3), stream,
          "clear group area sums") ||
      !rvdHost::zero(
          devGroupAbsAreas.get(), numCompacted * sizeof(double), stream,
          "clear group absolute areas") ||
      !rvdHost::zero(
          devBoundaryError.get(), sizeof(RvdPackedError), stream,
          "clear boundary error")) {
    return false;
  }

  accumulateGroupVolumeMomentsKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, inputFragments, devOldFragToNew.get(),
      devSeedPositions.get(), devGroupVolumes.get(), devGroupMoments.get(),
      devGroupAbsMoments.get());
  accumulateGroupAreaSumsKernel<<<
      rvdHost::blockCount(totalCompactedFaces), rvdHost::BlockSize, 0, stream>>>(
      totalCompactedFaces, fragmentFacesScratch.get(), numCompacted,
      devGroupAreaSums.get(), devGroupAbsAreas.get(), devBoundaryError.get());
  const double3 domainExtent = make_double3(
      double(baseDomain.domainMax.x) - double(baseDomain.domainMin.x),
      double(baseDomain.domainMax.y) - double(baseDomain.domainMin.y),
      double(baseDomain.domainMax.z) - double(baseDomain.domainMin.z));
  double lengthScale = sqrt(cudaMath::dot3(domainExtent, domainExtent));
  if (!(lengthScale > 0.0) || !std::isfinite(lengthScale)) lengthScale = 1.0;
  validateBoundaryIntegrityKernel<<<
      rvdHost::blockCount(numCompacted), rvdHost::BlockSize, 0, stream>>>(
      numCompacted, lengthScale, devBoundaryVolumes.get(), devBoundaryMoments.get(),
      devGroupVolumes.get(), devGroupMoments.get(),
      devGroupAbsMoments.get(), devGroupAreaSums.get(),
      devGroupAbsAreas.get(), devBoundaryError.get());
  RvdPackedError hostBoundaryError = 0;
  if (!rvdHost::checkLaunch("launch boundary integrity validation") ||
      !rvdHost::readPackedError(devBoundaryError, stream, hostBoundaryError)) {
    return false;
  }
  if (hostBoundaryError != 0) {
    std::cerr << "[RVDAgglomeration] boundary invariant failed code="
              << rvdStatusName(RVDStatus(rvdErrorCode(hostBoundaryError)))
              << " id=" << rvdErrorId(hostBoundaryError) << std::endl;
    return false;
  }

  if (!publishFinalFragments(
          devFragments.get(), devNewToOld.get(),
          devBoundaryVolumes.get(), devBoundaryMoments.get(),
          devSeedPositions.get(), numCompacted,
          outFragmentOwnerModelIds,
          outFragmentCentroids, outFragmentVolumes, stream)) {
    return false;
  }
  outFragmentCount = numCompacted;

  cudaUtils::CudaBuffer<uint32_t> newFaceLoopCounts;
  cudaUtils::CudaBuffer<uint32_t> newLoopVertexCounts;
  if (!newFaceLoopCounts.allocate(totalCompactedFaces) ||
      !outFaceLoopOffsets.allocate(size_t(totalCompactedFaces) + 1u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(outFaceLoopOffsets.get(), 0, sizeof(uint32_t), stream),
          "clear face loop offset head")) {
    return false;
  }
  if (build.devFaceLoopOffsets.size() < size_t(numFaces) + 1u) {
    std::cerr << "[RVDAgglomeration] face loop offsets are incomplete offsets="
              << build.devFaceLoopOffsets.size() << " faces=" << numFaces
              << " devFaces=" << build.devFaces.size()
              << " devFragments=" << build.devFragments.size() << std::endl;
    return false;
  }
  remapFaceLoopCountsKernel<<<rvdHost::blockCount(totalCompactedFaces), rvdHost::BlockSize, 0, stream>>>(
      totalCompactedFaces, newFaceToOld.get(), build.devFaceLoopOffsets.get(),
      newFaceLoopCounts.get());
  if (!rvdHost::checkLaunch("launch remap face loop counts") ||
      !rvdHost::inclusiveSum(
          newFaceLoopCounts.get(), outFaceLoopOffsets.get() + 1u,
          int(totalCompactedFaces), scratch, stream)) {
    return false;
  }
  uint32_t remappedLoopCount = 0;
  if (!rvdHost::readAt(
          remappedLoopCount, outFaceLoopOffsets.get(), totalCompactedFaces, stream,
          "read remapped loop count") ||
      !newLoopVertexCounts.allocate(remappedLoopCount) ||
      !outLoopVertexOffsets.allocate(size_t(remappedLoopCount) + 1u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(outLoopVertexOffsets.get(), 0, sizeof(uint32_t), stream),
          "clear loop vertex offset head")) {
    return false;
  }
  remapLoopVertexCountsKernel<<<rvdHost::blockCount(totalCompactedFaces), rvdHost::BlockSize, 0, stream>>>(
      totalCompactedFaces, newFaceToOld.get(), build.devFaceLoopOffsets.get(),
      build.devLoopVertexOffsets.get(), outFaceLoopOffsets.get(),
      newLoopVertexCounts.get());
  if (!rvdHost::checkLaunch("launch remap loop vertex counts") ||
      !rvdHost::inclusiveSum(
          newLoopVertexCounts.get(), outLoopVertexOffsets.get() + 1u,
          int(remappedLoopCount), scratch, stream)) {
    return false;
  }
  uint32_t remappedVertexCount = 0;
  if (!rvdHost::readAt(
          remappedVertexCount, outLoopVertexOffsets.get(), remappedLoopCount, stream,
          "read remapped vertex count") ||
      !outLoopVertices.allocate(remappedVertexCount)) {
    return false;
  }
  remapLoopVerticesKernel<<<rvdHost::blockCount(totalCompactedFaces), rvdHost::BlockSize, 0, stream>>>(
      totalCompactedFaces, newFaceToOld.get(), build.devFaceLoopOffsets.get(),
      build.devLoopVertexOffsets.get(), build.devLoopVertices.get(),
      outFaceLoopOffsets.get(), outLoopVertexOffsets.get(),
      outLoopVertices.get());
  if (!rvdHost::checkLaunch("launch remap loop vertices")) {
    return false;
  }
  outLoopCount = remappedLoopCount;
  outLoopVertexCount = remappedVertexCount;

  const uint32_t cellCount = baseDomain.count;
  cudaUtils::CudaBuffer<uint64_t> membershipKeysIn;
  cudaUtils::CudaBuffer<uint64_t> membershipKeysOut;
  cudaUtils::CudaBuffer<uint64_t> uniqueMembershipKeys;
  cudaUtils::CudaBuffer<uint32_t> uniqueMembershipCountDevice;
  cudaUtils::CudaBuffer<uint32_t> cellCounts;
  if (!membershipKeysIn.allocate(numFragments) ||
      !membershipKeysOut.allocate(numFragments) ||
      !uniqueMembershipKeys.allocate(numFragments) ||
      !uniqueMembershipCountDevice.allocate(1u) ||
      !cellCounts.allocate(size_t(cellCount) + 1u) ||
      !outCellFragmentOffsets.allocate(size_t(cellCount) + 1u)) {
    return false;
  }

  emitMembershipKeysKernel<<<
      rvdHost::blockCount(numFragments), rvdHost::BlockSize, 0, stream>>>(
      numFragments, devFragments.get(), devOldFragToNew.get(),
      membershipKeysIn.get());
  if (!rvdHost::checkLaunch("launch membership keys")) return false;
  size_t sortBytes = 0;
  if (cub::DeviceRadixSort::SortKeys(
          nullptr, sortBytes, membershipKeysIn.get(), membershipKeysOut.get(),
          int(numFragments), 0, 64, stream) != cudaSuccess ||
      !rvdHost::ensureCapacity(scratch, sortBytes) ||
      cub::DeviceRadixSort::SortKeys(
          scratch.get(), sortBytes, membershipKeysIn.get(), membershipKeysOut.get(),
          int(numFragments), 0, 64, stream) != cudaSuccess) {
    return false;
  }

  size_t uniqueBytes = 0;
  if (cub::DeviceSelect::Unique(
          nullptr, uniqueBytes, membershipKeysOut.get(),
          uniqueMembershipKeys.get(), uniqueMembershipCountDevice.get(),
          int(numFragments), stream) != cudaSuccess ||
      !rvdHost::ensureCapacity(scratch, uniqueBytes) ||
      cub::DeviceSelect::Unique(
          scratch.get(), uniqueBytes, membershipKeysOut.get(),
          uniqueMembershipKeys.get(), uniqueMembershipCountDevice.get(),
          int(numFragments), stream) != cudaSuccess) {
    return false;
  }
  uint32_t uniqueMembershipCount = 0u;
  if (!rvdHost::readAt(
          uniqueMembershipCount, uniqueMembershipCountDevice.get(), 0, stream,
          "read unique membership count")) {
    return false;
  }
  if (!rvdHost::zero(
          cellCounts.get(), (size_t(cellCount) + 1u) * sizeof(uint32_t), stream,
          "clear membership cell counts") ||
      !outCellFragments.allocate(uniqueMembershipCount)) {
    return false;
  }
  if (uniqueMembershipCount > 0u) {
    publishMembershipKernel<<<
        rvdHost::blockCount(uniqueMembershipCount), rvdHost::BlockSize, 0, stream>>>(
        uniqueMembershipCount, uniqueMembershipKeys.get(),
        cellCounts.get(), outCellFragments.get());
    if (!rvdHost::checkLaunch("launch membership publish")) return false;
  }
  if (!rvdHost::inclusiveSum(
          cellCounts.get(), outCellFragmentOffsets.get() + 1u,
          int(cellCount), scratch, stream) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(outCellFragmentOffsets.get(), 0, sizeof(uint32_t), stream),
          "initialize membership offsets")) {
    return false;
  }
  uint32_t membershipCount = 0u;
  if (uniqueMembershipCount == 0u) {
    return false;
  }
  if (!rvdHost::readAt(
          membershipCount, outCellFragmentOffsets.get(), cellCount, stream,
          "read membership count")) {
    return false;
  }
  if (membershipCount != uniqueMembershipCount) {
    std::cerr << "[RVDAgglomeration] membership count mismatch" << std::endl;
    return false;
  }
  outCellMembershipCount = membershipCount;

  if (!outCellFullyOccupied.allocate(cellCount)) return false;
  if (cellCount > 0u) {
    finalizeCellFullyOccupiedKernel<<<
        rvdHost::blockCount(cellCount), rvdHost::BlockSize, 0, stream>>>(
        cellCount, devCellHadFull.get(), outCellFragmentOffsets.get(),
        outCellFullyOccupied.get());
    if (!rvdHost::checkLaunch("launch cell full occupancy finalization")) return false;
  }

  return true;
}

} // namespace voronoi
