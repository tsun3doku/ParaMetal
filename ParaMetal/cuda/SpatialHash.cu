#include "SpatialHash.cuh"

#include <cub/cub.cuh>

#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>
#include <thrust/unique.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>

namespace spatialHash {

namespace {

constexpr uint32_t BlockSize = 256;

constexpr uint32_t blockCount(uint32_t count) {
  return (count + BlockSize - 1) / BlockSize;
}

struct AabbSummary {
  unsigned long long minKey[3];
  double extentSum;
  unsigned long long maxExtentKey;
  unsigned long long maxCoord[3];
};

union DoubleBits {
  double value;
  unsigned long long bits;
};

__host__ __device__ inline unsigned long long orderedDoubleKey(double value) {
  DoubleBits raw;
  raw.value = value;
  return (raw.bits & 0x8000000000000000ull)
      ? ~raw.bits
      : (raw.bits | 0x8000000000000000ull);
}

__host__ __device__ inline double orderedDoubleValue(unsigned long long key) {
  DoubleBits raw;
  raw.bits = (key & 0x8000000000000000ull)
      ? (key & 0x7fffffffffffffffull)
      : ~key;
  return raw.value;
}

bool checkLaunch(const char *label) {
  return cudaUtils::cudaCheck(cudaGetLastError(), label);
}

bool exclusiveSum(
    const uint32_t *input,
    uint32_t *output,
    int count,
    cudaUtils::CudaBuffer<uint8_t> &scratch,
    cudaStream_t stream) {
  if (count <= 0) return true;
  size_t bytes = 0;
  if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, input, output, count, stream) != cudaSuccess) {
    return false;
  }
  if (!scratch.ensureCapacity(bytes)) return false;
  return cub::DeviceScan::ExclusiveSum(scratch.get(), bytes, input, output, count, stream) == cudaSuccess;
}

uint64_t totalCounts(const uint32_t *counts, size_t count, cudaStream_t stream) {
  return thrust::reduce(
      thrust::cuda::par.on(stream),
      thrust::device_ptr<const uint32_t>(counts),
      thrust::device_ptr<const uint32_t>(counts) + count,
      uint64_t(0),
      thrust::plus<uint64_t>());
}

bool indexRangeFits(uint64_t total, const char *label) {
  if (total < uint64_t(std::numeric_limits<int>::max())) return true;
  std::cerr << "[SpatialHash] " << label << " " << total
            << " exceeds supported index range" << std::endl;
  return false;
}

__global__ void summarizeAabbsKernel(
    const Aabb *aabbs,
    uint32_t count,
    AabbSummary *summary,
    uint32_t *error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const Aabb &aabb = aabbs[index];
  if (!isfinite(aabb.min.x) || !isfinite(aabb.min.y) ||
      !isfinite(aabb.min.z) || !isfinite(aabb.max.x) ||
      !isfinite(aabb.max.y) || !isfinite(aabb.max.z) ||
      aabb.min.x > aabb.max.x || aabb.min.y > aabb.max.y ||
      aabb.min.z > aabb.max.z) {
    atomicExch(error, 1u);
    return;
  }
  atomicMin(&summary->minKey[0], orderedDoubleKey(aabb.min.x));
  atomicMin(&summary->minKey[1], orderedDoubleKey(aabb.min.y));
  atomicMin(&summary->minKey[2], orderedDoubleKey(aabb.min.z));
  const double dx = aabb.max.x - aabb.min.x;
  const double dy = aabb.max.y - aabb.min.y;
  const double dz = aabb.max.z - aabb.min.z;
  const double maximum = fmax(dx, fmax(dy, dz));
  atomicAdd(&summary->extentSum, maximum);
  atomicMax(&summary->maxExtentKey, orderedDoubleKey(maximum));
}

__global__ void buildSpatialHashRangesKernel(
    const Aabb *aabbs,
    uint32_t count,
    double tolerance,
    double3 gridMin,
    double cellSize,
    SpatialHashRange *ranges,
    AabbSummary *summary,
    uint32_t *error) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  SpatialHashRange range{};
  if (!deviceAabbRange(
          aabbs[index].min, aabbs[index].max, tolerance, gridMin,
          cellSize, range)) {
    atomicAdd(&error[0], 1u);
    atomicMin(&error[1], index);
    return;
  }
  ranges[index] = range;
  atomicMax(&summary->maxCoord[0], static_cast<unsigned long long>(range.maximum.x));
  atomicMax(&summary->maxCoord[1], static_cast<unsigned long long>(range.maximum.y));
  atomicMax(&summary->maxCoord[2], static_cast<unsigned long long>(range.maximum.z));
}

__global__ void emitSpatialHashEntriesKernel(
    const SpatialHashRange *ranges,
    uint32_t count,
    const uint32_t *offsets,
    const Aabb *aabbs,
    uint64_t dimX,
    uint64_t dimY,
    SpatialHashOccupancy *entries) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const SpatialHashRange range = ranges[index];
  const uint32_t group = aabbs[index].group;
  uint32_t destination = offsets[index];
  for (int64_t z = range.minimum.z; z <= range.maximum.z; ++z) {
    for (int64_t y = range.minimum.y; y <= range.maximum.y; ++y) {
      for (int64_t x = range.minimum.x; x <= range.maximum.x; ++x) {
        const uint64_t key =
            (uint64_t(z) * dimY + uint64_t(y)) * dimX + uint64_t(x);
        entries[destination++] = {key, group, index};
      }
    }
  }
}

__global__ void countPairsInSpatialEntriesKernel(
    const SpatialHashOccupancy *entries,
    uint32_t entryCount,
    const Aabb *aabbs,
    double searchRadius,
    bool excludeSameGroup,
    uint32_t *pairCounts,
    uint32_t *overflow) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= entryCount) return;
  pairCounts[index] = 0;
  if (excludeSameGroup) {
    if (index > 0 && entries[index - 1].key == entries[index].key &&
        entries[index - 1].group == entries[index].group) {
      return;
    }
  } else if (index > 0 && entries[index - 1].key == entries[index].key) {
    return;
  }

  uint32_t left = index + 1;
  uint32_t right = entryCount;
  while (left < right) {
    const uint32_t middle = left + (right - left) / 2;
    if (entries[middle].key <= entries[index].key) left = middle + 1;
    else right = middle;
  }

  uint64_t count = 0;
  if (excludeSameGroup) {
    uint32_t runEnd = index + 1;
    while (runEnd < left && entries[runEnd].group == entries[index].group) {
      ++runEnd;
    }
    for (uint32_t a = index; a < runEnd; ++a) {
      const Aabb &aabbA = aabbs[entries[a].object];
      for (uint32_t b = runEnd; b < left; ++b) {
        const Aabb &aabbB = aabbs[entries[b].object];
        if (aabbWithinRange(
                aabbA.min, aabbA.max,
                aabbB.min, aabbB.max, searchRadius)) {
          ++count;
        }
      }
    }
  } else {
    for (uint32_t a = index; a < left; ++a) {
      const Aabb &aabbA = aabbs[entries[a].object];
      for (uint32_t b = a + 1; b < left; ++b) {
        const Aabb &aabbB = aabbs[entries[b].object];
        if (aabbWithinRange(
                aabbA.min, aabbA.max,
                aabbB.min, aabbB.max, searchRadius)) {
          ++count;
        }
      }
    }
  }
  if (count > UINT32_MAX) {
    atomicExch(overflow, 1u);
    return;
  }
  pairCounts[index] = uint32_t(count);
}

__global__ void emitPairsFromSpatialEntriesKernel(
    const SpatialHashOccupancy *entries,
    uint32_t entryCount,
    const Aabb *aabbs,
    double searchRadius,
    bool excludeSameGroup,
    const uint32_t *pairOffsets,
    uint64_t *pairKeys) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= entryCount) return;
  if (excludeSameGroup) {
    if (index > 0 && entries[index - 1].key == entries[index].key &&
        entries[index - 1].group == entries[index].group) {
      return;
    }
  } else if (index > 0 && entries[index - 1].key == entries[index].key) {
    return;
  }

  uint32_t left = index + 1;
  uint32_t right = entryCount;
  while (left < right) {
    const uint32_t middle = left + (right - left) / 2;
    if (entries[middle].key <= entries[index].key) left = middle + 1;
    else right = middle;
  }

  uint32_t output = pairOffsets[index];
  if (excludeSameGroup) {
    uint32_t runEnd = index + 1;
    while (runEnd < left && entries[runEnd].group == entries[index].group) {
      ++runEnd;
    }
    for (uint32_t a = index; a < runEnd; ++a) {
      const uint32_t objectA = entries[a].object;
      const Aabb &aabbA = aabbs[objectA];
      for (uint32_t b = runEnd; b < left; ++b) {
        const uint32_t objectB = entries[b].object;
        const Aabb &aabbB = aabbs[objectB];
        if (!aabbWithinRange(
                aabbA.min, aabbA.max,
                aabbB.min, aabbB.max, searchRadius)) continue;
        const uint32_t first = min(objectA, objectB);
        const uint32_t second = max(objectA, objectB);
        pairKeys[output++] = (uint64_t(first) << 32) | uint64_t(second);
      }
    }
  } else {
    for (uint32_t a = index; a < left; ++a) {
      const uint32_t objectA = entries[a].object;
      const Aabb &aabbA = aabbs[objectA];
      for (uint32_t b = a + 1; b < left; ++b) {
        const uint32_t objectB = entries[b].object;
        const Aabb &aabbB = aabbs[objectB];
        if (!aabbWithinRange(
                aabbA.min, aabbA.max,
                aabbB.min, aabbB.max, searchRadius)) continue;
        const uint32_t first = min(objectA, objectB);
        const uint32_t second = max(objectA, objectB);
        pairKeys[output++] = (uint64_t(first) << 32) | uint64_t(second);
      }
    }
  }
}

} // namespace

__global__ void countOccupanciesKernel(
    const SpatialHashRange *ranges,
    uint32_t rangeCount,
    uint32_t *counts,
    uint32_t *overflow) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= rangeCount) return;
  counts[index] = 0;
  const SpatialHashRange range = ranges[index];
  const uint64_t nx = uint64_t(range.maximum.x - range.minimum.x + 1);
  const uint64_t ny = uint64_t(range.maximum.y - range.minimum.y + 1);
  const uint64_t nz = uint64_t(range.maximum.z - range.minimum.z + 1);
  if (nx == 0 || ny == 0 || nz == 0 ||
      nx > UINT32_MAX / ny || nx * ny > UINT32_MAX / nz) {
    atomicExch(overflow, 1u);
    return;
  }
  const uint64_t count = nx * ny * nz;
  if (count > UINT32_MAX) {
    atomicExch(overflow, 1u);
    return;
  }
  counts[index] = uint32_t(count);
}

bool buildPairs(
    const Aabb *aabbs,
    uint32_t count,
    double searchRadius,
    bool excludeSameGroup,
    cudaUtils::CudaBuffer<uint64_t> &outPairs,
    uint32_t &outCount,
    cudaStream_t stream) {
  outPairs.reset();
  outCount = 0;
  if (count == 0) return true;
  if (aabbs == nullptr) {
    std::cerr << "[SpatialHash] null AABB array" << std::endl;
    return false;
  }
  if (!(searchRadius > 0.0) || !std::isfinite(searchRadius)) {
    std::cerr << "[SpatialHash] invalid searchRadius=" << searchRadius << std::endl;
    return false;
  }

  cudaUtils::CudaBuffer<AabbSummary> deviceSummary;
  cudaUtils::CudaBuffer<uint32_t> deviceError;
  if (!deviceSummary.allocate(1u) || !deviceError.allocate(1u)) return false;
  AabbSummary hostSummary{};
  hostSummary.minKey[0] = ~0ull;
  hostSummary.minKey[1] = ~0ull;
  hostSummary.minKey[2] = ~0ull;
  if (!deviceSummary.uploadAsync(&hostSummary, 1u, stream) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceError.get(), 0, sizeof(uint32_t), stream),
          "clear spatial hash error")) {
    return false;
  }
  summarizeAabbsKernel<<<blockCount(count), BlockSize, 0, stream>>>(
      aabbs, count, deviceSummary.get(), deviceError.get());
  uint32_t summaryError = 0;
  if (!checkLaunch("launch summarizeAabbsKernel") ||
      !cudaUtils::cudaCheck(
          cudaMemcpyAsync(&summaryError, deviceError.get(), sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream),
          "read spatial hash summary error") ||
      !deviceSummary.downloadAsync(&hostSummary, 1u, stream) ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync spatial hash summary")) {
    return false;
  }
  if (summaryError != 0u) {
    std::cerr << "[SpatialHash] invalid AABB" << std::endl;
    return false;
  }

  const double3 boundsMin = make_double3(
      orderedDoubleValue(hostSummary.minKey[0]),
      orderedDoubleValue(hostSummary.minKey[1]),
      orderedDoubleValue(hostSummary.minKey[2]));
  const double maximumExtent = orderedDoubleValue(hostSummary.maxExtentKey);
  const double averageExtent = hostSummary.extentSum / double(count);
  const double cellSize = std::max(
      std::max(searchRadius * 8.0, averageExtent * 1.5), maximumExtent / 16.0);
  if (!(cellSize > 0.0) || !std::isfinite(cellSize)) {
    std::cerr << "[SpatialHash] invalid cell size" << std::endl;
    return false;
  }
  const double3 gridMin = make_double3(
      boundsMin.x - searchRadius,
      boundsMin.y - searchRadius,
      boundsMin.z - searchRadius);

  cudaUtils::CudaBuffer<SpatialHashRange> deviceRanges;
  cudaUtils::CudaBuffer<uint32_t> deviceRangeError;
  if (!deviceRanges.allocate(count) ||
      !deviceRangeError.allocate(2u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceRangeError.get(), 0, sizeof(uint32_t), stream),
          "clear spatial hash range error count") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceRangeError.get() + 1, 0xFF, sizeof(uint32_t), stream),
          "clear spatial hash range error index")) {
    return false;
  }
  buildSpatialHashRangesKernel<<<blockCount(count), BlockSize, 0, stream>>>(
      aabbs, count, searchRadius, gridMin, cellSize, deviceRanges.get(),
      deviceSummary.get(), deviceRangeError.get());
  uint32_t hostRangeError[2] = {0u, UINT32_MAX};
  if (!checkLaunch("launch buildSpatialHashRangesKernel") ||
      !cudaUtils::cudaCheck(
          cudaMemcpyAsync(hostRangeError, deviceRangeError.get(),
                          2u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
          "read spatial hash range error") ||
      !deviceSummary.downloadAsync(&hostSummary, 1u, stream) ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync spatial hash ranges")) {
    return false;
  }
  if (hostRangeError[0] != 0u) {
    std::cerr << "[SpatialHash] invalid hash range index="
              << hostRangeError[1] << std::endl;
    return false;
  }

  const uint64_t dimX = hostSummary.maxCoord[0] + 1u;
  const uint64_t dimY = hostSummary.maxCoord[1] + 1u;
  if (dimX != 0 && dimY > UINT64_MAX / dimX) return false;
  const uint64_t xy = dimX * dimY;
  const uint64_t dimZ = hostSummary.maxCoord[2] + 1u;
  if (xy != 0 && dimZ > UINT64_MAX / xy) return false;

  cudaUtils::CudaBuffer<uint32_t> deviceEntryCounts;
  cudaUtils::CudaBuffer<uint32_t> deviceEntryOffsets;
  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!deviceEntryCounts.allocate(size_t(count) + 1u) ||
      !deviceEntryOffsets.allocate(size_t(count) + 1u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceError.get(), 0, sizeof(uint32_t), stream),
          "clear spatial hash occupancy overflow") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceEntryCounts.get() + count, 0, sizeof(uint32_t), stream),
          "clear spatial hash entry count tail")) {
    return false;
  }
  countOccupanciesKernel<<<blockCount(count), BlockSize, 0, stream>>>(
      deviceRanges.get(), count, deviceEntryCounts.get(), deviceError.get());
  if (!checkLaunch("launch countOccupanciesKernel")) return false;
  if (!indexRangeFits(
          totalCounts(deviceEntryCounts.get(), count, stream),
          "spatial hash entries")) {
    return false;
  }
  if (!exclusiveSum(
          deviceEntryCounts.get(), deviceEntryOffsets.get(),
          int(count) + 1, scanScratch, stream)) {
    return false;
  }
  uint32_t entryOverflow = 0u;
  uint32_t entryCount = 0u;
  if (!cudaUtils::cudaCheck(
          cudaMemcpyAsync(&entryOverflow, deviceError.get(), sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream),
          "read spatial hash occupancy overflow") ||
      !cudaUtils::cudaCheck(
          cudaMemcpyAsync(&entryCount, deviceEntryOffsets.get() + count,
                          sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
          "read spatial hash entry count") ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "read spatial hash entry layout")) {
    return false;
  }
  if (entryOverflow != 0u) {
    std::cerr << "[SpatialHash] occupancy overflow" << std::endl;
    return false;
  }
  if (entryCount == 0u) return true;

  cudaUtils::CudaBuffer<SpatialHashOccupancy> deviceEntries;
  if (!deviceEntries.allocate(entryCount)) return false;
  emitSpatialHashEntriesKernel<<<blockCount(count), BlockSize, 0, stream>>>(
      deviceRanges.get(), count, deviceEntryOffsets.get(), aabbs, dimX, dimY,
      deviceEntries.get());
  if (!checkLaunch("launch emitSpatialHashEntriesKernel")) return false;
  thrust::sort(
      thrust::cuda::par.on(stream),
      thrust::device_ptr<SpatialHashOccupancy>(deviceEntries.get()),
      thrust::device_ptr<SpatialHashOccupancy>(deviceEntries.get()) + entryCount);

  cudaUtils::CudaBuffer<uint32_t> devicePairCounts;
  cudaUtils::CudaBuffer<uint32_t> devicePairOffsets;
  if (!devicePairCounts.allocate(size_t(entryCount) + 1u) ||
      !devicePairOffsets.allocate(size_t(entryCount) + 1u) ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceError.get(), 0, sizeof(uint32_t), stream),
          "clear spatial hash pair overflow") ||
      !cudaUtils::cudaCheck(
          cudaMemsetAsync(devicePairCounts.get() + entryCount, 0, sizeof(uint32_t), stream),
          "clear spatial hash pair count tail")) {
    return false;
  }
  countPairsInSpatialEntriesKernel<<<blockCount(entryCount), BlockSize, 0, stream>>>(
      deviceEntries.get(), entryCount, aabbs, searchRadius, excludeSameGroup,
      devicePairCounts.get(), deviceError.get());
  if (!checkLaunch("launch countPairsInSpatialEntriesKernel")) return false;
  if (!indexRangeFits(
          totalCounts(devicePairCounts.get(), entryCount, stream),
          "spatial hash pairs")) {
    return false;
  }
  if (!exclusiveSum(
          devicePairCounts.get(), devicePairOffsets.get(),
          int(entryCount) + 1, scanScratch, stream)) {
    return false;
  }
  uint32_t pairOverflow = 0u;
  uint32_t pairCount = 0u;
  if (!cudaUtils::cudaCheck(
          cudaMemcpyAsync(&pairOverflow, deviceError.get(), sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, stream),
          "read spatial hash pair overflow") ||
      !cudaUtils::cudaCheck(
          cudaMemcpyAsync(&pairCount, devicePairOffsets.get() + entryCount,
                          sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
          "read spatial hash pair count") ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "read spatial hash pair layout")) {
    return false;
  }
  if (pairOverflow != 0u) {
    std::cerr << "[SpatialHash] pair count overflow" << std::endl;
    return false;
  }
  if (pairCount == 0u) return true;

  cudaUtils::CudaBuffer<uint64_t> devicePairKeys;
  if (!devicePairKeys.allocate(pairCount)) return false;
  emitPairsFromSpatialEntriesKernel<<<blockCount(entryCount), BlockSize, 0, stream>>>(
      deviceEntries.get(), entryCount, aabbs, searchRadius, excludeSameGroup,
      devicePairOffsets.get(), devicePairKeys.get());
  if (!checkLaunch("launch emitPairsFromSpatialEntriesKernel")) return false;
  thrust::sort(
      thrust::cuda::par.on(stream),
      thrust::device_ptr<uint64_t>(devicePairKeys.get()),
      thrust::device_ptr<uint64_t>(devicePairKeys.get()) + pairCount);
  const auto uniqueEnd = thrust::unique(
      thrust::cuda::par.on(stream),
      thrust::device_ptr<uint64_t>(devicePairKeys.get()),
      thrust::device_ptr<uint64_t>(devicePairKeys.get()) + pairCount);
  const uint32_t uniquePairCount =
      uint32_t(uniqueEnd - thrust::device_ptr<uint64_t>(devicePairKeys.get()));
  if (uniquePairCount == 0u) return true;

  outPairs.swap(devicePairKeys);
  outCount = uniquePairCount;
  return true;
}

} // namespace spatialHash
