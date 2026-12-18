#pragma once

#include "CudaBuffer.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <limits>

namespace spatialHash {

struct GridCoord {
  int64_t x = 0;
  int64_t y = 0;
  int64_t z = 0;
};

struct Aabb {
  double3 min;
  double3 max;
  uint32_t group = 0;
};

struct SpatialHashOccupancy {
  uint64_t key;
  uint32_t group;
  uint32_t object;

  __host__ __device__ bool operator<(const SpatialHashOccupancy &other) const {
    if (key != other.key) return key < other.key;
    if (group != other.group) return group < other.group;
    return object < other.object;
  }
};

struct SpatialHashRange {
  GridCoord minimum;
  GridCoord maximum;
};

__global__ void countOccupanciesKernel(
    const SpatialHashRange *ranges,
    uint32_t rangeCount,
    uint32_t *counts,
    uint32_t *overflow);

inline bool gridCoordinate(
    double value,
    double minimum,
    double cellSize,
    int64_t &result) {
  if (!(cellSize > 0.0) || !std::isfinite(cellSize) ||
      !std::isfinite(value) || !std::isfinite(minimum)) {
    return false;
  }
  const double coordinate = std::floor((value - minimum) / cellSize);
  if (!std::isfinite(coordinate) ||
      coordinate < double(std::numeric_limits<int64_t>::min()) ||
      coordinate >= double(std::numeric_limits<int64_t>::max())) {
    return false;
  }
  result = int64_t(coordinate);
  return true;
}

inline bool aabbRange(
    const double3 &boundsMin,
    const double3 &boundsMax,
    double tolerance,
    const double3 &origin,
    double cellSize,
    SpatialHashRange &range) {
  return gridCoordinate(boundsMin.x - tolerance, origin.x, cellSize, range.minimum.x) &&
         gridCoordinate(boundsMin.y - tolerance, origin.y, cellSize, range.minimum.y) &&
         gridCoordinate(boundsMin.z - tolerance, origin.z, cellSize, range.minimum.z) &&
         gridCoordinate(boundsMax.x + tolerance, origin.x, cellSize, range.maximum.x) &&
         gridCoordinate(boundsMax.y + tolerance, origin.y, cellSize, range.maximum.y) &&
         gridCoordinate(boundsMax.z + tolerance, origin.z, cellSize, range.maximum.z);
}

static __device__ inline bool aabbWithinRange(
    const double3 &minA, const double3 &maxA,
    const double3 &minB, const double3 &maxB,
    double range) {
  const double dx = fmax(0.0, fmax(minA.x - maxB.x, minB.x - maxA.x));
  const double dy = fmax(0.0, fmax(minA.y - maxB.y, minB.y - maxA.y));
  const double dz = fmax(0.0, fmax(minA.z - maxB.z, minB.z - maxA.z));
  return (dx * dx + dy * dy + dz * dz) <= (range * range);
}

static __device__ inline bool deviceGridCoordinate(
    double value,
    double minimum,
    double cellSize,
    int64_t &result) {
  if (!(cellSize > 0.0) || !isfinite(cellSize) || !isfinite(value) ||
      !isfinite(minimum)) {
    return false;
  }
  const double coordinate = floor((value - minimum) / cellSize);
  if (!isfinite(coordinate) || coordinate < -9.0e18 || coordinate >= 9.0e18) {
    return false;
  }
  result = int64_t(coordinate);
  return true;
}

static __device__ inline bool deviceAabbRange(
    const double3 &boundsMin,
    const double3 &boundsMax,
    double tolerance,
    const double3 &origin,
    double cellSize,
    SpatialHashRange &range) {
  return deviceGridCoordinate(boundsMin.x - tolerance, origin.x, cellSize, range.minimum.x) &&
         deviceGridCoordinate(boundsMin.y - tolerance, origin.y, cellSize, range.minimum.y) &&
         deviceGridCoordinate(boundsMin.z - tolerance, origin.z, cellSize, range.minimum.z) &&
         deviceGridCoordinate(boundsMax.x + tolerance, origin.x, cellSize, range.maximum.x) &&
         deviceGridCoordinate(boundsMax.y + tolerance, origin.y, cellSize, range.maximum.y) &&
         deviceGridCoordinate(boundsMax.z + tolerance, origin.z, cellSize, range.maximum.z);
}

bool buildPairs(
    const Aabb *aabbs,
    uint32_t count,
    double searchRadius,
    bool excludeSameGroup,
    cudaUtils::CudaBuffer<uint64_t> &outPairs,
    uint32_t &outCount,
    cudaStream_t stream);

} // namespace spatialHash








