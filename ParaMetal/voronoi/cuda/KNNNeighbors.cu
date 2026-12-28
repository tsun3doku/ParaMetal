#include "KNNNeighbors.hpp"

#include "KNNNeighbors.cuh"

#include <cub/device/device_scan.cuh>

#include "../../cuda/CudaEvent.cuh"
#include "../../cuda/CudaVulkanDevice.hpp"
#include "../../vulkan/VulkanDevice.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace voronoi {

constexpr double TargetOccupancy = 3.1;

template <class T> using DeviceBuffer = cudaUtils::CudaBuffer<T>;
constexpr auto cudaOk = cudaUtils::cudaCheck;

static __global__ void countSeedCellsKernel(
    const float4* seeds, uint32_t seedCount, DeviceGrid grid,
    uint32_t* cellCounts) {
  const uint32_t seed = blockIdx.x * blockDim.x + threadIdx.x;
  if (seed >= seedCount) return;
  const float4 point = seeds[seed];
  const int3 index = cellIndexOf(make_double3(point.x, point.y, point.z), grid);
  atomicAdd(cellCounts + linearCell(index.x, index.y, index.z, grid), 1u);
}

static __global__ void initializeLastCellOffsetKernel(
    uint32_t cellCount, uint32_t seedCount, uint32_t* cellStart) {
  if (blockIdx.x == 0u && threadIdx.x == 0u) cellStart[cellCount] = seedCount;
}

static __global__ void scatterSeedCellsKernel(
    const float4* seeds, uint32_t seedCount, DeviceGrid grid,
    const uint32_t* cellStart, uint32_t* cellCursor,
    BucketEntry* bucketEntries) {
  const uint32_t seed = blockIdx.x * blockDim.x + threadIdx.x;
  if (seed >= seedCount) return;
  const float4 point = seeds[seed];
  const int3 index = cellIndexOf(make_double3(point.x, point.y, point.z), grid);
  const uint32_t cell = linearCell(index.x, index.y, index.z, grid);
  const uint32_t slot = cellStart[cell] + atomicAdd(cellCursor + cell, 1u);
  BucketEntry entry{};
  entry.position = point;
  entry.id = seed;
  bucketEntries[slot] = entry;
}

struct HostAabb {
  double minx, miny, minz, maxx, maxy, maxz;
};

static bool computeAabb(const std::vector<glm::vec4> &seeds, HostAabb &aabb) {
  if (seeds.empty())
    return false;
  aabb.minx = aabb.miny = aabb.minz = std::numeric_limits<double>::max();
  aabb.maxx = aabb.maxy = aabb.maxz = std::numeric_limits<double>::lowest();
  for (const glm::vec4 &seed : seeds) {
    if (!std::isfinite(seed.x) || !std::isfinite(seed.y) ||
        !std::isfinite(seed.z))
      return false;
    aabb.minx = std::min(aabb.minx, double(seed.x));
    aabb.miny = std::min(aabb.miny, double(seed.y));
    aabb.minz = std::min(aabb.minz, double(seed.z));
    aabb.maxx = std::max(aabb.maxx, double(seed.x));
    aabb.maxy = std::max(aabb.maxy, double(seed.y));
    aabb.maxz = std::max(aabb.maxz, double(seed.z));
  }
  return true;
}

static bool computeGrid(const HostAabb &aabb, uint32_t seedCount,
                        DeviceGrid &grid) {
  const double extentX = aabb.maxx - aabb.minx;
  const double extentY = aabb.maxy - aabb.miny;
  const double extentZ = aabb.maxz - aabb.minz;
  const double maximumExtent = std::max({extentX, extentY, extentZ});
  if (!(maximumExtent > 0.0) || !std::isfinite(maximumExtent))
    return false;

  const double dimensionValue = std::cbrt(double(seedCount) / TargetOccupancy);
  if (!std::isfinite(dimensionValue) ||
      dimensionValue > double(std::numeric_limits<int>::max())) {
    return false;
  }
  const int dimension = std::max(1, int(std::llround(dimensionValue)));
  const double cellWidth = maximumExtent / double(dimension);
  if (!(cellWidth > 0.0) || !std::isfinite(cellWidth))
    return false;

  grid.gridDim = make_int3(dimension, dimension, dimension);
  grid.dimXY = grid.gridDim.x * grid.gridDim.y;
  grid.totalCells = uint32_t(grid.gridDim.x) * uint32_t(grid.gridDim.y) *
                    uint32_t(grid.gridDim.z);
  if (grid.totalCells == 0)
    return false;
  grid.invCellWidth = float(1.0 / cellWidth);
  grid.gridMin =
      make_float3(float(aabb.minx), float(aabb.miny), float(aabb.minz));
  return grid.invCellWidth > 0.0f && std::isfinite(grid.invCellWidth);
}

static bool launchKnnChunks(const DeviceKnn &knn, uint32_t *neighbors,
                            double *distanceHeap, uint32_t *searchFailure,
                            uint32_t queryCount, uint32_t neighborCount,
                            uint32_t chunkSize, cudaStream_t stream) {
  if (queryCount == 0)
    return true;

  cudaUtils::CudaEvent chunkBegin;
  cudaUtils::CudaEvent chunkEnd;
  if (!chunkBegin.create() || !chunkEnd.create())
    return false;

  uint32_t currentChunkSize = std::max(1u, chunkSize);
  for (uint32_t begin = 0; begin < queryCount;) {
    const uint32_t chunkCount = std::min(currentChunkSize, queryCount - begin);
    if (!chunkBegin.record(stream))
      return false;

    const uint32_t blocks = (chunkCount + KNNBlockSize - 1) / KNNBlockSize;
    knnKernel<<<blocks, KNNBlockSize, 0, stream>>>(
        knn, neighbors, distanceHeap, neighborCount, searchFailure,
        chunkCount, begin);

    if (!cudaOk(cudaGetLastError(), "launch KNN kernel") ||
        !chunkEnd.record(stream) || !chunkEnd.synchronize())
      return false;

    float chunkMilliseconds = 0.0f;
    if (!chunkEnd.elapsedSince(chunkBegin, chunkMilliseconds))
      return false;
    if (chunkMilliseconds > 100.0f && currentChunkSize > 1) {
      currentChunkSize = std::max(1u, currentChunkSize / 2);
    }
    begin += chunkCount;
  }

  const bool endReset = chunkEnd.reset();
  const bool beginReset = chunkBegin.reset();
  return endReset && beginReset;
}

KNNNeighbors::Implementation::~Implementation() { cleanup(); }

bool KNNNeighbors::Implementation::initialize(VulkanDevice &vulkanDevice) {
  const int ordinal = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
  if (ordinal < 0) {
    std::cerr << "[KNN] Vulkan physical device has no matching CUDA UUID"
              << std::endl;
    return false;
  }
  return setupDevice(ordinal);
}

bool KNNNeighbors::Implementation::setupDevice(int ordinal) {
  cleanup();
  if (ordinal < 0)
    return false;

  int deviceCount = 0;
  if (cudaGetDeviceCount(&deviceCount) != cudaSuccess ||
      ordinal >= deviceCount) {
    std::cerr << "[KNN] invalid CUDA device ordinal " << ordinal << std::endl;
    return false;
  }

  cudaDeviceOrdinal = ordinal;
  if (!cudaOk(cudaSetDevice(cudaDeviceOrdinal), "select KNN CUDA device") ||
      !cudaOk(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              "create KNN stream")) {
    cleanup();
    return false;
  }
  initialized = true;
  return true;
}

void KNNNeighbors::Implementation::cleanup() {
  if (cudaDeviceOrdinal >= 0) {
    cudaSetDevice(cudaDeviceOrdinal);
  }
  seeds.reset();
  distanceHeap.reset();
  bucketEntries.reset();
  cellStart.reset();
  searchFailure.reset();
  if (stream) {
    cudaStreamDestroy(stream);
  }
  stream = nullptr;
  cudaDeviceOrdinal = -1;
  initialized = false;
  seedCountValue = 0;
}

bool KNNNeighbors::Implementation::buildSpatialIndex(
    const std::vector<glm::vec4> &seedsIn) {
  if (!initialized || seedsIn.empty() ||
      seedsIn.size() > std::numeric_limits<uint32_t>::max())
    return false;

  seedCountValue = uint32_t(seedsIn.size());
  HostAabb aabb{};
  if (!computeAabb(seedsIn, aabb)) {
    std::cerr << "[KNN] non-finite seed in input" << std::endl;
    return false;
  }
  if (!computeGrid(aabb, seedCountValue, grid)) {
    std::cerr << "[KNN] failed to construct a finite search grid" << std::endl;
    return false;
  }

  if (!seeds.allocate(seedCountValue) ||
      !bucketEntries.allocate(seedCountValue) ||
      !cellStart.allocate(grid.totalCells + 1))
    return false;

  std::vector<float4> uniformSeeds(seedCountValue);
  for (uint32_t i = 0; i < seedCountValue; ++i) {
    uniformSeeds[i] = make_float4(
        seedsIn[i].x, seedsIn[i].y, seedsIn[i].z, 0.0f);
  }
  if (!seeds.uploadAsync(uniformSeeds.data(), seedCountValue, stream))
    return false;

  const bool ok =
      buildGrid() &&
      cudaOk(
          cudaStreamSynchronize(stream),
          "synchronize KNN spatial index build");

  return ok;
}

bool KNNNeighbors::Implementation::buildGrid() {
  DeviceBuffer<uint32_t> cellCounts, cellCursor;
  DeviceBuffer<uint8_t> scanScratch;
  if (!cellCounts.allocate(grid.totalCells) || !cellCursor.allocate(grid.totalCells) ||
      !cudaOk(cudaMemsetAsync(cellCounts.get(), 0,
              size_t(grid.totalCells) * sizeof(uint32_t), stream),
              "clear KNN grid histogram") ||
      !cudaOk(cudaMemsetAsync(cellCursor.get(), 0,
              size_t(grid.totalCells) * sizeof(uint32_t), stream),
              "clear KNN grid cursors")) return false;

  countSeedCellsKernel<<<(seedCountValue + 255u) / 256u, 256u, 0u, stream>>>(
      seeds.get(), seedCountValue, grid, cellCounts.get());
  if (!cudaOk(cudaGetLastError(), "launch KNN grid histogram")) return false;
  size_t scratchBytes = 0u;
  if (!cudaOk(cub::DeviceScan::ExclusiveSum(
          nullptr, scratchBytes, cellCounts.get(), cellStart.get(),
          int(grid.totalCells), stream), "size KNN grid scan") ||
      !scanScratch.allocate(scratchBytes) ||
      !cudaOk(cub::DeviceScan::ExclusiveSum(
          scanScratch.get(), scratchBytes, cellCounts.get(), cellStart.get(),
          int(grid.totalCells), stream), "scan KNN grid histogram")) return false;
  initializeLastCellOffsetKernel<<<1u, 1u, 0u, stream>>>(
      grid.totalCells, seedCountValue, cellStart.get());
  if (!cudaOk(cudaGetLastError(), "publish KNN terminal cell offset")) return false;
  scatterSeedCellsKernel<<<(seedCountValue + 255u) / 256u, 256u, 0u, stream>>>(
      seeds.get(), seedCountValue, grid, cellStart.get(), cellCursor.get(),
      bucketEntries.get());
  return cudaOk(cudaGetLastError(), "scatter KNN grid buckets");
}

DeviceKnn KNNNeighbors::Implementation::makeDeviceKnn() const {
  return {seeds.get(),       seedCountValue,
          cellStart.get(),   bucketEntries.get(),
          grid};
}

bool KNNNeighbors::Implementation::buildNeighbors(uint32_t k,
                                                   uint32_t* output) {
  if (!initialized || seedCountValue == 0u || k == 0u || k >= seedCountValue)
    return false;
  if (output == nullptr ||
      !distanceHeap.allocate(size_t(std::min(seedCountValue, 8192u)) * k) ||
      !searchFailure.allocate(1u) ||
      !cudaOk(cudaMemsetAsync(searchFailure.get(), 0, sizeof(uint32_t), stream),
              "clear KNN search status")) return false;

  if (!launchKnnChunks(makeDeviceKnn(), output, distanceHeap.get(),
                       searchFailure.get(), seedCountValue, k, 8192u,
                       stream)) return false;
  uint32_t failed = 0u;
  if (!cudaOk(cudaMemcpy(&failed, searchFailure.get(), sizeof(failed),
                         cudaMemcpyDeviceToHost), "read KNN search status")) return false;
  if (failed != 0u) {
    std::cerr << "[KNN] exact shell search found too few neighbors" << std::endl;
    return false;
  }
  return true;
}

uint32_t KNNNeighbors::Implementation::seedCount() const {
  return seedCountValue;
}

KNNNeighbors::KNNNeighbors()
    : implementation(std::make_unique<Implementation>()) {}
KNNNeighbors::~KNNNeighbors() = default;
bool KNNNeighbors::initialize(VulkanDevice &vulkanDevice) {
  return implementation->initialize(vulkanDevice);
}
bool KNNNeighbors::initializeCuda(int ordinal) {
  return implementation ? implementation->setupDevice(ordinal) : false;
}
void KNNNeighbors::cleanup() { implementation->cleanup(); }
bool KNNNeighbors::buildNeighbors(uint32_t k, uint32_t* output) {
  return implementation ? implementation->buildNeighbors(k, output) : false;
}
bool KNNNeighbors::buildSpatialIndex(const std::vector<glm::vec4> &seeds) {
  return implementation ? implementation->buildSpatialIndex(seeds) : false;
}
DeviceKnn KNNNeighbors::deviceKnn() const {
  return implementation ? implementation->makeDeviceKnn() : DeviceKnn{};
}
uint32_t KNNNeighbors::seedCount() const { return implementation->seedCount(); }
int KNNNeighbors::cudaDeviceOrdinal() const {
  return implementation ? implementation->deviceOrdinal() : -1;
}

} // namespace voronoi
