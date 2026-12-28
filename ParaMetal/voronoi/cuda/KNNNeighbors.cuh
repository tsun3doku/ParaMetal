#pragma once

#include "KNNNeighborsKernels.cuh"

#include "../../cuda/CudaBuffer.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace voronoi {

class KNNNeighbors::Implementation {
public:
  Implementation() = default;
  ~Implementation();

  bool initialize(VulkanDevice &vulkanDevice);
  bool setupDevice(int ordinal);
  void cleanup();
  bool buildNeighbors(uint32_t neighborCount, uint32_t* output);
  bool buildSpatialIndex(const std::vector<glm::vec4> &seeds);

  uint32_t seedCount() const;
  int deviceOrdinal() const { return cudaDeviceOrdinal; }
  DeviceKnn makeDeviceKnn() const;

private:
  bool buildGrid();

  int cudaDeviceOrdinal = -1;
  cudaStream_t stream = nullptr;
  bool initialized = false;
  cudaUtils::CudaBuffer<float4> seeds;
  cudaUtils::CudaBuffer<double> distanceHeap;
  cudaUtils::CudaBuffer<uint32_t> searchFailure;
  cudaUtils::CudaBuffer<BucketEntry> bucketEntries;
  cudaUtils::CudaBuffer<uint32_t> cellStart;
  DeviceGrid grid{};
  uint32_t seedCountValue = 0;
};

} // namespace voronoi
