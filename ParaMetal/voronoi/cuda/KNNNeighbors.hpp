#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include <glm/glm.hpp>

#include "KNNNeighborsKernels.cuh"

class VulkanDevice;

namespace voronoi {

class KNNNeighbors {
public:
    KNNNeighbors();
    ~KNNNeighbors();

    KNNNeighbors(const KNNNeighbors&) = delete;
    KNNNeighbors& operator=(const KNNNeighbors&) = delete;

    bool initialize(VulkanDevice& vulkanDevice);
    bool initializeCuda(int ordinal = 0);

    bool buildNeighbors(uint32_t k, uint32_t* output);
    bool buildSpatialIndex(const std::vector<glm::vec4>& seeds);

    void cleanup();

    DeviceKnn deviceKnn() const;

    uint32_t seedCount() const;
    int cudaDeviceOrdinal() const;


private:
    class Implementation;
    std::unique_ptr<Implementation> implementation;
};

} // namespace voronoi
