#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>
#include <glm/glm.hpp>

#include "vulkan/VulkanExternalBuffer.hpp"
#include "cuda/CudaExternalBuffer.hpp"

class MemoryAllocator;
class VulkanDevice;
class CommandPool;
class VoronoiRuntime;
struct VoronoiProduct;

namespace voronoi {
class KNNNeighbors;
class RVD;
struct RVDResult;
}

class VoronoiSystemBuildStage {
  public:
    VoronoiSystemBuildStage(VulkanDevice &vulkanDevice, MemoryAllocator &memoryAllocator, CommandPool &commandPool);
    ~VoronoiSystemBuildStage();

    bool buildDomain(VoronoiRuntime &runtime);
    void copyGpu(VoronoiProduct &product) const;
    void cleanup();

  private:
    void clearSurfaceGeometry();
    void clearSeedPositions();
    void clearPointGeometry();
    bool uploadSeedPositions(const std::vector<glm::vec4> &positions);
    bool uploadPointGeometry(const std::vector<glm::vec4> &positions);
    bool uploadSurfaceGeometry(const voronoi::RVDResult &result);
    bool uploadCudaBufferToVulkan(
        const void *source,
        size_t bytes,
        VkBufferUsageFlags usage,
        VulkanExternalBuffer &external,
        CudaExternalBuffer &cuda,
        VkBuffer &outBuffer,
        VkDeviceSize &outOffset,
        const char *label);

    VulkanDevice &vulkanDevice;
    MemoryAllocator &memoryAllocator;
    CommandPool &commandPool;
    int cudaDevice = -1;

    uint32_t outDomainElementCount = 0;
    uint32_t outEmbeddedModelCount = 0;

    VkBuffer outSeedPositionBuffer = VK_NULL_HANDLE;
    VkDeviceSize outSeedPositionBufferOffset = 0;
    VkBuffer outPointVertexBuffer = VK_NULL_HANDLE;
    VkDeviceSize outPointVertexBufferOffset = 0;

    uint32_t outSurfaceVertexCount = 0;
    uint32_t outDomainSurfaceVertexCount = 0;
    std::vector<uint32_t> outEmbeddedSurfaceVertexCounts;
    VkBuffer outSurfaceVertexBuffer = VK_NULL_HANDLE;
    VkDeviceSize outSurfaceVertexBufferOffset = 0;
    VulkanExternalBuffer outSurfaceVertexExternal;
    CudaExternalBuffer outSurfaceVertexCuda;

    VkBuffer outCellNeighborOffsetsBuffer = VK_NULL_HANDLE;
    VkDeviceSize outCellNeighborOffsetsBufferOffset = 0;
    VulkanExternalBuffer outCellNeighborOffsetsExternal;
    CudaExternalBuffer outCellNeighborOffsetsCuda;

    VkBuffer outCellNeighborsBuffer = VK_NULL_HANDLE;
    VkDeviceSize outCellNeighborsBufferOffset = 0;
    VulkanExternalBuffer outCellNeighborsExternal;
    CudaExternalBuffer outCellNeighborsCuda;

    VkBuffer outFragmentIdGridBuffer = VK_NULL_HANDLE;
    VkDeviceSize outFragmentIdGridBufferOffset = 0;
    VulkanExternalBuffer outFragmentIdGridExternal;
    CudaExternalBuffer outFragmentIdGridCuda;

    std::unique_ptr<voronoi::KNNNeighbors> knn;
    std::unique_ptr<voronoi::RVD> rvd;
};
