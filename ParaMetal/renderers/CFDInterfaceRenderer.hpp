#pragma once
#include "cfd/CFDInterfaceGeometry.hpp"
#include "cuda/CudaExternalBuffer.hpp"
#include "vulkan/VulkanExternalBuffer.hpp"
#include <memory>
#include <unordered_map>
#include <vector>

class VulkanDevice;
class UniformBufferManager;
namespace render {
class CFDInterfaceRenderer {
public:
  struct RenderBinding {
    uint64_t bindingKey = 0, geometryHash = 0;
    const cfd::CFDBoundaryFaceGpu *boundaryFacesCuda = nullptr;
    const uint32_t *boundarySourceFacesCuda = nullptr;
    const uint32_t *faceLoopOffsetsCuda = nullptr;
    const uint32_t *loopVertexOffsetsCuda = nullptr;
    const glm::dvec3 *loopVerticesCuda = nullptr;
    uint32_t boundaryFaceCount = 0, faceCount = 0, loopCount = 0,
             loopVertexCount = 0, embeddedWallBoundary = 0;
  };
  CFDInterfaceRenderer(VulkanDevice &, UniformBufferManager &);
  ~CFDInterfaceRenderer();
  void initialize(VkRenderPass, uint32_t, uint32_t);
  void render(VkCommandBuffer, uint32_t, const std::vector<RenderBinding> &);
  void cleanup();

private:
  struct Buffer {
    VulkanExternalBuffer vertex;
    CudaExternalBuffer mapping;
    uint64_t hash = 0;
    uint32_t count = 0;
    bool failed = false;
    bool hasHash = false;
  };
  bool updateGeometry(const RenderBinding &);
  VulkanDevice &device;
  UniformBufferManager &ubos;
  VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
  VkDescriptorPool pool = VK_NULL_HANDLE;
  std::vector<VkDescriptorSet> sets;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  VkPipeline pipeline = VK_NULL_HANDLE;
  std::unordered_map<uint64_t, std::unique_ptr<Buffer>> buffers;
  int cudaDevice = -1;
  bool ready = false;
};
} // namespace render
