#include "CFDInterfaceRenderer.hpp"
#include "cuda/CudaVulkanDevice.hpp"
#include "util/Structs.hpp"
#include "util/file_utils.h"
#include "vulkan/UniformBufferManager.hpp"
#include "vulkan/VulkanDevice.hpp"
#include <cuda_runtime.h>
#include <cstddef>
#include <iostream>

namespace render {
CFDInterfaceRenderer::CFDInterfaceRenderer(VulkanDevice &d,
                                           UniformBufferManager &u)
    : device(d), ubos(u) {}
CFDInterfaceRenderer::~CFDInterfaceRenderer() { cleanup(); }
void CFDInterfaceRenderer::initialize(VkRenderPass rp, uint32_t sub,
                                      uint32_t frames) {
  cudaDevice = cudaVulkan::findDevice(device.getPhysicalDevice());
  VkDescriptorSetLayoutBinding b{};
  b.binding = 0;
  b.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
  b.descriptorCount = 1;
  b.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
  VkDescriptorSetLayoutCreateInfo li{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  li.bindingCount = 1;
  li.pBindings = &b;
  if (vkCreateDescriptorSetLayout(device.getDevice(), &li, nullptr,
                                  &setLayout) != VK_SUCCESS)
    return;
  VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, frames};
  VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pi.maxSets = frames;
  pi.poolSizeCount = 1;
  pi.pPoolSizes = &ps;
  if (vkCreateDescriptorPool(device.getDevice(), &pi, nullptr, &pool) !=
      VK_SUCCESS)
    return;
  std::vector<VkDescriptorSetLayout> ls(frames, setLayout);
  sets.resize(frames);
  VkDescriptorSetAllocateInfo ai{
      VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  ai.descriptorPool = pool;
  ai.descriptorSetCount = frames;
  ai.pSetLayouts = ls.data();
  if (vkAllocateDescriptorSets(device.getDevice(), &ai, sets.data()) !=
      VK_SUCCESS)
    return;
  for (uint32_t i = 0; i < frames; ++i) {
    VkDescriptorBufferInfo info{ubos.getUniformBuffers()[i],
                                ubos.getUniformBufferOffsets()[i],
                                sizeof(UniformBufferObject)};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = sets[i];
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &info;
    vkUpdateDescriptorSets(device.getDevice(), 1, &w, 0, nullptr);
  }
  VkPipelineLayoutCreateInfo pli{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pli.setLayoutCount = 1;
  pli.pSetLayouts = &setLayout;
  if (vkCreatePipelineLayout(device.getDevice(), &pli, nullptr, &layout) !=
      VK_SUCCESS)
    return;
  std::vector<char> vc, fc;
  if (!readFile("shaders/cfd_interface_vert.spv", vc) ||
      !readFile("shaders/cfd_interface_frag.spv", fc))
    return;
  auto module = [&](const std::vector<char> &code) {
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = code.size();
    ci.pCode = reinterpret_cast<const uint32_t *>(code.data());
    VkShaderModule m = VK_NULL_HANDLE;
    vkCreateShaderModule(device.getDevice(), &ci, nullptr, &m);
    return m;
  };
  VkShaderModule vm = module(vc), fm = module(fc);
  if (!vm || !fm) {
    std::cerr << "[CFDInterface] Failed to create shader modules\n";
    return;
  }
  VkPipelineShaderStageCreateInfo stages[2]{};
  stages[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               nullptr,
               0,
               VK_SHADER_STAGE_VERTEX_BIT,
               vm,
               "main",
               nullptr};
  stages[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
               nullptr,
               0,
               VK_SHADER_STAGE_FRAGMENT_BIT,
               fm,
               "main",
               nullptr};
  VkVertexInputBindingDescription vb{0, sizeof(cfd::CFDInterfaceVertex),
                                     VK_VERTEX_INPUT_RATE_VERTEX};
  VkVertexInputAttributeDescription va[2] = {
      {0, 0, VK_FORMAT_R32G32B32_SFLOAT,
       static_cast<uint32_t>(offsetof(cfd::CFDInterfaceVertex, position))},
      {1, 0, VK_FORMAT_R32G32B32_SFLOAT,
       static_cast<uint32_t>(offsetof(cfd::CFDInterfaceVertex, color))}};
  VkPipelineVertexInputStateCreateInfo vi{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  vi.vertexBindingDescriptionCount = 1;
  vi.pVertexBindingDescriptions = &vb;
  vi.vertexAttributeDescriptionCount = 2;
  vi.pVertexAttributeDescriptions = va;
  VkPipelineInputAssemblyStateCreateInfo ia{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo vp{
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  vp.viewportCount = 1;
  vp.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rs{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rs.polygonMode = VK_POLYGON_MODE_FILL;
  rs.cullMode = VK_CULL_MODE_NONE;
  rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rs.lineWidth = 1;
  rs.depthBiasEnable = VK_TRUE;
  rs.depthBiasConstantFactor = -2;
  rs.depthBiasSlopeFactor = -1;
  VkPipelineMultisampleStateCreateInfo ms{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  ms.rasterizationSamples = VK_SAMPLE_COUNT_8_BIT;
  VkPipelineDepthStencilStateCreateInfo ds{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  ds.depthTestEnable = VK_TRUE;
  ds.depthWriteEnable = VK_FALSE;
  ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
  VkPipelineColorBlendAttachmentState ca{};
  ca.colorWriteMask = 15;
  VkPipelineColorBlendStateCreateInfo cb{
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  cb.attachmentCount = 1;
  cb.pAttachments = &ca;
  VkDynamicState dyns[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dy{
      VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dy.dynamicStateCount = 2;
  dy.pDynamicStates = dyns;
  VkGraphicsPipelineCreateInfo gp{
      VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  gp.stageCount = 2;
  gp.pStages = stages;
  gp.pVertexInputState = &vi;
  gp.pInputAssemblyState = &ia;
  gp.pViewportState = &vp;
  gp.pRasterizationState = &rs;
  gp.pMultisampleState = &ms;
  gp.pDepthStencilState = &ds;
  gp.pColorBlendState = &cb;
  gp.pDynamicState = &dy;
  gp.layout = layout;
  gp.renderPass = rp;
  gp.subpass = sub;
  const VkResult pipelineResult = vkCreateGraphicsPipelines(
      device.getDevice(), VK_NULL_HANDLE, 1, &gp, nullptr, &pipeline);
  vkDestroyShaderModule(device.getDevice(), vm, nullptr);
  vkDestroyShaderModule(device.getDevice(), fm, nullptr);
  if (pipelineResult != VK_SUCCESS) {
    std::cerr << "[CFDInterface] Failed to create graphics pipeline: "
              << pipelineResult << '\n';
  }
  ready = pipeline != VK_NULL_HANDLE;
}
bool CFDInterfaceRenderer::updateGeometry(const RenderBinding &b) {
  auto &p = buffers[b.bindingKey];
  if (!p)
    p = std::make_unique<Buffer>();
  auto &g = *p;
  if (g.hasHash && g.hash == b.geometryHash)
    return !g.failed;
  g.failed = true;
  g.hash = b.geometryHash;
  g.hasHash = true;
  g.count = 0;
  uint32_t n = 0;
  if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess)
    return false;
  if (!cfd::buildCFDInterfaceMeshCuda(
          b.boundaryFacesCuda, b.boundarySourceFacesCuda, b.boundaryFaceCount,
          b.faceLoopOffsetsCuda, b.loopVertexOffsetsCuda, b.loopVerticesCuda,
          b.faceCount, b.loopCount, b.loopVertexCount,
          b.embeddedWallBoundary, nullptr, 0, &n))
    return false;
  if (!n) {
    g.failed = false;
    return true;
  }
  vkDeviceWaitIdle(device.getDevice());
  g.mapping.cleanup();
  g.vertex.cleanup();
  if (!g.vertex.initialize(device,
                           VkDeviceSize(n) * sizeof(cfd::CFDInterfaceVertex),
                           VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) ||
      !g.mapping.ensureMapped(g.vertex, cudaDevice))
    return false;
  if (!cfd::buildCFDInterfaceMeshCuda(
          b.boundaryFacesCuda, b.boundarySourceFacesCuda, b.boundaryFaceCount,
          b.faceLoopOffsetsCuda, b.loopVertexOffsetsCuda, b.loopVerticesCuda,
          b.faceCount, b.loopCount, b.loopVertexCount,
          b.embeddedWallBoundary,
          reinterpret_cast<cfd::CFDInterfaceVertex *>(g.mapping.getPointer()),
          n, &g.count) ||
      cudaDeviceSynchronize() != cudaSuccess)
    return false;
  g.failed = false;
  return true;
}
void CFDInterfaceRenderer::render(VkCommandBuffer cmd, uint32_t frame,
                                  const std::vector<RenderBinding> &bs) {
  if (!ready || frame >= sets.size())
    return;
  bool prune = false;
  for (const auto &[key, value] : buffers) {
    (void)value;
    bool keep = false;
    for (const auto &b : bs)
      if (b.bindingKey == key) {
        keep = true;
        break;
      }
    if (!keep) {
      prune = true;
      break;
    }
  }
  if (prune)
    vkDeviceWaitIdle(device.getDevice());
  for (auto it = buffers.begin(); it != buffers.end();) {
    bool keep = false;
    for (const auto &b : bs)
      if (b.bindingKey == it->first) {
        keep = true;
        break;
      }
    if (!keep)
      it = buffers.erase(it);
    else
      ++it;
  }
  for (const auto &b : bs) {
    if (!updateGeometry(b))
      continue;
    auto it = buffers.find(b.bindingKey);
    if (it == buffers.end() || !it->second->count)
      continue;
    VkDeviceSize off = 0;
    VkBuffer vb = it->second->vertex.getBuffer();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1,
                            &sets[frame], 0, nullptr);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &off);
    vkCmdDraw(cmd, it->second->count, 1, 0, 0);
  }
}
void CFDInterfaceRenderer::cleanup() {
  vkDeviceWaitIdle(device.getDevice());
  buffers.clear();
  VkDevice d = device.getDevice();
  if (pipeline)
    vkDestroyPipeline(d, pipeline, nullptr);
  if (layout)
    vkDestroyPipelineLayout(d, layout, nullptr);
  if (pool)
    vkDestroyDescriptorPool(d, pool, nullptr);
  if (setLayout)
    vkDestroyDescriptorSetLayout(d, setLayout, nullptr);
  pipeline = VK_NULL_HANDLE;
  layout = VK_NULL_HANDLE;
  pool = VK_NULL_HANDLE;
  setLayout = VK_NULL_HANDLE;
  sets.clear();
  ready = false;
}
} // namespace render
