#include "CFDSliceRenderer.hpp"

#include "cfd/CFDGpuStructs.hpp"
#include "cuda/CudaVulkanDevice.hpp"
#include "util/Structs.hpp"
#include "util/file_utils.h"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/UniformBufferManager.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanImage.hpp"
#include "vulkan/VulkanBuffer.hpp"

#include <array>
#include <cstddef>
#include <cuda_runtime.h>
#include <iostream>

namespace render {

CFDSliceRenderer::CFDSliceRenderer(
    VulkanDevice& device,
    MemoryAllocator& allocator,
    UniformBufferManager& uboManager,
    CommandPool& commandPool)
    : vulkanDevice(device),
      memoryAllocator(allocator),
      uniformBufferManager(uboManager),
      commandPool(commandPool) {
}

CFDSliceRenderer::~CFDSliceRenderer() {
    cleanup();
}

void CFDSliceRenderer::initialize(VkRenderPass renderPass, uint32_t subpass, uint32_t maxFramesInFlight) {
    if (initialized) {
        cleanup();
    }

    cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());

    if (!createPaletteTextures() ||
        !createDescriptorSetLayout() ||
        !createDescriptorPool(maxFramesInFlight) ||
        !createDescriptorSets(maxFramesInFlight) ||
        !createPipelineLayout() ||
        !createPipeline(renderPass, subpass, false, fillPipeline) ||
        !createPipeline(renderPass, subpass, true, wireframePipeline)) {
        cleanup();
        return;
    }

    initialized = true;
}

bool CFDSliceRenderer::createPaletteTextures() {
    if (createTextureImage16(vulkanDevice, memoryAllocator, commandPool, "textures/palettes/inferno.png", infernoImage, infernoMemory) != VK_SUCCESS ||
        createTextureImage16(vulkanDevice, memoryAllocator, commandPool, "textures/palettes/viridis.png", viridisImage, viridisMemory) != VK_SUCCESS ||
        createTextureImage16(vulkanDevice, memoryAllocator, commandPool, "textures/palettes/inferno2.png", inferno2Image, inferno2Memory) != VK_SUCCESS ||
        createTextureImage16(vulkanDevice, memoryAllocator, commandPool, "textures/palettes/parula.png", parulaImage, parulaMemory) != VK_SUCCESS ||
        createTextureImage16(vulkanDevice, memoryAllocator, commandPool, "textures/palettes/turbo.png", turboImage, turboMemory) != VK_SUCCESS ||
        createImageView(vulkanDevice, infernoImage, VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, infernoView) != VK_SUCCESS ||
        createImageView(vulkanDevice, viridisImage, VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, viridisView) != VK_SUCCESS ||
        createImageView(vulkanDevice, inferno2Image, VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, inferno2View) != VK_SUCCESS ||
        createImageView(vulkanDevice, parulaImage, VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, parulaView) != VK_SUCCESS ||
        createImageView(vulkanDevice, turboImage, VK_FORMAT_R16G16B16A16_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, turboView) != VK_SUCCESS ||
        createTextureSampler(vulkanDevice, paletteSampler) != VK_SUCCESS) {
        destroyPaletteTextures();
        return false;
    }
    return true;
}

void CFDSliceRenderer::destroyPaletteTextures() {
    VkDevice device = vulkanDevice.getDevice();
    if (paletteSampler != VK_NULL_HANDLE) vkDestroySampler(device, paletteSampler, nullptr);
    if (infernoView != VK_NULL_HANDLE) vkDestroyImageView(device, infernoView, nullptr);
    if (viridisView != VK_NULL_HANDLE) vkDestroyImageView(device, viridisView, nullptr);
    if (inferno2View != VK_NULL_HANDLE) vkDestroyImageView(device, inferno2View, nullptr);
    if (parulaView != VK_NULL_HANDLE) vkDestroyImageView(device, parulaView, nullptr);
    if (turboView != VK_NULL_HANDLE) vkDestroyImageView(device, turboView, nullptr);
    if (infernoImage != VK_NULL_HANDLE) vkDestroyImage(device, infernoImage, nullptr);
    if (viridisImage != VK_NULL_HANDLE) vkDestroyImage(device, viridisImage, nullptr);
    if (inferno2Image != VK_NULL_HANDLE) vkDestroyImage(device, inferno2Image, nullptr);
    if (parulaImage != VK_NULL_HANDLE) vkDestroyImage(device, parulaImage, nullptr);
    if (turboImage != VK_NULL_HANDLE) vkDestroyImage(device, turboImage, nullptr);
    if (infernoMemory != VK_NULL_HANDLE) memoryAllocator.freeImageMemory(infernoMemory);
    if (viridisMemory != VK_NULL_HANDLE) memoryAllocator.freeImageMemory(viridisMemory);
    if (inferno2Memory != VK_NULL_HANDLE) memoryAllocator.freeImageMemory(inferno2Memory);
    if (parulaMemory != VK_NULL_HANDLE) memoryAllocator.freeImageMemory(parulaMemory);
    if (turboMemory != VK_NULL_HANDLE) memoryAllocator.freeImageMemory(turboMemory);
    paletteSampler = VK_NULL_HANDLE;
    infernoView = viridisView = inferno2View = parulaView = turboView = VK_NULL_HANDLE;
    infernoImage = viridisImage = inferno2Image = parulaImage = turboImage = VK_NULL_HANDLE;
    infernoMemory = viridisMemory = inferno2Memory = parulaMemory = turboMemory = VK_NULL_HANDLE;
}

bool CFDSliceRenderer::createDescriptorSetLayout() {
    std::array<VkDescriptorSetLayoutBinding, 9> bindings{};

    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;

    for (uint32_t i = 1; i <= 3; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    for (uint32_t i = 4; i <= 8; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    }

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(vulkanDevice.getDevice(), &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "CFDSliceRenderer: Failed to create descriptor set layout" << std::endl;
        return false;
    }

    return true;
}

bool CFDSliceRenderer::createDescriptorPool(uint32_t maxFramesInFlight) {
    const uint32_t setCount = maxFramesInFlight * 16u;

    std::array<VkDescriptorPoolSize, 3> poolSizes{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = setCount;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = setCount * 3;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[2].descriptorCount = setCount * 5;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = setCount;

    descriptorPools.resize(maxFramesInFlight, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < maxFramesInFlight; ++i) {
        if (vkCreateDescriptorPool(vulkanDevice.getDevice(), &poolInfo, nullptr, &descriptorPools[i]) != VK_SUCCESS) {
            std::cerr << "CFDSliceRenderer: Failed to create descriptor pool " << i << std::endl;
            return false;
        }
    }

    return true;
}

bool CFDSliceRenderer::createDescriptorSets(uint32_t maxFramesInFlight) {
    descriptorSets.resize(maxFramesInFlight);
    for (uint32_t i = 0; i < maxFramesInFlight; ++i) {
        VkDescriptorSetLayout layouts[] = { descriptorSetLayout };
        VkDescriptorSetAllocateInfo allocInfo{};
        allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        allocInfo.descriptorPool = descriptorPools[i];
        allocInfo.descriptorSetCount = 1;
        allocInfo.pSetLayouts = layouts;

        VkDescriptorSet set = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(vulkanDevice.getDevice(), &allocInfo, &set) != VK_SUCCESS) {
            std::cerr << "CFDSliceRenderer: Failed to allocate descriptor set " << i << std::endl;
            return false;
        }
        descriptorSets[i].push_back(set);
    }
    return true;
}

void CFDSliceRenderer::updateDescriptorSet(VkDescriptorSet set, uint32_t frameIndex, const RenderBinding& binding) {
    VkDescriptorBufferInfo uboInfo{};
    uboInfo.buffer = uniformBufferManager.getUniformBuffers()[frameIndex];
    uboInfo.offset = uniformBufferManager.getUniformBufferOffsets()[frameIndex];
    uboInfo.range = sizeof(UniformBufferObject);

    std::array<VkDescriptorBufferInfo, 3> bufferInfos{};
    bufferInfos[0] = { binding.velocityBuffer, binding.velocityBufferOffset, VkDeviceSize(binding.fluidNodeCount) * sizeof(glm::vec4) };
    bufferInfos[1] = { binding.centroidBuffer, binding.centroidBufferOffset, VkDeviceSize(binding.fluidNodeCount) * sizeof(glm::vec4) };
    bufferInfos[2] = { binding.gradientBuffer, binding.gradientBufferOffset, VkDeviceSize(binding.fluidNodeCount) * 3u * sizeof(glm::vec4) };

    VkDescriptorImageInfo infernoInfo{};
    infernoInfo.sampler = paletteSampler;
    infernoInfo.imageView = infernoView;
    infernoInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorImageInfo viridisInfo = infernoInfo;
    viridisInfo.imageView = viridisView;
    VkDescriptorImageInfo inferno2Info = infernoInfo;
    inferno2Info.imageView = inferno2View;
    VkDescriptorImageInfo parulaInfo = infernoInfo;
    parulaInfo.imageView = parulaView;
    VkDescriptorImageInfo turboInfo = infernoInfo;
    turboInfo.imageView = turboView;
    const VkDescriptorImageInfo* paletteInfos[5] = {
        &infernoInfo, &viridisInfo, &inferno2Info, &parulaInfo, &turboInfo};

    std::array<VkWriteDescriptorSet, 9> writes{};

    writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstSet = set;
    writes[0].dstBinding = 0;
    writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    writes[0].descriptorCount = 1;
    writes[0].pBufferInfo = &uboInfo;

    for (uint32_t i = 0; i < 3; ++i) {
        writes[1 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[1 + i].dstSet = set;
        writes[1 + i].dstBinding = 1 + i;
        writes[1 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[1 + i].descriptorCount = 1;
        writes[1 + i].pBufferInfo = &bufferInfos[i];
    }

    for (uint32_t i = 0; i < 5; ++i) {
        writes[4 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[4 + i].dstSet = set;
        writes[4 + i].dstBinding = 4 + i;
        writes[4 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[4 + i].descriptorCount = 1;
        writes[4 + i].pImageInfo = paletteInfos[i];
    }

    vkUpdateDescriptorSets(vulkanDevice.getDevice(), static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
}

bool CFDSliceRenderer::createPipelineLayout() {
    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(cfd::SlicePushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1;
    layoutInfo.pSetLayouts = &descriptorSetLayout;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushConstantRange;

    if (vkCreatePipelineLayout(vulkanDevice.getDevice(), &layoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        std::cerr << "CFDSliceRenderer: Failed to create pipeline layout" << std::endl;
        return false;
    }
    return true;
}

bool CFDSliceRenderer::createPipeline(VkRenderPass renderPass, uint32_t subpass, bool wireframe, VkPipeline& outPipeline) {
    std::vector<char> vertShaderCode;
    std::vector<char> fragShaderCode;
    const char* vertPath = wireframe ? "shaders/cfd_slice_mesh_wire_vert.spv" : "shaders/cfd_slice_mesh_fill_vert.spv";
    const char* fragPath = wireframe ? "shaders/cfd_slice_mesh_wire_frag.spv" : "shaders/cfd_slice_mesh_fill_frag.spv";
    if (!readFile(vertPath, vertShaderCode) || !readFile(fragPath, fragShaderCode)) {
        std::cerr << "CFDSliceRenderer: Failed to read shader files" << std::endl;
        return false;
    }

    VkShaderModule vertShaderModule = VK_NULL_HANDLE;
    VkShaderModule fragShaderModule = VK_NULL_HANDLE;
    if (createShaderModule(vulkanDevice, vertShaderCode, vertShaderModule) != VK_SUCCESS ||
        createShaderModule(vulkanDevice, fragShaderCode, fragShaderModule) != VK_SUCCESS) {
        if (vertShaderModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(vulkanDevice.getDevice(), vertShaderModule, nullptr);
        }
        if (fragShaderModule != VK_NULL_HANDLE) {
            vkDestroyShaderModule(vulkanDevice.getDevice(), fragShaderModule, nullptr);
        }
        std::cerr << "CFDSliceRenderer: Failed to create shader modules" << std::endl;
        return false;
    }

    VkPipelineShaderStageCreateInfo shaderStages[2]{};
    shaderStages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    shaderStages[0].module = vertShaderModule;
    shaderStages[0].pName = "main";

    shaderStages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    shaderStages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    shaderStages[1].module = fragShaderModule;
    shaderStages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkVertexInputBindingDescription vertexBinding{};
    VkVertexInputAttributeDescription attributes[2]{};
    vertexBinding.binding = 0;
    vertexBinding.stride = sizeof(cfd::CFDSliceVertex);
    vertexBinding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    attributes[0] = {0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    uint32_t attributeCount = 1;
    if (!wireframe) {
        attributes[1] = {1, 0, VK_FORMAT_R32_UINT, uint32_t(offsetof(cfd::CFDSliceVertex, fluidNode))};
        attributeCount = 2;
    }
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &vertexBinding;
    vertexInput.vertexAttributeDescriptionCount = attributeCount;
    vertexInput.pVertexAttributeDescriptions = attributes;

    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = wireframe ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    inputAssembly.primitiveRestartEnable = VK_FALSE;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rasterizer{};
    rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rasterizer.depthClampEnable = VK_FALSE;
    rasterizer.rasterizerDiscardEnable = VK_FALSE;
    rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
    rasterizer.lineWidth = 1.0f;
    rasterizer.cullMode = VK_CULL_MODE_NONE;
    rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rasterizer.depthBiasEnable = wireframe ? VK_TRUE : VK_FALSE;
    rasterizer.depthBiasConstantFactor = -2.0f;
    rasterizer.depthBiasSlopeFactor = -1.0f;

    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_8_BIT;

    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = wireframe ? VK_FALSE : VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState colorAttachments[1] = {};
    colorAttachments[0].colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    colorAttachments[0].blendEnable = VK_FALSE;

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 1;
    colorBlending.pAttachments = colorAttachments;

    std::vector<VkDynamicState> dynamicStates = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = static_cast<uint32_t>(dynamicStates.size());
    dynamicState.pDynamicStates = dynamicStates.data();

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &inputAssembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &rasterizer;
    pipelineInfo.pMultisampleState = &multisampling;
    pipelineInfo.pDepthStencilState = &depthStencil;
    pipelineInfo.pColorBlendState = &colorBlending;
    pipelineInfo.pDynamicState = &dynamicState;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = renderPass;
    pipelineInfo.subpass = subpass;

    const VkResult result = vkCreateGraphicsPipelines(
        vulkanDevice.getDevice(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &outPipeline);

    vkDestroyShaderModule(vulkanDevice.getDevice(), vertShaderModule, nullptr);
    vkDestroyShaderModule(vulkanDevice.getDevice(), fragShaderModule, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "CFDSliceRenderer: Failed to create graphics pipeline" << std::endl;
        outPipeline = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool CFDSliceRenderer::isRenderable(const RenderBinding& binding) const {
    return binding.bindingKey != 0 &&
        binding.velocityBuffer != VK_NULL_HANDLE &&
        binding.gradientBuffer != VK_NULL_HANDLE &&
        binding.centroidBuffer != VK_NULL_HANDLE &&
        binding.fluidNodeCount != 0 &&
        binding.faceFragmentACuda != nullptr &&
        binding.faceFragmentBCuda != nullptr &&
        binding.faceAreaVectorACuda != nullptr &&
        binding.faceAreaVectorBCuda != nullptr &&
        binding.faceLoopOffsetsCuda != nullptr &&
        binding.loopVertexOffsetsCuda != nullptr &&
        binding.loopVerticesCuda != nullptr &&
        binding.fragmentToSpaceIndexCuda != nullptr &&
        binding.fragmentCount != 0 &&
        binding.faceCount != 0 &&
        binding.loopCount != 0 &&
        binding.loopVertexCount != 0;
}

bool CFDSliceRenderer::updateGeometry(
    uint64_t key,
    uint32_t frameIndex,
    const RenderBinding& binding,
    uint32_t axis,
    double coordinate) {
    auto& frames = geometryByBinding[key];
    if (frames.size() < descriptorSets.size()) frames.resize(descriptorSets.size());
    if (frameIndex >= frames.size() || cudaDevice < 0) return false;
    if (!frames[frameIndex]) frames[frameIndex] = std::make_unique<GeometryBuffers>();
    GeometryBuffers& buffers = *frames[frameIndex];
    if (buffers.sourceHash == binding.sliceGeometryHash &&
        buffers.axis == axis && buffers.coordinate == coordinate &&
        buffers.loopVertexCount == binding.loopVertexCount) {
        return !buffers.failed;
    }


    buffers.sourceHash = binding.sliceGeometryHash;
    buffers.axis = axis;
    buffers.coordinate = coordinate;
    buffers.loopVertexCount = binding.loopVertexCount;
    buffers.failed = true;
    buffers.triangleVertexCount = 0;
    buffers.lineVertexCount = 0;

    if (cudaSetDevice(cudaDevice) != cudaSuccess) return false;
    const double scale = glm::length(glm::dvec3(binding.domainMax) - glm::dvec3(binding.domainMin));

    uint32_t triangleCapacity = 0;
    uint32_t lineCapacity = 0;
    if (!cfd::queryCFDSliceMeshCapacityCuda(
            binding.faceFragmentACuda,
            binding.faceFragmentBCuda,
            binding.faceAreaVectorACuda,
            binding.faceAreaVectorBCuda,
            binding.faceLoopOffsetsCuda,
            binding.loopVertexOffsetsCuda,
            binding.loopVerticesCuda,
            binding.fragmentToSpaceIndexCuda,
            binding.fragmentCount,
            binding.fluidNodeCount,
            binding.faceCount,
            binding.loopCount,
            binding.loopVertexCount,
            axis,
            coordinate,
            scale,
            &triangleCapacity,
            &lineCapacity,
            nullptr)) {
        std::cerr << "[CFDSlice] GPU capacity query failed" << std::endl;
        return false;
    }
    if (triangleCapacity == 0u || lineCapacity == 0u) {
        buffers.triangleVertexCount = 0;
        buffers.lineVertexCount = 0;
        buffers.failed = false;

        return true;
    }

    const VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    const VkDeviceSize triangleBytes = VkDeviceSize(triangleCapacity) * sizeof(cfd::CFDSliceVertex);
    const VkDeviceSize lineBytes = VkDeviceSize(lineCapacity) * sizeof(cfd::CFDSliceVertex);
    const bool resize =
        !buffers.triangleBuffer.isValid() || buffers.triangleBuffer.getBufferSize() < triangleBytes ||
        buffers.triangleMapping.getPointer() == nullptr ||
        !buffers.lineBuffer.isValid() || buffers.lineBuffer.getBufferSize() < lineBytes ||
        buffers.lineMapping.getPointer() == nullptr;
    if (resize) {
        if (vkDeviceWaitIdle(vulkanDevice.getDevice()) != VK_SUCCESS) return false;
        buffers.triangleMapping.cleanup();
        buffers.lineMapping.cleanup();
        buffers.triangleBuffer.cleanup();
        buffers.lineBuffer.cleanup();
        if (!buffers.triangleBuffer.initialize(vulkanDevice, triangleBytes, usage) ||
            !buffers.triangleMapping.ensureMapped(buffers.triangleBuffer, cudaDevice) ||
            !buffers.lineBuffer.initialize(vulkanDevice, lineBytes, usage) ||
            !buffers.lineMapping.ensureMapped(buffers.lineBuffer, cudaDevice)) {
            buffers.triangleMapping.cleanup();
            buffers.lineMapping.cleanup();
            buffers.triangleBuffer.cleanup();
            buffers.lineBuffer.cleanup();
            return false;
        }
    }

    uint32_t triangleCount = 0;
    uint32_t lineCount = 0;
    if (!cfd::buildCFDSliceMeshCuda(
            binding.faceFragmentACuda,
            binding.faceFragmentBCuda,
            binding.faceAreaVectorACuda,
            binding.faceAreaVectorBCuda,
            binding.faceLoopOffsetsCuda,
            binding.loopVertexOffsetsCuda,
            binding.loopVerticesCuda,
            binding.fragmentToSpaceIndexCuda,
            binding.fragmentCount,
            binding.fluidNodeCount,
            binding.faceCount,
            binding.loopCount,
            binding.loopVertexCount,
            axis,
            coordinate,
            scale,
            reinterpret_cast<cfd::CFDSliceVertex*>(buffers.triangleMapping.getPointer()),
            triangleCapacity,
            &triangleCount,
            reinterpret_cast<cfd::CFDSliceVertex*>(buffers.lineMapping.getPointer()),
            lineCapacity,
            &lineCount,
            nullptr)) {
        std::cerr << "[CFDSlice] GPU mesh generation failed" << std::endl;
        return false;
    }

    buffers.triangleVertexCount = triangleCount;
    buffers.lineVertexCount = lineCount;
    buffers.failed = false;

    return true;
}

void CFDSliceRenderer::render(
    VkCommandBuffer commandBuffer,
    uint32_t frameIndex,
    VkExtent2D viewportExtent,
    const std::vector<RenderBinding>& slices,
    uint32_t palette,
    float minSpeed,
    float maxSpeed) {
    if (!initialized ||
        fillPipeline == VK_NULL_HANDLE ||
        wireframePipeline == VK_NULL_HANDLE ||
        pipelineLayout == VK_NULL_HANDLE ||
        frameIndex >= descriptorSets.size()) {
        return;
    }

    uint32_t bindingIndex = 0;
    for (const RenderBinding& binding : slices) {
        if (!isRenderable(binding)) {
            continue;
        }

        const uint32_t axis = binding.planeAxis;

        auto& frameSets = descriptorSets[frameIndex];
        if (bindingIndex >= frameSets.size()) {
            VkDescriptorSetLayout layout = descriptorSetLayout;
            VkDescriptorSetAllocateInfo allocInfo{};
            allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
            allocInfo.descriptorPool = descriptorPools[frameIndex];
            allocInfo.descriptorSetCount = 1;
            allocInfo.pSetLayouts = &layout;
            VkDescriptorSet extraSet = VK_NULL_HANDLE;
            if (vkAllocateDescriptorSets(vulkanDevice.getDevice(), &allocInfo, &extraSet) != VK_SUCCESS) return;
            frameSets.push_back(extraSet);
        }
        const VkDescriptorSet set = frameSets[bindingIndex++];
        updateDescriptorSet(set, frameIndex, binding);

        const float planeCoord =
            binding.domainMin[axis] + binding.planeFraction * (binding.domainMax[axis] - binding.domainMin[axis]);

        if (!updateGeometry(binding.bindingKey, frameIndex, binding, axis, planeCoord)) {
            continue;
        }

        cfd::SlicePushConstants pushConstants{};
        pushConstants.viewport = glm::ivec4(static_cast<int>(viewportExtent.width), static_cast<int>(viewportExtent.height), 0, 0);
        pushConstants.counts = glm::uvec4(binding.fluidNodeCount, 0u, 0u, 0u);
        pushConstants.plane = glm::vec4(planeCoord, 0.0f, 0.0f, 0.0f);
        pushConstants.range = glm::vec4(minSpeed, maxSpeed, 0.0f, 0.0f);
        pushConstants.options = glm::uvec4(axis, palette, 0u, 0u);

        vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, fillPipeline);
        vkCmdBindDescriptorSets(
            commandBuffer,
            VK_PIPELINE_BIND_POINT_GRAPHICS,
            pipelineLayout,
            0,
            1,
            &set,
            0,
            nullptr);
        vkCmdPushConstants(
            commandBuffer,
            pipelineLayout,
            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
            0,
            sizeof(pushConstants),
            &pushConstants);
        auto frameIt = geometryByBinding.find(binding.bindingKey);
        if (frameIt == geometryByBinding.end() ||
            frameIndex >= frameIt->second.size() ||
            !frameIt->second[frameIndex]) {
            continue;
        }
        GeometryBuffers& buffers = *frameIt->second[frameIndex];
        if (buffers.triangleVertexCount != 0) {
            VkBuffer triangleBuffer = buffers.triangleBuffer.getBuffer();
            const VkDeviceSize triangleOffset = 0;
            vkCmdBindVertexBuffers(commandBuffer, 0, 1, &triangleBuffer, &triangleOffset);
            vkCmdDraw(commandBuffer, buffers.triangleVertexCount, 1, 0, 0);
        }
        if (binding.showWireframe && buffers.lineVertexCount != 0) {
            VkBuffer lineBuffer = buffers.lineBuffer.getBuffer();
            const VkDeviceSize lineOffset = 0;
            vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, wireframePipeline);
            vkCmdBindVertexBuffers(commandBuffer, 0, 1, &lineBuffer, &lineOffset);
            vkCmdDraw(commandBuffer, buffers.lineVertexCount, 1, 0, 0);
        }
    }

}

void CFDSliceRenderer::cleanup() {
    VkDevice device = vulkanDevice.getDevice();

    if (fillPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, fillPipeline, nullptr);
        fillPipeline = VK_NULL_HANDLE;
    }
    if (wireframePipeline != VK_NULL_HANDLE) vkDestroyPipeline(device, wireframePipeline, nullptr);
    wireframePipeline = VK_NULL_HANDLE;
    for (auto& [key, frames] : geometryByBinding) {
        (void)key;
        for (std::unique_ptr<GeometryBuffers>& buffers : frames) {
            if (!buffers) continue;
            buffers->triangleMapping.cleanup();
            buffers->lineMapping.cleanup();
            buffers->triangleBuffer.cleanup();
            buffers->lineBuffer.cleanup();
        }
    }
    geometryByBinding.clear();
    if (pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
        pipelineLayout = VK_NULL_HANDLE;
    }
    for (auto pool : descriptorPools) {
        if (pool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(device, pool, nullptr);
        }
    }
    descriptorPools.clear();
    descriptorSets.clear();
    if (descriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        descriptorSetLayout = VK_NULL_HANDLE;
    }

    destroyPaletteTextures();

    initialized = false;
}

} // namespace render
