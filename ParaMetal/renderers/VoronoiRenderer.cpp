#include "VoronoiRenderer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/UniformBufferManager.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanImage.hpp"
#include "voronoi/VoronoiGpuStructs.hpp"
#include "util/Structs.hpp"
#include "util/StencilValues.hpp"
#include "util/file_utils.h"

#include <array>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <unordered_set>

VoronoiRenderer::VoronoiRenderer(VulkanDevice& device, MemoryAllocator& allocator, UniformBufferManager& uboManager, CommandPool& commandPool)
    : vulkanDevice(device), allocator(allocator), uniformBufferManager(uboManager), renderCommandPool(commandPool) {
}

VoronoiRenderer::~VoronoiRenderer() {
    cleanup();
}

uint32_t VoronoiRenderer::calculateMipLevels(uint32_t width, uint32_t height) {
    uint32_t levels = 1;
    while (width > 1 || height > 1) {
        width = std::max(1u, width / 2);
        height = std::max(1u, height / 2);
        ++levels;
    }
    return levels;
}

bool VoronoiRenderer::createWireframeTexture() {
    if (wireframeTextureSampler != VK_NULL_HANDLE ||
        wireframeTextureView != VK_NULL_HANDLE ||
        wireframeTextureImage != VK_NULL_HANDLE ||
        wireframeTextureMemory != VK_NULL_HANDLE) {
        return true;
    }

    const uint32_t width = 4096;
    const uint32_t height = 1;
    const float thickness = 0.5f;
    const VkFormat wireFormat = VK_FORMAT_R8G8B8A8_UNORM;
    const uint32_t mipLevels = calculateMipLevels(width, height);

    std::vector<uint8_t> pixels;
    std::vector<VkBufferImageCopy> copyRegions;
    pixels.reserve(width * height * 4 * mipLevels);
    copyRegions.reserve(mipLevels);

    uint32_t mipWidth = width;
    uint32_t mipHeight = height;
    for (uint32_t level = 0; level < mipLevels; ++level) {
        const size_t levelOffset = pixels.size();
        const size_t levelSize = static_cast<size_t>(mipWidth) * static_cast<size_t>(mipHeight) * 4;
        pixels.resize(levelOffset + levelSize, 0);

        float mipWidthFloat = static_cast<float>(mipWidth);
        float levelThickness;
        if (thickness < mipWidthFloat / 3.0f) {
            levelThickness = thickness;
        } else {
            levelThickness = mipWidthFloat / 3.0f;
        }
        int integerThickness = static_cast<int>(std::floor(levelThickness / 2.0f));
        float fractionalThickness = std::fmod(levelThickness, 2.0f);

        for (uint32_t i = 0; i < mipWidth; ++i) {
            const size_t idx = levelOffset + static_cast<size_t>(i) * 4;
            pixels[idx + 0] = 0;
            pixels[idx + 1] = 0;
            pixels[idx + 2] = 0;
            pixels[idx + 3] = 0;

            if (i < static_cast<uint32_t>(integerThickness)) {
                pixels[idx + 3] = 255;
            } else if (i == static_cast<uint32_t>(integerThickness) && fractionalThickness > 0.0f) {
                pixels[idx + 3] = static_cast<uint8_t>(fractionalThickness * 255.0f);
            } else if (i >= mipWidth - static_cast<uint32_t>(integerThickness)) {
                pixels[idx + 3] = 255;
            } else if (i == mipWidth - 1 - static_cast<uint32_t>(integerThickness) && fractionalThickness > 0.0f) {
                pixels[idx + 3] = static_cast<uint8_t>(fractionalThickness * 255.0f);
            }
        }

        VkBufferImageCopy region{};
        region.bufferOffset = static_cast<VkDeviceSize>(levelOffset);
        region.bufferRowLength = 0;
        region.bufferImageHeight = 0;
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.mipLevel = level;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        region.imageOffset = {0, 0, 0};
        region.imageExtent = {mipWidth, mipHeight, 1};
        copyRegions.push_back(region);

        if (mipWidth > 1) {
            mipWidth /= 2;
        }
        if (mipHeight > 1) {
            mipHeight /= 2;
        }
    }

    const VkDeviceSize imageSize = static_cast<VkDeviceSize>(pixels.size());
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceSize stagingBufferOffset = 0;
    void* data = nullptr;
    if (createStagingBuffer(allocator, imageSize, stagingBuffer, stagingBufferOffset, &data) != VK_SUCCESS || !data) {
        std::cerr << "VoronoiRenderer: Failed to create wireframe staging buffer" << std::endl;
        return false;
    }
    std::memcpy(data, pixels.data(), static_cast<size_t>(imageSize));

    if (createImage(
            vulkanDevice,
            allocator,
            width,
            height,
            wireFormat,
            VK_IMAGE_TILING_OPTIMAL,
            VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            wireframeTextureImage,
            wireframeTextureMemory,
            VK_SAMPLE_COUNT_1_BIT,
            mipLevels) != VK_SUCCESS) {
        allocator.free(stagingBuffer, stagingBufferOffset);
        return false;
    }

    if (transitionImageLayout(
            renderCommandPool,
            wireframeTextureImage,
            wireFormat,
            VK_IMAGE_LAYOUT_UNDEFINED,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            mipLevels) != VK_SUCCESS) {
        allocator.free(stagingBuffer, stagingBufferOffset);
        return false;
    }

    {
        VkCommandBuffer commandBuffer = renderCommandPool.beginCommands();
        if (commandBuffer == VK_NULL_HANDLE) {
            allocator.free(stagingBuffer, stagingBufferOffset);
            return false;
        }
        vkCmdCopyBufferToImage(
            commandBuffer,
            stagingBuffer,
            wireframeTextureImage,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(copyRegions.size()),
            copyRegions.data());
        renderCommandPool.endCommands(commandBuffer);
    }

    if (transitionImageLayout(
            renderCommandPool,
            wireframeTextureImage,
            wireFormat,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            mipLevels) != VK_SUCCESS) {
        allocator.free(stagingBuffer, stagingBufferOffset);
        return false;
    }

    allocator.free(stagingBuffer, stagingBufferOffset);

    wireframeTextureView = createImageView(
        vulkanDevice,
        wireframeTextureImage,
        wireFormat,
        VK_IMAGE_ASPECT_COLOR_BIT,
        mipLevels);
    if (wireframeTextureView == VK_NULL_HANDLE) {
        return false;
    }

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = static_cast<float>(mipLevels - 1);
    samplerInfo.anisotropyEnable = VK_FALSE;

    if (vkCreateSampler(vulkanDevice.getDevice(), &samplerInfo, nullptr, &wireframeTextureSampler) != VK_SUCCESS) {
        std::cerr << "VoronoiRenderer: Failed to create wireframe sampler" << std::endl;
        return false;
    }

    return true;
}

bool VoronoiRenderer::initialize(VkRenderPass renderPass, uint32_t subpass, uint32_t maxFramesInFlight) {
    if (initialized) {
        cleanup();
    }
    
    if (!createWireframeTexture() ||
        !createDescriptorSetLayout() ||
        !createDescriptorPool(maxFramesInFlight) ||
        !createPipeline(renderPass, subpass)) {
        cleanup();
        return false;
    }
    
    initialized = true;
    return true;
}

bool VoronoiRenderer::createDescriptorSetLayout() {
    std::array<VkDescriptorSetLayoutBinding, 5> bindings{};
    for (uint32_t i = 0; i < bindings.size(); ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorCount = 1;
        bindings[i].pImmutableSamplers = nullptr;
        bindings[i].stageFlags = i == 0u
            ? VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT
            : VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[3].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

    VkDescriptorSetLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    layoutInfo.bindingCount = static_cast<uint32_t>(bindings.size());
    layoutInfo.pBindings = bindings.data();

    if (vkCreateDescriptorSetLayout(vulkanDevice.getDevice(), &layoutInfo, nullptr, &descriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "VoronoiRenderer: Failed to create descriptor set layout" << std::endl;
        return false;
    }

    return true;
}

bool VoronoiRenderer::createDescriptorPool(uint32_t maxFramesInFlight) {
    const uint32_t maxDescriptorSets = MaxDescriptorSets;

    std::array<VkDescriptorPoolSize, 3> poolSizes{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[0].descriptorCount = maxDescriptorSets;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[1].descriptorCount = maxDescriptorSets * 3;
    poolSizes[2].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    poolSizes[2].descriptorCount = maxDescriptorSets;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = maxDescriptorSets;

    descriptorPools.resize(maxFramesInFlight, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < maxFramesInFlight; ++i) {
        if (vkCreateDescriptorPool(vulkanDevice.getDevice(), &poolInfo, nullptr, &descriptorPools[i]) != VK_SUCCESS) {
            std::cerr << "VoronoiRenderer: Failed to create descriptor pool " << i << std::endl;
            return false;
        }
    }

    return true;
}

VkDescriptorSet VoronoiRenderer::allocateDescriptorSet(VkDescriptorPool pool) {
    VkDescriptorSetLayout layouts[] = { descriptorSetLayout };
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = pool;
    allocInfo.descriptorSetCount = 1;
    allocInfo.pSetLayouts = layouts;

    VkDescriptorSet set = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(vulkanDevice.getDevice(), &allocInfo, &set) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return set;
}

void VoronoiRenderer::updateDescriptorSet(VkDescriptorSet set, uint32_t frameIndex, const RenderBinding& binding) {
    std::array<VkWriteDescriptorSet, 5> descriptorWrites{};

    VkDescriptorBufferInfo uboInfo{};
    uboInfo.buffer = uniformBufferManager.getUniformBuffers()[frameIndex];
    uboInfo.offset = uniformBufferManager.getUniformBufferOffsets()[frameIndex];
    uboInfo.range = sizeof(UniformBufferObject);

    VkDescriptorBufferInfo seedInfo{};
    seedInfo.buffer = binding.seedBuffer;
    seedInfo.offset = binding.seedOffset;
    seedInfo.range = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo neighborOffsetsInfo{};
    neighborOffsetsInfo.buffer = binding.neighborOffsetsBuffer;
    neighborOffsetsInfo.offset = binding.neighborOffsetsOffset;
    neighborOffsetsInfo.range = VK_WHOLE_SIZE;

    VkDescriptorBufferInfo neighborInfo{};
    neighborInfo.buffer = binding.neighborBuffer;
    neighborInfo.offset = binding.neighborOffset;
    neighborInfo.range = VK_WHOLE_SIZE;

    VkDescriptorImageInfo wireframeInfo{};
    wireframeInfo.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    wireframeInfo.imageView = wireframeTextureView;
    wireframeInfo.sampler = wireframeTextureSampler;

    const VkDescriptorBufferInfo* bufferInfos[4] = {
        &uboInfo, &seedInfo, &neighborOffsetsInfo, &neighborInfo
    };
    const VkDescriptorType bufferTypes[4] = {
        VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
        VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
    };
    for (uint32_t i = 0; i < 4; ++i) {
        descriptorWrites[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrites[i].dstSet = set;
        descriptorWrites[i].dstBinding = i;
        descriptorWrites[i].dstArrayElement = 0;
        descriptorWrites[i].descriptorType = bufferTypes[i];
        descriptorWrites[i].descriptorCount = 1;
        descriptorWrites[i].pBufferInfo = bufferInfos[i];
    }

    descriptorWrites[4].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptorWrites[4].dstSet = set;
    descriptorWrites[4].dstBinding = 4;
    descriptorWrites[4].dstArrayElement = 0;
    descriptorWrites[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    descriptorWrites[4].descriptorCount = 1;
    descriptorWrites[4].pImageInfo = &wireframeInfo;

    vkUpdateDescriptorSets(vulkanDevice.getDevice(), static_cast<uint32_t>(descriptorWrites.size()), descriptorWrites.data(), 0, nullptr);
}

bool VoronoiRenderer::createPipeline(VkRenderPass renderPass, uint32_t subpass) {
    std::vector<char> vertShaderCode;
    std::vector<char> fragShaderCode;
    if (!readFile("shaders/voronoi_surface_vert.spv", vertShaderCode) ||
        !readFile("shaders/voronoi_surface_frag.spv", fragShaderCode)) {
        std::cerr << "VoronoiRenderer: Failed to read shader files" << std::endl;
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
        std::cerr << "VoronoiRenderer: Failed to create shader modules" << std::endl;
        return false;
    }

    VkPipelineShaderStageCreateInfo vertShaderStageInfo{};
    vertShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    vertShaderStageInfo.stage = VK_SHADER_STAGE_VERTEX_BIT;
    vertShaderStageInfo.module = vertShaderModule;
    vertShaderStageInfo.pName = "main";

    VkPipelineShaderStageCreateInfo fragShaderStageInfo{};
    fragShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    fragShaderStageInfo.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    fragShaderStageInfo.module = fragShaderModule;
    fragShaderStageInfo.pName = "main";

    VkPipelineShaderStageCreateInfo shaderStages[] = {vertShaderStageInfo, fragShaderStageInfo};

    VkVertexInputBindingDescription bindingDescription{};
    bindingDescription.binding = 0;
    bindingDescription.stride = sizeof(voronoi::VoronoiSurfaceVertex);
    bindingDescription.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    VkVertexInputAttributeDescription attributeDescriptions[2]{};
    attributeDescriptions[0].location = 0;
    attributeDescriptions[0].binding = 0;
    attributeDescriptions[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributeDescriptions[0].offset = offsetof(voronoi::VoronoiSurfaceVertex, position);
    attributeDescriptions[1].location = 1;
    attributeDescriptions[1].binding = 0;
    attributeDescriptions[1].format = VK_FORMAT_R32_UINT;
    attributeDescriptions[1].offset = offsetof(voronoi::VoronoiSurfaceVertex, cellId);

    VkPipelineVertexInputStateCreateInfo vertexInputInfo{};
    vertexInputInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInputInfo.vertexBindingDescriptionCount = 1;
    vertexInputInfo.pVertexBindingDescriptions = &bindingDescription;
    vertexInputInfo.vertexAttributeDescriptionCount = 2;
    vertexInputInfo.pVertexAttributeDescriptions = attributeDescriptions;
    
    VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
    inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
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
    rasterizer.depthBiasEnable = VK_FALSE;
    
    VkPipelineMultisampleStateCreateInfo multisampling{};
    multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisampling.sampleShadingEnable = VK_FALSE;
    multisampling.minSampleShading = 0.0f;
    multisampling.rasterizationSamples = VK_SAMPLE_COUNT_8_BIT;
    
    VkPipelineDepthStencilStateCreateInfo depthStencil{};
    depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depthStencil.depthTestEnable = VK_TRUE;
    depthStencil.depthWriteEnable = VK_TRUE;
    depthStencil.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    depthStencil.depthBoundsTestEnable = VK_FALSE;
    depthStencil.stencilTestEnable = VK_TRUE;

    VkStencilOpState stencilOp{};
    stencilOp.passOp = VK_STENCIL_OP_REPLACE;
    stencilOp.failOp = VK_STENCIL_OP_KEEP;
    stencilOp.depthFailOp = VK_STENCIL_OP_KEEP;
    stencilOp.compareOp = VK_COMPARE_OP_ALWAYS;
    stencilOp.compareMask = 0xFF;
    stencilOp.writeMask = 0xFF;
    stencilOp.reference = stencil::None;
    depthStencil.front = stencilOp;
    depthStencil.back = stencilOp;
    
    VkPipelineColorBlendAttachmentState colorBlendAttachments[4] = {};
    for (int i = 0; i < 4; ++i) {
        colorBlendAttachments[i].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
            VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        colorBlendAttachments[i].blendEnable = VK_FALSE;
    }

    VkPipelineColorBlendStateCreateInfo colorBlending{};
    colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    colorBlending.logicOpEnable = VK_FALSE;
    colorBlending.attachmentCount = 4;
    colorBlending.pAttachments = colorBlendAttachments;
    
    VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_STENCIL_REFERENCE
    };
    VkPipelineDynamicStateCreateInfo dynamicState{};
    dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamicState.dynamicStateCount = 3;
    dynamicState.pDynamicStates = dynamicStates;
    
    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(SurfacePushConstant);
    
    VkPipelineLayoutCreateInfo pipelineLayoutInfo{};
    pipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayoutInfo.setLayoutCount = 1;
    pipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    pipelineLayoutInfo.pushConstantRangeCount = 1;
    pipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;
    
    if (vkCreatePipelineLayout(vulkanDevice.getDevice(), &pipelineLayoutInfo, nullptr, &pipelineLayout) != VK_SUCCESS) {
        vkDestroyShaderModule(vulkanDevice.getDevice(), fragShaderModule, nullptr);
        vkDestroyShaderModule(vulkanDevice.getDevice(), vertShaderModule, nullptr);
        std::cerr << "VoronoiRenderer: Failed to create pipeline layout" << std::endl;
        return false;
    }
    
    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = shaderStages;
    pipelineInfo.pVertexInputState = &vertexInputInfo;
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
    pipelineInfo.basePipelineHandle = VK_NULL_HANDLE;
    
    if (vkCreateGraphicsPipelines(vulkanDevice.getDevice(), VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
        vkDestroyPipelineLayout(vulkanDevice.getDevice(), pipelineLayout, nullptr);
        pipelineLayout = VK_NULL_HANDLE;
        vkDestroyShaderModule(vulkanDevice.getDevice(), fragShaderModule, nullptr);
        vkDestroyShaderModule(vulkanDevice.getDevice(), vertShaderModule, nullptr);
        std::cerr << "VoronoiRenderer: Failed to create graphics pipeline" << std::endl;
        return false;
    }
    
    vkDestroyShaderModule(vulkanDevice.getDevice(), fragShaderModule, nullptr);
    vkDestroyShaderModule(vulkanDevice.getDevice(), vertShaderModule, nullptr);
    return true;
}

void VoronoiRenderer::drawBinding(VkCommandBuffer cmd, const RenderBinding& binding) const {
    SurfacePushConstant pushConstant{};
    pushConstant.canonicalToWorldScale = binding.canonicalToWorldScale;
    vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
                      0, sizeof(SurfacePushConstant), &pushConstant);

    vkCmdSetStencilReference(cmd, VK_STENCIL_FACE_FRONT_AND_BACK, binding.runtimeModelId);

    VkBuffer vertexBuffers[] = {binding.vertexBuffer};
    VkDeviceSize offsets[] = {binding.vertexOffset};
    vkCmdBindVertexBuffers(cmd, 0, 1, vertexBuffers, offsets);
    vkCmdDraw(cmd, binding.vertexCount, 1, 0, 0);
}

void VoronoiRenderer::render(VkCommandBuffer cmd, uint32_t frameIndex, const std::vector<RenderBinding>& bindings) {
    if (!initialized || pipeline == VK_NULL_HANDLE || pipelineLayout == VK_NULL_HANDLE || frameIndex >= descriptorPools.size()) {
        return;
    }

    vkResetDescriptorPool(vulkanDevice.getDevice(), descriptorPools[frameIndex], 0);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);

    uint64_t currentSocketKey = 0;
    VkDescriptorSet currentSet = VK_NULL_HANDLE;
    for (const RenderBinding& binding : bindings) {
        if (binding.vertexCount == 0u) {
            continue;
        }
        if (currentSet == VK_NULL_HANDLE || binding.socketKey != currentSocketKey) {
            currentSet = allocateDescriptorSet(descriptorPools[frameIndex]);
            if (currentSet == VK_NULL_HANDLE) {
                std::cerr << "VoronoiRenderer: descriptor set allocation failed frame="
                          << frameIndex << " socketKey=" << binding.socketKey << std::endl;
                currentSocketKey = 0;
                continue;
            }
            updateDescriptorSet(currentSet, frameIndex, binding);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                    0, 1, &currentSet, 0, nullptr);
            currentSocketKey = binding.socketKey;
        }
        drawBinding(cmd, binding);
    }
}

void VoronoiRenderer::cleanup() {
    VkDevice device = vulkanDevice.getDevice();

    if (pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    }
    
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
    
    if (descriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
        descriptorSetLayout = VK_NULL_HANDLE;
    }

    if (wireframeTextureSampler != VK_NULL_HANDLE) {
        vkDestroySampler(device, wireframeTextureSampler, nullptr);
        wireframeTextureSampler = VK_NULL_HANDLE;
    }
    if (wireframeTextureView != VK_NULL_HANDLE) {
        vkDestroyImageView(device, wireframeTextureView, nullptr);
        wireframeTextureView = VK_NULL_HANDLE;
    }
    if (wireframeTextureImage != VK_NULL_HANDLE) {
        vkDestroyImage(device, wireframeTextureImage, nullptr);
        wireframeTextureImage = VK_NULL_HANDLE;
    }
    if (wireframeTextureMemory != VK_NULL_HANDLE) {
        allocator.freeImageMemory(wireframeTextureMemory);
        wireframeTextureMemory = VK_NULL_HANDLE;
    }
    
    initialized = false;
}
