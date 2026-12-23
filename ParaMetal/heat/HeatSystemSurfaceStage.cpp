#include "HeatSystemSurfaceStage.hpp"

#include "HeatDomainRuntime.hpp"
#include "cuda/CudaBuffer.cuh"
#include "cuda/CudaCheck.cuh"
#include "cuda/CudaVulkanDevice.hpp"
#include "cuda/GMLS.cuh"
#include "heat/HeatModelRuntime.hpp"
#include "heat/HeatSystemPlayback.hpp"
#include "heat/cuda/HeatSurfaceGmls.cuh"
#include "scene/Model.hpp"
#include "util/GeometryUtils.hpp"
#include "util/Structs.hpp"
#include "util/file_utils.h"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanImage.hpp"

#include <array>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <unordered_set>
#include <vector>

HeatSystemSurfaceStage::HeatSystemSurfaceStage(
    VulkanDevice& device,
    MemoryAllocator& memoryAllocator_,
    CommandPool& renderCommandPool_,
    CommandPool& transferCommandPool_,
    uint32_t frames)
    : vulkanDevice(device),
      memoryAllocator(memoryAllocator_),
      renderCommandPool(renderCommandPool_),
      transferCommandPool(transferCommandPool_),
      maxFramesInFlight(frames) {
}

HeatSystemSurfaceStage::~HeatSystemSurfaceStage() {
    VkDevice device = vulkanDevice.getDevice();
    if (gradientPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, gradientPipeline, nullptr);
    }
    if (pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(device, pipeline, nullptr);
    }
    if (gradientPipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, gradientPipelineLayout, nullptr);
    }
    if (pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device, pipelineLayout, nullptr);
    }
    if (gradientDescriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, gradientDescriptorSetLayout, nullptr);
    }
    if (descriptorSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device, descriptorSetLayout, nullptr);
    }
    if (descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(device, descriptorPool, nullptr);
    }
}

bool HeatSystemSurfaceStage::prepareSurfaceData(
    const HeatDomainRuntime& domainRuntime,
    const std::vector<uint32_t>& modelRuntimeModelIds,
    const std::unordered_map<uint32_t, uint32_t>& simNodeCounts) {
    if (!createDescriptorPool(static_cast<uint32_t>(modelRuntimeModelIds.size()))) {
        return false;
    }

    for (size_t i = 0; i < modelRuntimeModelIds.size(); ++i) {
        HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(modelRuntimeModelIds[i]);
        if (!model) continue;
        const auto countIt = simNodeCounts.find(modelRuntimeModelIds[i]);
        const uint32_t nodeCount = (countIt != simNodeCounts.end()) ? countIt->second : 0;
        if (nodeCount == 0) continue;
        if (!model->allocateSurfaceBuffers(renderCommandPool)) {
            return false;
        }
    }

    for (size_t i = 0; i < modelRuntimeModelIds.size(); ++i) {
        const uint32_t runtimeModelId = modelRuntimeModelIds[i];
        HeatModelRuntime* heatModel = domainRuntime.getModelByRuntimeId(runtimeModelId);
        if (!heatModel) continue;
        const auto countIt = simNodeCounts.find(runtimeModelId);
        const uint32_t nodeCount = (countIt != simNodeCounts.end()) ? countIt->second : 0;
        if (nodeCount == 0) continue;
        if (!heatModel->updateAllDescriptors(
                descriptorSetLayout,
                gradientDescriptorSetLayout,
                descriptorPool,
                true)) {
            return false;
        }
    }
    return true;
}

void HeatSystemSurfaceStage::clearGMLSSurfaceBuffers(
    const HeatDomainRuntime& domainRuntime) {
    for (const auto& [runtimeModelId, heatModel] : domainRuntime.getActiveModels()) {
        (void)runtimeModelId;
        if (heatModel) {
            heatModel->clearGMLSSurfaceBuffers();
        }
    }
}

bool HeatSystemSurfaceStage::buildGmlsSurfaceWeights(
    const HeatDomainRuntime& domainRuntime,
    const std::unordered_map<uint32_t, std::array<float, 16>>& modelLocalToWorldByModelId) {
    const auto& models = domainRuntime.getActiveModels();
    std::vector<uint32_t> modelIds;
    modelIds.reserve(models.size());
    for (const auto& [runtimeModelId, model] : models) {
        if (model) modelIds.push_back(runtimeModelId);
    }
    std::sort(modelIds.begin(), modelIds.end());

    const HeatDomainRuntime::DeviceTopology& topology = domainRuntime.getDeviceTopology();
    if (topology.fragmentOwnerModelIds == nullptr ||
        topology.fragmentCentroids == nullptr ||
        topology.faceFragmentA == nullptr ||
        topology.faceFragmentB == nullptr ||
        topology.fragmentCount == 0u || topology.faceCount == 0u ||
        topology.surfaceIncidenceRuntimeModelIds.empty() ||
        topology.surfaceIncidenceRuntimeModelIds.size() != topology.surfaceIncidenceVertexCounts.size() ||
        topology.surfaceIncidenceVertexOffsets == nullptr ||
        topology.surfaceIncidenceVertexFragments == nullptr) {
        std::cerr << "[HeatSystemSurfaceStage] GMLS surface topology unavailable" << std::endl;
        return false;
    }

    const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        std::cerr << "[HeatSystemSurfaceStage] CUDA device unavailable for GMLS" << std::endl;
        return false;
    }

    std::unordered_map<uint32_t, size_t> incidenceTableStart;
    incidenceTableStart.reserve(topology.surfaceIncidenceRuntimeModelIds.size());
    size_t incidenceTableCursor = 0u;
    for (size_t i = 0u; i < topology.surfaceIncidenceRuntimeModelIds.size(); ++i) {
        incidenceTableStart[topology.surfaceIncidenceRuntimeModelIds[i]] = incidenceTableCursor;
        incidenceTableCursor += size_t(topology.surfaceIncidenceVertexCounts[i]) + 1u;
    }

    for (uint32_t runtimeModelId : modelIds) {
        HeatModelRuntime* heatModelPtr = domainRuntime.getModelByRuntimeId(runtimeModelId);
        const auto placementIt = modelLocalToWorldByModelId.find(runtimeModelId);
        if (!heatModelPtr || placementIt == modelLocalToWorldByModelId.end()) {
            std::cerr << "[HeatSystemSurfaceStage] missing model runtime for GMLS id="
                      << runtimeModelId << std::endl;
            return false;
        }
        const std::array<float, 16>& placement = placementIt->second;
        const glm::mat4 localToWorld(
            placement[0], placement[1], placement[2], placement[3],
            placement[4], placement[5], placement[6], placement[7],
            placement[8], placement[9], placement[10], placement[11],
            placement[12], placement[13], placement[14], placement[15]);

        const auto& surfacePositions = heatModelPtr->getSurfacePositions();
        const uint32_t surfaceVertexCount = static_cast<uint32_t>(surfacePositions.size());
        const uint32_t nodeCount = heatModelPtr->getSimNodeCount();
        const auto incidenceIt = incidenceTableStart.find(runtimeModelId);
        if (surfaceVertexCount == 0u || nodeCount == 0u ||
            incidenceIt == incidenceTableStart.end()) {
            std::cerr << "[HeatSystemSurfaceStage] invalid GMLS model sizing id="
                      << runtimeModelId << std::endl;
            return false;
        }
        const size_t incidenceIndex = size_t(
            std::find(topology.surfaceIncidenceRuntimeModelIds.begin(),
                      topology.surfaceIncidenceRuntimeModelIds.end(),
                      runtimeModelId) - topology.surfaceIncidenceRuntimeModelIds.begin());
        if (topology.surfaceIncidenceVertexCounts[incidenceIndex] != surfaceVertexCount) {
            std::cerr << "[HeatSystemSurfaceStage] incidence vertex count mismatch id="
                      << runtimeModelId << std::endl;
            return false;
        }

        std::vector<glm::dvec3> targetPositions(surfaceVertexCount);
        for (uint32_t vertex = 0u; vertex < surfaceVertexCount; ++vertex) {
            const glm::vec3 world = glm::vec3(
                localToWorld * glm::vec4(surfacePositions[vertex], 1.0f));
            targetPositions[vertex] = glm::dvec3(world);
        }
        cudaUtils::CudaBuffer<glm::dvec3> deviceTargets;
        if (!deviceTargets.allocate(surfaceVertexCount) ||
            !deviceTargets.upload(targetPositions.data(), surfaceVertexCount)) {
            std::cerr << "[HeatSystemSurfaceStage] target position upload failed id="
                      << runtimeModelId << std::endl;
            return false;
        }

        heat::surfaceGmls::ThermalSupportInputs topologyInputs{};
        topologyInputs.runtimeModelId = runtimeModelId;
        topologyInputs.fragmentCount = topology.fragmentCount;
        topologyInputs.faceCount = topology.faceCount;
        topologyInputs.modelNodeCount = nodeCount;
        topologyInputs.targetVertexCount = surfaceVertexCount;
        topologyInputs.fragmentOwnerModelIds = topology.fragmentOwnerModelIds;
        topologyInputs.fragmentCentroids = topology.fragmentCentroids;
        topologyInputs.faceFragmentA = topology.faceFragmentA;
        topologyInputs.faceFragmentB = topology.faceFragmentB;
        topologyInputs.incidenceVertexOffsets =
            topology.surfaceIncidenceVertexOffsets + incidenceIt->second;
        topologyInputs.incidenceVertexFragments = topology.surfaceIncidenceVertexFragments;

        heat::surfaceGmls::ThermalSupportTopology topologyOutputs;
        if (!heat::surfaceGmls::buildThermalSupportTopology(topologyInputs, topologyOutputs)) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] thermal support topology failed id="
                      << runtimeModelId << std::endl;
            return false;
        }

        const uint64_t supportCapacity64 =
            uint64_t(surfaceVertexCount) * uint64_t(gmls::MaxSupport);
        if (supportCapacity64 > uint64_t(UINT32_MAX)) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            return false;
        }
        const uint32_t supportCapacity = uint32_t(supportCapacity64);

        cudaUtils::CudaBuffer<uint32_t> supportOffsets;
        cudaUtils::CudaBuffer<uint32_t> supportIndices;
        cudaUtils::CudaBuffer<uint32_t> supportStatus;
        cudaUtils::CudaBuffer<uint32_t> supportError;
        if (!supportOffsets.allocate(size_t(surfaceVertexCount) + 1u) ||
            !supportIndices.allocate(std::max<uint32_t>(1u, supportCapacity)) ||
            !supportStatus.allocate(surfaceVertexCount) ||
            !supportError.allocate(1u)) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            return false;
        }

        gmls::SupportInputs supportInputs{};
        supportInputs.targetPositions =
            reinterpret_cast<const glm::dvec3*>(deviceTargets.get());
        supportInputs.samplePositions = topologyOutputs.samplePositions.get();
        supportInputs.anchorOffsets = topologyOutputs.anchorOffsets.get();
        supportInputs.anchorIndices = topologyOutputs.anchorIndices.get();
        supportInputs.adjacencyOffsets = topologyOutputs.adjacencyOffsets.get();
        supportInputs.adjacencyIndices = topologyOutputs.adjacencyIndices.get();
        supportInputs.targetCount = surfaceVertexCount;
        supportInputs.sampleCount = nodeCount;
        supportInputs.anchorCount = topologyOutputs.anchorCount;
        supportInputs.adjacencyCount = topologyOutputs.adjacencyCount;
        supportInputs.maxSupport = gmls::MaxSupport;

        gmls::SupportOutputs supportOutputs{};
        supportOutputs.supportOffsets = supportOffsets.get();
        supportOutputs.supportIndices = supportIndices.get();
        supportOutputs.targetStatus = supportStatus.get();
        supportOutputs.structuralError = supportError.get();
        supportOutputs.supportCapacity = supportCapacity;
        if (!gmls::buildConnectedSupportCuda(supportInputs, supportOutputs)) {
            uint32_t supportErrorMask = 0u;
            cudaMemcpy(&supportErrorMask, supportError.get(), sizeof(uint32_t), cudaMemcpyDeviceToHost);
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] GMLS support selection failed id="
                      << runtimeModelId << " mask=" << supportErrorMask << std::endl;
            return false;
        }

        uint32_t totalSupport = 0u;
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(&totalSupport,
                                supportOffsets.get() + surfaceVertexCount,
                                sizeof(uint32_t), cudaMemcpyDeviceToHost, nullptr),
                "read GMLS total support count") ||
            !cudaUtils::cudaCheck(cudaStreamSynchronize(nullptr), "synchronize GMLS support count")) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            return false;
        }
        if (totalSupport == 0u || totalSupport > supportCapacity) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] invalid compact GMLS support count id="
                      << runtimeModelId << " count=" << totalSupport << std::endl;
            return false;
        }
        if (!heatModelPtr->allocateGMLSSurfaceBuffers(
                surfaceVertexCount, totalSupport, totalSupport)) {
            std::cerr << "[HeatSystemSurfaceStage] GMLS buffer allocation failed: id="
                      << runtimeModelId << std::endl;
            return false;
        }
        if (heatModelPtr->gmlsStencilDevice() == nullptr ||
            heatModelPtr->gmlsValueWeightDevice() == nullptr ||
            heatModelPtr->gmlsGradientWeightDevice() == nullptr) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] GMLS buffer mapping failed: id="
                      << runtimeModelId << std::endl;
            return false;
        }

        cudaUtils::CudaBuffer<uint32_t> computeStatus;
        cudaUtils::CudaBuffer<uint32_t> computeError;
        cudaUtils::CudaBuffer<uint32_t> failedStencilCount;
        if (!computeStatus.allocate(surfaceVertexCount) ||
            !computeError.allocate(1u) ||
            !failedStencilCount.allocate(1u)) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            return false;
        }

        gmls::WeightInputs weightInputs{};
        weightInputs.targetPositions =
            reinterpret_cast<const glm::dvec3*>(deviceTargets.get());
        weightInputs.samplePositions = topologyOutputs.samplePositions.get();
        weightInputs.supportOffsets = supportOffsets.get();
        weightInputs.supportSampleIndices = supportIndices.get();
        weightInputs.supportCount = totalSupport;
        weightInputs.targetCount = surfaceVertexCount;
        weightInputs.sampleCount = nodeCount;
        weightInputs.options.computeGradients = true;
        weightInputs.options.minKernelRadius = 1.0e-6;

        gmls::WeightOutputs weightOutputs{};
        weightOutputs.valueWeights = heatModelPtr->gmlsValueWeightDevice();
        weightOutputs.gradientWeights = heatModelPtr->gmlsGradientWeightDevice();
        weightOutputs.targetStatus = computeStatus.get();
        weightOutputs.structuralError = computeError.get();
        if (!gmls::computeWeightsCuda(weightInputs, weightOutputs)) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] GMLS weights failed: id="
                      << runtimeModelId << std::endl;
            return false;
        }

        if (!heat::surfaceGmls::launchSurfaceStencilBuild(
                surfaceVertexCount,
                supportOffsets.get(),
                computeStatus.get(),
                heatModelPtr->gmlsStencilDevice(),
                failedStencilCount.get())) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] GMLS stencil build failed: id="
                      << runtimeModelId << std::endl;
            return false;
        }

        uint32_t structuralError = 0u;
        uint32_t failedStencils = 0u;
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(&structuralError, computeError.get(), sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, nullptr),
                "read GMLS structural error") ||
            !cudaUtils::cudaCheck(
                cudaMemcpyAsync(&failedStencils, failedStencilCount.get(), sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, nullptr),
                "read GMLS stencil failure count") ||
            !cudaUtils::cudaCheck(cudaStreamSynchronize(nullptr), "synchronize GMLS surface work")) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            return false;
        }
        const uint32_t nonReproductionErrors =
            structuralError & ~gmls::StructuralErrorReproductionFailed;
        if (nonReproductionErrors != 0u) {
            heatModelPtr->clearGMLSSurfaceBuffers();
            std::cerr << "[HeatSystemSurfaceStage] GMLS structural error mask="
                      << nonReproductionErrors << " id=" << runtimeModelId << std::endl;
            return false;
        }
        if (failedStencils > 0u) {
            std::cerr << "[HeatSystemSurfaceStage] GMLS stencil failures: model="
                      << runtimeModelId << " failed=" << failedStencils
                      << " total=" << surfaceVertexCount << std::endl;
        }
    }
    return true;
}

bool HeatSystemSurfaceStage::readSurfaceTemperatures(
    const HeatDomainRuntime& domainRuntime,
    const std::vector<uint32_t>& modelRuntimeModelIds,
    const std::vector<std::vector<glm::vec3>>& modelSurfacePositions,
    const std::vector<std::vector<glm::vec3>>& modelSurfaceNormals,
    const std::vector<std::vector<uint32_t>>& modelSurfaceTriangleIndices,
    std::vector<std::vector<float>>& temperaturesByModel,
    std::string& outError) const {
    temperaturesByModel.clear();
    const size_t modelCount = modelRuntimeModelIds.size();
    if (modelCount == 0 || modelSurfacePositions.size() != modelCount ||
        modelSurfaceNormals.size() != modelCount ||
        modelSurfaceTriangleIndices.size() != modelCount) {
        outError = "Heat model surface arrays are inconsistent";
        return false;
    }
    std::unordered_set<uint32_t> seenModelIds;
    temperaturesByModel.reserve(modelCount);
    for (size_t i = 0; i < modelCount; ++i) {
        const uint32_t modelId = modelRuntimeModelIds[i];
        if (modelId == 0 || !seenModelIds.insert(modelId).second) {
            temperaturesByModel.clear();
            outError = "Heat model runtime IDs are invalid or duplicated";
            return false;
        }
        HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(modelId);
        if (!model || model->getSurfaceBuffer() == VK_NULL_HANDLE ||
            model->getSurfaceVertexCount() == 0 ||
            model->getSurfaceVertexCount() != modelSurfacePositions[i].size() ||
            modelSurfaceNormals[i].size() != modelSurfacePositions[i].size()) {
            temperaturesByModel.clear();
            outError = "Heat model surface buffer is unavailable or mismatched";
            return false;
        }
        const size_t vertexCount = model->getSurfaceVertexCount();
        std::vector<heat::SurfacePoint> surfacePoints(vertexCount);
        const VkResult result = downloadDeviceBuffer(
            memoryAllocator,
            transferCommandPool,
            model->getSurfaceBuffer(),
            model->getSurfaceBufferOffset(),
            sizeof(heat::SurfacePoint) * vertexCount,
            surfacePoints.data());
        if (result != VK_SUCCESS) {
            temperaturesByModel.clear();
            outError = "Failed to read back GMLS surface temperatures";
            return false;
        }
        std::vector<float> temperatures(vertexCount);
        for (size_t vertex = 0; vertex < vertexCount; ++vertex) {
            const float temperature = surfacePoints[vertex].temperatureC;
            if (!std::isfinite(temperature) || temperature < -1.0e20f) {
                temperaturesByModel.clear();
                outError = "Heat surface contains invalid temperatures";
                return false;
            }
            temperatures[vertex] = temperature;
        }
        temperaturesByModel.push_back(std::move(temperatures));
    }
    return true;
}

bool HeatSystemSurfaceStage::createDescriptorPool(uint32_t numModels) {
    if (descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(vulkanDevice.getDevice(), descriptorPool, nullptr);
        descriptorPool = VK_NULL_HANDLE;
    }

    const uint32_t effectiveModels = (numModels > 0) ? numModels : 1;
    const uint32_t totalSets = effectiveModels * 8;

    std::array<VkDescriptorPoolSize, 2> poolSizes{};
    poolSizes[0].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSizes[0].descriptorCount = totalSets * 5;
    poolSizes[1].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    poolSizes[1].descriptorCount = totalSets * 1;

    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    poolInfo.poolSizeCount = static_cast<uint32_t>(poolSizes.size());
    poolInfo.pPoolSizes = poolSizes.data();
    poolInfo.maxSets = totalSets;

    if (vkCreateDescriptorPool(vulkanDevice.getDevice(), &poolInfo, nullptr,
        &descriptorPool) != VK_SUCCESS) {
        return false;
    }
    return true;
}

bool HeatSystemSurfaceStage::createDescriptorSetLayout() {
    std::vector<VkDescriptorSetLayoutBinding> tempBindings = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {11, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };

    VkDescriptorSetLayoutCreateInfo tempLayoutInfo{};
    tempLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    tempLayoutInfo.flags = 0;
    tempLayoutInfo.bindingCount = static_cast<uint32_t>(tempBindings.size());
    tempLayoutInfo.pBindings = tempBindings.data();
    tempLayoutInfo.pNext = nullptr;

    if (vkCreateDescriptorSetLayout(vulkanDevice.getDevice(), &tempLayoutInfo, nullptr,
        &descriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "[HeatSystem] Failed to create surface temperature descriptor set layout" << std::endl;
        return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> gradientBindings = {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {10, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {12, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };

    VkDescriptorSetLayoutCreateInfo gradientLayoutInfo{};
    gradientLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    gradientLayoutInfo.flags = 0;
    gradientLayoutInfo.bindingCount = static_cast<uint32_t>(gradientBindings.size());
    gradientLayoutInfo.pBindings = gradientBindings.data();
    gradientLayoutInfo.pNext = nullptr;

    if (vkCreateDescriptorSetLayout(vulkanDevice.getDevice(), &gradientLayoutInfo, nullptr,
        &gradientDescriptorSetLayout) != VK_SUCCESS) {
        std::cerr << "[HeatSystem] Failed to create surface gradient descriptor set layout" << std::endl;
        return false;
    }

    return true;
}

bool HeatSystemSurfaceStage::createPipeline() {
    auto tempShaderCode = readFile("shaders/heat_surface_temp_comp.spv");
    VkShaderModule tempShaderModule = VK_NULL_HANDLE;
    if (createShaderModule(vulkanDevice, tempShaderCode, tempShaderModule) != VK_SUCCESS) {
        std::cerr << "[HeatSystem] Failed to create surface temperature compute shader module" << std::endl;
        return false;
    }

    VkPipelineShaderStageCreateInfo tempShaderStageInfo{};
    tempShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    tempShaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    tempShaderStageInfo.module = tempShaderModule;
    tempShaderStageInfo.pName = "main";

    VkPushConstantRange pushConstantRange{};
    pushConstantRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pushConstantRange.offset = 0;
    pushConstantRange.size = sizeof(heat::HeatModelPushConstant);

    VkPipelineLayoutCreateInfo tempPipelineLayoutInfo{};
    tempPipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    tempPipelineLayoutInfo.setLayoutCount = 1;
    tempPipelineLayoutInfo.pSetLayouts = &descriptorSetLayout;
    tempPipelineLayoutInfo.pushConstantRangeCount = 1;
    tempPipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    if (vkCreatePipelineLayout(vulkanDevice.getDevice(), &tempPipelineLayoutInfo, nullptr,
        &pipelineLayout) != VK_SUCCESS) {
        vkDestroyShaderModule(vulkanDevice.getDevice(), tempShaderModule, nullptr);
        std::cerr << "[HeatSystem] Failed to create surface temperature pipeline layout" << std::endl;
        return false;
    }

    VkComputePipelineCreateInfo tempPipelineInfo{};
    tempPipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    tempPipelineInfo.stage = tempShaderStageInfo;
    tempPipelineInfo.layout = pipelineLayout;

    if (vkCreateComputePipelines(vulkanDevice.getDevice(), VK_NULL_HANDLE, 1,
        &tempPipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
        vkDestroyPipelineLayout(vulkanDevice.getDevice(), pipelineLayout, nullptr);
        pipelineLayout = VK_NULL_HANDLE;
        vkDestroyShaderModule(vulkanDevice.getDevice(), tempShaderModule, nullptr);
        std::cerr << "[HeatSystem] Failed to create surface temperature compute pipeline" << std::endl;
        return false;
    }

    vkDestroyShaderModule(vulkanDevice.getDevice(), tempShaderModule, nullptr);

    auto gradientShaderCode = readFile("shaders/heat_surface_gradient_comp.spv");
    VkShaderModule gradientShaderModule = VK_NULL_HANDLE;
    if (createShaderModule(vulkanDevice, gradientShaderCode, gradientShaderModule) != VK_SUCCESS) {
        std::cerr << "[HeatSystem] Failed to create surface gradient compute shader module" << std::endl;
        return false;
    }

    VkPipelineShaderStageCreateInfo gradientShaderStageInfo{};
    gradientShaderStageInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    gradientShaderStageInfo.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    gradientShaderStageInfo.module = gradientShaderModule;
    gradientShaderStageInfo.pName = "main";

    VkPipelineLayoutCreateInfo gradientPipelineLayoutInfo{};
    gradientPipelineLayoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    gradientPipelineLayoutInfo.setLayoutCount = 1;
    gradientPipelineLayoutInfo.pSetLayouts = &gradientDescriptorSetLayout;
    gradientPipelineLayoutInfo.pushConstantRangeCount = 1;
    gradientPipelineLayoutInfo.pPushConstantRanges = &pushConstantRange;

    if (vkCreatePipelineLayout(vulkanDevice.getDevice(), &gradientPipelineLayoutInfo, nullptr,
        &gradientPipelineLayout) != VK_SUCCESS) {
        vkDestroyShaderModule(vulkanDevice.getDevice(), gradientShaderModule, nullptr);
        std::cerr << "[HeatSystem] Failed to create surface gradient pipeline layout" << std::endl;
        return false;
    }

    VkComputePipelineCreateInfo gradientPipelineInfo{};
    gradientPipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    gradientPipelineInfo.stage = gradientShaderStageInfo;
    gradientPipelineInfo.layout = gradientPipelineLayout;

    if (vkCreateComputePipelines(vulkanDevice.getDevice(), VK_NULL_HANDLE, 1,
        &gradientPipelineInfo, nullptr, &gradientPipeline) != VK_SUCCESS) {
        vkDestroyPipelineLayout(vulkanDevice.getDevice(), gradientPipelineLayout, nullptr);
        gradientPipelineLayout = VK_NULL_HANDLE;
        vkDestroyShaderModule(vulkanDevice.getDevice(), gradientShaderModule, nullptr);
        std::cerr << "[HeatSystem] Failed to create surface gradient compute pipeline" << std::endl;
        return false;
    }

    vkDestroyShaderModule(vulkanDevice.getDevice(), gradientShaderModule, nullptr);
    return true;
}

void HeatSystemSurfaceStage::dispatchSurfaceTemperatureUpdates(
    VkCommandBuffer commandBuffer,
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
    bool replayFromHistory,
    bool currentIsB,
    uint32_t currentFrame) const {
    dispatchSurfacePass(commandBuffer, pipeline, pipelineLayout, activeModels, replayFromHistory, currentIsB, false, currentFrame);
}

void HeatSystemSurfaceStage::dispatchSurfaceGradientUpdates(
    VkCommandBuffer commandBuffer,
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
    bool replayFromHistory,
    bool currentIsB,
    uint32_t currentFrame) const {
    dispatchSurfacePass(commandBuffer, gradientPipeline, gradientPipelineLayout, activeModels, replayFromHistory, currentIsB, true, currentFrame);
}

void HeatSystemSurfaceStage::dispatchSurfacePass(
    VkCommandBuffer commandBuffer,
    VkPipeline pipeline,
    VkPipelineLayout layout,
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& activeModels,
    bool replayFromHistory,
    bool currentIsB,
    bool isGradientPass,
    uint32_t currentFrame) const {
    if (pipeline == VK_NULL_HANDLE || layout == VK_NULL_HANDLE) {
        return;
    }

    vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

    heat::HeatModelPushConstant surfacePushConstant{};
    surfacePushConstant.elementCount = 0;
    const bool useB = (currentFrame % 2) == 1;

    for (const auto& [runtimeModelId, heatModel] : activeModels) {
        if (!heatModel || heatModel->getSurfaceVertexCount() == 0) {
            continue;
        }

        VkDescriptorSet set = VK_NULL_HANDLE;
        if (replayFromHistory) {
            set = isGradientPass
                ? heatModel->getSurfaceGradientHistorySet(useB ? 1u : 0u)
                : heatModel->getSurfaceHistoryComputeSet(useB ? 1u : 0u);
        } else if (isGradientPass) {
            set = heatModel->getSurfaceGradientComputeSet(currentIsB);
        } else {
            set = heatModel->getSurfaceComputeSet(currentIsB);
        }

        if (set != VK_NULL_HANDLE) {
            const uint32_t vertexCount = static_cast<uint32_t>(heatModel->getSurfaceVertexCount());
            const uint32_t workGroupCount = (vertexCount + 255) / 256;

            surfacePushConstant.elementCount = vertexCount;
            surfacePushConstant.metersPerUnit = heatModel->getMetersPerWorldUnit();
            vkCmdPushConstants(commandBuffer, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(heat::HeatModelPushConstant), &surfacePushConstant);
            vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
            vkCmdDispatch(commandBuffer, workGroupCount, 1, 1);
        }
    }
}
