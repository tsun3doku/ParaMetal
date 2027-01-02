#include "CFDSystem.hpp"
#include "CFDStreamlineStage.hpp"
#include "../cuda/CudaVulkanDevice.hpp"
#include "../cuda/CudaCheck.cuh"
#include "vulkan/VulkanDevice.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/CommandBufferManager.hpp"

#include <iostream>
#include <algorithm>
#include <cmath>

namespace cfd {

CFDSystem::CFDSystem(
    VulkanDevice& vulkanDevice,
    MemoryAllocator& memoryAllocator,
    CommandPool& commandPool,
    uint32_t maxFramesInFlight,
    SimulationHistoryBudget& playbackBudget)
    : vulkanDevice(vulkanDevice),
      memoryAllocator(memoryAllocator),
      commandPool(commandPool),
      maxFramesInFlight(maxFramesInFlight),
      playback(memoryAllocator, playbackBudget) {
    streamlineStage = std::make_unique<CFDStreamlineStage>(vulkanDevice);
}

CFDSystem::~CFDSystem() {
    cleanup();
}

bool CFDSystem::configure(
    const uint32_t* fragmentOwnerModelIds,
    const glm::dvec3* fragmentCentroidsCuda,
    const double* fragmentVolumesCuda,
    const uint32_t* faceFragmentACuda,
    const uint32_t* faceFragmentBCuda,
    const double* faceAreasCuda,
    const glm::dvec3* faceAreaVectorsCuda,
    const glm::dvec3* faceMomentsCuda,
    const uint8_t* faceTypesCuda,
    const uint32_t* faceBoundaryElementsCuda,
    const uint32_t* boundaryFaceIndicesCuda,
    const uint32_t* faceLoopOffsetsCuda,
    const uint32_t* loopVertexOffsetsCuda,
    const glm::dvec3* loopVerticesCuda,
    const uint32_t* inFragmentToFluid,
    const uint32_t* inFluidToFragment,
    const uint32_t* fragmentFaceOffsetsCuda,
    const uint32_t* fragmentFaceSidesCuda,
    uint32_t fragmentCount,
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    uint32_t boundaryFaceCount,
    uint32_t spaceFragmentCount,
    float kinematicViscosity,
    const glm::vec3& initialVelocity,
    const std::vector<uint32_t>& domainBoundaryTypes,
    const std::vector<glm::vec3>& domainBoundaryVelocities,
    const std::vector<uint32_t>& boundaryConditionByElement,
    uint64_t boundaryMappingHash,
    uint64_t boundaryTypeHash,
    uint64_t boundaryValueHash,
    float fixedTimeStep,
    float targetCourant,
    uint8_t timeScheme,
    uint8_t momentumFlux,
    uint8_t viscosityModel,
    uint8_t reconstructionScheme,
    int pressureIterations,
    float pressureTolerance,
    float simulationDuration) {
    if (fragmentOwnerModelIds == nullptr || fragmentCentroidsCuda == nullptr ||
        fragmentVolumesCuda == nullptr || faceFragmentACuda == nullptr ||
        faceFragmentBCuda == nullptr || faceAreasCuda == nullptr ||
         faceAreaVectorsCuda == nullptr ||
         faceMomentsCuda == nullptr ||
         faceTypesCuda == nullptr ||
        faceBoundaryElementsCuda == nullptr || faceLoopOffsetsCuda == nullptr ||
        loopVertexOffsetsCuda == nullptr || loopVerticesCuda == nullptr ||
        inFragmentToFluid == nullptr ||
        inFluidToFragment == nullptr ||
        fragmentFaceOffsetsCuda == nullptr ||
        fragmentFaceSidesCuda == nullptr ||
        (boundaryFaceCount > 0u && boundaryFaceIndicesCuda == nullptr) ||
        fragmentCount == 0u || faceCount == 0u ||
        loopCount == 0u || loopVertexCount == 0u || spaceFragmentCount == 0u) {
        std::cerr << "[CFDSystem] Invalid CFD fragment geometry input\n";
        return false;
    }
    if (!std::isfinite(targetCourant) || targetCourant <= 0.0f) {
        std::cerr << "[CFDSystem] Invalid target Courant number\n";
        return false;
    }

    const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        std::cerr << "[CFDSystem] Failed to select CUDA device\n";
        return false;
    }

    this->kinematicViscosity = kinematicViscosity;
    this->initialVelocity = initialVelocity;
    this->fixedTimeStep = fixedTimeStep;
    this->targetCourant = targetCourant;
    this->simulationDuration = simulationDuration;

    if (domainBoundaryTypes.size() != domainBoundaryVelocities.size()) {
        std::cerr << "[CFDSystem] Invalid boundary condition table\n";
        return false;
    }
    for (uint32_t type : domainBoundaryTypes) {
        if (type > BoundaryTypePressureOutlet) {
            std::cerr << "[CFDSystem] Invalid boundary condition type\n";
            return false;
        }
    }
    const uint32_t domainConditionCount =
        static_cast<uint32_t>(domainBoundaryTypes.size());
    for (uint32_t condition : boundaryConditionByElement) {
        if (condition >= domainConditionCount) {
            std::cerr << "[CFDSystem] Invalid boundary condition mapping\n";
            return false;
        }
    }
    this->domainBoundaryTypes = domainBoundaryTypes;
    this->domainBoundaryVelocities = domainBoundaryVelocities;
    this->boundaryConditionByElement = boundaryConditionByElement;
    this->boundaryMappingHash = boundaryMappingHash;
    this->boundaryTypeHash = boundaryTypeHash;
    this->boundaryValueHash = boundaryValueHash;
    boundaryConditions = fromFlatArrays(domainBoundaryTypes, domainBoundaryVelocities);
    const uint32_t fluidCount = spaceFragmentCount;
    if (fluidCount == 0u) {
        cleanup();
        return false;
    }

    if (!solver.initialize(vulkanDevice)) {
        std::cerr << "[CFDSystem] Failed to initialize CFDSolver\n";
        cleanup();
        return false;
    }
    if (!solver.configureNumerics(
            timeScheme, momentumFlux, viscosityModel,
            reconstructionScheme)) {
        std::cerr << "[CFDSystem] unsupported CFD numerics\n";
        cleanup();
        return false;
    }
    if (!solver.configurePressureSolver(
            pressureIterations > 0 ? uint32_t(pressureIterations) : 0u,
            pressureTolerance)) {
        std::cerr << "[CFDSystem] invalid pressure solver configuration\n";
        cleanup();
        return false;
    }

    if (!solver.setBoundaryConditions(
            boundaryConditions,
            boundaryMappingHash,
            boundaryTypeHash,
            boundaryValueHash)) {
        std::cerr << "[CFDSystem] failed to upload boundary conditions\n";
        cleanup();
        return false;
    }

    if (!runtime.initialize(vulkanDevice, solver.getCudaDevice(), fluidCount, faceCount, boundaryFaceCount)) {
        std::cerr << "[CFDSystem] Failed to initialize CFDRuntime\n";
        cleanup();
        return false;
    }
    if (!runtime.setBoundaryConditions(
            domainBoundaryTypes,
            domainBoundaryVelocities,
            boundaryConditionByElement,
            boundaryMappingHash,
            boundaryTypeHash,
            boundaryValueHash)) {
        std::cerr << "[CFDSystem] Failed to configure boundary conditions\n";
        cleanup();
        return false;
    }

    fragmentGeometry = {};
    fragmentGeometry.fragmentFaceOffsets = fragmentFaceOffsetsCuda;
    fragmentGeometry.fragmentFaceSides = fragmentFaceSidesCuda;
    fragmentGeometry.faceFragmentA = faceFragmentACuda;
    fragmentGeometry.faceFragmentB = faceFragmentBCuda;
    fragmentGeometry.faceLoopOffsets = faceLoopOffsetsCuda;
    fragmentGeometry.loopVertexOffsets = loopVertexOffsetsCuda;
    fragmentGeometry.loopVertices = reinterpret_cast<const double3*>(loopVerticesCuda);
    fragmentGeometry.faceAreaVectors = reinterpret_cast<const double3*>(faceAreaVectorsCuda);
    if (!runtime.buildTopology(
            fragmentOwnerModelIds,
            fragmentCentroidsCuda,
            fragmentVolumesCuda,
            faceFragmentACuda,
            faceFragmentBCuda,
            faceAreasCuda,
            faceAreaVectorsCuda,
            faceMomentsCuda,
            faceTypesCuda,
            faceBoundaryElementsCuda,
            boundaryFaceIndicesCuda,
            inFragmentToFluid,
            inFluidToFragment,
            fragmentCount,
            faceCount,
            boundaryFaceCount,
            spaceFragmentCount)) {
        std::cerr << "[CFDSystem] Topology build failed" << std::endl;
        cleanup();
        return false;
    }
    if (!solver.buildTopology(
            runtime,
            fragmentCentroidsCuda,
            fragmentVolumesCuda,
            faceFragmentACuda,
            faceAreasCuda,
            faceAreaVectorsCuda,
            faceMomentsCuda,
            faceLoopOffsetsCuda,
            loopVertexOffsetsCuda,
            loopVerticesCuda,
            faceCount,
            loopCount,
            loopVertexCount)) {
        std::cerr << "[CFDSystem] CFDSolver::buildTopology failed\n";
        cleanup();
        return false;
    }

    if (!solver.bindOutput(
            runtime.velocityCuda(),
            runtime.faceFluxCuda(),
            faceCount,
            runtime.boundaryFluxCuda(),
            boundaryFaceCount,
            runtime.velocityGradientsCuda())) {
        std::cerr << "[CFDSystem] CFDSolver::bindOutput failed\n";
        cleanup();
        return false;
    }

    if (!createSyncObjects()) {
        std::cerr << "[CFDSystem] createSyncObjects failed\n";
        cleanup();
        return false;
    }
    
    if (!solver.initializeVelocity(initialVelocity)) {
        std::cerr << "[CFDSystem] CFDSolver::initializeVelocity failed\n";
        cleanup();
        return false;
    }

    std::vector<uint32_t> boundaryTypesHost;
    boundaryTypesHost.reserve(domainBoundaryTypes.size() + 1u);
    for (uint32_t type : domainBoundaryTypes) {
        boundaryTypesHost.push_back(type);
    }
    boundaryTypesHost.push_back(BoundaryTypeNoSlipWall);
    if (!streamlineStage) {
        streamlineStage = std::make_unique<CFDStreamlineStage>(vulkanDevice);
    }
    if (!streamlineStage->buildSeeds(
            runtime,
            solver.getCudaDevice(),
            boundaryFaceIndicesCuda,
            faceFragmentACuda,
            faceBoundaryElementsCuda,
            faceAreasCuda,
            faceAreaVectorsCuda,
            faceMomentsCuda,
            boundaryTypesHost.data(),
            boundaryFaceCount,
            static_cast<uint32_t>(boundaryTypesHost.size()),
            fragmentGeometry)) {
        std::cerr << "[CFDSystem] Streamline seed generation failed\n";
        cleanup();
        return false;
    }
    if (streamlineStage->seedCount() > 0u && !streamlineStage->isValid()) {
        std::cerr << "[CFDSystem] Streamline stage unavailable; streamlines disabled\n";
    }

    const VkDeviceSize positionAlignment = vulkanDevice.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;

    if (outVelocityBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outVelocityBuffer, outVelocityBufferOffset);
        outVelocityBuffer = VK_NULL_HANDLE;
        outVelocityBufferOffset = 0;
    }
    auto [displayBuffer, displayOffset] = memoryAllocator.allocate(
        static_cast<VkDeviceSize>(fluidCount) * sizeof(glm::vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        positionAlignment);
    if (displayBuffer != VK_NULL_HANDLE) {
        outVelocityBuffer = displayBuffer;
        outVelocityBufferOffset = displayOffset;
    } else {
        std::cerr << "[CFDSystem] Failed to allocate display velocity buffer\n";
    }

    if (outGradientBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outGradientBuffer, outGradientBufferOffset);
        outGradientBuffer = VK_NULL_HANDLE;
        outGradientBufferOffset = 0;
    }
    auto [gradBuffer, gradOffset] = memoryAllocator.allocate(
        static_cast<VkDeviceSize>(fluidCount) * 3 * sizeof(glm::vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        positionAlignment);
    if (gradBuffer != VK_NULL_HANDLE) {
        outGradientBuffer = gradBuffer;
        outGradientBufferOffset = gradOffset;
    } else {
        std::cerr << "[CFDSystem] Failed to allocate display gradient buffer\n";
    }

    playbackAllocationFailed = false;

    completedSimulationSteps = 0;
    simulatedTime = 0.0f;
    physicsAccumulator = 0.0f;
    currentDisplayFrame = 0;
    currentReplayFromHistory = false;
    currentHistoryUnavailable = false;
    lastDisplayFrame = 0;
    lastReplayFromHistory = false;
    lastHistoryUnavailable = false;
    needsInitialCapture = true;
    displayDirty = true;
    displayCopyRecorded = false;

    if (computeCommandBuffers.empty()) {
        if (!createComputeCommandBuffers(maxFramesInFlight)) {
            std::cerr << "[CFDSystem] createComputeCommandBuffers failed\n";
            cleanup();
            return false;
        }
    }

    cudaWorkFailed = false;
    initialized = true;
    return true;
}
bool CFDSystem::createSyncObjects() {
    if (cfdReadyVkSemaphore != VK_NULL_HANDLE &&
        cfdVulkanReleaseVkSemaphore != VK_NULL_HANDLE) {
        return true;
    }

    cleanupSyncObjects();

    VkDevice device = vulkanDevice.getDevice();
    if (!cudaVulkan::createTimelineSemaphore(device, cfdReadyVkSemaphore)) {
        std::cerr << "[CFDSystem] Failed to create cfdReadyVkSemaphore\n";
        return false;
    }
    if (!cudaVulkan::importTimelineSemaphoreToCuda(
            device, cfdReadyVkSemaphore, cfdReadyCudaSemaphore)) {
        std::cerr << "[CFDSystem] Failed to import cfdReadyVkSemaphore to CUDA\n";
        return false;
    }
    if (!cudaVulkan::createTimelineSemaphore(device, cfdVulkanReleaseVkSemaphore)) {
        std::cerr << "[CFDSystem] Failed to create cfdVulkanReleaseVkSemaphore\n";
        return false;
    }
    if (!cudaVulkan::importTimelineSemaphoreToCuda(
            device, cfdVulkanReleaseVkSemaphore, cfdVulkanReleaseCudaSemaphore)) {
        std::cerr << "[CFDSystem] Failed to import cfdVulkanReleaseVkSemaphore to CUDA\n";
        return false;
    }

    cfdPublicationCounter = 0;
    completedSimulationSteps = 0;
    cfdPublishedValue = 0;
    cfdVulkanReleaseCounter = 0;
    cfdReleaseWaitValue = 0;
    return true;
}

void CFDSystem::cleanupSyncObjects() {
    if (cfdReadyCudaSemaphore) {
        cudaDestroyExternalSemaphore(cfdReadyCudaSemaphore);
        cfdReadyCudaSemaphore = nullptr;
    }
    if (cfdVulkanReleaseCudaSemaphore) {
        cudaDestroyExternalSemaphore(cfdVulkanReleaseCudaSemaphore);
        cfdVulkanReleaseCudaSemaphore = nullptr;
    }
    cfdReleaseWaitValue = 0;

    VkDevice device = vulkanDevice.getDevice();
    if (device != VK_NULL_HANDLE) {
        if (cfdReadyVkSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, cfdReadyVkSemaphore, nullptr);
            cfdReadyVkSemaphore = VK_NULL_HANDLE;
        }
        if (cfdVulkanReleaseVkSemaphore != VK_NULL_HANDLE) {
            vkDestroySemaphore(device, cfdVulkanReleaseVkSemaphore, nullptr);
            cfdVulkanReleaseVkSemaphore = VK_NULL_HANDLE;
        }
    }
}
bool CFDSystem::createComputeCommandBuffers(uint32_t count) {
    computeCommandBuffers.resize(count);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = commandPool.getHandle();
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = count;

    if (vkAllocateCommandBuffers(vulkanDevice.getDevice(), &allocInfo, computeCommandBuffers.data()) != VK_SUCCESS) {
        computeCommandBuffers.clear();
        return false;
    }
    return true;
}

void CFDSystem::cleanup() {
    solver.cleanup();
    cleanupSyncObjects();
    if (vulkanDevice.getDevice() != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vulkanDevice.getDevice());
    }

    if (!computeCommandBuffers.empty()) {
        vkFreeCommandBuffers(
            vulkanDevice.getDevice(),
            commandPool.getHandle(),
            static_cast<uint32_t>(computeCommandBuffers.size()),
            computeCommandBuffers.data());
        computeCommandBuffers.clear();
    }

    if (outVelocityBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outVelocityBuffer, outVelocityBufferOffset);
        outVelocityBuffer = VK_NULL_HANDLE;
        outVelocityBufferOffset = 0;
    }
    if (outGradientBuffer != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, outGradientBuffer, outGradientBufferOffset);
        outGradientBuffer = VK_NULL_HANDLE;
        outGradientBufferOffset = 0;
    }
    streamlineReadbackRequested = false;
    playback.cleanup();
    if (streamlineStage) {
        streamlineStage->cleanup();
        streamlineStage.reset();
    }
    runtime.cleanup();
    initialized = false;
}

void CFDSystem::releaseWaits() {
    if (!initialized || cfdVulkanReleaseVkSemaphore == VK_NULL_HANDLE || cfdReleaseWaitValue == 0) {
        return;
    }

    uint64_t completed = 0;
    if (vkGetSemaphoreCounterValue(vulkanDevice.getDevice(), cfdVulkanReleaseVkSemaphore, &completed) != VK_SUCCESS) {
        return;
    }
    if (completed >= cfdReleaseWaitValue) {
        cfdReleaseWaitValue = 0;
        return;
    }

    if (cfdVulkanReleaseCounter >= cfdReleaseWaitValue) {
        uint64_t readyCompleted = 0;
        const bool queueCanDeliver =
            cfdPublishedValue == 0 ||
            (cfdReadyVkSemaphore != VK_NULL_HANDLE &&
             vkGetSemaphoreCounterValue(vulkanDevice.getDevice(), cfdReadyVkSemaphore, &readyCompleted) == VK_SUCCESS &&
             readyCompleted >= cfdPublishedValue);
        if (queueCanDeliver) {
            cfdReleaseWaitValue = 0;
            return;
        }
    }

    VkSemaphoreSignalInfo signalInfo{};
    signalInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    signalInfo.semaphore = cfdVulkanReleaseVkSemaphore;
    signalInfo.value = cfdReleaseWaitValue;
    const VkResult signalResult = vkSignalSemaphore(vulkanDevice.getDevice(), &signalInfo);
    if (signalResult != VK_SUCCESS) {
        std::cerr << "[CFDSystem] failed to signal publication release semaphore VkResult=" << static_cast<int>(signalResult) << "\n";
        return;
    }
    cfdReleaseWaitValue = 0;
}
bool CFDSystem::setTargetCourant(float value) {
    if (!std::isfinite(value) || value <= 0.0f) {
        return false;
    }
    targetCourant = value;
    return true;
}

void CFDSystem::setVisualizationGeneration(bool streamlines) {
    if (generateStreamlines == streamlines) {
        return;
    }
    generateStreamlines = streamlines;
    if (streamlines) {
        streamlinesDirty = true;
    }
}

void CFDSystem::requestStreamlineReconstruction() {
    streamlineReadbackRequested = true;
}

bool CFDSystem::resetSimulationState() {
    cfdPublishedValue = 0;
    completedSimulationSteps = 0;
    pendingSubmission = false;
    simulatedTime = 0.0f;
    physicsAccumulator = 0.0f;
    needsInitialCapture = true;
    displayDirty = true;
    displayCopyRecorded = false;
    streamlinesDirty = true;
    streamlineReadbackRequested = false;
    currentDisplayFrame = 0;
    currentReplayFromHistory = false;
    currentHistoryUnavailable = false;
    lastDisplayFrame = 0;
    lastReplayFromHistory = false;
    lastHistoryUnavailable = false;
    playbackAllocationFailed = false;
    if (!initialized) {
        playback.reset();
        cudaWorkFailed = false;
        return true;
    }
    cudaStream_t stream = solver.stream();
    if (stream == nullptr) return false;
    if (!waitForPublicationRelease(stream)) {
        std::cerr << "[CFDSystem] failed to wait for publication release\n";
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream),
            "sync CUDA stream before reset")) {
        return false;
    }
    playback.reset();
    if (!solver.setBoundaryConditions(
            boundaryConditions,
            boundaryMappingHash,
            boundaryTypeHash,
            boundaryValueHash)) {
        std::cerr << "[CFDSystem] failed to upload boundary conditions\n";
        return false;
    }
    if (!solver.initializeVelocity(initialVelocity)) {
        std::cerr << "[CFDSystem] failed to initialize velocity\n";
        return false;
    }
    cudaWorkFailed = false;
    return true;
}
uint32_t CFDSystem::computeTimelineFrameCount() const {
    if (simulationDuration <= 0.0f || fixedTimeStep <= 0.0f) {
        return 0;
    }
    return std::max(1u, static_cast<uint32_t>(std::ceil(simulationDuration / fixedTimeStep)));
}

bool CFDSystem::hasTimelineMetadata() const {
    return getSimNodeState() != SimNodeState::Inactive && simulationDuration > 0.0f;
}

uint32_t CFDSystem::getTimelineFrameCount() const {
    return computeTimelineFrameCount();
}

uint32_t CFDSystem::getSimulationAvailableFrame() const {
    return static_cast<uint32_t>(
        std::min<uint64_t>(completedSimulationSteps, computeTimelineFrameCount()));
}

void CFDSystem::updateDisplayFrameState(const SimTickContext& context) {
    currentDisplayFrame = context.currentFrame;
    const uint32_t recordedFrames = playback.getRecordedFrameCount();
    const uint32_t availableFrame = getSimulationAvailableFrame();
    const bool historicalRequested = context.playing || !context.followLive;
    const bool historyFrameAvailable = playback.isValid() && currentDisplayFrame < recordedFrames;
    const bool simulationCompleted = simulatedTime >= simulationDuration;
    currentReplayFromHistory = historicalRequested && historyFrameAvailable;
    currentHistoryUnavailable =
        historicalRequested && !historyFrameAvailable &&
        (!context.playing || simulationCompleted);

    if (currentHistoryUnavailable && !lastHistoryUnavailable) {
        std::cerr << "[CFDSystem] Historical frame " << currentDisplayFrame
                  << " unavailable (recordedFrames=" << recordedFrames
                  << ", availableFrame=" << availableFrame
                  << ", playbackValid=" << playback.isValid() << ")" << std::endl;
    }

    const bool replayChanged = currentReplayFromHistory != lastReplayFromHistory;
    const bool unavailableChanged = currentHistoryUnavailable != lastHistoryUnavailable;
    const bool frameChanged = currentReplayFromHistory && currentDisplayFrame != lastDisplayFrame;
    if (replayChanged || unavailableChanged || frameChanged) {
        displayDirty = true;
    }

    lastReplayFromHistory = currentReplayFromHistory;
    lastHistoryUnavailable = currentHistoryUnavailable;
    lastDisplayFrame = currentDisplayFrame;
}

bool CFDSystem::initializePlayback() {
    const uint32_t fluidNodeCount = runtime.getFluidNodeCount();
    const uint32_t requestedFrames = computeHistoryFrameCapacity();
    const bool initializedPlayback = playback.initialize(
        fluidNodeCount,
        requestedFrames,
        maxFramesInFlight);
    if (!initializedPlayback) {
        std::cerr << "[CFDSystem] Velocity history playback unavailable"
                  << " (nodeCount=" << fluidNodeCount
                  << ", requestedFrames=" << requestedFrames << ")\n";
    }
    return initializedPlayback;
}

bool CFDSystem::waitForPublicationRelease(cudaStream_t stream) {
    if (cfdReleaseWaitValue == 0u) return true;
    if (cfdVulkanReleaseCudaSemaphore == nullptr) return false;
    cudaExternalSemaphoreWaitParams waitParams{};
    waitParams.params.fence.value = cfdReleaseWaitValue;
    if (!cudaUtils::cudaCheck(
            cudaWaitExternalSemaphoresAsync(
                &cfdVulkanReleaseCudaSemaphore, &waitParams, 1u, stream),
            "wait Vulkan publication release")) {
        return false;
    }
    cfdReleaseWaitValue = 0u;
    return true;
}
bool CFDSystem::captureHistoryFrame(cudaStream_t stream) {
    if (!playback.isValid()) {
        return true;
    }

    return playback.recordFrame(
        reinterpret_cast<const float4*>(runtime.velocityCuda()),
        stream);
}

bool CFDSystem::updateStreamlines(cudaStream_t stream) {
    const float4* velocity = reinterpret_cast<const float4*>(runtime.velocityCuda());
    const float4* gradients = runtime.velocityGradientsCuda();
    if (currentHistoryUnavailable) {
        velocity = nullptr;
        gradients = nullptr;
    } else if (currentReplayFromHistory) {
        velocity = playback.uploadFrameCuda(
            currentDisplayFrame,
            stream);

        if (velocity == nullptr) {
            return false;
        }

        gradients = nullptr;
    }

    if (velocity == nullptr) {
        if (!streamlineStage->clearOutput(stream)) {
            return false;
        }
    } else {
        cfd::CFDStreamlineLaunch input{};
        input.geometry = fragmentGeometry;
        input.fragmentToFluid = runtime.fragmentToFluidCuda();
        input.seeds = streamlineStage->seedPositions();
        input.seedFragments = streamlineStage->seedFragments();
        input.velocity = velocity;
        input.gradients = gradients;
        input.centroids = reinterpret_cast<const float4*>(runtime.cellCentroidsCuda());
        input.seedCount = streamlineStage->seedCount();
        input.fluidNodeCount = runtime.getFluidNodeCount();
        input.maxSegmentsPerLine = CFDStreamlineStage::MaxSegmentsPerLine;
        input.stepLength = streamlineStage->stepLength();
        if (!streamlineStage->launch(input, stream)) {
            return false;
        }
    }

    streamlinesDirty = false;
    streamlineReadbackRequested = false;
    return true;
}

bool CFDSystem::signalPublication(cudaStream_t stream) {
    if (cfdReadyCudaSemaphore == nullptr) return false;
    const uint64_t publicationValue = cfdPublicationCounter + 1u;
    cudaExternalSemaphoreSignalParams signalParams{};
    signalParams.params.fence.value = publicationValue;
    if (!cudaUtils::cudaCheck(
            cudaSignalExternalSemaphoresAsync(
                &cfdReadyCudaSemaphore, &signalParams, 1u, stream),
            "signal CUDA publication ready")) {
        return false;
    }
    cfdPublicationCounter = publicationValue;
    cfdPublishedValue = publicationValue;
    pendingSubmission = true;
    return true;
}

void CFDSystem::failCudaWork(const char* operation, bool playing) {
    std::cerr << "[CFDSystem] " << operation << " failed.\n";
    cudaWorkFailed = true;
    pendingSubmission = false;
    displayDirty = false;
    displayCopyRecorded = false;
    cfdPublishedValue = 0u;
    updateLifecycleState(false, false, playing);
}

void CFDSystem::update(const SimTickContext& context) {
    if (context.resetEpoch != processedResetEpoch) {
        processedResetEpoch = context.resetEpoch;
        resetLifecycleState();
        if (!resetSimulationState()) {
            failCudaWork("reset simulation state", context.playing);
            return;
        }
    }

    const bool inputsValid = initialized && runtime.getFluidNodeCount() > 0 && !solver.hasFailed() && !cudaWorkFailed;
    const bool completed = inputsValid && simulationDuration > 0.0f && simulatedTime >= simulationDuration;
    updateLifecycleState(inputsValid, completed, context.playing);

    if (playback.isValid() &&
        !cudaWorkFailed &&
        !playback.pollCompletedTransfers()) {
        failCudaWork("complete history recording", context.playing);
        return;
    }

    updateDisplayFrameState(context);

    if (pendingSubmission || !inputsValid) return;

    streamlinesDirty |= displayDirty;

    if (streamlineReadbackRequested &&
        !streamlinesDirty &&
        !currentHistoryUnavailable) {
        streamlineReadbackRequested = false;
    }

    const bool canAdvance =
        getSimNodeState() == SimNodeState::Running &&
        context.playing &&
        simulatedTime < simulationDuration;

    if (canAdvance) {
        physicsAccumulator = std::min(physicsAccumulator + context.deltaSeconds, fixedTimeStep);
    } else {
        physicsAccumulator = 0.0f;
    }

    const bool stepDue = canAdvance && physicsAccumulator >= fixedTimeStep;
    const bool initialCapture = needsInitialCapture;
    const bool streamlinesRequested =(generateStreamlines || streamlineReadbackRequested) && streamlineStage && streamlineStage->isValid();
    const bool requiresCudaWork =initialCapture || stepDue || (streamlinesRequested && streamlinesDirty);

    if (!requiresCudaWork) return;

    cudaStream_t stream = solver.stream();

    if (stream == nullptr ||
        !waitForPublicationRelease(stream)) {
        failCudaWork("acquire publication release", context.playing);
        return;
    }

    if (initialCapture) {
        if (!playback.isValid() && !playbackAllocationFailed) {
            playbackAllocationFailed = !initializePlayback();
        }

        if (!captureHistoryFrame(stream)) {
            failCudaWork("capture initial history", context.playing);
            return;
        }

        needsInitialCapture = false;
    }

    if (stepDue) {
        const auto outcome = solver.stepCfd(
            kinematicViscosity,
            fixedTimeStep,
            targetCourant);

        if (outcome != CFDSolver::StepOutcome::Completed) {
            failCudaWork("CFD step", context.playing);
            return;
        }

        ++completedSimulationSteps;

        simulatedTime = std::min(simulationDuration, static_cast<float>(completedSimulationSteps) * fixedTimeStep);

        physicsAccumulator = std::max(0.0f, physicsAccumulator - fixedTimeStep);

        if (!captureHistoryFrame(stream)) {
            failCudaWork("capture velocity history", context.playing);
            return;
        }
    }

    if (initialCapture || stepDue) {
        if (playback.isValid() &&
            !playback.pollCompletedTransfers()) {
            failCudaWork(
                "complete history recording",
                context.playing);
            return;
        }

        updateDisplayFrameState(context);
    }

    if (stepDue &&
        !currentReplayFromHistory &&
        !currentHistoryUnavailable) {
        displayDirty = true;
    }

    streamlinesDirty |= displayDirty;

    if (streamlinesRequested && streamlinesDirty) {
        if (!updateStreamlines(stream)) {
            failCudaWork("update streamlines", context.playing);
            return;
        }
    }

    if (!signalPublication(stream)) {
        failCudaWork("signal publication", context.playing);
    }
}

bool CFDSystem::isSubmissionReady() const {
    return initialized &&
        runtime.getFluidNodeCount() > 0 &&
        !solver.hasFailed() &&
        !cudaWorkFailed &&
        !computeCommandBuffers.empty();
}

uint64_t CFDSystem::completedStepCount() const {
    return completedSimulationSteps;
}

void CFDSystem::recordComputeCommands(VkCommandBuffer commandBuffer, uint32_t currentFrame) {
    displayCopyRecorded = false;

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        return;
    }

    VkBufferMemoryBarrier barriers[4]{};
    uint32_t barrierCount = 0;

    if (runtime.velocityBuffer() != VK_NULL_HANDLE) {
        auto& b = barriers[barrierCount++];
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        b.buffer = runtime.velocityBuffer();
        b.offset = 0;
        b.size = runtime.getFluidNodeCount() * sizeof(glm::vec4);
    }
    if (runtime.faceFluxBuffer() != VK_NULL_HANDLE && runtime.getGlobalFaceCount() > 0) {
        auto& b = barriers[barrierCount++];
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        b.buffer = runtime.faceFluxBuffer();
        b.offset = 0;
        b.size = runtime.getGlobalFaceCount() * sizeof(float);
    }
    if (runtime.boundaryFluxBuffer() != VK_NULL_HANDLE && runtime.getGlobalBoundaryFaceCount() > 0) {
        auto& b = barriers[barrierCount++];
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        b.buffer = runtime.boundaryFluxBuffer();
        b.offset = 0;
        b.size = runtime.getGlobalBoundaryFaceCount() * sizeof(float);
    }
    if (runtime.velocityGradientsBuffer() != VK_NULL_HANDLE && runtime.getFluidNodeCount() > 0) {
        auto& b = barriers[barrierCount++];
        b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        b.buffer = runtime.velocityGradientsBuffer();
        b.offset = 0;
        b.size = static_cast<VkDeviceSize>(runtime.getFluidNodeCount()) * 3 * sizeof(glm::vec4);
    }

    if (barrierCount > 0) {
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
            0,
            0, nullptr,
            barrierCount, barriers,
            0, nullptr);
    }

    bool displayCopyRecordedNow = false;

    if (hasDispatchableComputeWork()) {
        const VkBuffer liveVelocity = runtime.velocityBuffer();
        const VkDeviceSize velocityBytes = static_cast<VkDeviceSize>(runtime.getFluidNodeCount()) * sizeof(glm::vec4);

        if (displayDirty && outVelocityBuffer != VK_NULL_HANDLE) {
            VkBuffer sourceBuffer = liveVelocity;
            VkDeviceSize sourceOffset = 0;
            if (currentHistoryUnavailable) {
                sourceBuffer = VK_NULL_HANDLE;
            } else if (currentReplayFromHistory) {
                if (!playback.stageFrameVulkan(
                        currentDisplayFrame,
                        currentFrame,
                        sourceBuffer,
                        sourceOffset)) {
                    sourceBuffer = VK_NULL_HANDLE;
                }
            }

            if (currentHistoryUnavailable || sourceBuffer != VK_NULL_HANDLE) {
                const VkDeviceSize gradientBytes =
                    static_cast<VkDeviceSize>(runtime.getFluidNodeCount()) * 3 * sizeof(glm::vec4);
                if (currentHistoryUnavailable) {
                    vkCmdFillBuffer(commandBuffer, outVelocityBuffer, outVelocityBufferOffset, velocityBytes, 0u);
                    if (outGradientBuffer != VK_NULL_HANDLE) {
                        vkCmdFillBuffer(commandBuffer, outGradientBuffer, outGradientBufferOffset, gradientBytes, 0u);
                    }
                } else {
                    VkBufferCopy displayRegion{};
                    displayRegion.srcOffset = sourceOffset;
                    displayRegion.dstOffset = outVelocityBufferOffset;
                    displayRegion.size = velocityBytes;
                    vkCmdCopyBuffer(commandBuffer, sourceBuffer, outVelocityBuffer, 1, &displayRegion);

                    if (outGradientBuffer != VK_NULL_HANDLE && runtime.velocityGradientsBuffer() != VK_NULL_HANDLE) {
                        if (currentReplayFromHistory) {
                            vkCmdFillBuffer(commandBuffer, outGradientBuffer, outGradientBufferOffset, gradientBytes, 0u);
                        } else {
                            VkBufferCopy gradientRegion{};
                            gradientRegion.srcOffset = 0;
                            gradientRegion.dstOffset = outGradientBufferOffset;
                            gradientRegion.size = gradientBytes;
                            vkCmdCopyBuffer(commandBuffer, runtime.velocityGradientsBuffer(), outGradientBuffer, 1, &gradientRegion);
                        }
                    }
                }

                VkBufferMemoryBarrier displayBarriers[2]{};
                displayBarriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                displayBarriers[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                displayBarriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                displayBarriers[0].buffer = outVelocityBuffer;
                displayBarriers[0].offset = outVelocityBufferOffset;
                displayBarriers[0].size = velocityBytes;

                uint32_t numDisplayBarriers = 1;
                if (outGradientBuffer != VK_NULL_HANDLE) {
                    displayBarriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    displayBarriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    displayBarriers[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    displayBarriers[1].buffer = outGradientBuffer;
                    displayBarriers[1].offset = outGradientBufferOffset;
                    displayBarriers[1].size = gradientBytes;
                    numDisplayBarriers = 2;
                }

                vkCmdPipelineBarrier(
                    commandBuffer,
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                    0,
                    0, nullptr,
                    numDisplayBarriers, displayBarriers,
                    0, nullptr);
                displayCopyRecordedNow = true;
            }
        }
    }

    if (vkEndCommandBuffer(commandBuffer) == VK_SUCCESS) {
        if (displayCopyRecordedNow) {
            displayCopyRecorded = true;
        }
    }
}

VkBuffer CFDSystem::streamlineVertexBuffer() const {
    return streamlineStage ? streamlineStage->vertexBuffer() : VK_NULL_HANDLE;
}

VkDeviceSize CFDSystem::streamlineVertexBufferOffset() const {
    return streamlineStage ? streamlineStage->vertexBufferOffset() : 0;
}

uint32_t CFDSystem::streamlineVertexCount() const {
    return streamlineStage ? streamlineStage->vertexCount() : 0;
}

bool CFDSystem::readStreamlinePolylines(
    std::vector<mesh::Polyline>& polylines,
    std::string& outError) {
    polylines.clear();
    outError.clear();
    if (solver.stream() != nullptr &&
        !cudaUtils::cudaCheck(cudaStreamSynchronize(solver.stream()), "sync streamline readback")) {
        outError = "Failed to synchronize CFD streamlines";
        return false;
    }
    if (!streamlineStage || !streamlineStage->isValid()) {
        outError = "CFD streamline stage is unavailable";
        return false;
    }
    const uint32_t vertexCount = streamlineVertexCount();
    if (vertexCount == 0) {
        outError = "CFD streamline buffer is empty";
        return false;
    }

    std::vector<glm::vec4> vertices(vertexCount);
    if (downloadDeviceBuffer(
            memoryAllocator,
            commandPool,
            streamlineStage->vertexBuffer(),
            streamlineStage->vertexBufferOffset(),
            sizeof(glm::vec4) * vertexCount,
            vertices.data()) != VK_SUCCESS) {
        outError = "Failed to read back CFD streamlines";
        return false;
    }

    const uint32_t segmentCount = CFDStreamlineStage::MaxSegmentsPerLine;
    const uint32_t lineCount = vertexCount / (segmentCount * 2u);
    polylines.reserve(lineCount);
    for (uint32_t line = 0; line < lineCount; ++line) {
        const size_t base = static_cast<size_t>(line) * segmentCount * 2u;
        mesh::Polyline polyline;
        polyline.points.push_back(glm::vec3(vertices[base]));
        for (uint32_t segment = 0; segment < segmentCount; ++segment) {
            const glm::vec4& start = vertices[base + 2u * segment];
            const glm::vec4& end = vertices[base + 2u * segment + 1u];
            if (!(start.w > 0.0f) && !(end.w > 0.0f)) break;
            const glm::vec3 position(end);
            if (position != polyline.points.back()) polyline.points.push_back(position);
        }
        if (polyline.points.size() >= 2) polylines.push_back(std::move(polyline));
    }
    if (polylines.empty()) {
        outError = "CFD streamlines have no geometry";
        return false;
    }
    return true;
}

ComputePass::Synchronization CFDSystem::getSynchronization() const {
    ComputePass::Synchronization sync{};
    if (cfdPublishedValue > 0 && cfdReadyVkSemaphore != VK_NULL_HANDLE) {
        sync.addWait(cfdReadyVkSemaphore, cfdPublishedValue, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    return sync;
}

} // namespace cfd



