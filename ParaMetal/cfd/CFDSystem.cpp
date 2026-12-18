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
    uint32_t maxFramesInFlight)
    : vulkanDevice(vulkanDevice),
      memoryAllocator(memoryAllocator),
      commandPool(commandPool),
      maxFramesInFlight(maxFramesInFlight) {
    streamlineStage = std::make_unique<CFDStreamlineStage>(vulkanDevice, memoryAllocator, commandPool, maxFramesInFlight);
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
    const double* faceAreasACuda,
    const double* faceAreasBCuda,
    const glm::dvec3* faceAreaVectorsACuda,
    const glm::dvec3* faceAreaVectorsBCuda,
    const glm::dvec3* faceMomentsACuda,
    const glm::dvec3* faceMomentsBCuda,
    const uint8_t* faceTypesCuda,
    const uint32_t* faceDomainFacesCuda,
    const uint32_t* boundaryFaceIndicesCuda,
    const uint32_t* faceLoopOffsetsCuda,
    const uint32_t* loopVertexOffsetsCuda,
    const glm::dvec3* loopVerticesCuda,
    const uint32_t* seedToSpaceIndexCuda,
    const uint32_t* spaceToFragmentIndexCuda,
    uint32_t fragmentCount,
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    uint32_t boundaryFaceCount,
    uint32_t seedCount,
    uint32_t spaceFragmentCount,
    bool hasUniqueSeedToSpaceMapping,
    VkBuffer seedIdGridBuffer,
    VkDeviceSize seedIdGridBufferOffset,
    float kinematicViscosity,
    const glm::vec3& initialVelocity,
    const uint32_t* domainBoundaryTypes,
    const glm::vec3* domainBoundaryVelocities,
    float fixedTimeStep,
    float targetCourant,
    uint8_t timeScheme,
    uint8_t momentumFlux,
    uint8_t viscosityModel,
    uint8_t reconstructionScheme,
    int pressureIterations,
    float pressureTolerance,
    float simulationDuration,
    const glm::vec3& domainMin,
    const glm::vec3& domainMax,
    const glm::vec3& volumeGridMin,
    const glm::ivec3& volumeGridDim,
    float volumeGridCellSize) {
    if (!hasUniqueSeedToSpaceMapping || seedToSpaceIndexCuda == nullptr ||
        spaceToFragmentIndexCuda == nullptr || fragmentCount == 0 || faceCount == 0 ||
        seedCount == 0 || spaceFragmentCount == 0) {
        std::cerr << "[CFDSystem] Invalid seed-to-Space mapping input\n";
        return false;
    }

    const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
        std::cerr << "[CFDSystem] Failed to select CUDA device\n";
        return false;
    }

    (void)fragmentVolumesCuda;
    (void)faceFragmentACuda;
    (void)faceAreasACuda;
    (void)faceAreaVectorsACuda;
    (void)faceMomentsACuda;
    (void)faceDomainFacesCuda;

    this->seedIdGridBuffer = seedIdGridBuffer;
    this->seedIdGridBufferOffset = seedIdGridBufferOffset;
    this->kinematicViscosity = kinematicViscosity;
    this->initialVelocity = initialVelocity;
    this->fixedTimeStep = fixedTimeStep;
    this->targetCourant = targetCourant;
    this->simulationDuration = simulationDuration;

    if (domainBoundaryTypes && domainBoundaryVelocities) {
        boundaryConditions = fromFlatArrays(domainBoundaryTypes, domainBoundaryVelocities);
    } else {
        boundaryConditions = createDefaultDomainBoundaries(initialVelocity);
    }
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

    if (!solver.setBoundaryConditions(boundaryConditions)) {
        std::cerr << "[CFDSystem] failed to upload boundary conditions\n";
        cleanup();
        return false;
    }

    if (!runtime.initialize(vulkanDevice, solver.getCudaDevice(), fluidCount, faceCount, boundaryFaceCount)) {
        std::cerr << "[CFDSystem] Failed to initialize CFDRuntime\n";
        cleanup();
        return false;
    }

    if (!runtime.buildTopology(
            fragmentOwnerModelIds,
            fragmentCentroidsCuda,
            fragmentVolumesCuda,
            faceFragmentACuda,
            faceFragmentBCuda,
            faceAreasACuda,
            faceAreasBCuda,
            faceAreaVectorsACuda,
            faceAreaVectorsBCuda,
            faceMomentsACuda,
            faceMomentsBCuda,
            faceTypesCuda,
            faceDomainFacesCuda,
            boundaryFaceIndicesCuda,
            spaceToFragmentIndexCuda,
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
            faceAreasACuda,
            faceAreasBCuda,
            faceAreaVectorsACuda,
            faceAreaVectorsBCuda,
            faceMomentsACuda,
            faceMomentsBCuda,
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

    solver.bindCompletionSemaphore(cfdReadyCudaSemaphore);
    solver.bindReleaseSemaphore(cfdVulkanReleaseCudaSemaphore);

    if (!solver.initializeVelocity(initialVelocity)) {
        std::cerr << "[CFDSystem] CFDSolver::initializeVelocity failed\n";
        cleanup();
        return false;
    }

    uint32_t boundaryTypesHost[DomainBoundaryCount];
    for (uint32_t i = 0; i < DomainBoundaryCount; ++i) {
        boundaryTypesHost[i] = static_cast<uint32_t>(boundaryConditions[i].type);
    }
    constexpr VkBufferUsageFlags streamlineSeedUsage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    uint32_t streamlineSeedCount = 0;
    VkBuffer streamlineSeedBuffer = VK_NULL_HANDLE;
    glm::vec4* deviceStreamlineSeeds = nullptr;
    streamlineSeedCuda.cleanup();
    streamlineSeedExternal.cleanup();
    if (boundaryFaceCount > 0u) {
        if (!streamlineSeedExternal.initialize(
                vulkanDevice,
                VkDeviceSize(boundaryFaceCount) * sizeof(glm::vec4),
                streamlineSeedUsage) ||
            !streamlineSeedCuda.ensureMapped(streamlineSeedExternal, solver.getCudaDevice())) {
            std::cerr << "[CFDSystem] Failed to allocate streamline seed buffer\n";
            cleanup();
            return false;
        }
        deviceStreamlineSeeds = reinterpret_cast<glm::vec4*>(streamlineSeedCuda.getPointer());
        streamlineSeedBuffer = streamlineSeedExternal.getBuffer();
    }
    if (!runtime.buildStreamlineSeeds(
            boundaryFaceIndicesCuda,
            faceFragmentACuda,
            faceDomainFacesCuda,
            faceAreasACuda,
            faceAreaVectorsACuda,
            faceMomentsACuda,
            boundaryTypesHost,
            boundaryFaceCount,
            DomainBoundaryCount,
            deviceStreamlineSeeds,
            boundaryFaceCount,
            streamlineSeedCount,
            streamlineStepLength,
            nullptr) ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(nullptr), "sync streamline seeds")) {
        std::cerr << "[CFDSystem] Streamline seed generation failed\n";
        cleanup();
        return false;
    }
    if (!uploadFluidField(
            seedToSpaceIndexCuda,
            spaceToFragmentIndexCuda,
            seedCount,
            spaceFragmentCount)) {
        std::cerr << "[CFDSystem] Fluid field publication failed\n";
        cleanup();
        return false;
    }
    if (!streamlineStage) {
        streamlineStage = std::make_unique<CFDStreamlineStage>(
            vulkanDevice, memoryAllocator, commandPool, maxFramesInFlight);
    }
    if (streamlineSeedCount == 0u || streamlineSeedBuffer == VK_NULL_HANDLE) {
        streamlineStage->cleanup();
    } else if (!streamlineStage->initialize(
            domainMin,
            domainMax,
            volumeGridMin,
            volumeGridDim,
            volumeGridCellSize,
            streamlineSeedBuffer,
            0,
            streamlineSeedCount,
            seedToFluidNodeBuffer,
            seedToFluidNodeBufferOffset,
            seedToFluidNodeCount,
            fluidCentroidBuffer,
            fluidCentroidBufferOffset)) {
        std::cerr << "[CFDSystem] Streamline stage unavailable; streamlines disabled\n";
    }

    const VkDeviceSize positionAlignment =
        vulkanDevice.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;

    if (displayVelocityBufferHandle != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, displayVelocityBufferHandle, displayVelocityOffset);
        displayVelocityBufferHandle = VK_NULL_HANDLE;
        displayVelocityOffset = 0;
    }
    auto [displayBuffer, displayOffset] = memoryAllocator.allocate(
        static_cast<VkDeviceSize>(fluidCount) * sizeof(glm::vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        positionAlignment);
    if (displayBuffer != VK_NULL_HANDLE) {
        displayVelocityBufferHandle = displayBuffer;
        displayVelocityOffset = displayOffset;
    } else {
        std::cerr << "[CFDSystem] Failed to allocate display velocity buffer\n";
    }

    if (displayGradientBufferHandle != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, displayGradientBufferHandle, displayGradientOffset);
        displayGradientBufferHandle = VK_NULL_HANDLE;
        displayGradientOffset = 0;
    }
    auto [gradBuffer, gradOffset] = memoryAllocator.allocate(
        static_cast<VkDeviceSize>(fluidCount) * 3 * sizeof(glm::vec4),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
        positionAlignment);
    if (gradBuffer != VK_NULL_HANDLE) {
        displayGradientBufferHandle = gradBuffer;
        displayGradientOffset = gradOffset;
    } else {
        std::cerr << "[CFDSystem] Failed to allocate display gradient buffer\n";
    }

    const uint32_t requestedPlaybackFrames = computeHistoryFrameCapacity();
    const VkDeviceSize playbackAlignment = vulkanDevice.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;
    const VkDeviceSize rawPlaybackStride = static_cast<VkDeviceSize>(fluidCount) * sizeof(glm::vec4);
    const VkDeviceSize playbackStride = (rawPlaybackStride + playbackAlignment - 1u) & ~(playbackAlignment - 1u);
    const size_t playbackReserveBytes = size_t(512u) * 1024u * 1024u;
    size_t playbackFreeBytes = 0u;
    size_t cudaTotalBytes = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemGetInfo(&playbackFreeBytes, &cudaTotalBytes),
            "query free device memory")) {
        playbackFreeBytes = 0u;
    }
    const size_t playbackAvailableBytes =
        playbackFreeBytes > playbackReserveBytes
            ? playbackFreeBytes - playbackReserveBytes
            : 0u;
    playbackCapacity = playbackStride > 0u
        ? static_cast<uint32_t>(
              std::min<uint64_t>(
                  requestedPlaybackFrames,
                  static_cast<uint64_t>(playbackAvailableBytes) /
                      static_cast<uint64_t>(playbackStride)))
        : 0u;
    playbackAllocationFailed = false;

    simulatedTime = 0.0f;
    physicsAccumulator = 0.0f;
    currentDisplayFrame = 0;
    currentReplayFromHistory = false;
    lastDisplayFrame = 0;
    lastReplayFromHistory = false;
    needsInitialCapture = true;
    displayDirty = true;

    if (computeCommandBuffers.empty()) {
        if (!createComputeCommandBuffers(maxFramesInFlight)) {
            std::cerr << "[CFDSystem] createComputeCommandBuffers failed\n";
            cleanup();
            return false;
        }
    }

    initialized = true;
    return true;
}
bool CFDSystem::createSyncObjects() {
    if (cfdReadyVkSemaphore != VK_NULL_HANDLE && cfdVulkanReleaseVkSemaphore != VK_NULL_HANDLE) {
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

    cfdReadyCounter = 0;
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
    solver.bindCompletionSemaphore(nullptr);
    solver.bindReleaseSemaphore(nullptr);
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
    cleanupSyncObjects();

    if (!computeCommandBuffers.empty()) {
        vkFreeCommandBuffers(
            vulkanDevice.getDevice(),
            commandPool.getHandle(),
            static_cast<uint32_t>(computeCommandBuffers.size()),
            computeCommandBuffers.data());
        computeCommandBuffers.clear();
    }

    if (displayVelocityBufferHandle != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, displayVelocityBufferHandle, displayVelocityOffset);
        displayVelocityBufferHandle = VK_NULL_HANDLE;
        displayVelocityOffset = 0;
    }
    if (displayGradientBufferHandle != VK_NULL_HANDLE) {
        freeBuffer(memoryAllocator, displayGradientBufferHandle, displayGradientOffset);
        displayGradientBufferHandle = VK_NULL_HANDLE;
        displayGradientOffset = 0;
    }
    streamlineSeedCuda.cleanup();
    streamlineSeedExternal.cleanup();
    seedToFluidNodeCuda.cleanup();
    seedToFluidNodeExternal.cleanup();
    seedToFluidNodeBuffer = VK_NULL_HANDLE;
    seedToFluidNodeBufferOffset = 0;
    seedToFluidNodeCount = 0;
    fluidCentroidCuda.cleanup();
    fluidCentroidExternal.cleanup();
    fluidCentroidBuffer = VK_NULL_HANDLE;
    fluidCentroidBufferOffset = 0;
    playback.cleanup();
    if (streamlineStage) {
        streamlineStage->cleanup();
        streamlineStage.reset();
    }
    streamlineStepLength = 0.0f;
    seedIdGridBuffer = VK_NULL_HANDLE;
    seedIdGridBufferOffset = 0;

    solver.cleanup();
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
    vkSignalSemaphore(vulkanDevice.getDevice(), &signalInfo);
    cfdReleaseWaitValue = 0;
}

bool CFDSystem::resetSimulationState(uint64_t releaseWaitValue) {
    cfdPublishedValue = 0;
    pendingSubmission = false;
    simulatedTime = 0.0f;
    physicsAccumulator = 0.0f;
    needsInitialCapture = true;
    displayDirty = true;
    playback.reset();
    playbackAllocationFailed = false;
    if (!initialized) return true;
    if (!solver.waitForRelease(releaseWaitValue)) {
        std::cerr << "[CFDSystem] failed to wait for publication release\n";
        return false;
    }
    cfdReleaseWaitValue = 0;
    if (!solver.setBoundaryConditions(boundaryConditions)) {
        std::cerr << "[CFDSystem] failed to upload boundary conditions\n";
        return false;
    }
    if (!solver.initializeVelocity(initialVelocity)) {
        std::cerr << "[CFDSystem] failed to initialize velocity\n";
        return false;
    }
    return true;
}

uint32_t CFDSystem::computeTimelineFrameCount() const {
    if (simulationDuration <= 0.0f || fixedTimeStep <= 0.0f) {
        return 0;
    }
    return std::max(1u, static_cast<uint32_t>(std::ceil(simulationDuration / fixedTimeStep)));
}

bool CFDSystem::hasTimelineMetadata() const {
    return getSimNodeState() != SimNodeState::Inactive && simulationDuration > 0.0f && playback.isValid();
}

uint32_t CFDSystem::getTimelineFrameCount() const {
    return computeTimelineFrameCount();
}

uint32_t CFDSystem::getPlaybackAvailableFrame() const {
    const uint32_t recordedFrames = playback.getRecordedFrameCount();
    if (recordedFrames == 0) {
        return 0;
    }
    return std::min(recordedFrames - 1u, computeTimelineFrameCount());
}

bool CFDSystem::uploadFluidField(
    const uint32_t* seedToSpaceIndex,
    const uint32_t* spaceToFragmentIndex,
    uint32_t seedCount,
    uint32_t spaceFragmentCount) {
    seedToFluidNodeCuda.cleanup();
    seedToFluidNodeExternal.cleanup();
    seedToFluidNodeBuffer = VK_NULL_HANDLE;
    seedToFluidNodeBufferOffset = 0;
    seedToFluidNodeCount = 0;
    fluidCentroidCuda.cleanup();
    fluidCentroidExternal.cleanup();
    fluidCentroidBuffer = VK_NULL_HANDLE;
    fluidCentroidBufferOffset = 0;

    constexpr VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;

    if (seedCount > 0u) {
        if (!seedToSpaceIndex || !spaceToFragmentIndex ||
            !seedToFluidNodeExternal.initialize(vulkanDevice, VkDeviceSize(seedCount) * sizeof(uint32_t), usage) ||
            !seedToFluidNodeCuda.ensureMapped(seedToFluidNodeExternal, solver.getCudaDevice())) {
            std::cerr << "[CFDSystem] Failed to allocate seedToFluidNode buffer." << std::endl;
            return false;
        }
        uint32_t* deviceSeedToFluid = reinterpret_cast<uint32_t*>(
            seedToFluidNodeCuda.getPointer());
        if (!runtime.buildSeedToFluidMapping(
                seedToSpaceIndex, spaceToFragmentIndex, seedCount,
                spaceFragmentCount, deviceSeedToFluid, nullptr) ||
            !cudaUtils::cudaCheck(cudaStreamSynchronize(nullptr), "sync seed to fluid mapping")) {
            std::cerr << "[CFDSystem] Failed to build seedToFluidNode mapping." << std::endl;
            return false;
        }
        seedToFluidNodeBuffer = seedToFluidNodeExternal.getBuffer();
        seedToFluidNodeBufferOffset = 0;
        seedToFluidNodeCount = seedCount;
    }

    const uint32_t fluidCount = runtime.getFluidNodeCount();
    if (fluidCount > 0u) {
        if (!fluidCentroidExternal.initialize(
            vulkanDevice, VkDeviceSize(fluidCount) * sizeof(glm::vec4), usage) ||
            !fluidCentroidCuda.ensureMapped(fluidCentroidExternal, solver.getCudaDevice())) {
            std::cerr << "[CFDSystem] Failed to allocate fluid centroid buffer." << std::endl;
            return false;
        }
        glm::vec4* deviceCentroids = reinterpret_cast<glm::vec4*>(
            fluidCentroidCuda.getPointer());
        if (!runtime.writeFluidCentroids(deviceCentroids, nullptr) ||
            !cudaUtils::cudaCheck(cudaStreamSynchronize(nullptr), "sync fluid centroids")) {
            std::cerr << "[CFDSystem] Failed to write fluid centroids." << std::endl;
            return false;
        }
        fluidCentroidBuffer = fluidCentroidExternal.getBuffer();
        fluidCentroidBufferOffset = 0;
    }
    return true;
}

void CFDSystem::updateDisplayFrameState(const SimTickContext& context) {
    currentDisplayFrame = context.currentFrame;
    currentReplayFromHistory = currentDisplayFrame < playback.getRecordedFrameCount();

    const bool replayChanged = currentReplayFromHistory != lastReplayFromHistory;
    const bool frameChanged = currentReplayFromHistory && currentDisplayFrame != lastDisplayFrame;
    if (replayChanged || frameChanged) {
        displayDirty = true;
    }

    lastReplayFromHistory = currentReplayFromHistory;
    lastDisplayFrame = currentDisplayFrame;
}

bool CFDSystem::initializePlayback() {
    if (playbackCapacity == 0u || runtime.getFluidNodeCount() == 0u) {
        return false;
    }
    if (playback.initialize(vulkanDevice, memoryAllocator, runtime.getFluidNodeCount(), playbackCapacity)) {
        return true;
    }
    std::cerr << "[CFDSystem] Failed to allocate velocity history; " "playback disabled\n";
    return false;
}

void CFDSystem::update(const SimTickContext& context) {
    if (context.resetEpoch != processedResetEpoch) {
        processedResetEpoch = context.resetEpoch;
        const uint64_t releaseWaitValue = cfdReleaseWaitValue;
        resetLifecycleState();
        if (!resetSimulationState(releaseWaitValue)) {
            updateLifecycleState(false, false, context.playing);
            return;
        }
    }

    const bool inputsValid = initialized && runtime.getFluidNodeCount() > 0 && !solver.hasFailed();
    const bool completed = inputsValid && simulationDuration > 0.0f && simulatedTime >= simulationDuration;
    updateLifecycleState(inputsValid, completed, context.playing);

    updateDisplayFrameState(context);

    if (pendingSubmission) return;

    const bool canAdvance = getSimNodeState() == SimNodeState::Running && context.playing && simulatedTime < simulationDuration;
    if (canAdvance) {
        physicsAccumulator = std::min(physicsAccumulator + context.deltaSeconds, fixedTimeStep);
    } else {
        physicsAccumulator = 0.0f;
    }
    if (!canAdvance || physicsAccumulator < fixedTimeStep) {
        return;
    }

    if (!playback.isValid() && !playbackAllocationFailed) {
        playbackAllocationFailed = !initializePlayback();
    }

    const uint64_t completionVal = cfdReadyCounter + 1;
    const CFDSolver::StepOutcome stepOutcome = solver.stepCfd(kinematicViscosity, fixedTimeStep, targetCourant, completionVal, cfdReleaseWaitValue);
    switch (stepOutcome) {
    case CFDSolver::StepOutcome::Completed:
        cfdReadyCounter = completionVal;
        cfdPublishedValue = completionVal;
        pendingSubmission = true;
        cfdReleaseWaitValue = 0;
        simulatedTime = std::min(simulationDuration, simulatedTime + fixedTimeStep);
        physicsAccumulator = std::max(0.0f, physicsAccumulator - fixedTimeStep);
        break;
    case CFDSolver::StepOutcome::Failed:
        pendingSubmission = false;
        cfdPublishedValue = 0;
        cfdReleaseWaitValue = 0;
        updateLifecycleState(false, false, context.playing);
        break;
    }
}

bool CFDSystem::isSubmissionReady() const {
    return initialized &&
        runtime.getFluidNodeCount() > 0 &&
        !solver.hasFailed() &&
        !computeCommandBuffers.empty();
}

uint64_t CFDSystem::completedStepCount() const {
    return cfdReadyCounter;
}

void CFDSystem::recordComputeCommands(VkCommandBuffer commandBuffer, uint32_t currentFrame) {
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

    if (hasDispatchableComputeWork()) {
        const VkBuffer liveVelocity = runtime.velocityBuffer();
        const VkDeviceSize velocityBytes = static_cast<VkDeviceSize>(runtime.getFluidNodeCount()) * sizeof(glm::vec4);

        if (needsInitialCapture || pendingSubmission) {
            displayDirty = true;
            if (liveVelocity != VK_NULL_HANDLE &&
                playback.isValid() &&
                playback.getRecordedFrameCount() < playback.getFrameCapacity()) {
                playback.recordFrame(commandBuffer, liveVelocity, 0);
            }
            needsInitialCapture = false;
        }

        if (displayDirty && displayVelocityBufferHandle != VK_NULL_HANDLE) {
            VkBuffer sourceBuffer = liveVelocity;
            VkDeviceSize sourceOffset = 0;
            if (currentReplayFromHistory && playback.isValid()) {
                sourceBuffer = playback.getHistoryBuffer();
                sourceOffset = playback.getHistoryBufferOffset() + static_cast<VkDeviceSize>(currentDisplayFrame) * playback.getFrameStride();
            }

            if (sourceBuffer != VK_NULL_HANDLE) {
                VkBufferCopy displayRegion{};
                displayRegion.srcOffset = sourceOffset;
                displayRegion.dstOffset = displayVelocityOffset;
                displayRegion.size = velocityBytes;
                vkCmdCopyBuffer(commandBuffer, sourceBuffer, displayVelocityBufferHandle, 1, &displayRegion);

                const VkDeviceSize gradientBytes =
                    static_cast<VkDeviceSize>(runtime.getFluidNodeCount()) * 3 * sizeof(glm::vec4);
                if (displayGradientBufferHandle != VK_NULL_HANDLE && runtime.velocityGradientsBuffer() != VK_NULL_HANDLE) {
                    if (currentReplayFromHistory) {
                        vkCmdFillBuffer(commandBuffer, displayGradientBufferHandle, displayGradientOffset, gradientBytes, 0u);
                    } else {
                        VkBufferCopy gradientRegion{};
                        gradientRegion.srcOffset = 0;
                        gradientRegion.dstOffset = displayGradientOffset;
                        gradientRegion.size = gradientBytes;
                        vkCmdCopyBuffer(commandBuffer, runtime.velocityGradientsBuffer(), displayGradientBufferHandle, 1, &gradientRegion);
                    }
                }

                VkBufferMemoryBarrier displayBarriers[2]{};
                displayBarriers[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                displayBarriers[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                displayBarriers[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                displayBarriers[0].buffer = displayVelocityBufferHandle;
                displayBarriers[0].offset = displayVelocityOffset;
                displayBarriers[0].size = velocityBytes;

                uint32_t numDisplayBarriers = 1;
                if (displayGradientBufferHandle != VK_NULL_HANDLE) {
                    displayBarriers[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                    displayBarriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    displayBarriers[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    displayBarriers[1].buffer = displayGradientBufferHandle;
                    displayBarriers[1].offset = displayGradientOffset;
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

                if (streamlineStage &&
                    streamlineStage->isValid() &&
                    seedIdGridBuffer != VK_NULL_HANDLE) {

                    streamlineStage->recordCompute(
                        commandBuffer,
                        currentFrame,
                        seedIdGridBuffer,
                        seedIdGridBufferOffset,
                        displayVelocityBufferHandle,
                        displayVelocityOffset,
                        displayGradientBufferHandle,
                        displayGradientOffset,
                        runtime.getFluidNodeCount(),
                        streamlineStepLength);
                }
                displayDirty = false;
            }
        }
    }

    vkEndCommandBuffer(commandBuffer);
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

