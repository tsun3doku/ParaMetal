#pragma once

#include "simgraph/SimNode.hpp"
#include "cfd/CFDRuntime.hpp"
#include "cfd/CFDSolver.hpp"
#include "cfd/CFDSystemPlayback.hpp"
#include "cfd/CFDBoundaryConditions.hpp"
#include "mesh/Polyline.hpp"
#include <cuda_runtime.h>
#include <vulkan/vulkan.h>
#include <vector>
#include <memory>
#include <cstdint>
#include <string>

class VulkanDevice;
class CommandPool;
class MemoryAllocator;
class CFDStreamlineStage;

namespace cfd {

class CFDSystem : public SimNode {
public:
    CFDSystem(VulkanDevice& vulkanDevice, MemoryAllocator& memoryAllocator, CommandPool& commandPool, uint32_t maxFramesInFlight);
    ~CFDSystem() override;

    bool configure(
        const uint32_t* fragmentOwnerModelIds,
        const glm::dvec3* fragmentCentroids,
        const double* fragmentVolumes,
        const uint32_t* faceFragmentA,
        const uint32_t* faceFragmentB,
        const double* faceAreasA,
        const double* faceAreasB,
        const glm::dvec3* faceAreaVectorsA,
        const glm::dvec3* faceAreaVectorsB,
        const glm::dvec3* faceMomentsA,
        const glm::dvec3* faceMomentsB,
        const uint8_t* faceTypes,
        const uint32_t* faceDomainFaces,
        const uint32_t* boundaryFaceIndices,
        const uint32_t* faceLoopOffsets,
        const uint32_t* loopVertexOffsets,
        const glm::dvec3* loopVertices,
        const uint32_t* seedToSpaceIndex,
        const uint32_t* spaceToFragmentIndex,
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
        float volumeGridCellSize);

    void update(const SimTickContext& context) override;
    bool isSubmissionReady() const override;
    bool hasPendingSubmission() const override { return pendingSubmission || displayDirty; }
    float computeGpuMs() const override { return solver.getLastStepGpuMs(); }
    uint64_t completedStepCount() const override;
    const std::vector<VkCommandBuffer>& getComputeCommandBuffers() const override { return computeCommandBuffers; }
    void recordComputeCommands(VkCommandBuffer commandBuffer, uint32_t currentFrame) override;
    ComputePass::Synchronization getSynchronization() const override;

    bool hasTimelineMetadata() const override;
    float getSimulationDurationSeconds() const override { return simulationDuration; }
    float getSimulationTimeSeconds() const override { return simulatedTime; }
    uint32_t getTimelineFrameCount() const override;
    uint32_t getRecordedTimelineFrames() const override { return playback.getRecordedFrameCount(); }
    uint32_t getPlaybackAvailableFrame() const override;

    const CFDRuntime& getRuntime() const { return runtime; }

    VkBuffer streamlineVertexBuffer() const;
    VkDeviceSize streamlineVertexBufferOffset() const;
    uint32_t streamlineVertexCount() const;

    VkBuffer getDisplayVelocityBuffer() const { return displayVelocityBufferHandle; }
    VkDeviceSize getDisplayVelocityBufferOffset() const { return displayVelocityOffset; }
    VkBuffer getDisplayGradientBuffer() const { return displayGradientBufferHandle; }
    VkDeviceSize getDisplayGradientBufferOffset() const { return displayGradientOffset; }
    VkBuffer getFluidCentroidBuffer() const { return fluidCentroidBuffer; }
    VkDeviceSize getFluidCentroidBufferOffset() const { return fluidCentroidBufferOffset; }

    bool readStreamlinePolylines(std::vector<mesh::Polyline>& polylines, std::string& outError);

    VkSemaphore publicationReadySemaphore() const override { return cfdReadyVkSemaphore; }
    uint64_t publicationReadyValue() const override { return cfdPublishedValue; }
    VkSemaphore publicationReleaseSemaphore() const override { return cfdVulkanReleaseVkSemaphore; }
    uint64_t peekPublicationRelease() const override { return cfdVulkanReleaseCounter + 1; }
    void commitPublicationRelease(uint64_t value) override { cfdVulkanReleaseCounter = value; }
    void setPublicationReleaseWait(uint64_t value) override { cfdReleaseWaitValue = value; }
    void onComputeSubmitted() override { pendingSubmission = false; }

    bool isInitialized() const { return initialized; }

    void cleanup();

    void releaseWaits();

private:
    void onEnteredInactive() override { cfdPublishedValue = 0; }
    bool createSyncObjects();
    bool resetSimulationState(uint64_t releaseWaitValue);
    bool createComputeCommandBuffers(uint32_t maxFramesInFlight);
    void cleanupSyncObjects();
    uint32_t computeTimelineFrameCount() const;
    uint32_t computeHistoryFrameCapacity() const { return computeTimelineFrameCount() + 1u; }
    void updateDisplayFrameState(const SimTickContext& context);
    bool initializePlayback();
    bool uploadFluidField(const uint32_t* seedToSpaceIndex, const uint32_t* spaceToFragmentIndex, uint32_t seedCount, uint32_t spaceFragmentCount);

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    CommandPool& commandPool;
    uint32_t maxFramesInFlight = 2;

    CFDRuntime runtime;
    CFDSolver solver;
    CFDSystemPlayback playback;
    uint32_t playbackCapacity = 0u;
    bool playbackAllocationFailed = false;

    std::unique_ptr<CFDStreamlineStage> streamlineStage;
    VkBuffer seedIdGridBuffer = VK_NULL_HANDLE;
    VkDeviceSize seedIdGridBufferOffset = 0;
    VkBuffer displayVelocityBufferHandle = VK_NULL_HANDLE;
    VkDeviceSize displayVelocityOffset = 0;
    VkBuffer displayGradientBufferHandle = VK_NULL_HANDLE;
    VkDeviceSize displayGradientOffset = 0;
    VkBuffer seedToFluidNodeBuffer = VK_NULL_HANDLE;
    VkDeviceSize seedToFluidNodeBufferOffset = 0;
    uint32_t seedToFluidNodeCount = 0;
    VulkanExternalBuffer streamlineSeedExternal;
    CudaExternalBuffer streamlineSeedCuda;
    VulkanExternalBuffer seedToFluidNodeExternal;
    CudaExternalBuffer seedToFluidNodeCuda;
    VkBuffer fluidCentroidBuffer = VK_NULL_HANDLE;
    VkDeviceSize fluidCentroidBufferOffset = 0;
    VulkanExternalBuffer fluidCentroidExternal;
    CudaExternalBuffer fluidCentroidCuda;
    float streamlineStepLength = 0.0f;

    float kinematicViscosity = 1.516e-5f;
    glm::vec3 initialVelocity{0.0f};
    DomainBoundaryConditions boundaryConditions = createDefaultDomainBoundaries();
    float fixedTimeStep = 1.0f / 60.0f;
    float targetCourant = 0.5f;
    float simulationDuration = 10.0f;

    float simulatedTime = 0.0f;
    float physicsAccumulator = 0.0f;
    bool needsInitialCapture = false;
    uint32_t currentDisplayFrame = 0;
    bool currentReplayFromHistory = false;
    uint32_t lastDisplayFrame = 0;
    bool lastReplayFromHistory = false;
    bool displayDirty = false;

    std::vector<VkCommandBuffer> computeCommandBuffers;

    VkSemaphore cfdReadyVkSemaphore = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cfdReadyCudaSemaphore = nullptr;
    uint64_t cfdReadyCounter = 0;
    uint64_t cfdPublishedValue = 0;

    VkSemaphore cfdVulkanReleaseVkSemaphore = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cfdVulkanReleaseCudaSemaphore = nullptr;
    uint64_t cfdVulkanReleaseCounter = 0;
    uint64_t cfdReleaseWaitValue = 0;

    bool initialized = false;
    bool pendingSubmission = false;
    uint32_t processedResetEpoch = 0;
};

} // namespace cfd
