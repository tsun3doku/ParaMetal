#pragma once

#include "simgraph/SimNode.hpp"
#include "cfd/CFDRuntime.hpp"

#include "../cuda/FragmentQuery.cuh"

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
    CFDSystem(
        VulkanDevice& vulkanDevice,
        MemoryAllocator& memoryAllocator,
        CommandPool& commandPool,
        uint32_t maxFramesInFlight,
        SimulationHistoryBudget& playbackBudget);
    ~CFDSystem() override;

    bool configure(
        const uint32_t* fragmentOwnerModelIds,
        const glm::dvec3* fragmentCentroids,
        const double* fragmentVolumes,
        const uint32_t* faceFragmentA,
        const uint32_t* faceFragmentB,
        const double* faceAreas,
        const glm::dvec3* faceAreaVectors,
        const glm::dvec3* faceMoments,
        const uint8_t* faceTypes,
        const uint32_t* faceBoundaryElements,
        const uint32_t* boundaryFaceIndices,
        const uint32_t* faceLoopOffsets,
        const uint32_t* loopVertexOffsets,
        const glm::dvec3* loopVertices,
        const uint32_t* inFragmentToFluid,
        const uint32_t* inFluidToFragment,
        const uint32_t* fragmentFaceOffsets,
        const uint32_t* fragmentFaceSides,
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
        float simulationDuration);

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
    uint32_t getSimulationAvailableFrame() const override;
    bool setTargetCourant(float value);
    void setVisualizationGeneration(bool streamlines);
    void requestStreamlineReconstruction();

    const CFDRuntime& getRuntime() const { return runtime; }

    VkBuffer streamlineVertexBuffer() const;
    VkDeviceSize streamlineVertexBufferOffset() const;
    uint32_t streamlineVertexCount() const;

    VkBuffer getDisplayVelocityBuffer() const { return outVelocityBuffer; }
    VkDeviceSize getDisplayVelocityBufferOffset() const { return outVelocityBufferOffset; }
    VkBuffer getDisplayGradientBuffer() const { return outGradientBuffer; }
    VkDeviceSize getDisplayGradientBufferOffset() const { return outGradientBufferOffset; }
    VkBuffer getFluidCentroidBuffer() const { return runtime.cellCentroidBuffer(); }
    VkDeviceSize getFluidCentroidBufferOffset() const { return 0; }

    bool readStreamlinePolylines(std::vector<mesh::Polyline>& polylines, std::string& outError);

    VkSemaphore publicationReadySemaphore() const override { return cfdReadyVkSemaphore; }
    uint64_t publicationReadyValue() const override { return cfdPublishedValue; }
    VkSemaphore publicationReleaseSemaphore() const override { return cfdVulkanReleaseVkSemaphore; }
    uint64_t peekPublicationRelease() const override { return cfdVulkanReleaseCounter + 1; }
    void commitPublicationRelease(uint64_t value) override { cfdVulkanReleaseCounter = value; }
    void setPublicationReleaseWait(uint64_t value) override { cfdReleaseWaitValue = value; }
    void onComputeSubmitted() override {
        pendingSubmission = false;

        if (displayCopyRecorded) {
            displayDirty = false;
            displayCopyRecorded = false;
        }
    }

    bool isInitialized() const { return initialized; }

    void cleanup();

    void releaseWaits();

private:
    void onEnteredInactive() override { cfdPublishedValue = 0; }
    bool createSyncObjects();
    bool resetSimulationState();
    bool createComputeCommandBuffers(uint32_t maxFramesInFlight);
    void cleanupSyncObjects();
    uint32_t computeTimelineFrameCount() const;
    uint32_t computeHistoryFrameCapacity() const { return computeTimelineFrameCount() + 1u; }
    void updateDisplayFrameState(const SimTickContext& context);
    bool initializePlayback();
    bool waitForPublicationRelease(cudaStream_t stream);
    bool captureHistoryFrame(cudaStream_t stream);
    bool updateStreamlines(cudaStream_t stream);
    bool signalPublication(cudaStream_t stream);
    void failCudaWork(const char* operation, bool playing);

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    CommandPool& commandPool;
    uint32_t maxFramesInFlight = 2;

    CFDRuntime runtime;
    CFDSolver solver;
    CFDSystemPlayback playback;
    bool playbackAllocationFailed = false;

    std::unique_ptr<CFDStreamlineStage> streamlineStage;
    VkBuffer outVelocityBuffer = VK_NULL_HANDLE;
    VkDeviceSize outVelocityBufferOffset = 0;
    VkBuffer outGradientBuffer = VK_NULL_HANDLE;
    VkDeviceSize outGradientBufferOffset = 0;
    fragmentQuery::DeviceFragmentGeometry fragmentGeometry;

    float kinematicViscosity = 1.516e-5f;
    glm::vec3 initialVelocity{0.0f};
    DomainBoundaryConditions boundaryConditions;
    std::vector<uint32_t> domainBoundaryTypes;
    std::vector<glm::vec3> domainBoundaryVelocities;
    std::vector<uint32_t> boundaryConditionByElement;
    uint64_t boundaryMappingHash = 0;
    uint64_t boundaryTypeHash = 0;
    uint64_t boundaryValueHash = 0;
    float fixedTimeStep = 1.0f / 60.0f;
    float targetCourant = 0.5f;
    float simulationDuration = 10.0f;
    bool generateStreamlines = false;
    bool streamlinesDirty = true;
    bool streamlineReadbackRequested = false;

    float simulatedTime = 0.0f;
    float physicsAccumulator = 0.0f;
    bool needsInitialCapture = false;
    uint32_t currentDisplayFrame = 0;
    bool currentReplayFromHistory = false;
    bool currentHistoryUnavailable = false;
    uint32_t lastDisplayFrame = 0;
    bool lastReplayFromHistory = false;
    bool lastHistoryUnavailable = false;
    bool displayDirty = false;
    bool displayCopyRecorded = false;

    std::vector<VkCommandBuffer> computeCommandBuffers;

    VkSemaphore cfdReadyVkSemaphore = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cfdReadyCudaSemaphore = nullptr;
    uint64_t cfdPublicationCounter = 0;
    uint64_t completedSimulationSteps = 0;
    uint64_t cfdPublishedValue = 0;

    VkSemaphore cfdVulkanReleaseVkSemaphore = VK_NULL_HANDLE;
    cudaExternalSemaphore_t cfdVulkanReleaseCudaSemaphore = nullptr;
    uint64_t cfdVulkanReleaseCounter = 0;
    uint64_t cfdReleaseWaitValue = 0;

    bool initialized = false;
    bool cudaWorkFailed = false;
    bool pendingSubmission = false;
    uint32_t processedResetEpoch = 0;
};

} // namespace cfd


