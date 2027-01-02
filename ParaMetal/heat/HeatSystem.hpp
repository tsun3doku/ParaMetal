#pragma once

#include "framegraph/ComputePass.hpp"
#include "simgraph/SimNode.hpp"
#include "util/Structs.hpp"
#include "util/Units.hpp"
#include "HeatDomainRuntime.hpp"
#include "HeatFluidRuntime.hpp"
#include "HeatProbeRuntime.hpp"
#include "HeatSystemPlayback.hpp"
#include "heat/HeatProbeConfig.hpp"
#include "heat/HeatFluidVolumeStage.hpp"


#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <array>
#include <glm/glm.hpp>

class MemoryAllocator;
class VulkanDevice;
class CommandPool;
class FrameSync;
class HeatSystemSurfaceStage;
class TemperatureTelemetryReceiver;

class HeatSystem : public SimNode {
public:
    HeatSystem(VulkanDevice& vulkanDevice, MemoryAllocator& memoryAllocator,
        FrameSync& frameSync, SimulationHistoryBudget& historyBudget,
        uint32_t maxFramesInFlight,
        CommandPool& renderCommandPool, CommandPool& transferCommandPool);
    ~HeatSystem() override;

    void update(const SimTickContext& context) override;
    bool ensureConfigured();
    void recordComputeCommands(VkCommandBuffer commandBuffer, uint32_t currentFrame) override;
    bool createComputeCommandBuffers(uint32_t maxFramesInFlight);
    void cleanup();

    void setParams(float simulationDuration);
    void setVisualizationGeneration(
        bool surfaceTemperatures,
        bool surfaceGradients,
        bool fluidVolume);
    void requestSurfaceTemperatureReconstruction();
    void setHeatModels(
        const std::vector<std::vector<glm::vec3>>& modelSurfacePositions,
        const std::vector<std::vector<glm::vec3>>& modelSurfaceNormals,
        const std::vector<std::vector<uint32_t>>& modelSurfaceTriangleIndices,
        const std::vector<uint32_t>& modelRuntimeModelIds,
        const std::unordered_map<uint32_t, float>& modelInitialTemperaturesCByRuntimeId,
        const std::unordered_map<uint32_t, float>& modelVolumetricPowerDensitiesByRuntimeId,
        const std::unordered_map<uint32_t, bool>& modelPrescribedTemperatureEnabledByRuntimeId,
        const std::unordered_map<uint32_t, float>& modelPrescribedTemperaturesCByRuntimeId,
        const std::unordered_map<uint32_t, float>& modelDensity,
        const std::unordered_map<uint32_t, float>& modelSpecificHeat,
        const std::unordered_map<uint32_t, float>& modelConductivity,
        units::LengthUnit worldUnit);

    bool clearGlobalVoronoiInput();
    void setDeviceTopology(const HeatDomainRuntime::DeviceTopology& topology) {
        domainRuntime.setDeviceTopology(topology);
    }

    void setHeatFluid(
        float density,
        float specificHeat,
        float conductivity,
        float initialTemperatureC);
    void clearHeatFluid();

    void setAdvectionInput(
        VkBuffer faceFluxBuffer,
        VkDeviceSize faceFluxBufferSize,
        VkBuffer boundaryFluxBuffer,
        VkDeviceSize boundaryFluxBufferSize,
        uint32_t faceCount,
        uint32_t boundaryFaceCount);
    void clearAdvectionInput();

    void bindConsumedInput(uint64_t connectionId, VkSemaphore producerReady, uint64_t producerReadyValue) override {
        (void)producerReady;
        (void)producerReadyValue;
        boundInputConnectionId = connectionId;
    }
    void clearConsumedInputs() override {
        boundInputConnectionId = 0;
    }
    bool consumedInput(uint64_t connectionId) const override {
        return connectionId != 0 &&
            connectionId == boundInputConnectionId &&
            domainRuntime.advectionStagingCopyScheduled();
    }

    bool setGlobalVoronoiInput(
        const std::vector<uint32_t>& fragmentInstanceIds,
        const std::vector<glm::dvec3>& fragmentCentroids,
        const std::vector<double>& fragmentVolumes,
        const std::vector<uint32_t>& faceFragmentA,
        const std::vector<uint32_t>& faceFragmentB,
        const std::vector<double>& faceAreas,
        const std::vector<glm::dvec3>& faceAreaVectors,
        const std::vector<glm::dvec3>& faceMoments,
        const std::vector<uint8_t>& faceTypes,
        const std::vector<uint32_t>& faceBoundaryElements,
        const std::vector<uint32_t>& boundaryFaceIndices,
        const std::vector<uint32_t>& contactFaceA,
        const std::vector<uint32_t>& contactFragmentA,
        const std::vector<uint32_t>& contactFaceB,
        const std::vector<uint32_t>& contactFragmentB,
        const std::vector<double>& contactAreas,
        const std::unordered_map<uint32_t, std::array<float, 16>>& modelLocalToWorld,
        VkBuffer fragmentIdGridBuffer,
        VkDeviceSize fragmentIdGridBufferOffset,
        const glm::ivec3& volumeGridDim);

    void setDomainBoundaryConditions(
        const std::vector<uint32_t>& types,
        const std::vector<float>& temperaturesC,
        const std::vector<float>& heatFluxes,
        const std::vector<float>& heatTransferCoefficients,
        const std::vector<float>& inflowTemperaturesC,
        const std::vector<uint32_t>& boundaryConditionByElement,
        uint64_t boundaryMappingHash = 0,
        uint64_t boundaryTypeHash = 0,
        uint64_t boundaryValueHash = 0);
    void setDomainBoundaryConditions(const heat::DomainBoundaryConditions& boundaries);
    void setGlobalSolverParameters(uint32_t maxIterations, float convergenceTolerance) {
        domainRuntime.setGlobalSolverParameters(maxIterations, convergenceTolerance);
    }
    bool waitForSolvesIdle() { return domainRuntime.waitGlobalSolveIdle(); }
    bool releasePendingSolveWaitOnHost() { return domainRuntime.releasePendingSolveWaitOnHost(); }
    void setInitialTemperatures(const std::unordered_map<uint32_t, float>& temperatures);
    bool setRuntimeFluidInitialTemperature(float temperatureC);
    bool setRuntimeVolumetricPowerDensity(uint32_t runtimeModelId, float powerDensity);
    bool setRuntimePrescribedTemperature(uint32_t runtimeModelId, float tempC);

    bool isInitialized() const { return initialized; }
    bool isSubmissionReady() const override;
    bool hasPendingSubmission() const override { return computeWorkPendingThisFrame; }
    void onComputeSubmitted() override;
    float computeGpuMs() const override { return domainRuntime.getLastSolveMs(); }
    uint64_t completedStepCount() const override { return completedSteps; }
    bool advectionStagingCopyScheduled() const { return domainRuntime.advectionStagingCopyScheduled(); }
    bool voronoiReady() const;

    bool hasTimelineMetadata() const override;
    float getSimulationTimeSeconds() const override { return simulatedTime; }
    uint32_t getRecordedTimelineFrames() const override;
    uint32_t getTimelineFrameCount() const override;
    float getSimulationDurationSeconds() const override { return simulationDuration; }
    uint32_t getSimulationAvailableFrame() const override;

    const std::vector<VkCommandBuffer>& getComputeCommandBuffers() const override { return computeCommandBuffers; }
    ComputePass::Synchronization getSynchronization() const override;
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& getActiveModels() const { return domainRuntime.getActiveModels(); }
    HeatModelRuntime* getModelByRuntimeId(uint32_t runtimeModelId) const { return domainRuntime.getModelByRuntimeId(runtimeModelId); }
    HeatFluidRuntime* getFluidRuntime() { return fluidRuntime.get(); }
    const HeatFluidRuntime* getFluidRuntime() const { return fluidRuntime.get(); }
    VkImageView getFluidTemperatureVolumeView() const {
        return (fluidRuntime && fluidRuntime->getNodeCount() > 0 &&
                fluidVolumeStage && fluidVolumeStage->isValid())
            ? fluidVolumeStage->getTemperatureVolumeView()
            : VK_NULL_HANDLE;
    }
    VkSampler getFluidTemperatureVolumeSampler() const {
        return (fluidRuntime && fluidRuntime->getNodeCount() > 0 &&
                fluidVolumeStage && fluidVolumeStage->isValid())
            ? fluidVolumeStage->getTemperatureVolumeSampler()
            : VK_NULL_HANDLE;
    }

    void syncHeatProbes(const std::unordered_map<uint64_t, HeatProbeConfig>& probes);
    void publishProbeTelemetry(TemperatureTelemetryReceiver& receiver) const;
    bool readCurrentSurfaceTemperatures(
        std::vector<std::vector<float>>& temperaturesByModel,
        std::string& outError);
    bool updateHeatProbes();

private:
    static constexpr float TimelineFPS = 60.0f;
    static constexpr float FixedTimeStep = 1.0f / 60.0f;

    uint32_t computeTimelineFrameCount() const;
    uint32_t computeHistoryFrameCapacity() const { return computeTimelineFrameCount() + 1; }
    uint32_t playbackCapacity() const;
    void cleanupPlayback();
    bool fluidVolumeReady() const;
    void failInitialization(const char* stage);
    bool rebuildGlobalThermalDomain();
    float getInitialTemperatureC(uint32_t runtimeModelId) const;
    void configureModelProperties(HeatModelRuntime& model, uint32_t runtimeModelId) const;
    bool rebuildDomainRuntime();
    void applyDomainBoundaryConditions(
        const heat::DomainBoundaryConditions& boundaries,
        const std::vector<uint32_t>& conditionByElement,
        uint64_t mappingHash,
        uint64_t typeHash,
        uint64_t valueHash);

    void forwardSim(const SimTickContext& context);
    void updateDisplayFrameState(const SimTickContext& context);
    bool historicalSurfaceTemperaturesAvailable() const;
    void onEnteredInactive() override {
        computeWorkPendingThisFrame = false;
        surfaceTemperatureReadbackRequested = false;
        surfaceDataDirty = true;
        surfaceGradientDirty = true;
        fluidVolumeDirty = true;
    }
    bool configureThermalCellLayout();
    bool resetSimulationState();
    bool synchronizeTemperatureState(const char* operation);

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    FrameSync& frameSync;
    SimulationHistoryBudget& historyBudget;
    CommandPool& renderCommandPool;
    CommandPool& transferCommandPool;
    std::vector<VkCommandBuffer> computeCommandBuffers;
    uint32_t maxFramesInFlight;

    std::unique_ptr<HeatSystemSurfaceStage> surfaceStage;

    HeatDomainRuntime domainRuntime;
    HeatSystemPlayback playback;
    std::unique_ptr<HeatFluidRuntime> fluidRuntime;
    std::unordered_map<uint64_t, std::unique_ptr<HeatProbeRuntime>> probeRuntimes;

    std::vector<std::vector<glm::vec3>> modelSurfacePositions;
    std::vector<std::vector<glm::vec3>> modelSurfaceNormals;
    std::vector<std::vector<uint32_t>> modelSurfaceTriangleIndices;
    std::vector<uint32_t> modelRuntimeModelIds;
    std::unordered_map<uint32_t, float> modelInitialTemperaturesCByRuntimeId;
    std::unordered_map<uint32_t, float> modelVolumetricPowerDensitiesByRuntimeId;
    std::unordered_map<uint32_t, bool> modelPrescribedTemperatureEnabledByRuntimeId;
    std::unordered_map<uint32_t, float> modelPrescribedTemperaturesCByRuntimeId;
    std::unordered_map<uint32_t, float> modelDensity;
    std::unordered_map<uint32_t, float> modelSpecificHeat;
    std::unordered_map<uint32_t, float> modelConductivity;
    units::LengthUnit worldUnit = units::defaultLengthUnit();

    float simulationDuration = 5.0f;
    float simulatedTime = 0.0f;
    uint32_t simulationStep = 0;
    bool shouldStepPhysics = false;
    bool physicsStepCompletedThisFrame = false;
    // terminal solve failure flag
    bool physicsFailed = false;
    uint64_t completedSteps = 0;
    bool needsInitialCapture = false;
    float physicsAccumulator = 0.0f;
    bool temperatureBufferAIsCurrent = true;

    bool initialized = false;
    bool domainDirty = true;
    bool voronoiConfigDirty = true;
    bool heatParamsDirty = true;
    uint32_t processedResetEpoch = 0;
    uint64_t boundInputConnectionId = 0;

    bool computeWorkPendingThisFrame = false;
    uint32_t currentDisplayFrame = 0;
    bool currentReplayFromHistory = false;
    bool currentHistoryUnavailable = false;

    heat::DomainBoundaryConditions domainBoundaries = heat::createDefaultDomainBoundaries(HeatSimDefaults::ambientTemperatureC);
    std::vector<uint32_t> boundaryConditionByElement;
    uint64_t boundaryMappingHash = 0;
    uint64_t boundaryTypeHash = 0;
    uint64_t boundaryValueHash = 0;

    std::unordered_map<uint32_t, std::array<float, 16>> modelLocalToWorldByModelId;

    std::unique_ptr<HeatFluidVolumeStage> fluidVolumeStage;
    bool fluidVolumeDirty = true;
    bool lastReplayFromHistory = false;
    bool lastHistoryUnavailable = false;
    uint32_t lastDisplayFrame = 0;

    bool surfaceDataDirty = true;
    bool surfaceGradientDirty = true;
    bool surfaceTemperatureReadbackRequested = false;
    bool surfaceTemperatureRecorded = false;
    bool surfaceGradientRecorded = false;
    bool fluidVolumeRecorded = false;
    bool initialCaptureRecorded = false;
    bool generateSurfaceTemperatures = false;
    bool generateSurfaceGradients = false;
    bool generateFluidVolume = false;
};



