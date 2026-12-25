#include "HeatSystem.hpp"
#include "telemetry/RuntimeTelemetry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <unordered_set>
#include <cuda_runtime.h>

#include "heat/HeatModelRuntime.hpp"
#include "heat/HeatSystemPlayback.hpp"
#include "HeatSystemSurfaceStage.hpp"
#include "heat/HeatFluidVolumeStage.hpp"
#include "heat/HeatGpuStructs.hpp"
#include "vulkan/CommandBufferManager.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanDevice.hpp"

HeatSystem::HeatSystem(
    VulkanDevice& vulkanDevice,
    MemoryAllocator& memoryAllocator,
    uint32_t maxFramesInFlight,
    CommandPool& renderCommandPool,
    CommandPool& transferCommandPool)
    : vulkanDevice(vulkanDevice),
      memoryAllocator(memoryAllocator),
      renderCommandPool(renderCommandPool),
      transferCommandPool(transferCommandPool),
      maxFramesInFlight(maxFramesInFlight) {

    surfaceStage = std::make_unique<HeatSystemSurfaceStage>(
        vulkanDevice, memoryAllocator, renderCommandPool, transferCommandPool,
        maxFramesInFlight);
    fluidVolumeStage = std::make_unique<HeatFluidVolumeStage>(vulkanDevice, memoryAllocator, renderCommandPool, maxFramesInFlight);

    if (!surfaceStage->createDescriptorPool(0) ||  
        !surfaceStage->createDescriptorSetLayout() ||
        !surfaceStage->createPipeline()) {
        failInitialization("create compute resources");
        return;
    }

    if (!createComputeCommandBuffers(maxFramesInFlight)) {
        failInitialization("allocate compute command buffers");
        return;
    }

    initialized = true;
}

HeatSystem::~HeatSystem() {
    cleanup();
}

void HeatSystem::failInitialization(const char* stage) {
    std::cerr << "[HeatSystem] Initialization failed at stage: " << stage << std::endl;
    initialized = false;
    cleanup();
}

void HeatSystem::setHeatModels(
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
    units::LengthUnit worldUnit) {
    this->modelSurfacePositions = modelSurfacePositions;
    this->modelSurfaceNormals = modelSurfaceNormals;
    this->modelSurfaceTriangleIndices = modelSurfaceTriangleIndices;
    this->modelRuntimeModelIds = modelRuntimeModelIds;
    this->modelInitialTemperaturesCByRuntimeId = modelInitialTemperaturesCByRuntimeId;
    this->modelVolumetricPowerDensitiesByRuntimeId = modelVolumetricPowerDensitiesByRuntimeId;
    this->modelPrescribedTemperatureEnabledByRuntimeId = modelPrescribedTemperatureEnabledByRuntimeId;
    this->modelPrescribedTemperaturesCByRuntimeId = modelPrescribedTemperaturesCByRuntimeId;
    this->modelDensity = modelDensity;
    this->modelSpecificHeat = modelSpecificHeat;
    this->modelConductivity = modelConductivity;
    this->worldUnit = worldUnit;
    domainDirty = true;
}

float HeatSystem::getInitialTemperatureC(uint32_t runtimeModelId) const {
    const auto it = modelInitialTemperaturesCByRuntimeId.find(runtimeModelId);
    return it != modelInitialTemperaturesCByRuntimeId.end()
        ? it->second
        : HeatSimDefaults::ambientTemperatureC;
}

void HeatSystem::configureModelProperties(
    HeatModelRuntime& model,
    uint32_t runtimeModelId) const {
    const auto densityIt = modelDensity.find(runtimeModelId);
    const float density = densityIt != modelDensity.end()
        ? densityIt->second
        : HeatSimDefaults::density;
    const auto specificHeatIt = modelSpecificHeat.find(runtimeModelId);
    const float specificHeat = specificHeatIt != modelSpecificHeat.end()
        ? specificHeatIt->second
        : HeatSimDefaults::specificHeat;
    const auto conductivityIt = modelConductivity.find(runtimeModelId);
    const float conductivity = conductivityIt != modelConductivity.end()
        ? conductivityIt->second
        : HeatSimDefaults::conductivity;
    const auto powerDensityIt = modelVolumetricPowerDensitiesByRuntimeId.find(runtimeModelId);
    const float volumetricPowerDensity = powerDensityIt != modelVolumetricPowerDensitiesByRuntimeId.end()
        ? powerDensityIt->second
        : 0.0f;
    const auto prescribedEnabledIt = modelPrescribedTemperatureEnabledByRuntimeId.find(runtimeModelId);
    const bool prescribedEnabled = prescribedEnabledIt != modelPrescribedTemperatureEnabledByRuntimeId.end()
        ? prescribedEnabledIt->second : false;
    const auto prescribedTempIt = modelPrescribedTemperaturesCByRuntimeId.find(runtimeModelId);
    const float prescribedTemp = prescribedTempIt != modelPrescribedTemperaturesCByRuntimeId.end()
        ? prescribedTempIt->second : HeatSimDefaults::ambientTemperatureC;

    model.setMaterialProperties(density, specificHeat, conductivity);
    model.setWorldUnit(worldUnit);
    model.setInitialTemperatureC(getInitialTemperatureC(runtimeModelId));
    model.setVolumetricPowerDensity(volumetricPowerDensity);
    model.setPrescribedTemperature(prescribedEnabled, prescribedTemp);
}

bool HeatSystem::rebuildDomainRuntime() {
    if (!domainDirty) {
        return true;
    }

    const std::size_t modelCount = std::min({
        modelRuntimeModelIds.size(),
        modelSurfacePositions.size(),
        modelSurfaceNormals.size(),
        modelSurfaceTriangleIndices.size()});
    std::unordered_set<uint32_t> incomingModelIds;
    for (std::size_t index = 0; index < modelCount; ++index) {
        if (modelRuntimeModelIds[index] != 0) {
            incomingModelIds.insert(modelRuntimeModelIds[index]);
        }
    }
    domainRuntime.removeModelsNotIn(incomingModelIds);

    std::unordered_set<uint32_t> configuredModelIds;
    for (std::size_t index = 0; index < modelCount; ++index) {
        const uint32_t runtimeModelId = modelRuntimeModelIds[index];
        if (runtimeModelId == 0 || !configuredModelIds.insert(runtimeModelId).second) {
            continue;
        }

        const auto& positions = modelSurfacePositions[index];
        const auto& normals = modelSurfaceNormals[index];
        const auto& triangleIndices = modelSurfaceTriangleIndices[index];
        HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(runtimeModelId);
        const bool geometryChanged = model &&
            (model->getSurfacePositions() != positions ||
             model->getSurfaceNormals() != normals ||
             model->getSurfaceTriangleIndices() != triangleIndices);

        if (!model || geometryChanged) {
            auto replacement = std::make_unique<HeatModelRuntime>(
                vulkanDevice,
                memoryAllocator,
                positions,
                normals,
                triangleIndices,
                getInitialTemperatureC(runtimeModelId));
            configureModelProperties(*replacement, runtimeModelId);
            if (replacement->isInitialized()) {
                domainRuntime.setModel(runtimeModelId, std::move(replacement));
            } else {
                std::cerr << "[HeatSystem] Failed to initialize heat model for model "
                          << runtimeModelId << std::endl;
                domainRuntime.removeModel(runtimeModelId);
            }
        } else {
            configureModelProperties(*model, runtimeModelId);
        }
    }

    domainDirty = false;
    return true;
}


void HeatSystem::setParams(float updatedSimulationDuration) {
    if (simulationDuration != updatedSimulationDuration) {
        simulationDuration = updatedSimulationDuration;
        heatParamsDirty = true;
    }
}

void HeatSystem::setVisualizationGeneration(
    bool surfaceTemperatures,
    bool surfaceGradients,
    bool fluidVolume) {
    if (generateSurfaceTemperatures != surfaceTemperatures) {
        generateSurfaceTemperatures = surfaceTemperatures;
        if (surfaceTemperatures) surfaceDataDirty = true;
    }
    if (generateSurfaceGradients != surfaceGradients) {
        generateSurfaceGradients = surfaceGradients;
        if (surfaceGradients) surfaceGradientDirty = true;
    }
    if (generateFluidVolume != fluidVolume) {
        generateFluidVolume = fluidVolume;
        if (fluidVolume) fluidVolumeDirty = true;
    }
}

void HeatSystem::requestSurfaceTemperatureReconstruction() {
    surfaceTemperatureReadbackRequested = true;
}

void HeatSystem::setDomainBoundaryConditions(const heat::DomainBoundaryConditions& boundaries) {
    bool formulationChanged = false;
    bool valuesChanged = false;
    for (size_t i = 0; i < 6; ++i) {
        if (domainBoundaries[i].type != boundaries[i].type) {
            formulationChanged = true;
        }
        if (domainBoundaries[i].temperatureC != boundaries[i].temperatureC ||
            domainBoundaries[i].heatFlux != boundaries[i].heatFlux ||
            domainBoundaries[i].htc != boundaries[i].htc ||
            domainBoundaries[i].inflowTemperatureC != boundaries[i].inflowTemperatureC) {
            valuesChanged = true;
        }
    }
    domainBoundaries = boundaries;
    if (formulationChanged || valuesChanged) {
        heatParamsDirty = true;
        domainRuntime.setDomainBoundaryConditions(domainBoundaries);
        if (domainRuntime.hasGlobalDomain()) {
            if (formulationChanged) {
                domainRuntime.markGlobalTopologyDirty();
            } else if (valuesChanged) {
                domainRuntime.markGlobalValuesDirty();
            }
        }
    }
}

void HeatSystem::setDomainBoundaryConditions(
    const uint32_t types[6],
    const float temperaturesC[6],
    const float heatFluxes[6],
    const float heatTransferCoefficients[6],
    const float inflowTemperaturesC[6]) {
    setDomainBoundaryConditions(heat::fromFlatArrays(types, temperaturesC, heatFluxes, heatTransferCoefficients, inflowTemperaturesC));
}

uint32_t HeatSystem::computeTimelineFrameCount() const {
    if (simulationDuration <= 0.0f) {
        return 0;
    }
    return std::max(1u, static_cast<uint32_t>(std::ceil(simulationDuration * TimelineFPS)));
}

void HeatSystem::clearGlobalVoronoiInput() {
    surfaceStage->clearGMLSSurfaceBuffers(domainRuntime);
    simNodeCounts.clear();
    modelLocalToWorldByModelId.clear();
    domainRuntime.clearGlobalDomain();
    voronoiConfigDirty = true;
}

void HeatSystem::setHeatFluid(
    float density,
    float specificHeat,
    float conductivity,
    float initialTemperatureC) {
    if (!fluidRuntime) {
        fluidRuntime = std::make_unique<HeatFluidRuntime>();
    }
    fluidRuntime->setMaterialProperties(density, specificHeat, conductivity, initialTemperatureC);
    domainDirty = true;
}

void HeatSystem::clearHeatFluid() {
    if (fluidRuntime) {
        fluidRuntime->cleanup();
        fluidRuntime.reset();
    }
    domainDirty = true;
}

void HeatSystem::setAdvectionInput(
    VkBuffer faceFluxBuffer,
    VkDeviceSize faceFluxBufferSize,
    VkBuffer boundaryFluxBuffer,
    VkDeviceSize boundaryFluxBufferSize,
    uint32_t faceCount,
    uint32_t boundaryFaceCount) {
    HeatDomainRuntime::AdvectionInput input{};
    input.enabled = true;
    input.faceFluxBuffer = faceFluxBuffer;
    input.faceFluxBufferSize = faceFluxBufferSize;
    input.boundaryFluxBuffer = boundaryFluxBuffer;
    input.boundaryFluxBufferSize = boundaryFluxBufferSize;
    input.faceCount = faceCount;
    input.boundaryFaceCount = boundaryFaceCount;
    domainRuntime.setAdvectionInput(input);
}

void HeatSystem::clearAdvectionInput() {
    domainRuntime.clearAdvectionInput();
}

bool HeatSystem::setGlobalVoronoiInput(
    const std::vector<uint32_t>& fragmentInstanceIds,
    const std::vector<glm::dvec3>& fragmentCentroids,
    const std::vector<double>& fragmentVolumes,
    const std::vector<uint32_t>& faceFragmentA,
    const std::vector<uint32_t>& faceFragmentB,
    const std::vector<double>& faceAreas,
    const std::vector<glm::dvec3>& faceAreaVectors,
    const std::vector<glm::dvec3>& faceMoments,
    const std::vector<uint8_t>& faceTypes,
    const std::vector<uint32_t>& faceDomainFaces,
    const std::vector<uint32_t>& boundaryFaceIndices,
    const std::vector<uint32_t>& contactFaceA,
    const std::vector<uint32_t>& contactFragmentA,
    const std::vector<uint32_t>& contactFaceB,
    const std::vector<uint32_t>& contactFragmentB,
    const std::vector<double>& contactAreas,
    const std::unordered_map<uint32_t, std::array<float, 16>>& modelLocalToWorld,
    VkBuffer fragmentIdGridBuffer,
    VkDeviceSize fragmentIdGridBufferOffset,
    const glm::ivec3& volumeGridDim) {
    modelLocalToWorldByModelId = modelLocalToWorld;
    if (!domainRuntime.configureGlobalDomain(
            fragmentInstanceIds,
            fragmentCentroids,
            fragmentVolumes,
            faceFragmentA,
            faceFragmentB,
            faceAreas,
            faceAreaVectors,
            faceMoments,
            faceTypes,
            faceDomainFaces,
            boundaryFaceIndices,
            contactFaceA,
            contactFragmentA,
            contactFaceB,
            contactFragmentB,
            contactAreas,fragmentIdGridBuffer,
            fragmentIdGridBufferOffset,
            volumeGridDim)) {
        std::cerr << "[HeatSystem] Failed to configure VEM topology\n";
        return false;
    }
    domainDirty = true;
    voronoiConfigDirty = true;
    return true;
}

bool HeatSystem::fluidVolumeReady() const {
    return fluidVolumeStage && fluidVolumeStage->isValid() &&
        domainRuntime.hasGlobalDomain() &&
        fluidRuntime && fluidRuntime->getNodeCount() > 0 &&
        domainRuntime.getFragmentIdGridBuffer() != VK_NULL_HANDLE;
}

void HeatSystem::update(const SimTickContext& context) {
    const float deltaTime = std::min(context.deltaSeconds, 1.0f / TimelineFPS);

    if (context.resetEpoch != processedResetEpoch) {
        processedResetEpoch = context.resetEpoch;
        resetLifecycleState();
        resetSimulationState();
    }

    physicsStepCompletedThisFrame = false;
    domainRuntime.clearGlobalSynchronization();
    domainRuntime.resetAdvectionStagingCopySchedule();
    domainRuntime.setAdvectionConnected(boundInputConnectionId != 0);

    if (domainRuntime.hasGlobalDomain()) {
        bool completedDestinationIsA = false;
        if (domainRuntime.pollGlobalSolve(completedDestinationIsA)) {
            if (domainRuntime.hasSolveFailed()) {
                if (!physicsFailed) {
                    std::cerr << "[HeatSystem] PCG solve failed; heat physics halted until reset." << std::endl;
                }
                physicsFailed = true;
            } else {
                temperatureBufferAIsCurrent = completedDestinationIsA;
                physicsStepCompletedThisFrame = true;
                ++completedSteps;
                ++simulationStep;
                simulatedTime = std::min(
                    simulationDuration,
                    static_cast<float>(simulationStep) * FixedTimeStep);
                updateHeatProbes();
            }
        }
        if (!physicsFailed) {
            if (domainRuntime.globalValuesDirty()) {
                if (!domainRuntime.updateGlobalValues(domainRuntime.getActiveModels(), fluidRuntime.get(), FixedTimeStep)) {
                    std::cerr << "[HeatSystem] global value update failed; heat physics halted until reset." << std::endl;
                    physicsFailed = true;
                }
            }

            if (!physicsFailed && domainRuntime.globalAdvectionDirty()) {
                if (!domainRuntime.updateGlobalAdvection(FixedTimeStep)) {
                    std::cerr << "[HeatSystem] global advection update failed; heat physics halted until reset." << std::endl;
                    physicsFailed = true;
                }
            }
        }
    }

    const bool inputsValid = initialized &&
        domainRuntime.hasGlobalDomain() &&
        !domainRuntime.getActiveModels().empty() &&
        !physicsFailed;
    const bool completedBefore = inputsValid &&
        simulationDuration > 0.0f &&
        simulationStep >= computeTimelineFrameCount();
    updateLifecycleState(inputsValid, completedBefore, context.playing);

    if (getSimNodeState() != SimNodeState::Inactive) {
        forwardSim(SimTickContext{
            context.tick,
            context.renderFrameSlot,
            deltaTime,
            context.playing,
            context.currentFrame,
            context.resetEpoch,
            context.followLive});
    }

    bool solveLaunched = false;
    if (getSimNodeState() == SimNodeState::Running &&
        !physicsFailed &&
        shouldStepPhysics &&
        !domainRuntime.isGlobalSolveInFlight()) {
        if (domainRuntime.launchGlobalSolve(temperatureBufferAIsCurrent)) {
            physicsAccumulator = std::max(0.0f, physicsAccumulator - FixedTimeStep);
            solveLaunched = true;
        }
        shouldStepPhysics = false;
    }

    const bool completedAfter = inputsValid &&
        simulationDuration > 0.0f &&
        simulationStep >= computeTimelineFrameCount();
    updateLifecycleState(inputsValid, completedAfter, context.playing);

    updateDisplayFrameState(context);
    if (inputsValid &&
        surfaceTemperatureReadbackRequested && !surfaceDataDirty &&
        ((!currentReplayFromHistory && !currentHistoryUnavailable) ||
         historicalSurfaceTemperaturesAvailable())) {
        surfaceTemperatureReadbackRequested = false;
    }

    computeWorkPendingThisFrame = getSimNodeState() != SimNodeState::Inactive &&
        isSubmissionReady() &&
        (physicsStepCompletedThisFrame ||
         solveLaunched ||
         domainRuntime.advectionStagingCopyScheduled() ||
         needsInitialCapture ||
         (surfaceDataDirty &&
          (generateSurfaceTemperatures || surfaceTemperatureReadbackRequested)) ||
         (generateSurfaceGradients && surfaceGradientDirty) ||
         (generateFluidVolume && fluidVolumeDirty && fluidVolumeReady()));

    if (computeWorkPendingThisFrame) {
        domainRuntime.prepareGlobalRenderSynchronization(physicsStepCompletedThisFrame);
    }
}

ComputePass::Synchronization HeatSystem::getSynchronization() const {
    if (!domainRuntime.hasGlobalDomain()) {
        return ComputePass::Synchronization{};
    }
    return domainRuntime.getGlobalSynchronization();
}

bool HeatSystem::setRuntimeVolumetricPowerDensity(uint32_t runtimeModelId, float powerDensity) {
    HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(runtimeModelId);
    if (!model || !model->setVolumetricPowerDensity(powerDensity)) {
        return false;
    }
    modelVolumetricPowerDensitiesByRuntimeId[runtimeModelId] = powerDensity;
    domainRuntime.markGlobalValuesDirty();
    return true;
}

bool HeatSystem::setRuntimePrescribedTemperature(uint32_t runtimeModelId, float tempC) {
    HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(runtimeModelId);
    if (!model) {
        return false;
    }
    model->setPrescribedTemperature(model->hasPrescribedTemperature(), tempC);
    modelPrescribedTemperaturesCByRuntimeId[runtimeModelId] = tempC;
    domainRuntime.markGlobalValuesDirty();
    return true;
}

void HeatSystem::setInitialTemperatures(
    const std::unordered_map<uint32_t, float>& temperatures) {
    modelInitialTemperaturesCByRuntimeId = temperatures;
    for (const auto& [runtimeModelId, temperatureC] : temperatures) {
        HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(runtimeModelId);
        if (model) {
            model->setInitialTemperatureC(temperatureC);
        }
    }
}

bool HeatSystem::setRuntimeFluidInitialTemperature(float temperatureC) {
    if (!fluidRuntime) {
        return false;
    }
    fluidRuntime->setInitialTemperatureC(temperatureC);
    return true;
}

void HeatSystem::forwardSim(const SimTickContext& context) {
    const bool canAdvance = getSimNodeState() == SimNodeState::Running &&
        context.playing &&
        simulationStep < computeTimelineFrameCount();
    if (canAdvance) {
        physicsAccumulator = std::min(physicsAccumulator + context.deltaSeconds, FixedTimeStep);
    } else {
        physicsAccumulator = 0.0f;
    }
    shouldStepPhysics = canAdvance && physicsAccumulator >= FixedTimeStep;

    if (shouldStepPhysics) {
        if (!domainRuntime.hasGlobalDomain()) {
            ++simulationStep;
            simulatedTime = std::min(
                simulationDuration,
                static_cast<float>(simulationStep) * FixedTimeStep);
            physicsAccumulator = std::max(0.0f, physicsAccumulator - FixedTimeStep);
        }
    }
}

void HeatSystem::updateDisplayFrameState(const SimTickContext& context) {
    const uint32_t recordedFrames = getRecordedTimelineFrames();
    const uint32_t availableFrame = getSimulationAvailableFrame();
    const uint32_t capacity = playbackCapacity();

    currentDisplayFrame = context.currentFrame;
    const bool historicalRequested = context.playing || !context.followLive;
    const bool historyFrameAvailable =
        capacity > 0u && currentDisplayFrame < recordedFrames;
    currentReplayFromHistory = historicalRequested && historyFrameAvailable;
    currentHistoryUnavailable =
        historicalRequested && !historyFrameAvailable && !context.playing;

    if (currentHistoryUnavailable && !lastHistoryUnavailable) {
        std::cerr << "[HeatSystem] Historical frame " << currentDisplayFrame
                  << " unavailable (recordedFrames=" << recordedFrames
                  << ", availableFrame=" << availableFrame
                  << ", playbackCapacity=" << capacity << ")" << std::endl;
    }

    const bool sourceChanged =
        currentReplayFromHistory != lastReplayFromHistory ||
        currentHistoryUnavailable != lastHistoryUnavailable;

    const bool temperatureChanged =
        currentReplayFromHistory
            ? currentDisplayFrame != lastDisplayFrame
            : physicsStepCompletedThisFrame;

    if (sourceChanged || temperatureChanged) {
        surfaceDataDirty = true;
        surfaceGradientDirty = true;
        fluidVolumeDirty = true;
    }

    lastReplayFromHistory = currentReplayFromHistory;
    lastHistoryUnavailable = currentHistoryUnavailable;
    lastDisplayFrame = currentDisplayFrame;
}

bool HeatSystem::hasTimelineMetadata() const {
    return getSimNodeState() != SimNodeState::Inactive && simulationDuration > 0.0f;
}

uint32_t HeatSystem::getSimulationAvailableFrame() const {
    return std::min(
        simulationStep,
        computeTimelineFrameCount());
}

bool HeatSystem::ensureConfigured() {
    const bool needsHardRebuild = domainDirty || voronoiConfigDirty || heatParamsDirty;
    if (!needsHardRebuild) return true;

    const bool modelsReady = rebuildDomainRuntime();
    if (!modelsReady) {
        std::cerr << "[HeatSystem] ensureConfigured FAILED: rebuildDomainRuntime"
                  << " domainDirty=" << domainDirty
                  << " activeModels=" << domainRuntime.getActiveModels().size() << std::endl;
        return false;
    }

    configureModelSimResources();

    for (const auto& [runtimeModelId, heatModel] : domainRuntime.getActiveModels()) {
        if (!heatModel) continue;
        const auto countIt = simNodeCounts.find(runtimeModelId);
        const uint32_t nodeCount = (countIt != simNodeCounts.end()) ? countIt->second : 0;
        if (!heatModel->ensureSimulationBuffers(nodeCount)) {
            std::cerr << "[HeatSystem] ensureConfigured FAILED: ensureSimulationBuffers"
                      << " runtimeModelId=" << runtimeModelId
                      << " nodeCount=" << nodeCount << std::endl;
            return false;
        }
    }

    const bool heatVoronoiReady = domainRuntime.hasGlobalDomain() && rebuildGlobalThermalDomain();

    if (!heatVoronoiReady) {
        surfaceStage->clearGMLSSurfaceBuffers(domainRuntime);
        std::cerr << "[HeatSystem] ensureConfigured FAILED: rebuildVoronoiRuntime"
                  << " modelRuntimeModelIds=" << modelRuntimeModelIds.size()
                  << " activeModels=" << domainRuntime.getActiveModels().size() << std::endl;
        return false;
    }

    const uint32_t frameCapacity = computeHistoryFrameCapacity();
    bool playbackReady = true;
    for (const auto& [runtimeModelId, heatModel] : domainRuntime.getActiveModels()) {
        (void)runtimeModelId;
        if (!heatModel) continue;
        if (!heatModel->initializePlayback(frameCapacity)) {
            playbackReady = false;
            break;
        }
    }
    if (playbackReady && fluidRuntime &&
        !fluidRuntime->initializePlayback(vulkanDevice, memoryAllocator, frameCapacity)) {
        playbackReady = false;
    }
    if (!playbackReady) {
        std::cerr << "[HeatSystem] playback allocation failed; continuing without temperature history"
                  << std::endl;
        cleanupPlayback();
    }

    if (!surfaceStage->prepareSurfaceData(
            domainRuntime, modelRuntimeModelIds, simNodeCounts)) {
        std::cerr << "[HeatSystem] ensureConfigured FAILED: prepareSurfaceData" << std::endl;
        return false;
    }

    if (domainRuntime.hasGlobalDomain()) {
        const auto& models = domainRuntime.getActiveModels();
        if (domainRuntime.globalTopologyDirty() || !domainRuntime.hasGlobalSolver()) {
            if (!domainRuntime.rebuildGlobalSolver(models, fluidRuntime.get(), vulkanDevice, FixedTimeStep)) {
                std::cerr << "[HeatSystem] ensureConfigured FAILED: rebuildGlobalSolver"
                          << " activeModels=" << models.size() << std::endl;
                return false;
            }
        } else if (domainRuntime.globalValuesDirty()) {
            if (!domainRuntime.updateGlobalValues(models, fluidRuntime.get(), FixedTimeStep)) {
                std::cerr << "[HeatSystem] ensureConfigured FAILED: updateGlobalValues"
                          << " activeModels=" << models.size() << std::endl;
                return false;
            }
        }

        if (fluidVolumeStage) {
            if (fluidRuntime && fluidRuntime->getNodeCount() > 0) {
                if (!fluidVolumeStage->initialize(domainRuntime.getVolumeGridDim()) ||
                    !fluidVolumeStage->updateFragmentToThermalNode(domainRuntime.getGlobalFragmentToFluidNode())) {
                    std::cerr << "[HeatSystem] fluidVolumeStage configuration failed" << std::endl;
                }
            } else {
                fluidVolumeStage->cleanup();
            }
        }
    }
    resetSimulationState();

    voronoiConfigDirty = false;
    heatParamsDirty = false;
    return true;
}

void HeatSystem::configureModelSimResources() {
    if (domainRuntime.hasGlobalDomain()) {
        const auto& vemMesh = domainRuntime.getVemMesh();
        const auto& models = domainRuntime.getActiveModels();
        std::unordered_map<uint32_t, uint32_t> fragmentCounts;
        for (const vem::CellGeometry& cell : vemMesh.cells) {
            fragmentCounts[cell.ownerModelId] = fragmentCounts[cell.ownerModelId] + 1;
        }

        for (const auto& [runtimeModelId, heatModel] : models) {
            if (!heatModel) continue;
            const auto countIt = fragmentCounts.find(runtimeModelId);
            if (countIt == fragmentCounts.end() || countIt->second == 0) {
                continue;
            }
            const uint32_t nodeCount = countIt->second;
            simNodeCounts[runtimeModelId] = nodeCount;
        }
    }
}

uint32_t HeatSystem::playbackCapacity() const {
    uint32_t capacity = 0u;
    bool found = false;
    for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
        (void)id;
        if (!heatModel || heatModel->getSimNodeCount() == 0) continue;
        auto* pb = heatModel->getPlayback();
        if (!pb || !pb->isValid() || pb->getFrameCapacity() == 0u) return 0u;
        if (!found) {
            capacity = pb->getFrameCapacity();
            found = true;
        } else if (capacity != pb->getFrameCapacity()) {
            return 0u;
        }
    }
    if (fluidRuntime && fluidRuntime->getNodeCount() > 0) {
        auto* pb = fluidRuntime->getPlayback();
        if (!pb || !pb->isValid() || pb->getFrameCapacity() == 0u) return 0u;
        if (!found) {
            capacity = pb->getFrameCapacity();
            found = true;
        } else if (capacity != pb->getFrameCapacity()) {
            return 0u;
        }
    }
    return found ? capacity : 0u;
}

void HeatSystem::cleanupPlayback() {
    for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
        (void)id;
        if (heatModel) heatModel->cleanupPlayback();
    }
    if (fluidRuntime) fluidRuntime->cleanupPlayback();
}

uint32_t HeatSystem::getRecordedTimelineFrames() const {
    if (playbackCapacity() == 0u) return 0u;

    uint32_t recorded = UINT32_MAX;
    bool found = false;
    for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
        (void)id;
        if (!heatModel || heatModel->getSimNodeCount() == 0) continue;
        auto* pb = heatModel->getPlayback();
        if (!pb) return 0u;
        recorded = std::min(recorded, pb->getRecordedFrameCount());
        found = true;
    }
    if (fluidRuntime && fluidRuntime->getNodeCount() > 0) {
        auto* pb = fluidRuntime->getPlayback();
        if (!pb) return 0u;
        recorded = std::min(recorded, pb->getRecordedFrameCount());
        found = true;
    }
    return found ? recorded : 0u;
}

uint32_t HeatSystem::getTimelineFrameCount() const {
    return computeTimelineFrameCount();
}

void HeatSystem::resetSimulationState() {
    simulatedTime = 0.0f;
    simulationStep = 0;
    surfaceTemperatureReadbackRequested = false;
    shouldStepPhysics = false;
    physicsFailed = false;
    needsInitialCapture = true;
    physicsAccumulator = 0.0f;
    temperatureBufferAIsCurrent = true;
    domainRuntime.resetTemperatures(
        fluidRuntime.get(), memoryAllocator, transferCommandPool);

    for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
        if (!heatModel) {
            continue;
        }

        auto* playback = heatModel->getPlayback();
        if (playback) {
            playback->reset();
        }
    }

    if (fluidRuntime && fluidRuntime->getPlayback()) {
        fluidRuntime->getPlayback()->reset();
    }
    currentDisplayFrame = 0;
    currentReplayFromHistory = false;
    currentHistoryUnavailable = false;
    lastDisplayFrame = 0;
    lastReplayFromHistory = false;
    lastHistoryUnavailable = false;
    fluidVolumeDirty = true;
    surfaceDataDirty = true;
    surfaceGradientDirty = true;
}

bool HeatSystem::createComputeCommandBuffers(uint32_t maxFramesInFlight) {
    computeCommandBuffers.resize(maxFramesInFlight);

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = renderCommandPool.getHandle();
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = static_cast<uint32_t>(computeCommandBuffers.size());

    if (vkAllocateCommandBuffers(vulkanDevice.getDevice(), &allocInfo, computeCommandBuffers.data()) != VK_SUCCESS) {
        computeCommandBuffers.clear();
        return false;
    }
    return true;
}

bool HeatSystem::isSubmissionReady() const {
    return voronoiReady() && !computeCommandBuffers.empty();
}

bool HeatSystem::voronoiReady() const {
    if (modelRuntimeModelIds.empty()) {
        return false;
    }
    if (domainRuntime.hasGlobalDomain()) {
        return domainRuntime.hasGlobalSolver();
    }
    return false;
}

void HeatSystem::recordComputeCommands(VkCommandBuffer commandBuffer, uint32_t renderFrameSlot) {
    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        return;
    }

    domainRuntime.recordAdvectionCopy(commandBuffer);

    bool hasWork = hasDispatchableComputeWork();
    if (hasWork) {
        const uint32_t recordedFrames = getRecordedTimelineFrames();
        const uint32_t capacity = playbackCapacity();

        if (needsInitialCapture) {
            if (capacity > 0u) {
                playbackRuntime.recordInitialFrames(commandBuffer, domainRuntime.getActiveModels(), fluidRuntime.get());
            }
            needsInitialCapture = false;
        }

        const bool captureFrame =
            physicsStepCompletedThisFrame && capacity > 0u && recordedFrames < capacity;

        if (captureFrame) {
            playbackRuntime.recordCompletedFrame(
                commandBuffer, domainRuntime.getActiveModels(),
                fluidRuntime.get(), temperatureBufferAIsCurrent);
            domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
        }

        const uint32_t displayFrame = currentDisplayFrame;
        const bool replayFromHistory = currentReplayFromHistory;

        if (replayFromHistory) {
            for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
                if (!heatModel) continue;
                auto* pb = heatModel->getPlayback();
                if (!pb) continue;
                heatModel->updateHistoryDescriptorOffset(displayFrame, renderFrameSlot);
            }
        }

        const bool currentIsB = !temperatureBufferAIsCurrent;

        if (physicsStepCompletedThisFrame) {
            std::vector<VkBufferMemoryBarrier> surfaceReadBarriers;
            for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
                if (!heatModel || heatModel->getSimNodeCount() == 0) continue;

                VkBuffer finalBuf = currentIsB ? heatModel->getTempBufferB() : heatModel->getTempBufferA();

                VkBufferMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                barrier.buffer = finalBuf;
                barrier.offset = 0;
                barrier.size = heatModel->getSimNodeCount() * sizeof(float);
                surfaceReadBarriers.push_back(barrier);
            }
            if (fluidRuntime && fluidRuntime->getNodeCount() > 0) {
                VkBuffer finalBuf = currentIsB ? fluidRuntime->getTempBufferB() : fluidRuntime->getTempBufferA();

                VkBufferMemoryBarrier barrier{};
                barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                barrier.buffer = finalBuf;
                barrier.offset = 0;
                barrier.size = fluidRuntime->getNodeCount() * sizeof(float);
                surfaceReadBarriers.push_back(barrier);
            }
            if (!surfaceReadBarriers.empty()) {
                vkCmdPipelineBarrier(commandBuffer,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 0, nullptr,
                    static_cast<uint32_t>(surfaceReadBarriers.size()), surfaceReadBarriers.data(),
                    0, nullptr);
            }
        }

        if (surfaceDataDirty &&
            (generateSurfaceTemperatures || surfaceTemperatureReadbackRequested)) {
            if (!currentHistoryUnavailable) {
                if (!replayFromHistory) {
                    domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
                }
                surfaceStage->dispatchSurfaceTemperatureUpdates(
                    commandBuffer, domainRuntime.getActiveModels(),
                    replayFromHistory, currentIsB, renderFrameSlot);
            }
            surfaceDataDirty = false;
            surfaceTemperatureReadbackRequested = false;
        }

        if (generateSurfaceGradients && surfaceGradientDirty) {
            if (!currentHistoryUnavailable) {
                if (!replayFromHistory) {
                    domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
                }
                surfaceStage->dispatchSurfaceGradientUpdates(
                    commandBuffer, domainRuntime.getActiveModels(),
                    replayFromHistory, currentIsB, renderFrameSlot);
            }
            surfaceGradientDirty = false;
        }

        if (generateFluidVolume && fluidVolumeDirty && fluidVolumeReady()) {
            if (!currentHistoryUnavailable) {
                VkBuffer sourceBuf = VK_NULL_HANDLE;
                VkDeviceSize sourceOff = 0;
                if (replayFromHistory && fluidRuntime->getPlayback() && fluidRuntime->getPlayback()->getHistoryBuffer() != VK_NULL_HANDLE) {
                    auto* playback = fluidRuntime->getPlayback();
                    sourceBuf = playback->getHistoryBuffer();
                    sourceOff = playback->getHistoryBufferOffset() + static_cast<VkDeviceSize>(displayFrame) * playback->getFrameStride();
                } else {
                    sourceBuf = currentIsB ? fluidRuntime->getTempBufferB() : fluidRuntime->getTempBufferA();
                    sourceOff = 0;
                    domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
                }

                if (sourceBuf != VK_NULL_HANDLE) {
                    fluidVolumeStage->recordCompute(
                        commandBuffer,
                        renderFrameSlot,
                        domainRuntime.getFragmentIdGridBuffer(),
                        domainRuntime.getFragmentIdGridBufferOffset(),
                        sourceBuf,
                        sourceOff);
                }
            }
            fluidVolumeDirty = false;
        }
    }

    vkEndCommandBuffer(commandBuffer);
}

bool HeatSystem::rebuildGlobalThermalDomain() {
    if (!domainRuntime.hasGlobalDomain()) {
        return false;
    }
    const vem::VEMMesh& vemMesh = domainRuntime.getVemMesh();
    if (vemMesh.cells.empty()) {
        std::cerr << "[HeatSystem] rebuildGlobalThermalDomain FAILED: empty fragments" << std::endl;
        return false;
    }

    const auto& models = domainRuntime.getActiveModels();
    std::vector<uint32_t> modelIds;
    modelIds.reserve(models.size());
    for (const auto& [runtimeModelId, model] : models) {
        if (model) modelIds.push_back(runtimeModelId);
    }
    std::sort(modelIds.begin(), modelIds.end());

    std::unordered_map<uint32_t, std::vector<uint32_t>> fragmentIdsByModelId;
    uint32_t unownedFragmentCount = 0;
    for (uint32_t fragmentId = 0; fragmentId < vemMesh.cells.size(); ++fragmentId) {
        const auto& cell = vemMesh.cells[fragmentId];
        if (cell.ownerModelId == UINT32_MAX) {
            ++unownedFragmentCount;
        } else {
            fragmentIdsByModelId[cell.ownerModelId].push_back(fragmentId);
        }
    }

    if (fluidRuntime) {
        if (!fluidRuntime->ensureSimulationBuffers(unownedFragmentCount, vulkanDevice)) {
            std::cerr << "[HeatSystem] rebuildGlobalThermalDomain FAILED: fluidRuntime ensureSimulationBuffers"
                      << " unownedFragmentCount=" << unownedFragmentCount << std::endl;
            return false;
        }
    }

    for (uint32_t runtimeModelId : modelIds) {
        HeatModelRuntime* heatModelPtr = domainRuntime.getModelByRuntimeId(runtimeModelId);
        const auto fragmentIdsIt = fragmentIdsByModelId.find(runtimeModelId);
        if (!heatModelPtr) {
            std::cerr << "[HeatSystem] rebuildGlobalThermalDomain FAILED: no HeatModelRuntime for id=" << runtimeModelId << std::endl;
            return false;
        }
        if (fragmentIdsIt == fragmentIdsByModelId.end() || fragmentIdsIt->second.empty()) {
            std::cerr << "[HeatSystem] rebuildGlobalThermalDomain FAILED: no fragments for id=" << runtimeModelId << std::endl;
            return false;
        }
        const auto countIt = simNodeCounts.find(runtimeModelId);
        if (countIt == simNodeCounts.end() || countIt->second != fragmentIdsIt->second.size()) {
            std::cerr << "[HeatSystem] rebuildGlobalThermalDomain FAILED: simNodeCount mismatch id=" << runtimeModelId << std::endl;
            return false;
        }
    }

    if (!surfaceStage->buildGmlsSurfaceWeights(domainRuntime, modelLocalToWorldByModelId)) {
        return false;
    }

    std::vector<HeatProbeRuntime::FragmentCentroid> probeCentroids;
    probeCentroids.reserve(vemMesh.cells.size());
    for (const auto& [runtimeModelId, fragmentIds] : fragmentIdsByModelId) {
        for (uint32_t local = 0; local < static_cast<uint32_t>(fragmentIds.size()); ++local) {
            probeCentroids.push_back({
                runtimeModelId,
                local,
                glm::vec3(vemMesh.cells[fragmentIds[local]].centroid)});
        }
    }
    for (auto& [key, runtime] : probeRuntimes) {
        if (runtime) {
            runtime->rebuildWeights(probeCentroids);
        }
    }

    return true;
}

void HeatSystem::syncHeatProbes(const std::unordered_map<uint64_t, HeatProbeConfig>& probes) {
    std::unordered_set<uint64_t> activeKeys;
    std::vector<HeatProbeRuntime::FragmentCentroid> sharedCentroids;
    bool centroidsBuilt = false;
    const auto buildCentroids = [&]() {
        if (centroidsBuilt) {
            return;
        }
        centroidsBuilt = true;
        if (!domainRuntime.hasGlobalDomain()) {
            return;
        }
        const vem::VEMMesh& vemMesh = domainRuntime.getVemMesh();
        if (vemMesh.cells.empty()) {
            return;
        }
        std::unordered_map<uint32_t, uint32_t> localCounts;
        sharedCentroids.reserve(vemMesh.cells.size());
        for (const vem::CellGeometry& cell : vemMesh.cells) {
            if (cell.ownerModelId == UINT32_MAX) {
                continue;
            }
            sharedCentroids.push_back({
                cell.ownerModelId,
                localCounts[cell.ownerModelId]++,
                glm::vec3(cell.centroid)});
        }
    };

    for (const auto& [key, data] : probes) {
        activeKeys.insert(key);
        auto& runtime = probeRuntimes[key];
        const bool isNew = (!runtime);
        if (isNew) {
            runtime = std::make_unique<HeatProbeRuntime>();
        }
        runtime->configure(data.enabled, data.opcPort, data.items);

        if ((isNew || runtime->hasDirtyWeights()) && domainRuntime.hasGlobalDomain()) {
            buildCentroids();
            if (!sharedCentroids.empty()) {
                runtime->rebuildWeights(sharedCentroids);
            }
        }
    }
    for (auto it = probeRuntimes.begin(); it != probeRuntimes.end();) {
        if (activeKeys.find(it->first) == activeKeys.end()) {
            it = probeRuntimes.erase(it);
        } else {
            ++it;
        }
    }
}

void HeatSystem::publishProbeTelemetry(TemperatureTelemetryReceiver& receiver) const {
    for (const auto& [sourceKey, runtime] : probeRuntimes) {
        if (!runtime) {
            continue;
        }
        TelemetryTemperatures telemetry;
        telemetry.nodeId = static_cast<uint32_t>(sourceKey);
        telemetry.values = runtime->temperatureData();
        telemetry.count = runtime->temperatureCount();
        receiver.onTemperatures(telemetry);
    }
}

bool HeatSystem::historicalSurfaceTemperaturesAvailable() const {
    if (currentHistoryUnavailable) return false;
    if (!currentReplayFromHistory) return true;
    if (currentDisplayFrame >= getRecordedTimelineFrames()) return false;
    bool hasModel = false;
    for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
        (void)id;
        if (!heatModel || heatModel->getSimNodeCount() == 0) continue;
        hasModel = true;
        auto* playback = heatModel->getPlayback();
        if (!playback || !playback->isValid() ||
            playback->getHistoryBuffer() == VK_NULL_HANDLE ||
            currentDisplayFrame >= playback->getRecordedFrameCount()) {
            return false;
        }
    }
    return hasModel;
}

bool HeatSystem::readCurrentSurfaceTemperatures(
    std::vector<std::vector<float>>& temperaturesByModel,
    std::string& outError) {
    temperaturesByModel.clear();
    outError.clear();
    if (currentHistoryUnavailable ||
        (currentReplayFromHistory && !historicalSurfaceTemperaturesAvailable())) {
        surfaceTemperatureReadbackRequested = false;
        outError = "Selected historical heat temperature frame is unavailable";
        return false;
    }
    if (surfaceDataDirty) {
        surfaceTemperatureReadbackRequested = false;
        outError = "Heat surface temperatures are not current";
        return false;
    }
    surfaceTemperatureReadbackRequested = false;
    return surfaceStage->readSurfaceTemperatures(
        domainRuntime,
        modelRuntimeModelIds,
        modelSurfacePositions,
        modelSurfaceNormals,
        modelSurfaceTriangleIndices,
        temperaturesByModel,
        outError);
}

void HeatSystem::updateHeatProbes() {
    const bool hasEnabledProbes = std::any_of(
        probeRuntimes.begin(),
        probeRuntimes.end(),
        [](const auto& entry) {
            return entry.second && entry.second->isEnabled();
        });
    if (!hasEnabledProbes) return;

    std::unordered_map<uint32_t, std::vector<float>> tempsByModel;
    for (const auto& [runtimeModelId, heatModel] : domainRuntime.getActiveModels()) {
        if (!heatModel) continue;
        const uint32_t nodeCount = heatModel->getSimNodeCount();
        if (nodeCount == 0) continue;

        std::vector<float>& temps = tempsByModel[runtimeModelId];
        temps.resize(nodeCount);

        float* cudaPtr = temperatureBufferAIsCurrent
            ? heatModel->getCudaTempBufferA().getPointer()
            : heatModel->getCudaTempBufferB().getPointer();

        if (cudaPtr) {
            cudaMemcpy(temps.data(), cudaPtr, nodeCount * sizeof(float), cudaMemcpyDeviceToHost);
        } else {
            std::fill(temps.begin(), temps.end(), heatModel->getInitialTemperatureC());
        }
    }

    for (auto& [key, runtime] : probeRuntimes) {
        if (runtime && runtime->isEnabled()) {
            runtime->sample(tempsByModel);
            runtime->updateServer();
        }
    }
}

void HeatSystem::cleanup() {
    probeRuntimes.clear();
    if (!computeCommandBuffers.empty()) {
        vkFreeCommandBuffers(
            vulkanDevice.getDevice(),
            renderCommandPool.getHandle(),
            static_cast<uint32_t>(computeCommandBuffers.size()),
            computeCommandBuffers.data());
        computeCommandBuffers.clear();
    }
    if (fluidVolumeStage) {
        fluidVolumeStage->cleanup();
        fluidVolumeStage.reset();
    }
    if (fluidRuntime) {
        fluidRuntime->cleanup();
        fluidRuntime.reset();
    }
    domainRuntime.cleanup();
}