#include "HeatSystem.hpp"
#include "telemetry/RuntimeTelemetry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <unordered_set>
#include <utility>
#include <cuda_runtime.h>

#include "framegraph/FrameSync.hpp"
#include "cuda/CudaCheck.cuh"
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
    FrameSync& frameSync,
    SimulationHistoryBudget& historyBudget,
    uint32_t maxFramesInFlight,
    CommandPool& renderCommandPool,
    CommandPool& transferCommandPool)
    : vulkanDevice(vulkanDevice),
      memoryAllocator(memoryAllocator),
      frameSync(frameSync),
      historyBudget(historyBudget),
      renderCommandPool(renderCommandPool),
      transferCommandPool(transferCommandPool),
      maxFramesInFlight(maxFramesInFlight),
      playback(frameSync, historyBudget) {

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
    applyDomainBoundaryConditions(
        boundaries,
        boundaryConditionByElement,
        boundaryMappingHash,
        boundaryTypeHash,
        boundaryValueHash);
}

void HeatSystem::setDomainBoundaryConditions(
    const std::vector<uint32_t>& types,
    const std::vector<float>& temperaturesC,
    const std::vector<float>& heatFluxes,
    const std::vector<float>& heatTransferCoefficients,
    const std::vector<float>& inflowTemperaturesC,
    const std::vector<uint32_t>& conditionByElement,
    uint64_t mappingHash,
    uint64_t typeHash,
    uint64_t valueHash) {
    applyDomainBoundaryConditions(
        heat::fromFlatArrays(
            types, temperaturesC, heatFluxes,
            heatTransferCoefficients, inflowTemperaturesC),
        conditionByElement,
        mappingHash,
        typeHash,
        valueHash);
}

void HeatSystem::applyDomainBoundaryConditions(
    const heat::DomainBoundaryConditions& boundaries,
    const std::vector<uint32_t>& conditionByElement,
    uint64_t mappingHash,
    uint64_t typeHash,
    uint64_t valueHash) {
    heat::DomainBoundaryConditions normalized = boundaries.empty()
        ? heat::createDefaultDomainBoundaries(HeatSimDefaults::ambientTemperatureC)
        : boundaries;

    const bool mappingChanged =
        boundaryConditionByElement != conditionByElement ||
        boundaryMappingHash != mappingHash;
    bool typeChanged =
        domainBoundaries.size() != normalized.size() ||
        boundaryTypeHash != typeHash;
    bool valuesChanged = false;
    bool inflowChanged = false;
    if (domainBoundaries.size() != normalized.size()) {
        valuesChanged = true;
        inflowChanged = true;
    } else {
        for (size_t i = 0; i < normalized.size(); ++i) {
            if (domainBoundaries[i].type != normalized[i].type) {
                typeChanged = true;
            }
            if (domainBoundaries[i].temperatureC != normalized[i].temperatureC ||
                domainBoundaries[i].heatFlux != normalized[i].heatFlux ||
                domainBoundaries[i].htc != normalized[i].htc) {
                valuesChanged = true;
            }
            if (domainBoundaries[i].inflowTemperatureC != normalized[i].inflowTemperatureC) {
                valuesChanged = true;
                inflowChanged = true;
            }
        }
    }
    if (boundaryValueHash != valueHash) {
        valuesChanged = true;
    }

    domainBoundaries = std::move(normalized);
    boundaryConditionByElement = conditionByElement;
    boundaryMappingHash = mappingHash;
    boundaryTypeHash = typeHash;
    boundaryValueHash = valueHash;

    if (mappingChanged || typeChanged || valuesChanged) {
        heatParamsDirty = true;
        domainRuntime.setDomainBoundaryConditions(domainBoundaries);
        domainRuntime.setBoundaryConditionMapping(boundaryConditionByElement);
        if (domainRuntime.hasGlobalDomain()) {
            if (mappingChanged || typeChanged) {
                domainRuntime.markGlobalTopologyDirty();
            } else if (valuesChanged) {
                domainRuntime.markGlobalValuesDirty();
            }
            if (inflowChanged) {
                domainRuntime.markAdvectionDirty();
            }
        }
    }
}

uint32_t HeatSystem::computeTimelineFrameCount() const {
    if (simulationDuration <= 0.0f) {
        return 0;
    }
    return std::max(1u, static_cast<uint32_t>(std::ceil(simulationDuration * TimelineFPS)));
}

bool HeatSystem::clearGlobalVoronoiInput() {
    if (domainRuntime.hasGlobalDomain() && domainRuntime.getCellCount() > 0) {
        if (!synchronizeTemperatureState("clear global domain")) {
            return false;
        }
    }
    surfaceStage->clearGMLSSurfaceBuffers(domainRuntime);
    modelLocalToWorldByModelId.clear();
    domainRuntime.clearGlobalDomain();
    voronoiConfigDirty = true;
    return true;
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
    const glm::ivec3& volumeGridDim) {
    modelLocalToWorldByModelId = modelLocalToWorld;
    if (domainRuntime.hasGlobalDomain() && domainRuntime.getCellCount() > 0) {
        if (!synchronizeTemperatureState("reconfigure global domain")) {
            return false;
        }
    }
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
            faceBoundaryElements,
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
        if (!resetSimulationState()) {
            std::cerr << "[HeatSystem] reset simulation state failed\n";
            physicsFailed = true;
            return;
        }
    }

    if (playback.isValid() && !playback.pollCompleted()) {
        std::cerr << "[HeatSystem] history playback transfer failed; heat physics halted until reset." << std::endl;
        physicsFailed = true;
        return;
    }

    physicsStepCompletedThisFrame = false;
    domainRuntime.clearGlobalSynchronization();
    domainRuntime.resetAdvectionStagingCopySchedule();
    domainRuntime.setAdvectionConnected(boundInputConnectionId != 0);

    if (domainRuntime.hasGlobalDomain()) {
        bool completedDestinationIsA = false;
        const HeatGlobalSolver::SolvePollResult pollResult =
            domainRuntime.pollGlobalSolve(completedDestinationIsA);
        if (pollResult == HeatGlobalSolver::SolvePollResult::Failed) {
            if (!physicsFailed) {
                std::cerr << "[HeatSystem] global solve execution failed; heat physics halted until reset." << std::endl;
            }
            physicsFailed = true;
        } else if (pollResult == HeatGlobalSolver::SolvePollResult::Complete) {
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
                if (!updateHeatProbes()) {
                    std::cerr << "[HeatSystem] failed to read unified temperature state for heat probes; heat physics halted until reset." << std::endl;
                    physicsFailed = true;
                }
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
        } else {
            std::cerr << "[HeatSystem] global solve launch failed; heat physics halted until reset." << std::endl;
            physicsFailed = true;
        }
        shouldStepPhysics = false;
    }

    const bool inputsValidAfter = inputsValid && !physicsFailed;
    const bool completedAfter = inputsValidAfter &&
        simulationDuration > 0.0f &&
        simulationStep >= computeTimelineFrameCount();
    updateLifecycleState(inputsValidAfter, completedAfter, context.playing);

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
    const bool simulationCompleted = simulatedTime >= simulationDuration;
    currentReplayFromHistory = historicalRequested && historyFrameAvailable;
    currentHistoryUnavailable =
        historicalRequested && !historyFrameAvailable &&
        (!context.playing || simulationCompleted);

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

    if (!configureThermalCellLayout()) {
        std::cerr << "[HeatSystem] ensureConfigured FAILED: configureThermalCellLayout\n";
        return false;
    }

    uint32_t cellCount = 0;
    if (domainRuntime.hasGlobalDomain()) {
        cellCount = static_cast<uint32_t>(domainRuntime.getVemMesh().cells.size());
        if (cellCount == 0) {
            std::cerr << "[HeatSystem] ensureConfigured FAILED: empty thermal cell set\n";
            return false;
        }
        if (domainRuntime.getCellCount() > 0 &&
            domainRuntime.getCellCount() != cellCount &&
            !synchronizeTemperatureState("resize temperature state")) {
            return false;
        }
        if (!domainRuntime.ensureTemperatureState(vulkanDevice, cellCount)) {
            std::cerr << "[HeatSystem] ensureConfigured FAILED: ensureTemperatureState"
                      << " cellCount=" << cellCount << std::endl;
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
    if (cellCount > 0u && frameCapacity > 0u) {
        if (!playback.isValid() ||
            playback.getFrameCapacity() != frameCapacity ||
            playback.getNodeCount() != cellCount) {
            if (playback.isValid() &&
                !synchronizeTemperatureState("reinitialize playback")) {
                return false;
            }
            playback.cleanup();
            if (!playback.initialize(
                    vulkanDevice, memoryAllocator, cellCount, frameCapacity,
                    maxFramesInFlight)) {
                std::cerr << "[HeatSystem] playback allocation failed; continuing without temperature history"
                          << std::endl;
                playback.cleanup();
            }
        }
    } else {
        playback.cleanup();
    }

    if (!surfaceStage->prepareSurfaceData(
            domainRuntime, modelRuntimeModelIds)) {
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
                    !fluidVolumeStage->updateFragmentToThermalNode(domainRuntime.getGlobalFragmentToThermalCell())) {
                    std::cerr << "[HeatSystem] fluidVolumeStage configuration failed" << std::endl;
                }
            } else {
                fluidVolumeStage->cleanup();
            }
        }
    }
    if (!resetSimulationState()) {
        std::cerr << "[HeatSystem] ensureConfigured FAILED: resetSimulationState\n";
        return false;
    }

    voronoiConfigDirty = false;
    heatParamsDirty = false;
    return true;
}

bool HeatSystem::configureThermalCellLayout() {
    if (!domainRuntime.hasGlobalDomain()) {
        return false;
    }
    const vem::VEMMesh& vemMesh = domainRuntime.getVemMesh();
    const auto& models = domainRuntime.getActiveModels();
    if (vemMesh.cells.empty()) {
        return false;
    }

    std::unordered_map<uint32_t, uint32_t> modelCellCounts;
    uint32_t fluidCellCount = 0;
    const bool needProbeCentroids = !probeRuntimes.empty();
    std::vector<HeatProbeRuntime::FragmentCentroid> probeCentroids;
    if (needProbeCentroids) {
        probeCentroids.reserve(vemMesh.cells.size());
    }

    for (uint32_t cellIndex = 0;
         cellIndex < static_cast<uint32_t>(vemMesh.cells.size());
         ++cellIndex) {
        const vem::CellGeometry& cell = vemMesh.cells[cellIndex];
        if (cell.ownerModelId == UINT32_MAX) {
            ++fluidCellCount;
            continue;
        }
        const auto modelIt = models.find(cell.ownerModelId);
        if (modelIt == models.end() || !modelIt->second) {
            std::cerr << "[HeatSystem] thermal cell " << cellIndex
                      << " references missing model " << cell.ownerModelId << std::endl;
            return false;
        }
        ++modelCellCounts[cell.ownerModelId];
        if (needProbeCentroids) {
            probeCentroids.push_back({
                cell.ownerModelId,
                cellIndex,
                glm::vec3(cell.centroid)});
        }
    }

    for (const auto& [runtimeModelId, heatModel] : models) {
        if (!heatModel) continue;
        const auto countIt = modelCellCounts.find(runtimeModelId);
        const uint32_t nodeCount =
            (countIt != modelCellCounts.end()) ? countIt->second : 0u;
        if (nodeCount == 0u) {
            std::cerr << "[HeatSystem] active model " << runtimeModelId
                      << " has no thermal cells\n";
            return false;
        }
        heatModel->setSimNodeCount(nodeCount);
    }

    if (fluidRuntime) {
        fluidRuntime->setNodeCount(fluidCellCount);
    }

    if (needProbeCentroids) {
        for (auto& [key, runtime] : probeRuntimes) {
            (void)key;
            if (runtime) {
                runtime->rebuildWeights(probeCentroids);
            }
        }
    }
    return true;
}

uint32_t HeatSystem::playbackCapacity() const {
    return playback.isValid() ? playback.getFrameCapacity() : 0u;
}

void HeatSystem::cleanupPlayback() {
    playback.cleanup();
}

uint32_t HeatSystem::getRecordedTimelineFrames() const {
    return playback.isValid() ? playback.getRecordedFrameCount() : 0u;
}

uint32_t HeatSystem::getTimelineFrameCount() const {
    return computeTimelineFrameCount();
}

bool HeatSystem::synchronizeTemperatureState(const char* operation) {
    constexpr uint64_t FenceTimeoutNs = 5'000'000'000ull;
    if (!frameSync.waitForAllFrameFences(FenceTimeoutNs)) {
        std::cerr << "[HeatSystem] " << operation
                  << ": failed waiting for compute frame fences\n";
        return false;
    }
    if (!domainRuntime.releasePendingSolveWaitOnHost()) {
        std::cerr << "[HeatSystem] " << operation
                  << ": failed releasing pending solve wait\n";
        return false;
    }
    if (!domainRuntime.waitGlobalSolveIdle()) {
        std::cerr << "[HeatSystem] " << operation
                  << ": failed waiting for heat solve idle\n";
        return false;
    }
    return true;
}

bool HeatSystem::resetSimulationState() {
    simulatedTime = 0.0f;
    simulationStep = 0;
    surfaceTemperatureReadbackRequested = false;
    shouldStepPhysics = false;
    physicsFailed = false;
    needsInitialCapture = true;
    physicsAccumulator = 0.0f;
    temperatureBufferAIsCurrent = true;
    surfaceTemperatureRecorded = false;
    surfaceGradientRecorded = false;
    fluidVolumeRecorded = false;
    initialCaptureRecorded = false;

    if (domainRuntime.hasGlobalDomain()) {
        if (!synchronizeTemperatureState("reset simulation state")) {
            return false;
        }
        if (!domainRuntime.resetTemperatures(
                fluidRuntime.get(), memoryAllocator, transferCommandPool)) {
            std::cerr << "[HeatSystem] resetSimulationState: failed to reset temperatures\n";
            return false;
        }
    }
    playback.reset();
    currentDisplayFrame = 0;
    currentReplayFromHistory = false;
    currentHistoryUnavailable = false;
    lastDisplayFrame = 0;
    lastReplayFromHistory = false;
    lastHistoryUnavailable = false;
    fluidVolumeDirty = true;
    surfaceDataDirty = true;
    surfaceGradientDirty = true;
    return true;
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
    if (modelRuntimeModelIds.empty() &&
        (!fluidRuntime || fluidRuntime->getNodeCount() == 0)) {
        return false;
    }
    if (domainRuntime.hasGlobalDomain()) {
        return domainRuntime.hasGlobalSolver();
    }
    return false;
}

void HeatSystem::recordComputeCommands(VkCommandBuffer commandBuffer, uint32_t renderFrameSlot) {
    surfaceTemperatureRecorded = false;
    surfaceGradientRecorded = false;
    fluidVolumeRecorded = false;
    initialCaptureRecorded = false;

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        return;
    }

    domainRuntime.recordAdvectionCopy(commandBuffer);

    bool hasWork = hasDispatchableComputeWork();
    if (hasWork) {
        const uint32_t capacity = playbackCapacity();

        bool playbackRecordingReady = playback.isValid();
        if (playback.isValid()) {
            if (!playback.beginSubmission(renderFrameSlot)) {
                std::cerr << "[HeatSystem] failed to prepare history playback submission\n";
                physicsFailed = true;
                playbackRecordingReady = false;
            }
        }

        if (needsInitialCapture) {
            if (capacity > 0u && playback.isValid()) {
                if (playbackRecordingReady) {
                    if (!playback.recordFrame(
                            commandBuffer, renderFrameSlot,
                            domainRuntime.getTempBufferA(), 0)) {
                        std::cerr << "[HeatSystem] initial temperature history capture failed\n";
                        physicsFailed = true;
                    } else {
                        initialCaptureRecorded = true;
                        domainRuntime.noteTemperatureReader(true);
                    }
                }
            } else {
                initialCaptureRecorded = true;
            }
        }

        const bool captureFrame =
            physicsStepCompletedThisFrame && capacity > 0u && playbackRecordingReady;

        if (captureFrame) {
            VkBuffer sourceBuffer = temperatureBufferAIsCurrent
                ? domainRuntime.getTempBufferA()
                : domainRuntime.getTempBufferB();
            if (!playback.recordFrame(
                    commandBuffer, renderFrameSlot, sourceBuffer, 0)) {
                std::cerr << "[HeatSystem] temperature history capture failed\n";
                physicsFailed = true;
            } else {
                domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
            }
        }

        const uint32_t displayFrame = currentDisplayFrame;
        const bool replayFromHistory = currentReplayFromHistory;
        const VkDeviceSize temperatureBytes =
            static_cast<VkDeviceSize>(domainRuntime.getCellCount()) * sizeof(float);
        VkBuffer replayBuffer = VK_NULL_HANDLE;
        VkDeviceSize replayOffset = 0;
        bool replayStaged = false;

        if (replayFromHistory && playback.isValid()) {
            replayStaged = playback.stageReplayFrame(
                commandBuffer, displayFrame, renderFrameSlot,
                replayBuffer, replayOffset);
            if (replayStaged) {
                for (const auto& [id, heatModel] : domainRuntime.getActiveModels()) {
                    (void)id;
                    if (!heatModel) continue;
                    heatModel->updateHistoryDescriptorBuffer(
                        replayBuffer,
                        replayOffset,
                        temperatureBytes,
                        renderFrameSlot);
                }
            } else {
                std::cerr << "[HeatSystem] failed to stage historical frame "
                          << displayFrame << " for replay\n";
            }
        }

        const bool historyFrameReady =
            !currentHistoryUnavailable &&
            (!replayFromHistory || replayStaged);

        const bool currentIsB = !temperatureBufferAIsCurrent;

        if (physicsStepCompletedThisFrame) {
            const VkBuffer finalBuf = currentIsB
                ? domainRuntime.getTempBufferB()
                : domainRuntime.getTempBufferA();
            VkBufferMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
            barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            barrier.buffer = finalBuf;
            barrier.offset = 0;
            barrier.size = static_cast<VkDeviceSize>(domainRuntime.getCellCount()) * sizeof(float);
            vkCmdPipelineBarrier(commandBuffer,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr,
                1, &barrier,
                0, nullptr);
        }

        if (surfaceDataDirty &&
            (generateSurfaceTemperatures || surfaceTemperatureReadbackRequested)) {
            if (historyFrameReady) {
                if (!replayFromHistory) {
                    domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
                }
                surfaceStage->dispatchSurfaceTemperatureUpdates(
                    commandBuffer, domainRuntime.getActiveModels(),
                    replayFromHistory, currentIsB, renderFrameSlot);
                surfaceTemperatureRecorded = true;
            }
        }

        if (generateSurfaceGradients && surfaceGradientDirty) {
            if (historyFrameReady) {
                if (!replayFromHistory) {
                    domainRuntime.noteTemperatureReader(temperatureBufferAIsCurrent);
                }
                surfaceStage->dispatchSurfaceGradientUpdates(
                    commandBuffer, domainRuntime.getActiveModels(),
                    replayFromHistory, currentIsB, renderFrameSlot);
                surfaceGradientRecorded = true;
            }
        }

        if (generateFluidVolume && fluidVolumeDirty && fluidVolumeReady()) {
            if (historyFrameReady) {
                VkBuffer sourceBuf = VK_NULL_HANDLE;
                VkDeviceSize sourceOff = 0;
                if (replayFromHistory) {
                    sourceBuf = replayBuffer;
                    sourceOff = replayOffset;
                } else {
                    sourceBuf = currentIsB
                        ? domainRuntime.getTempBufferB()
                        : domainRuntime.getTempBufferA();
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
                        sourceOff,
                        temperatureBytes);
                    fluidVolumeRecorded = true;
                }
            }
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
    if (!surfaceStage->buildGmlsSurfaceWeights(domainRuntime, modelLocalToWorldByModelId)) {
        return false;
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
        sharedCentroids.reserve(vemMesh.cells.size());
        for (uint32_t cellIndex = 0; cellIndex < vemMesh.cells.size(); ++cellIndex) {
            const vem::CellGeometry& cell = vemMesh.cells[cellIndex];
            if (cell.ownerModelId == UINT32_MAX) {
                continue;
            }
            sharedCentroids.push_back({
                cell.ownerModelId,
                cellIndex,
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
    if (!playback.isValid() ||
        currentDisplayFrame >= playback.getRecordedFrameCount()) {
        return false;
    }
    return !domainRuntime.getActiveModels().empty();
}

void HeatSystem::onComputeSubmitted() {
    playback.onComputeSubmitted(getTickContext().renderFrameSlot);
    if (initialCaptureRecorded) {
        needsInitialCapture = false;
        initialCaptureRecorded = false;
    }
    if (surfaceTemperatureRecorded) {
        surfaceDataDirty = false;
        surfaceTemperatureReadbackRequested = false;
        surfaceTemperatureRecorded = false;
    }
    if (surfaceGradientRecorded) {
        surfaceGradientDirty = false;
        surfaceGradientRecorded = false;
    }
    if (fluidVolumeRecorded) {
        fluidVolumeDirty = false;
        fluidVolumeRecorded = false;
    }
    computeWorkPendingThisFrame = false;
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

bool HeatSystem::updateHeatProbes() {
    const bool hasEnabledProbes = std::any_of(
        probeRuntimes.begin(),
        probeRuntimes.end(),
        [](const auto& entry) {
            return entry.second && entry.second->isEnabled();
        });
    if (!hasEnabledProbes) return true;

    const uint32_t cellCount = domainRuntime.getCellCount();
    if (cellCount == 0) {
        return true;
    }

    std::vector<float> temperatures(cellCount, HeatSimDefaults::ambientTemperatureC);
    const CudaExternalBuffer& currentState = temperatureBufferAIsCurrent
        ? domainRuntime.getCudaTempBufferA()
        : domainRuntime.getCudaTempBufferB();
    const float* cudaPtr = currentState.getPointer();
    if (cudaPtr) {
        if (!cudaUtils::cudaCheck(
                cudaMemcpy(temperatures.data(), cudaPtr,
                           static_cast<size_t>(cellCount) * sizeof(float),
                           cudaMemcpyDeviceToHost),
                "download unified heat state for probes")) {
            return false;
        }
    } else {
        const float fluidTemperatureC = fluidRuntime
            ? fluidRuntime->getInitialTemperatureC()
            : HeatSimDefaults::ambientTemperatureC;
        std::fill(temperatures.begin(), temperatures.end(), fluidTemperatureC);
        const vem::VEMMesh& vemMesh = domainRuntime.getVemMesh();
        for (uint32_t c = 0; c < cellCount && c < vemMesh.cells.size(); ++c) {
            const uint32_t ownerModelId = vemMesh.cells[c].ownerModelId;
            if (ownerModelId == UINT32_MAX) continue;
            const HeatModelRuntime* model = domainRuntime.getModelByRuntimeId(ownerModelId);
            if (!model) continue;
            temperatures[c] = model->hasPrescribedTemperature()
                ? model->getPrescribedTemperatureC()
                : model->getInitialTemperatureC();
        }
    }

    for (auto& [key, runtime] : probeRuntimes) {
        (void)key;
        if (runtime && runtime->isEnabled()) {
            runtime->sample(temperatures);
            runtime->updateServer();
        }
    }
    return true;
}

void HeatSystem::cleanup() {
    playback.cleanup();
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