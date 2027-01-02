#include "HeatSystemComputeController.hpp"
#include "telemetry/RuntimeTelemetry.hpp"

#include <iostream>
#include "HeatSystem.hpp"
#include "hash/HashBuilder.hpp"
#include "hash/HashProduct.hpp"
#include "heat/HeatModelRuntime.hpp"
#include "runtime/RuntimeProducts.hpp"
#include "util/GeometryUtils.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"
#include "cuda/CudaVulkanDevice.hpp"
#include <cuda_runtime.h>

#include <cassert>
#include <unordered_set>

namespace {

bool copyDeviceArray(void* destination, const void* source, size_t bytes) {
    if (bytes == 0) return true;
    return cudaMemcpy(destination, source, bytes, cudaMemcpyDeviceToHost) == cudaSuccess;
}

template <class T>
bool copyDeviceVector(
    std::vector<T>& destination,
    const void* source,
    uint32_t count) {
    destination.resize(count);
    return copyDeviceArray(destination.data(), source, size_t(count) * sizeof(T));
}

bool copyDeviceDVec3(
    std::vector<glm::dvec3>& destination,
    const glm::dvec3* source,
    uint32_t count) {
    destination.resize(count);
    return copyDeviceArray(
        destination.data(), source, size_t(count) * sizeof(glm::dvec3));
}

} // namespace

static HeatSystemComputeController::Config makeRetainedConfig(
    const HeatSystemComputeController::Config& config) {
    HeatSystemComputeController::Config retained{};
    retained.simulationDuration = config.simulationDuration;
    retained.hasFluid = config.hasFluid;
    retained.generateSurfaceTemperatures = config.generateSurfaceTemperatures;
    retained.generateSurfaceGradients = config.generateSurfaceGradients;
    retained.generateFluidVolume = config.generateFluidVolume;
    retained.fluidDensity = config.fluidDensity;
    retained.fluidSpecificHeat = config.fluidSpecificHeat;
    retained.fluidConductivity = config.fluidConductivity;
    retained.fluidInitialTemperatureC = config.fluidInitialTemperatureC;
    retained.hasAdvection = config.hasAdvection;
    retained.advectionFaceFluxBuffer = config.advectionFaceFluxBuffer;
    retained.advectionFaceFluxBufferSize = config.advectionFaceFluxBufferSize;
    retained.advectionBoundaryFluxBuffer = config.advectionBoundaryFluxBuffer;
    retained.advectionBoundaryFluxBufferSize = config.advectionBoundaryFluxBufferSize;
    retained.advectionFaceCount = config.advectionFaceCount;
    retained.advectionBoundaryFaceCount = config.advectionBoundaryFaceCount;
    retained.domainBoundaryTypes = config.domainBoundaryTypes;
    retained.domainBoundaryTemperaturesC = config.domainBoundaryTemperaturesC;
    retained.domainBoundaryHeatFluxes = config.domainBoundaryHeatFluxes;
    retained.domainBoundaryHeatTransferCoefficients = config.domainBoundaryHeatTransferCoefficients;
    retained.domainBoundaryInflowTemperaturesC = config.domainBoundaryInflowTemperaturesC;
    retained.boundaryConditionByElement = config.boundaryConditionByElement;
    retained.boundaryMappingHash = config.boundaryMappingHash;
    retained.boundaryTypeHash = config.boundaryTypeHash;
    retained.boundaryValueHash = config.boundaryValueHash;
    retained.solverMaxIterations = config.solverMaxIterations;
    retained.solverConvergenceTolerance = config.solverConvergenceTolerance;
    retained.modelSurfacePositions = config.modelSurfacePositions;
    retained.modelSurfaceNormals = config.modelSurfaceNormals;
    retained.modelSurfaceTriangleIndices = config.modelSurfaceTriangleIndices;
    retained.heatModelKeys = config.heatModelKeys;
    retained.modelRuntimeModelIds = config.modelRuntimeModelIds;
    retained.modelInitialTemperaturesCByRuntimeId = config.modelInitialTemperaturesCByRuntimeId;
    retained.modelVolumetricPowerDensitiesByRuntimeId = config.modelVolumetricPowerDensitiesByRuntimeId;
    retained.modelDensity = config.modelDensity;
    retained.modelSpecificHeat = config.modelSpecificHeat;
    retained.modelConductivity = config.modelConductivity;
    retained.worldUnit = config.worldUnit;
    retained.serialEnabledBySourceKey = config.serialEnabledBySourceKey;
    retained.serialPortNamesBySourceKey = config.serialPortNamesBySourceKey;
    retained.serialBaudRatesBySourceKey = config.serialBaudRatesBySourceKey;
    retained.heatProbesBySourceKey = config.heatProbesBySourceKey;
    retained.modelLocalToWorldByModelId = config.modelLocalToWorldByModelId;
    retained.deviceTopology = config.deviceTopology;
    retained.modelPrescribedTemperatureEnabledByRuntimeId = config.modelPrescribedTemperatureEnabledByRuntimeId;
    retained.modelPrescribedTemperaturesCByRuntimeId = config.modelPrescribedTemperaturesCByRuntimeId;
    retained.computeHash = config.computeHash;
    retained.geometryHash = config.geometryHash;
    return retained;
}

HeatSystemComputeController::HeatSystemComputeController(VulkanDevice& vulkanDevice, MemoryAllocator& memoryAllocator,
    CommandPool& renderCommandPool,
    CommandPool& transferCommandPool,
    FrameSync& frameSync,
    SimulationHistoryBudget& historyBudget,
    uint32_t maxFramesInFlight)
    : vulkanDevice(vulkanDevice),
      memoryAllocator(memoryAllocator),
      renderCommandPool(renderCommandPool),
      transferCommandPool(transferCommandPool),
      frameSync(frameSync),
      historyBudget(historyBudget),
      maxFramesInFlight(maxFramesInFlight) {
}

bool HeatSystemComputeController::configureHeatSystem(HeatSystem& system, const Config& config) {
    if (!system.clearGlobalVoronoiInput()) {
        return false;
    }
    if (config.hasFluid) {
        system.setHeatFluid(
            config.fluidDensity,
            config.fluidSpecificHeat,
            config.fluidConductivity,
            config.fluidInitialTemperatureC);
    } else {
        system.clearHeatFluid();
    }
    if (config.hasAdvection) {
        system.setAdvectionInput(
            config.advectionFaceFluxBuffer,
            config.advectionFaceFluxBufferSize,
            config.advectionBoundaryFluxBuffer,
            config.advectionBoundaryFluxBufferSize,
            config.advectionFaceCount,
            config.advectionBoundaryFaceCount);
    } else {
        system.clearAdvectionInput();
    }
    system.setDomainBoundaryConditions(
        config.domainBoundaryTypes,
        config.domainBoundaryTemperaturesC,
        config.domainBoundaryHeatFluxes,
        config.domainBoundaryHeatTransferCoefficients,
        config.domainBoundaryInflowTemperaturesC,
        config.boundaryConditionByElement,
        config.boundaryMappingHash,
        config.boundaryTypeHash,
        config.boundaryValueHash);
    const HeatDomainRuntime::DeviceTopology& deviceTopology = config.deviceTopology;
    if (deviceTopology.fragmentCount != 0) {
        const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
        if (cudaDevice < 0 || cudaSetDevice(cudaDevice) != cudaSuccess) {
            std::cerr << "[HeatSystemComputeController] Failed to select CUDA device\n";
            return false;
        }

        std::vector<uint32_t> fragmentInstanceIds;
        std::vector<glm::dvec3> fragmentCentroids;
        std::vector<double> fragmentVolumes;
        std::vector<uint32_t> faceFragmentA;
        std::vector<uint32_t> faceFragmentB;
        std::vector<double> faceAreas;
        std::vector<glm::dvec3> faceAreaVectors;
        std::vector<glm::dvec3> faceMoments;
        std::vector<uint8_t> faceTypes;
        std::vector<uint32_t> faceBoundaryElements;
        std::vector<uint32_t> boundaryFaceIndices;
        std::vector<uint32_t> contactCouplingFaceA;
        std::vector<uint32_t> contactCouplingFragmentA;
        std::vector<uint32_t> contactCouplingFaceB;
        std::vector<uint32_t> contactCouplingFragmentB;
        std::vector<double> contactCouplingAreas;
        static_assert(sizeof(glm::dvec3) == sizeof(double3), "glm::dvec3 must pack as double3");

        if (!copyDeviceVector(fragmentInstanceIds, deviceTopology.fragmentOwnerModelIds, deviceTopology.fragmentCount) ||
            !copyDeviceDVec3(fragmentCentroids, deviceTopology.fragmentCentroids, deviceTopology.fragmentCount) ||
            !copyDeviceVector(fragmentVolumes, config.inFragmentVolumes, deviceTopology.fragmentCount) ||
            !copyDeviceVector(faceFragmentA, deviceTopology.faceFragmentA, deviceTopology.faceCount) ||
            !copyDeviceVector(faceFragmentB, deviceTopology.faceFragmentB, deviceTopology.faceCount) ||
            !copyDeviceVector(faceAreas, config.inFaceAreas, deviceTopology.faceCount) ||
            !copyDeviceDVec3(faceAreaVectors, config.inFaceAreaVectors, deviceTopology.faceCount) ||
            !copyDeviceDVec3(faceMoments, config.inFaceMoments, deviceTopology.faceCount) ||
            !copyDeviceVector(faceTypes, config.inFaceTypes, deviceTopology.faceCount) ||
            !copyDeviceVector(faceBoundaryElements, config.inFaceBoundaryElements, deviceTopology.faceCount) ||
            !copyDeviceVector(boundaryFaceIndices, config.inBoundaryFaceIndices,config.inBoundaryFaceCount) ||
            !copyDeviceVector(contactCouplingFaceA, config.inContactCouplingFaceA, config.inContactCouplingCount) ||
            !copyDeviceVector(contactCouplingFragmentA, config.inContactCouplingFragmentA, config.inContactCouplingCount) ||
            !copyDeviceVector(contactCouplingFaceB, config.inContactCouplingFaceB, config.inContactCouplingCount) ||
            !copyDeviceVector(contactCouplingFragmentB, config.inContactCouplingFragmentB, config.inContactCouplingCount) ||
            !copyDeviceVector(contactCouplingAreas, config.inContactCouplingAreas, config.inContactCouplingCount)) {
            std::cerr << "[HeatSystemComputeController] Failed to read published domain topology\n";
            return false;
        }

        if (!system.setGlobalVoronoiInput(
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
                contactCouplingFaceA,
                contactCouplingFragmentA,
                contactCouplingFaceB,
                contactCouplingFragmentB,
                contactCouplingAreas,
                config.modelLocalToWorldByModelId,
                config.fragmentIdGridBuffer,
                config.fragmentIdGridBufferOffset,
                config.volumeGridDim)) {
            return false;
        }
        system.setDeviceTopology(config.deviceTopology);
    }
    system.setHeatModels(
        config.modelSurfacePositions,
        config.modelSurfaceNormals,
        config.modelSurfaceTriangleIndices,
        config.modelRuntimeModelIds,
        config.modelInitialTemperaturesCByRuntimeId,
        config.modelVolumetricPowerDensitiesByRuntimeId,
        config.modelPrescribedTemperatureEnabledByRuntimeId,
        config.modelPrescribedTemperaturesCByRuntimeId,
        config.modelDensity,
        config.modelSpecificHeat,
        config.modelConductivity,
        config.worldUnit);
    system.setParams(config.simulationDuration);
    system.setGlobalSolverParameters(config.solverMaxIterations, config.solverConvergenceTolerance);
    system.setVisualizationGeneration(config.generateSurfaceTemperatures, config.generateSurfaceGradients, config.generateFluidVolume);
    return true;
}

bool HeatSystemComputeController::apply(uint64_t socketKey, const Config& config) {
    if (socketKey == 0) {
        return false;
    }

    const auto configIt = configuredConfigs.find(socketKey);
    if (configIt != configuredConfigs.end() && configIt->second.computeHash == config.computeHash) {
        configIt->second.heatProbesBySourceKey = config.heatProbesBySourceKey;
        configIt->second.serialEnabledBySourceKey = config.serialEnabledBySourceKey;
        configIt->second.serialPortNamesBySourceKey = config.serialPortNamesBySourceKey;
        configIt->second.serialBaudRatesBySourceKey = config.serialBaudRatesBySourceKey;
        configIt->second.generateSurfaceTemperatures = config.generateSurfaceTemperatures;
        configIt->second.generateSurfaceGradients = config.generateSurfaceGradients;
        configIt->second.generateFluidVolume = config.generateFluidVolume;
        if (HeatSystem* system = getSystem(socketKey)) {
            system->syncHeatProbes(config.heatProbesBySourceKey);
            system->setVisualizationGeneration(config.generateSurfaceTemperatures, config.generateSurfaceGradients, config.generateFluidVolume);
        }
        syncSerialInputs();
        cancelCandidate(socketKey);
        return true;
    }

    const auto failedIt = failedComputeHashes.find(socketKey);
    if (failedIt != failedComputeHashes.end() && failedIt->second == config.computeHash) {
        return false;
    }
    failedComputeHashes.erase(socketKey);

    const auto slotIt = generationSlots.find(socketKey);
    if (slotIt != generationSlots.end() &&
        (slotIt->second.retiring || slotIt->second.candidate)) {
        return false;
    }

    std::unique_ptr<HeatSystem> candidate = buildHeatSystem();
    if (!candidate) {
        failedComputeHashes[socketKey] = config.computeHash;
        return false;
    }

    if (!configureHeatSystem(*candidate, config) || !candidate->ensureConfigured()) {
        generationSlots[socketKey].retiring = std::move(candidate);
        failedComputeHashes[socketKey] = config.computeHash;
        return false;
    }
    candidate->syncHeatProbes(config.heatProbesBySourceKey);

    GenerationSlot& slot = generationSlots[socketKey];
    configuredConfigs.try_emplace(socketKey);
    pendingConfigs[socketKey] = makeRetainedConfig(config);
    slot.candidate = std::move(candidate);

    syncSerialInputs();
    for (const auto& [sourceKey, portName] : config.serialPortNamesBySourceKey) {
        auto& runtime = serialRuntimes[sourceKey];
        if (!runtime) {
            runtime = std::make_unique<SerialTemperatureRuntime>();
        }
        runtime->configure(config.serialEnabledBySourceKey.at(sourceKey), portName, config.serialBaudRatesBySourceKey.at(sourceKey));
    }
    return true;
}

bool HeatSystemComputeController::remove(uint64_t socketKey) {
    if (socketKey == 0) {
        return true;
    }

    failedComputeHashes.erase(socketKey);
    const bool retired = retireCurrent(socketKey);
    syncSerialInputs();
    return retired;
}

bool HeatSystemComputeController::hasAnyRetiring() const {
    for (const auto& [socketKey, slot] : generationSlots) {
        (void)socketKey;
        if (slot.retiring) return true;
    }
    return false;
}

void HeatSystemComputeController::clearAllRetiring() {
    for (auto it = generationSlots.begin(); it != generationSlots.end();) {
        GenerationSlot& slot = it->second;
        slot.retiring.reset();
        if (configuredConfigs.find(it->first) == configuredConfigs.end()) {
            slot.current.reset();
            slot.candidate.reset();
        }
        if (!slot.current && !slot.candidate && !slot.retiring) {
            it = generationSlots.erase(it);
        } else {
            ++it;
        }
    }
}

bool HeatSystemComputeController::commitPending(uint64_t socketKey) noexcept {
    const auto it = generationSlots.find(socketKey);
    if (it == generationSlots.end()) {
        return false;
    }
    GenerationSlot& slot = it->second;
    if (slot.retiring != nullptr) {
        return false;
    }
    if (!slot.candidate) {
        return false;
    }
    slot.retiring = std::move(slot.current);
    slot.current = std::move(slot.candidate);

    const auto pending = pendingConfigs.find(socketKey);
    if (pending != pendingConfigs.end()) {
        const auto committed = configuredConfigs.find(socketKey);
        if (committed != configuredConfigs.end()) {
            committed->second = std::move(pending->second);
        }
        pendingConfigs.erase(pending);
    }
    failedComputeHashes.erase(socketKey);
    return true;
}

void HeatSystemComputeController::cancelCandidate(uint64_t socketKey) {
    const auto it = generationSlots.find(socketKey);
    if (it != generationSlots.end() && it->second.candidate) {
        assert(it->second.retiring == nullptr);
        if (!it->second.retiring) {
            it->second.retiring = std::move(it->second.candidate);
        }
    }
    const bool hasCurrent = it != generationSlots.end() && it->second.current;
    const auto pending = pendingConfigs.find(socketKey);
    if (pending != pendingConfigs.end()) {
        pendingConfigs.erase(pending);
        const auto committed = configuredConfigs.find(socketKey);
        if (committed != configuredConfigs.end() &&
            committed->second.computeHash == 0 &&
            !hasCurrent) {
            configuredConfigs.erase(committed);
        }
    }
}

bool HeatSystemComputeController::retireCurrent(uint64_t socketKey) {
    configuredConfigs.erase(socketKey);
    pendingConfigs.erase(socketKey);

    const auto it = generationSlots.find(socketKey);
    if (it == generationSlots.end()) {
        return true;
    }
    GenerationSlot& slot = it->second;
    if (slot.retiring) {
        return false;
    }
    if (slot.candidate) {
        slot.retiring = std::move(slot.candidate);
        return !slot.current;
    }
    if (slot.current) {
        slot.retiring = std::move(slot.current);
    }
    return true;
}

void HeatSystemComputeController::quiescedClear() noexcept {
    generationSlots.clear();
    configuredConfigs.clear();
    pendingConfigs.clear();
    failedComputeHashes.clear();
    serialRuntimes.clear();
    lastSerialRevisions.clear();
}

void HeatSystemComputeController::syncSerialInputs() {
    std::unordered_set<uint64_t> requiredSourceKeys;
    for (const auto& [socketKey, config] : configuredConfigs) {
        for (const auto& [sourceKey, portName] : config.serialPortNamesBySourceKey) {
            requiredSourceKeys.insert(sourceKey);
            auto& runtime = serialRuntimes[sourceKey];
            if (!runtime) {
                runtime = std::make_unique<SerialTemperatureRuntime>();
            }
            runtime->configure(
                config.serialEnabledBySourceKey.at(sourceKey),
                portName,
                config.serialBaudRatesBySourceKey.at(sourceKey));
        }
    }

    for (auto it = serialRuntimes.begin(); it != serialRuntimes.end();) {
        if (requiredSourceKeys.find(it->first) == requiredSourceKeys.end()) {
            it = serialRuntimes.erase(it);
        } else {
            ++it;
        }
    }
    lastSerialRevisions.clear();
}

void HeatSystemComputeController::updateSerialInputs() {
    for (auto& [sourceKey, runtime] : serialRuntimes) {
        if (runtime) runtime->update();
    }
}

void HeatSystemComputeController::publishProbeTelemetry(TemperatureTelemetryReceiver& receiver) const {
    for (const auto& [socketKey, slot] : generationSlots) {
        if (configuredConfigs.find(socketKey) == configuredConfigs.end()) {
            continue;
        }
        if (slot.current) {
            slot.current->publishProbeTelemetry(receiver);
        }
    }
}

void HeatSystemComputeController::publishSerialTelemetry(ConnectionTelemetryReceiver& receiver) const {
    for (const auto& [sourceKey, runtime] : serialRuntimes) {
        if (!runtime) {
            continue;
        }
        TelemetryConnection telemetry;
        telemetry.nodeId = static_cast<uint32_t>(sourceKey >> 32);
        telemetry.status = &runtime->status();
        receiver.onConnection(telemetry);
    }
}

std::unique_ptr<HeatSystem> HeatSystemComputeController::buildHeatSystem() {
    std::unique_ptr<HeatSystem> system = std::make_unique<HeatSystem>(
        vulkanDevice,
        memoryAllocator,
        frameSync,
        historyBudget,
        maxFramesInFlight,
        renderCommandPool,
        transferCommandPool);
    if (!system || !system->isInitialized()) {
        std::cerr << "[HeatSystemComputeController] HeatSystem initialization failed" << std::endl;
        return nullptr;
    }
    return system;
}

void HeatSystemComputeController::waitIdle() {
    for (auto& [key, slot] : generationSlots) {
        (void)key;
        if (slot.current) slot.current->waitForSolvesIdle();
        if (slot.retiring) slot.retiring->waitForSolvesIdle();
        if (slot.candidate) slot.candidate->waitForSolvesIdle();
    }
}

void HeatSystemComputeController::releaseWaits() {
    for (auto& [key, slot] : generationSlots) {
        (void)key;
        if (slot.current) slot.current->releasePendingSolveWaitOnHost();
        if (slot.retiring) slot.retiring->releasePendingSolveWaitOnHost();
        if (slot.candidate) slot.candidate->releasePendingSolveWaitOnHost();
    }
}

bool HeatSystemComputeController::buildProduct(uint64_t socketKey, HeatProduct& outProduct) {
    outProduct = {};
    if (socketKey == 0) return false;

    const auto sysIt = generationSlots.find(socketKey);
    if (sysIt == generationSlots.end()) return false;
    HeatSystem* systemPtr = sysIt->second.candidate
        ? sysIt->second.candidate.get()
        : sysIt->second.current.get();
    if (!systemPtr) return false;
    HeatSystem& system = *systemPtr;

    const Config* config = getBuildConfig(socketKey);
    if (!config) return false;

    outProduct.modelRuntimeModelIds.reserve(config->modelRuntimeModelIds.size());
    outProduct.modelSurfaceBuffers.reserve(config->modelRuntimeModelIds.size());
    outProduct.modelSurfaceBufferOffsets.reserve(config->modelRuntimeModelIds.size());
    outProduct.modelSurfacePointCounts.reserve(config->modelRuntimeModelIds.size());
    outProduct.modelSurfaceGradientBuffers.reserve(config->modelRuntimeModelIds.size());
    outProduct.modelSurfaceGradientBufferOffsets.reserve(config->modelRuntimeModelIds.size());

    for (uint32_t runtimeModelId : config->modelRuntimeModelIds) {
        HeatModelRuntime* model = system.getModelByRuntimeId(runtimeModelId);
        if (!model) continue;

        const VkBuffer surfaceBuffer = model->getSurfaceBuffer();
        const VkBuffer gradientBuffer = model->getSurfaceGradientBuffer();
        if (surfaceBuffer == VK_NULL_HANDLE || gradientBuffer == VK_NULL_HANDLE) {
            outProduct = {};
            return false;
        }

        outProduct.modelRuntimeModelIds.push_back(runtimeModelId);
        outProduct.modelSurfaceBuffers.push_back(surfaceBuffer);
        outProduct.modelSurfaceBufferOffsets.push_back(model->getSurfaceBufferOffset());
        outProduct.modelSurfacePointCounts.push_back(static_cast<uint32_t>(model->getSurfaceVertexCount()));
        outProduct.modelSurfaceGradientBuffers.push_back(gradientBuffer);
        outProduct.modelSurfaceGradientBufferOffsets.push_back(model->getSurfaceGradientBufferOffset());
    }

    outProduct.fluidTemperatureVolumeView = system.getFluidTemperatureVolumeView();
    outProduct.fluidTemperatureVolumeSampler = system.getFluidTemperatureVolumeSampler();
    outProduct.hasFluidVolume = (outProduct.fluidTemperatureVolumeView != VK_NULL_HANDLE);

    if (!outProduct.isValid()) {
        outProduct = {};
        return false;
    }

    HashProduct::seal(outProduct, config->geometryHash, config->computeHash);
    return true;
}

bool HeatSystemComputeController::hasSystem(uint64_t socketKey) const {
    return getSystem(socketKey) != nullptr;
}

const HeatSystem* HeatSystemComputeController::getSystem(uint64_t socketKey) const {
    if (configuredConfigs.find(socketKey) == configuredConfigs.end()) {
        return nullptr;
    }
    const auto systemIt = generationSlots.find(socketKey);
    if (systemIt == generationSlots.end() || !systemIt->second.current) {
        return nullptr;
    }
    return systemIt->second.current.get();
}

HeatSystem* HeatSystemComputeController::getSystem(uint64_t socketKey) {
    if (configuredConfigs.find(socketKey) == configuredConfigs.end()) {
        return nullptr;
    }
    const auto systemIt = generationSlots.find(socketKey);
    if (systemIt == generationSlots.end() || !systemIt->second.current) {
        return nullptr;
    }
    return systemIt->second.current.get();
}

bool HeatSystemComputeController::requestSurfaceTemperatureReconstruction(
    uint64_t socketKey) {
    HeatSystem* system = getSystem(socketKey);
    if (!system) {
        return false;
    }
    system->requestSurfaceTemperatureReconstruction();
    return true;
}

bool HeatSystemComputeController::readSurfaceTemperatures(
    uint64_t socketKey,
    std::vector<std::vector<float>>& temperatures,
    std::string& outError) {
    HeatSystem* system = getSystem(socketKey);
    if (!system) {
        temperatures.clear();
        outError = "Heat runtime is unavailable";
        return false;
    }
    return system->readCurrentSurfaceTemperatures(temperatures, outError);
}

const HeatSystemComputeController::Config* HeatSystemComputeController::getConfig(uint64_t socketKey) const {
    const auto configIt = configuredConfigs.find(socketKey);
    return configIt != configuredConfigs.end() ? &configIt->second : nullptr;
}

const HeatSystemComputeController::Config* HeatSystemComputeController::getBuildConfig(uint64_t socketKey) const {
    const auto pendingIt = pendingConfigs.find(socketKey);
    if (pendingIt != pendingConfigs.end()) {
        return &pendingIt->second;
    }
    const auto configIt = configuredConfigs.find(socketKey);
    return configIt != configuredConfigs.end() ? &configIt->second : nullptr;
}


