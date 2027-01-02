#include "HeatDomainRuntime.hpp"

#include "heat/HeatGlobalSolver.hpp"
#include "heat/HeatModelRuntime.hpp"
#include "heat/HeatFluidRuntime.hpp"
#include "cuda/CudaVulkanDevice.hpp"
#include "vulkan/CommandBufferManager.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"

#include <cuda_runtime.h>
#include <cstring>
#include "../vem/VEMMeshBuilder.hpp"
#include "../vem/VEMDiffusion.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>


HeatDomainRuntime::~HeatDomainRuntime() {
    cleanupTemperatureState();
}

HeatModelRuntime* HeatDomainRuntime::getModelByRuntimeId(uint32_t runtimeModelId) const {
    auto it = activeModels.find(runtimeModelId);
    return (it != activeModels.end()) ? it->second.get() : nullptr;
}

void HeatDomainRuntime::removeModelsNotIn(const std::unordered_set<uint32_t>& runtimeModelIds) {
    for (auto it = activeModels.begin(); it != activeModels.end();) {
        if (runtimeModelIds.find(it->first) == runtimeModelIds.end()) {
            it = activeModels.erase(it);
        } else {
            ++it;
        }
    }
}

void HeatDomainRuntime::setModel(
    uint32_t runtimeModelId,
    std::unique_ptr<HeatModelRuntime> model) {
    activeModels[runtimeModelId] = std::move(model);
}

void HeatDomainRuntime::removeModel(uint32_t runtimeModelId) {
    activeModels.erase(runtimeModelId);
}

bool HeatDomainRuntime::configureGlobalDomain(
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
    VkBuffer newFragmentIdGridBuffer,
    VkDeviceSize newFragmentIdGridBufferOffset,
    const glm::ivec3& newVolumeGridDim) {
    if (!releasePendingSolveWaitOnHost() || !waitGlobalSolveIdle()) {
        std::cerr << "[HeatDomainRuntime] configureGlobalDomain: synchronization failed\n";
        return false;
    }
    globalSolver.reset();
    cleanupTemperatureState();

    const size_t fragmentCount = fragmentInstanceIds.size();
    const size_t faceCount = faceFragmentA.size();
    if (fragmentCount == 0 || faceCount == 0 ||
        fragmentCentroids.size() != fragmentCount ||
        fragmentVolumes.size() != fragmentCount ||
        faceFragmentB.size() != faceCount ||
        faceAreas.size() != faceCount ||
        faceAreaVectors.size() != faceCount ||
        faceMoments.size() != faceCount ||
        faceTypes.size() != faceCount ||
        faceBoundaryElements.size() != faceCount ||
        contactFaceA.size() != contactFaceB.size() ||
        contactFaceA.size() != contactFragmentA.size() ||
        contactFaceA.size() != contactFragmentB.size() ||
        contactAreas.size() != contactFaceA.size()) {
        return false;
    }
    for (size_t coupling = 0; coupling < contactFaceA.size(); ++coupling) {
        if (!std::isfinite(contactAreas[coupling]) || !(contactAreas[coupling] > 0.0)) {
            return false;
        }
    }
    for (size_t face = 0; face < faceCount; ++face) {
        if ((faceFragmentA[face] != UINT32_MAX && faceFragmentA[face] >= fragmentCount) ||
            (faceFragmentB[face] != UINT32_MAX && faceFragmentB[face] >= fragmentCount)) {
            return false;
        }
    }
    size_t boundarySlot = 0;
    for (size_t face = 0; face < faceCount; ++face) {
        if (faceTypes[face] != 1u) continue;
        if (boundarySlot >= boundaryFaceIndices.size() ||
            boundaryFaceIndices[boundarySlot] != face) {
            return false;
        }
        ++boundarySlot;
    }
    if (boundarySlot != boundaryFaceIndices.size()) {
        return false;
    }

    vemMeshCache = vem::VEMMeshBuilder::buildFromArrays(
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
        boundaryConditionByElement,
        contactFaceA,
        contactFragmentA,
        contactFaceB,
        contactFragmentB,
        contactAreas);
    if (vemMeshCache.cells.empty()) {
        return false;
    }

    const uint32_t fragmentCount32 = static_cast<uint32_t>(fragmentCount);
    advectionFaces.resize(faceFragmentA.size());
    for (size_t i = 0; i < faceFragmentA.size(); ++i) {
        advectionFaces[i].nodeA = faceFragmentA[i] < fragmentCount32
            ? faceFragmentA[i]
            : InvalidSolverNode;
        advectionFaces[i].nodeB = faceFragmentB[i] < fragmentCount32
            ? faceFragmentB[i]
            : InvalidSolverNode;
    }
    advectionBoundaryFaces.resize(boundaryFaceIndices.size());
    advectionBoundaryFaceElements.resize(boundaryFaceIndices.size());
    for (size_t i = 0; i < boundaryFaceIndices.size(); ++i) {
        const uint32_t faceIndex = boundaryFaceIndices[i];
        advectionBoundaryFaces[i].node = faceIndex < faceFragmentA.size() &&
            faceFragmentA[faceIndex] < fragmentCount
            ? faceFragmentA[faceIndex]
            : InvalidSolverNode;
        const uint32_t element = faceIndex < faceBoundaryElements.size()
            ? faceBoundaryElements[faceIndex]
            : UINT32_MAX;
        advectionBoundaryFaceElements[i] = element;
        advectionBoundaryFaces[i].conditionIndex = resolveBoundaryConditionIndex(element);
    }

    fragmentIdGridBuffer = newFragmentIdGridBuffer;
    fragmentIdGridBufferOffset = newFragmentIdGridBufferOffset;
    volumeGridDim = newVolumeGridDim;
    hasGlobalDomainFlag = true;
    globalTopologyDirtyFlag = true;
    globalValuesDirtyFlag = true;
    globalAdvectionDirtyFlag = true;
    return true;
}

bool HeatDomainRuntime::ensureTemperatureState(
    VulkanDevice& vulkanDevice,
    uint32_t requestedCellCount) {
    if (!hasGlobalDomainFlag || requestedCellCount == 0 ||
        size_t(requestedCellCount) != vemMeshCache.cells.size()) {
        return false;
    }

    const VkDeviceSize byteSize =
        static_cast<VkDeviceSize>(requestedCellCount) * sizeof(float);
    const VkDeviceSize maxStorageRange =
        vulkanDevice.getPhysicalDeviceProperties().limits.maxStorageBufferRange;
    if (maxStorageRange > 0 && byteSize > maxStorageRange) {
        std::cerr << "[HeatDomainRuntime] unified temperature state exceeds"
                  << " maxStorageBufferRange (bytes=" << byteSize
                  << ", max=" << maxStorageRange << ")\n";
        return false;
    }

    if (cellCount == requestedCellCount &&
        tempBufferA.isValid() &&
        tempBufferB.isValid() &&
        cudaTempBufferA.getPointer() != nullptr &&
        cudaTempBufferB.getPointer() != nullptr) {
        globalFragmentToThermalCell.assign(cellCount, UINT32_MAX);
        for (uint32_t c = 0; c < cellCount; ++c) {
            if (vemMeshCache.cells[c].ownerModelId == UINT32_MAX) {
                globalFragmentToThermalCell[c] = c;
            }
        }
        return true;
    }

    cleanupTemperatureState();

    constexpr VkBufferUsageFlags usage =
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (!tempBufferA.initialize(vulkanDevice, byteSize, usage) ||
        !tempBufferB.initialize(vulkanDevice, byteSize, usage)) {
        cleanupTemperatureState();
        return false;
    }

    const int cudaDevice =
        cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0 ||
        cudaSetDevice(cudaDevice) != cudaSuccess ||
        !cudaTempBufferA.ensureMapped(tempBufferA, cudaDevice) ||
        !cudaTempBufferB.ensureMapped(tempBufferB, cudaDevice)) {
        cleanupTemperatureState();
        (void)cudaGetLastError();
        return false;
    }

    cellCount = requestedCellCount;
    globalFragmentToThermalCell.assign(cellCount, UINT32_MAX);
    for (uint32_t c = 0; c < cellCount; ++c) {
        if (vemMeshCache.cells[c].ownerModelId == UINT32_MAX) {
            globalFragmentToThermalCell[c] = c;
        }
    }
    return true;
}

void HeatDomainRuntime::cleanupTemperatureState() {
    cudaTempBufferA.cleanup();
    cudaTempBufferB.cleanup();
    tempBufferA.cleanup();
    tempBufferB.cleanup();
    cellCount = 0;
    globalFragmentToThermalCell.clear();
}

void HeatDomainRuntime::clearGlobalDomain() {
    hasGlobalDomainFlag = false;
    deviceTopology = {};
    fragmentIdGridBuffer = VK_NULL_HANDLE;
    fragmentIdGridBufferOffset = 0;
    volumeGridDim = glm::ivec3(0);
    advectionFaces.clear();
    advectionBoundaryFaces.clear();
    advectionBoundaryFaceElements.clear();
    vemMeshCache = vem::VEMMesh{};
    globalSolver.reset();
    cleanupTemperatureState();
    globalTopologyDirtyFlag = false;
    globalValuesDirtyFlag = false;
    globalAdvectionDirtyFlag = false;
    clearGlobalSynchronization();
    globalSolveInFlight = false;
    pendingDestinationIsA = false;
    cudaReadyCounter = 0;
    vulkanReleaseCounter = 0;
    pendingCudaReadyValue = 0;
    completedCudaReadyValue = 0;
    pendingSolveReleaseValue = 0;
    lastReaderReleaseValue[0] = 0;
    lastReaderReleaseValue[1] = 0;
    stagingCopyScheduled = false;
    advectionConnected = false;
    advectionFaceFluxCuda.cleanup();
    advectionBoundaryFluxCuda.cleanup();
    advectionFaceFlux.cleanup();
    advectionBoundaryFlux.cleanup();
    vulkanDeviceHandle = VK_NULL_HANDLE;
}

void HeatDomainRuntime::cleanup() {
    clearGlobalDomain();
    activeModels.clear();
}

uint32_t HeatDomainRuntime::resolveBoundaryConditionIndex(uint32_t element) const {
    if (element == UINT32_MAX) {
        return UINT32_MAX;
    }
    if (boundaryConditionByElement.empty()) {
        return 0u;
    }
    if (element >= boundaryConditionByElement.size()) {
        return UINT32_MAX;
    }
    return boundaryConditionByElement[element];
}

void HeatDomainRuntime::applyBoundaryConditionMapping() {
    if (vemMeshCache.faceBoundaryElements.size() == vemMeshCache.faceIncidences.size()) {
        for (size_t i = 0; i < vemMeshCache.faceIncidences.size(); ++i) {
            vemMeshCache.faceIncidences[i].boundaryCondition =
                resolveBoundaryConditionIndex(vemMeshCache.faceBoundaryElements[i]);
        }
    }
    if (advectionBoundaryFaces.size() == advectionBoundaryFaceElements.size()) {
        for (size_t i = 0; i < advectionBoundaryFaces.size(); ++i) {
            advectionBoundaryFaces[i].conditionIndex =
                resolveBoundaryConditionIndex(advectionBoundaryFaceElements[i]);
        }
    }
}

void HeatDomainRuntime::setBoundaryConditionMapping(const std::vector<uint32_t>& mapping) {
    if (boundaryConditionByElement == mapping) {
        return;
    }
    boundaryConditionByElement = mapping;
    if (hasGlobalDomainFlag) {
        applyBoundaryConditionMapping();
        globalTopologyDirtyFlag = true;
    }
}

std::vector<vem::DirichletTrace> HeatDomainRuntime::buildDirichletTraces(
    const vem::VEMMesh& vemMesh,
    const std::vector<float>& fixedCellTemperatures) const {
    std::unordered_map<uint32_t, float> traceToFixedTemp;
    const uint32_t cellCount = static_cast<uint32_t>(vemMesh.cells.size());
    for (uint32_t c = 0; c < cellCount; ++c) {
        if (std::isnan(fixedCellTemperatures[c])) continue;
        const float T_fix = fixedCellTemperatures[c];
        const vem::CellGeometry& cell = vemMesh.cells[c];
        for (uint32_t i = 0; i < cell.faceCount; ++i) {
            const uint32_t traceIndex = vemMesh.faceIncidences[cell.faceOffset + i].traceIndex;
            auto it = traceToFixedTemp.find(traceIndex);
            if (it == traceToFixedTemp.end()) {
                traceToFixedTemp[traceIndex] = T_fix;
            } else if (std::abs(it->second - T_fix) > 1e-3f) {
                std::cerr << "[HeatDomainRuntime] Warning: Dirichlet trace " << traceIndex
                          << " has conflicting temperatures between adjoining bodies: "
                          << it->second << " C vs " << T_fix << " C (retaining " << it->second << " C).\n";
            }
        }
    }
    std::vector<vem::DirichletTrace> dirichletTraces;
    dirichletTraces.reserve(traceToFixedTemp.size());
    for (const auto& [traceIdx, temp] : traceToFixedTemp) {
        dirichletTraces.push_back({ traceIdx, temp });
    }
    return dirichletTraces;
}

bool HeatDomainRuntime::extractVEMInputs(
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& models,
    HeatFluidRuntime* fluidRuntime,
    float fixedTimeStep,
    std::vector<float>& cellConductivity,
    std::vector<float>& cellCapacityOverDt,
    std::vector<float>& cellSourceAdditions,
    std::vector<float>& fixedCellTemperatures,
    std::vector<vem::BoundaryCondition>& vemBcs) const {

    if (!hasGlobalDomainFlag || vemMeshCache.cells.empty()) {
        return false;
    }

    const uint32_t cellCount = static_cast<uint32_t>(vemMeshCache.cells.size());
    cellConductivity.assign(cellCount, 0.0f);
    cellCapacityOverDt.assign(cellCount, 0.0f);
    cellSourceAdditions.assign(cellCount, 0.0f);
    fixedCellTemperatures.assign(cellCount, std::numeric_limits<float>::quiet_NaN());

    for (uint32_t c = 0; c < cellCount; ++c) {
        const vem::CellGeometry& cell = vemMeshCache.cells[c];
        float k = 0.0f;
        float rho = 0.0f;
        float cp = 0.0f;
        float qVol = 0.0f;
        bool isFixed = false;
        bool hasMaterial = false;

        if (cell.ownerModelId != UINT32_MAX) {
            const auto it = models.find(cell.ownerModelId);
            if (it == models.end() || !it->second) {
                std::cerr << "[HeatDomainRuntime] cell " << c
                          << " references missing model " << cell.ownerModelId << std::endl;
                return false;
            }
            k = it->second->getConductivity();
            rho = it->second->getDensity();
            cp = it->second->getSpecificHeat();
            qVol = it->second->getVolumetricPowerDensity();
            if (it->second->hasPrescribedTemperature()) {
                isFixed = true;
                fixedCellTemperatures[c] = it->second->getPrescribedTemperatureC();
            }
            hasMaterial = true;
        } else if (fluidRuntime) {
            k = fluidRuntime->getConductivity();
            rho = fluidRuntime->getDensity();
            cp = fluidRuntime->getSpecificHeat();
            hasMaterial = true;
        }

        if (!hasMaterial ||
            !std::isfinite(k) || !(k > 0.0f) ||
            !std::isfinite(rho) || !(rho > 0.0f) ||
            !std::isfinite(cp) || !(cp > 0.0f)) {
            std::cerr << "[HeatDomainRuntime] cell " << c
                      << " has invalid material properties (k=" << k
                      << ", rho=" << rho << ", cp=" << cp << ')' << std::endl;
            return false;
        }

        cellConductivity[c] = k;
        cellCapacityOverDt[c] = static_cast<float>((double(rho) * double(cp) * double(cell.volume)) / double(fixedTimeStep));
        if (!isFixed && qVol != 0.0f && std::isfinite(qVol)) {
            cellSourceAdditions[c] = static_cast<float>(double(qVol) * cell.volume);
        }
    }

    vemBcs.assign(domainBoundaries.size(), vem::BoundaryCondition{});
    for (size_t i = 0; i < domainBoundaries.size(); ++i) {
        const auto& bc = domainBoundaries[i];
        switch (bc.type) {
        case heat::BoundaryType::Adiabatic:
            vemBcs[i].type = vem::BoundaryType::Neumann;
            vemBcs[i].value = 0.0f;
            break;
        case heat::BoundaryType::Dirichlet:
            vemBcs[i].type = vem::BoundaryType::Dirichlet;
            vemBcs[i].value = bc.temperatureC;
            break;
        case heat::BoundaryType::Neumann:
            vemBcs[i].type = vem::BoundaryType::Neumann;
            vemBcs[i].value = bc.heatFlux;
            break;
        case heat::BoundaryType::Robin:
            vemBcs[i].type = vem::BoundaryType::Robin;
            vemBcs[i].robinCoefficient = bc.htc;
            vemBcs[i].referenceValue = bc.temperatureC;
            break;
        }
    }

    return true;
}

bool HeatDomainRuntime::rebuildGlobalSolver(
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& models,
    HeatFluidRuntime* fluidRuntime,
    VulkanDevice& vulkanDevice,
    float fixedTimeStep) {
    if (!releasePendingSolveWaitOnHost() || !waitGlobalSolveIdle()) {
        std::cerr << "[HeatDomainRuntime] rebuildGlobalSolver: synchronization failed\n";
        return false;
    }
    globalSolver.reset();

    if (!hasGlobalDomainFlag || vemMeshCache.cells.empty()) {
        return false;
    }

    std::vector<float> cellConductivity;
    std::vector<float> cellCapacityOverDt;
    std::vector<float> cellSourceAdditions;
    std::vector<float> fixedCellTemperatures;
    std::vector<vem::BoundaryCondition> vemBcs;
    if (!extractVEMInputs(models, fluidRuntime, fixedTimeStep,
                          cellConductivity, cellCapacityOverDt, cellSourceAdditions, fixedCellTemperatures, vemBcs)) {
        return false;
    }

    std::string meshValidationReason;
    if (!vem::validateMesh(vemMeshCache, cellConductivity, &meshValidationReason)) {
        std::cerr << "[HeatDomainRuntime] VEM mesh validation failed: "
                  << meshValidationReason << std::endl;
        return false;
    }
    for (auto& pair : vemMeshCache.traceCouplings) {
        pair.coefficientPerArea = HeatSimDefaults::contactConductance;
    }
    const uint32_t cellCount = static_cast<uint32_t>(vemMeshCache.cells.size());
    if (cellCount == 0 || vemMeshCache.totalTraceCount == 0 ||
        cellCapacityOverDt.size() != cellCount) {
        return false;
    }

    std::vector<vem::DirichletTrace> dirichletTraces = buildDirichletTraces(vemMeshCache, fixedCellTemperatures);

    vem::VEMTraceSystem traceSystem;
    if (!vem::VEMDiffusion::assembleTraceSystem(
            vemMeshCache.faceIncidences,
            vemMeshCache.cells,
            cellConductivity,
            cellCapacityOverDt,
            vemMeshCache.totalTraceCount,
            vemMeshCache.perfectContinuityPairs,
            vemBcs.data(),
            static_cast<uint32_t>(vemBcs.size()),
            vemMeshCache.traceCouplings,
            dirichletTraces,
            traceSystem)) {
        std::cerr << "[HeatDomainRuntime] VEMDiffusion::assembleTraceSystem FAILED\n";
        return false;
    }

    if (!ensureTemperatureState(vulkanDevice, cellCount)) {
        std::cerr << "[HeatDomainRuntime] unified temperature state unavailable\n";
        clearGlobalSynchronization();
        return false;
    }

    globalSolver = std::make_unique<HeatGlobalSolver>();
    globalSolver->setSolverParameters(solverMaxIterations, solverConvergenceTolerance);
    if (!globalSolver->initialize(
            vulkanDevice, traceSystem, cellCapacityOverDt, cellSourceAdditions,
            cudaTempBufferA.getPointer(), cudaTempBufferB.getPointer(),
            fixedCellTemperatures)) {
        globalSolver.reset();
        clearGlobalSynchronization();
        return false;
    }

    vulkanDeviceHandle = vulkanDevice.getDevice();
    const int cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());

    if (fluidRuntime && fluidRuntime->getNodeCount() > 0 && advectionInput.enabled) {
        if (advectionInput.faceFluxBufferSize > 0) {
            if (!advectionFaceFlux.isValid() || advectionFaceFlux.getSize() < advectionInput.faceFluxBufferSize) {
                advectionFaceFlux.cleanup();
                if (!advectionFaceFlux.initialize(vulkanDevice, advectionInput.faceFluxBufferSize,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                    globalSolver.reset();
                    clearGlobalSynchronization();
                    return false;
                }
            }
            if (!advectionFaceFluxCuda.ensureMapped(advectionFaceFlux, cudaDevice)) {
                globalSolver.reset();
                clearGlobalSynchronization();
                return false;
            }
        }
        if (advectionInput.boundaryFluxBufferSize > 0) {
            if (!advectionBoundaryFlux.isValid() || advectionBoundaryFlux.getSize() < advectionInput.boundaryFluxBufferSize) {
                advectionBoundaryFlux.cleanup();
                if (!advectionBoundaryFlux.initialize(vulkanDevice, advectionInput.boundaryFluxBufferSize,
                        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
                    globalSolver.reset();
                    clearGlobalSynchronization();
                    return false;
                }
            }
            if (!advectionBoundaryFluxCuda.ensureMapped(advectionBoundaryFlux, cudaDevice)) {
                globalSolver.reset();
                clearGlobalSynchronization();
                return false;
            }
        }

        {
            std::vector<float> cellVolumes(cellCount, 0.0f);
            for (uint32_t c = 0; c < cellCount; ++c) {
                cellVolumes[c] = static_cast<float>(vemMeshCache.cells[c].volume);
            }

            std::vector<float> inflowTemps;
            inflowTemps.reserve(domainBoundaries.size());
            for (const auto& bc : domainBoundaries) {
                inflowTemps.push_back(bc.inflowTemperatureC);
            }
            if (!globalSolver->configureAdvectionTopology(
                    static_cast<uint32_t>(advectionFaces.size()),
                    static_cast<uint32_t>(advectionBoundaryFaces.size()),
                    static_cast<uint32_t>(inflowTemps.size()),
                    advectionFaces, advectionBoundaryFaces,
                    reinterpret_cast<const float*>(advectionFaceFluxCuda.getPointer()),
                    reinterpret_cast<const float*>(advectionBoundaryFluxCuda.getPointer()),
                    cellVolumes)) {
                globalSolver.reset();
                clearGlobalSynchronization();
                return false;
            }
            if (!globalSolver->updateAdvectionStep(
                    inflowTemps.empty() ? nullptr : inflowTemps.data(),
                    static_cast<uint32_t>(inflowTemps.size()),
                    fixedTimeStep)) {
                return false;
            }
        }
    } else {
        advectionFaceFluxCuda.cleanup();
        advectionBoundaryFluxCuda.cleanup();
        advectionFaceFlux.cleanup();
        advectionBoundaryFlux.cleanup();
    }

    cudaReadyCounter = 0;
    vulkanReleaseCounter = 0;
    pendingCudaReadyValue = 0;
    completedCudaReadyValue = 0;
    pendingSolveReleaseValue = 0;
    lastReaderReleaseValue[0] = 0;
    lastReaderReleaseValue[1] = 0;
    globalSolveInFlight = false;
    globalTopologyDirtyFlag = false;
    globalValuesDirtyFlag = false;
    globalAdvectionDirtyFlag = false;
    clearGlobalSynchronization();
    return true;
}

bool HeatDomainRuntime::updateGlobalValues(
    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& models,
    HeatFluidRuntime* fluidRuntime,
    float fixedTimeStep) {
    if (!globalSolver) {
        return false;
    }
    if (!waitGlobalSolveIdle()) {
        std::cerr << "[HeatDomainRuntime] updateGlobalValues: failed to wait for solve idle\n";
        return false;
    }

    std::vector<float> cellConductivity;
    std::vector<float> cellCapacityOverDt;
    std::vector<float> cellSourceAdditions;
    std::vector<float> fixedCellTemperatures;
    std::vector<vem::BoundaryCondition> vemBcs;
    if (!extractVEMInputs(models, fluidRuntime, fixedTimeStep,
                          cellConductivity, cellCapacityOverDt, cellSourceAdditions, fixedCellTemperatures, vemBcs)) {
        return false;
    }

    // Geometry is cached from the last topology build, only coefficients change here
    if (vemMeshCache.cells.empty()) {
        std::cerr << "[HeatDomainRuntime] updateGlobalValues: VEM mesh missing (topology rebuild required)\n";
        return false;
    }
    std::vector<vem::DirichletTrace> dirichletTraces = buildDirichletTraces(vemMeshCache, fixedCellTemperatures);

    vem::VEMTraceSystem traceSystem;
    if (!vem::VEMDiffusion::assembleTraceSystem(
            vemMeshCache.faceIncidences,
            vemMeshCache.cells,
            cellConductivity,
            cellCapacityOverDt,
            vemMeshCache.totalTraceCount,
            vemMeshCache.perfectContinuityPairs,
            vemBcs.data(),
            static_cast<uint32_t>(vemBcs.size()),
            vemMeshCache.traceCouplings,
            dirichletTraces,
            traceSystem)) {
        return false;
    }

    if (!globalSolver->updateValues(traceSystem, cellCapacityOverDt, cellSourceAdditions, fixedCellTemperatures)) {
        return false;
    }

    globalValuesDirtyFlag = false;
    return true;
}

bool HeatDomainRuntime::advectionActive() const {
    const bool faceSourceReady = advectionInput.faceFluxBuffer != VK_NULL_HANDLE &&
        advectionInput.faceFluxBufferSize >=
            static_cast<VkDeviceSize>(advectionInput.faceCount) * sizeof(float);
    const bool boundarySourceReady = advectionInput.boundaryFaceCount == 0 ||
        (advectionInput.boundaryFluxBuffer != VK_NULL_HANDLE &&
         advectionInput.boundaryFluxBufferSize >=
             static_cast<VkDeviceSize>(advectionInput.boundaryFaceCount) * sizeof(float) &&
         advectionBoundaryFlux.isValid());

    return advectionInput.enabled && advectionConnected &&
        advectionInput.faceCount > 0 &&
        faceSourceReady && advectionFaceFlux.isValid() &&
        boundarySourceReady;
}

bool HeatDomainRuntime::updateGlobalAdvection(float fixedTimeStep) {
    if (!globalSolver) {
        return false;
    }
    if (globalSolveInFlight) {
        return true;
    }

    if (advectionActive()) {
        std::vector<float> inflowTemps;
        inflowTemps.reserve(domainBoundaries.size());
        for (const auto& bc : domainBoundaries) {
            inflowTemps.push_back(bc.inflowTemperatureC);
        }
        if (!globalSolver->updateAdvectionStep(
                inflowTemps.empty() ? nullptr : inflowTemps.data(),
                static_cast<uint32_t>(inflowTemps.size()),
                fixedTimeStep)) {
            return false;
        }
    }

    globalAdvectionDirtyFlag = false;
    return true;
}

bool HeatDomainRuntime::launchGlobalSolve(bool sourceIsA) {
    if (!globalSolver || globalSolveInFlight) {
        return false;
    }

    const uint64_t cudaReady = ++cudaReadyCounter;

    stagingCopyScheduled = advectionActive();

    // Destination overwrite only waits for its last real reader, staging copies wait on this frame submission
    const uint64_t destinationLastReader = lastReaderReleaseValue[sourceIsA ? 1u : 0u];
    pendingSolveReleaseValue = stagingCopyScheduled
        ? (vulkanReleaseCounter + 1)
        : (destinationLastReader != 0 ? destinationLastReader : (vulkanReleaseCounter + 1));

    if (!globalSolver->launch(sourceIsA, pendingSolveReleaseValue, cudaReady, stagingCopyScheduled)) {
        return false;
    }

    globalSolveInFlight = true;
    pendingDestinationIsA = !sourceIsA;
    pendingCudaReadyValue = cudaReady;
    return true;
}

HeatGlobalSolver::SolvePollResult HeatDomainRuntime::pollGlobalSolve(
    bool& completedDestinationIsA) {
    if (!globalSolveInFlight || !globalSolver) {
        return HeatGlobalSolver::SolvePollResult::Pending;
    }
    const auto result = globalSolver->poll();
    if (result == HeatGlobalSolver::SolvePollResult::Complete) {
        globalSolveInFlight = false;
        completedDestinationIsA = pendingDestinationIsA;
        completedCudaReadyValue = pendingCudaReadyValue;
        return result;
    }
    if (result == HeatGlobalSolver::SolvePollResult::Failed) {
        globalSolveInFlight = false;
    }
    return result;
}

void HeatDomainRuntime::prepareGlobalRenderSynchronization(bool newSolveCompleted) {
    clearGlobalSynchronization();
    if (!globalSolver) {
        return;
    }

    const uint64_t vulkanRelease = ++vulkanReleaseCounter;

    if (newSolveCompleted) {
        globalSynchronization.addWait(globalSolver->getCudaReadySemaphore(), completedCudaReadyValue, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
    }
    globalSynchronization.addSignal(globalSolver->getVulkanReleaseSemaphore(), vulkanRelease);
}

void HeatDomainRuntime::noteTemperatureReader(bool currentIsA) {
    if (!globalSolver) {
        return;
    }
    // Release value already assigned by prepareGlobalRenderSynchronization
    lastReaderReleaseValue[currentIsA ? 0u : 1u] = vulkanReleaseCounter;
}

void HeatDomainRuntime::recordAdvectionCopy(VkCommandBuffer commandBuffer) {
    if (!advectionStagingCopyScheduled()) return;
    const auto& adv = advectionInput;
    std::vector<VkBufferMemoryBarrier> barriers;
    if (adv.faceFluxBuffer != VK_NULL_HANDLE && getAdvectionFaceFluxBuffer() != VK_NULL_HANDLE && adv.faceFluxBufferSize > 0) {
        VkBufferCopy copyRegion{};
        copyRegion.size = adv.faceFluxBufferSize;
        vkCmdCopyBuffer(commandBuffer, adv.faceFluxBuffer, getAdvectionFaceFluxBuffer(), 1, &copyRegion);

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        barrier.buffer = getAdvectionFaceFluxBuffer();
        barrier.offset = 0;
        barrier.size = adv.faceFluxBufferSize;
        barriers.push_back(barrier);
    }
    if (adv.boundaryFluxBuffer != VK_NULL_HANDLE && getAdvectionBoundaryFluxBuffer() != VK_NULL_HANDLE && adv.boundaryFluxBufferSize > 0) {
        VkBufferCopy copyRegion{};
        copyRegion.size = adv.boundaryFluxBufferSize;
        vkCmdCopyBuffer(commandBuffer, adv.boundaryFluxBuffer, getAdvectionBoundaryFluxBuffer(), 1, &copyRegion);

        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        barrier.buffer = getAdvectionBoundaryFluxBuffer();
        barrier.offset = 0;
        barrier.size = adv.boundaryFluxBufferSize;
        barriers.push_back(barrier);
    }
    if (!barriers.empty()) {
        vkCmdPipelineBarrier(
            commandBuffer,
            VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
            0, 0, nullptr,
            static_cast<uint32_t>(barriers.size()), barriers.data(),
            0, nullptr);
    }
}

bool HeatDomainRuntime::resetTemperatures(
    HeatFluidRuntime* fluidRuntime,
    MemoryAllocator& memoryAllocator,
    CommandPool& transferCommandPool) {
    if (!hasGlobalDomainFlag || cellCount == 0 ||
        size_t(cellCount) != vemMeshCache.cells.size() ||
        !tempBufferA.isValid() || !tempBufferB.isValid()) {
        std::cerr << "[HeatDomainRuntime] resetTemperatures: unified temperature state unavailable\n";
        return false;
    }

    const float fluidResetTemperatureC = fluidRuntime
        ? fluidRuntime->getInitialTemperatureC()
        : HeatSimDefaults::ambientTemperatureC;
    std::vector<float> temperatures(cellCount, fluidResetTemperatureC);
    for (uint32_t c = 0; c < cellCount; ++c) {
        const uint32_t ownerModelId = vemMeshCache.cells[c].ownerModelId;
        if (ownerModelId == UINT32_MAX) {
            continue;
        }
        const auto it = activeModels.find(ownerModelId);
        if (it == activeModels.end() || !it->second) {
            std::cerr << "[HeatDomainRuntime] resetTemperatures: missing model "
                      << ownerModelId << " for cell " << c << "\n";
            return false;
        }
        temperatures[c] = it->second->hasPrescribedTemperature()
            ? it->second->getPrescribedTemperatureC()
            : it->second->getInitialTemperatureC();
    }

    const VkDeviceSize bufferSize =
        static_cast<VkDeviceSize>(cellCount) * sizeof(float);
    VkBuffer stagingBuffer = VK_NULL_HANDLE;
    VkDeviceSize stagingOffset = 0;
    void* stagingMapped = nullptr;
    if (createStagingBuffer(
            memoryAllocator, bufferSize, stagingBuffer, stagingOffset,
            &stagingMapped) != VK_SUCCESS || !stagingMapped) {
        std::cerr << "[HeatDomainRuntime] resetTemperatures: staging allocation failed\n";
        return false;
    }
    std::memcpy(stagingMapped, temperatures.data(),
                static_cast<size_t>(bufferSize));

    VkCommandBuffer cmd = transferCommandPool.beginCommands();
    if (cmd == VK_NULL_HANDLE) {
        memoryAllocator.free(stagingBuffer, stagingOffset);
        return false;
    }
    VkBufferCopy regionA{};
    regionA.srcOffset = stagingOffset;
    regionA.dstOffset = 0;
    regionA.size = bufferSize;
    vkCmdCopyBuffer(cmd, stagingBuffer, tempBufferA.getBuffer(), 1, &regionA);
    VkBufferCopy regionB{};
    regionB.srcOffset = stagingOffset;
    regionB.dstOffset = 0;
    regionB.size = bufferSize;
    vkCmdCopyBuffer(cmd, stagingBuffer, tempBufferB.getBuffer(), 1, &regionB);

    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
    barrier.buffer = tempBufferA.getBuffer();
    barrier.offset = 0;
    barrier.size = bufferSize;
    VkBufferMemoryBarrier barrierB = barrier;
    barrierB.buffer = tempBufferB.getBuffer();
    VkBufferMemoryBarrier barriers[2] = {barrier, barrierB};
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        2, barriers,
        0, nullptr);

    if (!transferCommandPool.endCommands(cmd)) {
        memoryAllocator.free(stagingBuffer, stagingOffset);
        std::cerr << "[HeatDomainRuntime] resetTemperatures: transfer submission failed\n";
        return false;
    }
    memoryAllocator.free(stagingBuffer, stagingOffset);
    return true;
}

bool HeatDomainRuntime::waitGlobalSolveIdle() {
    if (globalSolver) {
        if (!globalSolver->waitIdle()) {
            std::cerr << "[HeatDomainRuntime] failed to wait for heat solve idle\n";
            return false;
        }
    }
    globalSolveInFlight = false;
    return true;
}

bool HeatDomainRuntime::releasePendingSolveWaitOnHost() {
    if (!globalSolver || pendingSolveReleaseValue == 0) {
        return true;
    }
    if (vulkanDeviceHandle == VK_NULL_HANDLE) {
        std::cerr << "[HeatDomainRuntime] cannot release pending solve wait without a Vulkan device\n";
        return false;
    }

    const VkSemaphore semaphore = globalSolver->getVulkanReleaseSemaphore();
    uint64_t current = 0;
    if (semaphore == VK_NULL_HANDLE ||
        vkGetSemaphoreCounterValue(vulkanDeviceHandle, semaphore, &current) != VK_SUCCESS) {
        std::cerr << "[HeatDomainRuntime] failed to query pending solve release semaphore\n";
        return false;
    }
    if (current < pendingSolveReleaseValue) {
        VkSemaphoreSignalInfo signalInfo{};
        signalInfo.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
        signalInfo.semaphore = semaphore;
        signalInfo.value = pendingSolveReleaseValue;
        const VkResult signalResult = vkSignalSemaphore(vulkanDeviceHandle, &signalInfo);
        if (signalResult != VK_SUCCESS) {
            std::cerr << "[HeatDomainRuntime] failed to signal pending solve release semaphore VkResult=" << static_cast<int>(signalResult) << "\n";
            return false;
        }
    }
    pendingSolveReleaseValue = 0;
    return true;
}




