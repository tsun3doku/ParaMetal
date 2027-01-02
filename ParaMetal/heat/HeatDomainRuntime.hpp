#pragma once

#include "framegraph/ComputePass.hpp"

#include <cstdint>
#include <glm/glm.hpp>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <vulkan/vulkan.h>

#include "heat/HeatGlobalSolver.hpp"
#include "heat/HeatSystemPresets.hpp"
#include "heat/HeatBoundaryConditions.hpp"
#include "heat/HeatGpuStructs.hpp"
#include "vem/VEMMeshBuilder.hpp"
#include "cuda/CudaExternalBuffer.hpp"
#include "vulkan/VulkanExternalBuffer.hpp"

class HeatModelRuntime;
class CommandPool;
class HeatFluidRuntime;
class MemoryAllocator;
class VulkanDevice;

class HeatDomainRuntime {
public:
    static constexpr uint32_t InvalidSolverNode = 0xFFFFFFFFu;

    struct DeviceTopology {
        const uint32_t* fragmentOwnerModelIds = nullptr;
        const glm::dvec3* fragmentCentroids = nullptr;
        const uint32_t* faceFragmentA = nullptr;
        const uint32_t* faceFragmentB = nullptr;
        uint32_t fragmentCount = 0;
        uint32_t faceCount = 0;
        std::vector<uint32_t> surfaceIncidenceRuntimeModelIds;
        std::vector<uint32_t> surfaceIncidenceVertexCounts;
        const uint32_t* surfaceIncidenceVertexOffsets = nullptr;
        const uint32_t* surfaceIncidenceVertexFragments = nullptr;
    };

    ~HeatDomainRuntime();

    void setDeviceTopology(const DeviceTopology& topology) { deviceTopology = topology; }
    const DeviceTopology& getDeviceTopology() const { return deviceTopology; }

    const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& getActiveModels() const { return activeModels; }
    HeatModelRuntime* getModelByRuntimeId(uint32_t runtimeModelId) const;
    void removeModelsNotIn(const std::unordered_set<uint32_t>& runtimeModelIds);
    void setModel(uint32_t runtimeModelId, std::unique_ptr<HeatModelRuntime> model);
    void removeModel(uint32_t runtimeModelId);

    void cleanup();

    bool hasGlobalDomain() const { return hasGlobalDomainFlag; }
    bool ensureTemperatureState(VulkanDevice& vulkanDevice, uint32_t cellCount);
    void cleanupTemperatureState();
    uint32_t getCellCount() const { return cellCount; }
    VkBuffer getTempBufferA() const { return tempBufferA.getBuffer(); }
    VkBuffer getTempBufferB() const { return tempBufferB.getBuffer(); }
    const CudaExternalBuffer& getCudaTempBufferA() const { return cudaTempBufferA; }
    const CudaExternalBuffer& getCudaTempBufferB() const { return cudaTempBufferB; }
    const std::vector<uint32_t>& getGlobalFragmentToThermalCell() const {
        return globalFragmentToThermalCell;
    }
    bool configureGlobalDomain(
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
        VkBuffer fragmentIdGridBuffer,
        VkDeviceSize fragmentIdGridBufferOffset,
        const glm::ivec3& volumeGridDim);
    void clearGlobalDomain();

    VkBuffer getFragmentIdGridBuffer() const { return fragmentIdGridBuffer; }
    VkDeviceSize getFragmentIdGridBufferOffset() const { return fragmentIdGridBufferOffset; }
    const glm::ivec3& getVolumeGridDim() const { return volumeGridDim; }
    const vem::VEMMesh& getVemMesh() const { return vemMeshCache; }

    bool hasGlobalSolver() const { return globalSolver != nullptr; }
    bool globalTopologyDirty() const { return globalTopologyDirtyFlag; }
    bool globalValuesDirty() const { return globalValuesDirtyFlag; }
    bool globalAdvectionDirty() const { return globalAdvectionDirtyFlag; }
    void markGlobalTopologyDirty() { globalTopologyDirtyFlag = true; }
    void markGlobalValuesDirty() { globalValuesDirtyFlag = true; }
    void markAdvectionDirty() { globalAdvectionDirtyFlag = true; }

    void setDomainBoundaryConditions(const heat::DomainBoundaryConditions& boundaries) {
        domainBoundaries = boundaries.empty()
            ? heat::createDefaultDomainBoundaries(HeatSimDefaults::ambientTemperatureC)
            : boundaries;
    }
    void setBoundaryConditionMapping(const std::vector<uint32_t>& mapping);

    struct AdvectionInput {
        bool enabled = false;
        // Canonical per-face fluxes on shared fluid faces
        VkBuffer faceFluxBuffer = VK_NULL_HANDLE;
        VkDeviceSize faceFluxBufferSize = 0;
        VkBuffer boundaryFluxBuffer = VK_NULL_HANDLE;
        VkDeviceSize boundaryFluxBufferSize = 0;
        uint32_t faceCount = 0;
        uint32_t boundaryFaceCount = 0;
    };

    void setAdvectionInput(const AdvectionInput& input) {
        advectionInput = input;
        globalAdvectionDirtyFlag = true;
    }

    void clearAdvectionInput() {
        advectionInput = {};
        globalAdvectionDirtyFlag = true;
    }

    // Update advection connection availability
    void setAdvectionConnected(bool connected) {
        if (advectionConnected == connected) {
            return;
        }
        advectionConnected = connected;
        globalAdvectionDirtyFlag = true;
    }

    bool advectionStagingCopyScheduled() const { return stagingCopyScheduled; }
    void resetAdvectionStagingCopySchedule() { stagingCopyScheduled = false; }

    bool rebuildGlobalSolver(
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& models,
        HeatFluidRuntime* fluidRuntime,
        VulkanDevice& vulkanDevice,
        float fixedTimeStep);
    bool updateGlobalValues(
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& models,
        HeatFluidRuntime* fluidRuntime,
        float fixedTimeStep);
    bool updateGlobalAdvection(float fixedTimeStep);
    bool launchGlobalSolve(bool sourceIsA);
    HeatGlobalSolver::SolvePollResult pollGlobalSolve(bool& completedDestinationIsA);
    bool isGlobalSolveInFlight() const { return globalSolveInFlight; }
    void prepareGlobalRenderSynchronization(bool newSolveCompleted);
    void noteTemperatureReader(bool currentIsA);
    void recordAdvectionCopy(VkCommandBuffer commandBuffer);
    bool resetTemperatures(
        HeatFluidRuntime* fluidRuntime,
        MemoryAllocator& memoryAllocator,
        CommandPool& transferCommandPool);
    bool waitGlobalSolveIdle();
    bool releasePendingSolveWaitOnHost();
    bool hasSolveFailed() const { return globalSolver ? globalSolver->hasSolveFailed() : false; }

    void setGlobalSolverParameters(uint32_t maxIterations, float convergenceTolerance) {
        solverMaxIterations = maxIterations;
        solverConvergenceTolerance = convergenceTolerance;
        if (globalSolver) globalSolver->setSolverParameters(maxIterations, convergenceTolerance);
    }

    float getLastSolveMs() const {
        return globalSolver ? globalSolver->getLastSolveMs() : 0.0f;
    }

    ComputePass::Synchronization getGlobalSynchronization() const { return globalSynchronization; }
    void clearGlobalSynchronization() { globalSynchronization = ComputePass::Synchronization{}; }

    VkBuffer getAdvectionFaceFluxBuffer() const { return advectionFaceFlux.getBuffer(); }
    VkBuffer getAdvectionBoundaryFluxBuffer() const { return advectionBoundaryFlux.getBuffer(); }
    const AdvectionInput& getAdvectionInput() const { return advectionInput; }

private:
    bool advectionActive() const;
    bool extractVEMInputs(
        const std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>>& models,
        HeatFluidRuntime* fluidRuntime,
        float fixedTimeStep,
        std::vector<float>& cellConductivity,
        std::vector<float>& cellCapacityOverDt,
        std::vector<float>& cellSourceAdditions,
        std::vector<float>& fixedCellTemperatures,
        std::vector<vem::BoundaryCondition>& vemBcs) const;

    uint32_t resolveBoundaryConditionIndex(uint32_t element) const;
    void applyBoundaryConditionMapping();

    std::vector<vem::DirichletTrace> buildDirichletTraces(
        const vem::VEMMesh& vemMesh,
        const std::vector<float>& fixedCellTemperatures) const;

    std::unordered_map<uint32_t, std::unique_ptr<HeatModelRuntime>> activeModels;

    bool hasGlobalDomainFlag = false;
    DeviceTopology deviceTopology;
    VkBuffer fragmentIdGridBuffer = VK_NULL_HANDLE;
    VkDeviceSize fragmentIdGridBufferOffset = 0;
    glm::ivec3 volumeGridDim{0};
    std::vector<heat::AdvectionFace> advectionFaces;
    std::vector<heat::AdvectionBoundaryFace> advectionBoundaryFaces;
    std::vector<uint32_t> advectionBoundaryFaceElements;
    // Cached VEM mesh from last topology build
    vem::VEMMesh vemMeshCache;
    heat::DomainBoundaryConditions domainBoundaries = heat::createDefaultDomainBoundaries(HeatSimDefaults::ambientTemperatureC);
    std::vector<uint32_t> boundaryConditionByElement;

    bool globalTopologyDirtyFlag = false;
    bool globalValuesDirtyFlag = false;
    bool globalAdvectionDirtyFlag = false;

    std::unique_ptr<HeatGlobalSolver> globalSolver;
    uint32_t solverMaxIterations = 0;
    float solverConvergenceTolerance = 0.0f;
    ComputePass::Synchronization globalSynchronization;
    bool globalSolveInFlight = false;
    bool pendingDestinationIsA = false;
    uint64_t cudaReadyCounter = 0;
    uint64_t vulkanReleaseCounter = 0;
    uint64_t pendingCudaReadyValue = 0;
    uint64_t completedCudaReadyValue = 0;
    uint64_t pendingSolveReleaseValue = 0;
    uint64_t lastReaderReleaseValue[2] = {0, 0};

    VulkanExternalBuffer tempBufferA;
    VulkanExternalBuffer tempBufferB;
    CudaExternalBuffer cudaTempBufferA;
    CudaExternalBuffer cudaTempBufferB;
    uint32_t cellCount = 0;
    std::vector<uint32_t> globalFragmentToThermalCell;

    AdvectionInput advectionInput{};
    bool advectionConnected = false;
    bool stagingCopyScheduled = false;
    VulkanExternalBuffer advectionFaceFlux;
    VulkanExternalBuffer advectionBoundaryFlux;
    CudaExternalBuffer advectionFaceFluxCuda;
    CudaExternalBuffer advectionBoundaryFluxCuda;
    VkDevice vulkanDeviceHandle = VK_NULL_HANDLE;
};


