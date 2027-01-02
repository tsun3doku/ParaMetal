#pragma once

#include "HeatGpuStructs.hpp"
#include "../vem/VEMDiffusion.hpp"

#include <cstdint>
#include <memory>
#include <vector>
#include <vulkan/vulkan.h>

class VulkanDevice;

class HeatGlobalSolver {
public:
    HeatGlobalSolver();
    ~HeatGlobalSolver();

    HeatGlobalSolver(const HeatGlobalSolver&) = delete;
    HeatGlobalSolver& operator=(const HeatGlobalSolver&) = delete;

    bool initialize(
        VulkanDevice& vulkanDevice,
        const vem::VEMTraceSystem& traceSystem,
        const std::vector<float>& cellCapacityOverDt,
        const std::vector<float>& cellSourceAdditions,
        float* unifiedStateA,
        float* unifiedStateB,
        const std::vector<float>& fixedCellTemperatures = {});

    enum class SolvePollResult {
        Pending,
        Complete,
        Failed
    };

    bool launch(
        bool sourceIsA,
        uint64_t releaseValue,
        uint64_t cudaReadyValue,
        bool runAdvection);

    SolvePollResult poll() const;
    bool waitIdle();

    bool updateValues(
        const vem::VEMTraceSystem& traceSystem,
        const std::vector<float>& cellCapacityOverDt,
        const std::vector<float>& cellSourceAdditions,
        const std::vector<float>& fixedCellTemperatures = {});

    bool configureAdvectionTopology(
        uint32_t faceCount,
        uint32_t boundaryFaceCount,
        uint32_t inflowTemperatureCount,
        const std::vector<heat::AdvectionFace>& faces,
        const std::vector<heat::AdvectionBoundaryFace>& boundaryFaces,
        const float* deviceFaceFlux,
        const float* deviceBoundaryFlux,
        const std::vector<float>& cellVolumes);

    bool updateAdvectionStep(
        const float* inflowTemperaturesC,
        uint32_t inflowTemperatureCount,
        float stepDt);

    VkSemaphore getCudaReadySemaphore() const;
    VkSemaphore getVulkanReleaseSemaphore() const;
    bool hasSolveFailed() const;
    void setSolverParameters(uint32_t maxIterations, float convergenceTolerance);
    float getLastSolveMs() const;

private:
    class Implementation;
    std::unique_ptr<Implementation> implementation;
};
