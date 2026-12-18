#pragma once

#include <cstdint>

#include <glm/glm.hpp>

#include "CFDBoundaryConditions.hpp"
#include "CFDGpuStructs.hpp"
#include "CFDReconstruction.hpp"
#include "CFDRuntime.hpp"
#include "cuda/momentum/CFDMomentumKernels.cuh"
#include "cuda/time/CFDTimeIntegration.cuh"
#include "cuda/viscosity/CFDViscosity.cuh"
#include "../cuda/CudaBuffer.cuh"
#include "../cuda/amg/CudaAmgSolver.cuh"
#include "../cuda/amg/CudaAmgHierarchy.cuh"
#include "../cuda/SubcycleTimestep.cuh"

class VulkanDevice;

namespace cfd {

class CFDSolver {
public:
    CFDSolver();
    ~CFDSolver();

    bool initialize(VulkanDevice& vulkanDevice);

    bool buildTopology(
        const CFDRuntime& runtime,
        const glm::dvec3* fragmentCentroids,
        const double* fragmentVolumes,
        const uint32_t* faceFragmentA,
        const double* faceAreasA,
        const double* faceAreasB,
        const glm::dvec3* faceAreaVectorsA,
        const glm::dvec3* faceAreaVectorsB,
        const glm::dvec3* faceMomentsA,
        const glm::dvec3* faceMomentsB,
        const uint32_t* faceLoopOffsets,
        const uint32_t* loopVertexOffsets,
        const glm::dvec3* loopVertices,
        uint32_t domainFaceCount,
        uint32_t loopCount,
        uint32_t loopVertexCount);

    bool bindOutput(
        glm::vec4* velocityVec4,
        float* canonicalFaceFlux,
        uint32_t canonicalFaceCount,
        float* canonicalBoundaryFlux,
        uint32_t canonicalBoundaryFaceCount,
        float4* velocityGradients = nullptr);

    bool bindCompletionSemaphore(cudaExternalSemaphore_t semaphore);
    bool bindReleaseSemaphore(cudaExternalSemaphore_t semaphore);

    bool initializeVelocity(const glm::vec3& initialVelocity);
    bool setBoundaryConditions(const DomainBoundaryConditions& conditions);
    bool configureNumerics(
        uint8_t timeScheme, uint8_t momentumFlux, uint8_t viscosityModel,
        uint8_t reconstructionScheme = 0u);
    bool configurePressureSolver(uint32_t maxIterations, float tolerance);

    enum class StepOutcome {
        Completed,
        Failed,
    };

    StepOutcome stepCfd(
        float kinematicViscosity,
        float macroDt,
        float targetCourant = 0.5f,
        uint64_t completionValue = 0,
        uint64_t releaseWaitValue = 0);

    bool waitForRelease(uint64_t value);

    int getCudaDevice() const { return cudaDevice; }
    bool hasFailed() const { return failed; }
    float getLastStepGpuMs() const { return lastStepGpuMs; }

    void cleanup();

private:
    struct CFDFlowBuffers {
        cudaUtils::CudaBuffer<glm::vec4> u0;
        cudaUtils::CudaBuffer<glm::vec4> uA;
        cudaUtils::CudaBuffer<glm::vec4> uB;
        cudaUtils::CudaBuffer<float> acceptedFaceFlux;
        cudaUtils::CudaBuffer<float> stageFaceFlux;
    };

    struct CFDMomentumBuffers {
        cudaUtils::CudaBuffer<glm::vec4> rhs;
        cudaUtils::CudaBuffer<float4> faceMomentumFlux;
        cudaUtils::CudaBuffer<float> coefficients;
        cudaUtils::CudaBuffer<uint32_t> error;
    };

    struct CFDViscousBuffers {
        cudaUtils::CudaBuffer<float4> cellGradients;
        cudaUtils::CudaBuffer<float> cellRate;
    };

    struct CFDPressureSystem {
        cudaUtils::CudaBuffer<float> x;
        cudaUtils::CudaBuffer<float> b;
        cudaUtils::CudaBuffer<float> bSolver;
        cudaUtils::CudaBuffer<float> Ap;
        cudaUtils::CudaBuffer<float> r;
        cudaUtils::CudaBuffer<float> z;
        cudaUtils::CudaBuffer<float> p;
        cudaUtils::CudaBuffer<cudaPcg::PcgStatus> status;
        cudaUtils::CudaBuffer<cudaPcg::PcgConfig> config;
        cudaUtils::CudaBuffer<int> successFlag;
        cudaUtils::CudaBuffer<uint32_t> error;
        cudaUtils::CudaBuffer<uint32_t> componentHasOutlet;
        cudaUtils::CudaBuffer<uint32_t> gaugeMask;
        cudaUtils::CudaBuffer<uint32_t> factorOffsets;
        cudaUtils::CudaBuffer<uint32_t> factorNeighbors;
        cudaUtils::CudaBuffer<float3> factorHalfAreas;
        cudaUtils::CudaBuffer<double3> factorOutletAreas;
        cudaUtils::CudaBuffer<double3> factorWork;
        cudaUtils::CudaBuffer<float> componentRhsSum;
        cudaUtils::CudaBuffer<float> componentRhsAbsSum;
        cudaAmg::AmgHierarchy amg;
        uint32_t componentCount = 0u;
        cudaGraphExec_t compatibleGraphExec = nullptr;

        cudaSpmv::FactorizedOperator factorizedOperator(
            const float* volumes) {
            return {factorOffsets.get(), factorNeighbors.get(),
                    factorHalfAreas.get(), factorOutletAreas.get(), volumes,
                    gaugeMask.get(), factorWork.get(),
                    amg.physicalToSolverCuda()};
        }
    };

    struct CFDSubcycleBuffers {
        cudaUtils::CudaBuffer<float> cellRates;
        cudaUtils::CudaBuffer<float> maxRate;
        cudaUtils::CudaBuffer<uint32_t> invalidFlag;
        cudaUtils::CudaBuffer<float> macroDt;
        cudaUtils::CudaBuffer<cudaSubcycle::SubcycleTimestep> timestep;
        cudaUtils::CudaBuffer<uint32_t> iteration;
    };

    void waitForIdle();
    void clearTopology();
    bool initializeFaceFlux(cudaStream_t stream);
    bool buildCompatiblePressureOperator(const CFDRuntime& runtime, cudaStream_t stream);
    bool buildCompatiblePressureGraph();
    bool buildViscousRates(const CFDRuntime& runtime, cudaStream_t stream);
    bool auditViscousOperator(const CFDRuntime& runtime, cudaStream_t stream);
    bool evaluateMomentum(const glm::vec4* velocity, const float* faceFlux, glm::vec4* residual, float viscosity, cudaStream_t stream);
    bool buildVelocityFaceFlux(const glm::vec4* velocity, float* faceFlux, cudaStream_t stream);
    bool prepareCompatibleVelocityProjection(const glm::vec4* velocity, cudaStream_t stream);
    bool finishCompatibleVelocityProjection(glm::vec4* velocity, float* faceFlux, cudaStream_t stream);
    bool projectCompatibleVelocity(glm::vec4* velocity, float* faceFlux, cudaStream_t stream);
    bool buildMacrostepGraph(float viscosity, float targetCourant, cudaStream_t stream);
    bool publishCompletedState();
    bool submitFlowValidation(cudaStream_t stream);
    bool projectionSucceeded();

    int cudaDevice = -1;
    cudaStream_t flowStream = nullptr;
    bool initialized = false;
    bool failed = false;

    const CFDRuntime* runtime = nullptr;

    CFDReconstruction reconstruction;

    uint32_t fluidNodeCount = 0u;
    uint32_t faceCount = 0u;
    uint32_t boundaryFaceCount = 0u;

    CFDFlowBuffers flow;
    CFDMomentumBuffers momentum;
    CFDViscousBuffers viscous;
    CFDPressureSystem pressure;
    CFDSubcycleBuffers subcycle;

    momentumKernels::MomentumFluxMode momentumFluxMode = momentumKernels::MomentumFluxMode::Upwind;
    timeIntegration::TimeIntegrationScheme timeScheme = timeIntegration::TimeIntegrationScheme::SSPRK43;
    uint32_t pressureMaxIterations = 400u;
    float pressureTolerance = 3.0e-5f;

    cudaUtils::CudaBuffer<BoundaryConditionGpu> boundaryConditionGpu;

    glm::vec4* externalVelocity = nullptr;
    float4* externalVelocityGradients = nullptr;
    float* externalCanonicalFaceFlux = nullptr;
    uint32_t externalCanonicalFaceCount = 0u;
    float* externalCanonicalBoundaryFlux = nullptr;
    uint32_t externalCanonicalBoundaryFaceCount = 0u;

    cudaExternalSemaphore_t completionSemaphore = nullptr;
    cudaExternalSemaphore_t releaseSemaphore = nullptr;

    static constexpr uint32_t MaxCfdSubsteps = 1024u;
    cudaGraphExec_t macrostepExec = nullptr;
    float macrostepGraphViscosity = 0.0f;
    float macrostepGraphTolerance = 0.0f;
    float macrostepGraphCourant = 0.0f;
    float lastStepGpuMs = 0.0f;
    cudaEvent_t stepStart = nullptr;
    cudaEvent_t stepEnd = nullptr;

    DomainBoundaryConditions boundaryConditions = createDefaultDomainBoundaries();

};

} // namespace cfd
