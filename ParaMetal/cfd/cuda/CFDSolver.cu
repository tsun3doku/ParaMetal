#include "../CFDSolver.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <vector>

#include "../../cuda/CudaCheck.cuh"
#include "../../cuda/CudaVulkanDevice.hpp"
#include "../../vulkan/VulkanDevice.hpp"
#include "CFDSolverKernels.cuh"

namespace cfd {

CFDSolver::CFDSolver() = default;

CFDSolver::~CFDSolver() {
    cleanup();
}

bool CFDSolver::initialize(VulkanDevice& vulkanDevice) {
    cleanup();
    cudaDevice = cudaVulkan::findDevice(vulkanDevice.getPhysicalDevice());
    if (cudaDevice < 0) {
        std::cerr << "[CFDSolver] invalid CUDA device\n";
        return false;
    }
    if (!cudaUtils::cudaCheck(cudaSetDevice(cudaDevice), "cudaSetDevice")) {
        return false;
    }
    if (!cudaUtils::cudaCheck(cudaStreamCreateWithFlags(&flowStream, cudaStreamNonBlocking), "create flow stream")) {
        return false;
    }
    if (!cudaUtils::cudaCheck(cudaEventCreate(&stepStart), "create step start event") ||
        !cudaUtils::cudaCheck(cudaEventCreate(&stepEnd), "create step end event")) {
        return false;
    }
    const uint32_t conditionCount = boundaryConditionCount();
    if (!boundaryConditionGpu.allocate(conditionCount)) {
        return false;
    }
    const std::vector<BoundaryConditionGpu> gpuConditions =
        buildGpuConditionTable(boundaryConditions);
    if (!boundaryConditionGpu.uploadAsync(
            gpuConditions.data(), conditionCount, flowStream) ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(flowStream), "sync boundary conditions")) {
        return false;
    }
    initialized = true;
    return true;
}

bool CFDSolver::bindOutput(
    glm::vec4* velocityVec4,
    float* canonicalFaceFlux,
    uint32_t canonicalFaceCount,
    float* canonicalBoundaryFlux,
    uint32_t canonicalBoundaryFaceCount,
    float4* velocityGradients) {
    externalVelocity = velocityVec4;
    externalCanonicalFaceFlux = canonicalFaceFlux;
    externalCanonicalFaceCount = canonicalFaceCount;
    externalCanonicalBoundaryFlux = canonicalBoundaryFlux;
    externalCanonicalBoundaryFaceCount = canonicalBoundaryFaceCount;
    externalVelocityGradients = velocityGradients;
    return true;
}

void CFDSolver::clearTopology() {
    reconstruction.reset();
    runtime = nullptr;
    if (macrostepExec != nullptr) {
        cudaGraphExecDestroy(macrostepExec);
        macrostepExec = nullptr;
    }
    macrostepGraphViscosity = 0.0f;
    macrostepGraphTolerance = 0.0f;
    macrostepGraphCourant = 0.0f;
    if (pressure.compatibleGraphExec != nullptr) {
        cudaGraphExecDestroy(pressure.compatibleGraphExec);
        pressure.compatibleGraphExec = nullptr;
    }
    flow = CFDFlowBuffers{};
    momentum = CFDMomentumBuffers{};
    viscous = CFDViscousBuffers{};
    pressure = CFDPressureSystem{};
    subcycle = CFDSubcycleBuffers{};
    fluidNodeCount = 0u;
    faceCount = 0u;
    boundaryFaceCount = 0u;
    failed = false;
}

void CFDSolver::cleanup() {
    if (flowStream != nullptr) {
        cudaStreamSynchronize(flowStream);
    }
    clearTopology();
    if (stepEnd != nullptr) {
        cudaEventDestroy(stepEnd);
        stepEnd = nullptr;
    }
    if (stepStart != nullptr) {
        cudaEventDestroy(stepStart);
        stepStart = nullptr;
    }
    if (flowStream != nullptr) {
        cudaStreamDestroy(flowStream);
        flowStream = nullptr;
    }
    boundaryConditionGpu.reset();
    boundaryConditions.clear();
    boundaryMappingHash = 0;
    boundaryTypeHash = 0;
    boundaryValueHash = 0;
    externalVelocity = nullptr;
    externalVelocityGradients = nullptr;
    externalCanonicalFaceFlux = nullptr;
    externalCanonicalFaceCount = 0u;
    externalCanonicalBoundaryFlux = nullptr;
    externalCanonicalBoundaryFaceCount = 0u;
    cudaDevice = -1;
    initialized = false;
    lastStepGpuMs = 0.0f;
}

void CFDSolver::waitForIdle() {
    if (flowStream != nullptr) {
        cudaStreamSynchronize(flowStream);
    }
}

bool CFDSolver::buildTopology(
    const CFDRuntime& runtime,
    const glm::dvec3* fragmentCentroids,
    const double* fragmentVolumes,
    const uint32_t* faceFragmentA,
    const double* faceAreas,
    const glm::dvec3* faceAreaVectors,
    const glm::dvec3* faceMoments,
    const uint32_t* faceLoopOffsets,
    const uint32_t* loopVertexOffsets,
    const glm::dvec3* loopVertices,
    uint32_t domainFaceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount) {
    if (!initialized || cudaDevice < 0) return false;
    if (!cudaUtils::cudaCheck(cudaSetDevice(cudaDevice), "set CFD device")) {
        return false;
    }
    waitForIdle();
    clearTopology();

    // Publish runtime volumes before building the pressure operator and graph
    this->runtime = &runtime;
    cudaStream_t stream = flowStream;

    fluidNodeCount = runtime.getFluidNodeCount();
    faceCount = runtime.flowFaceCount();
    boundaryFaceCount = runtime.flowBoundaryFaceCount();
    if (fluidNodeCount == 0u) return true;

    const uint32_t totalFaceCount = faceCount + boundaryFaceCount;
    const size_t coefficientCount =
        size_t(fluidNodeCount) * 3u * ReconQuadraticUnknownCount;
    if (!flow.u0.allocate(fluidNodeCount) ||
        !flow.uA.allocate(fluidNodeCount) ||
        !flow.uB.allocate(fluidNodeCount) ||
        !flow.acceptedFaceFlux.allocate(totalFaceCount) ||
        !flow.stageFaceFlux.allocate(totalFaceCount) ||
        !momentum.rhs.allocate(fluidNodeCount) ||
        !momentum.faceMomentumFlux.allocate(totalFaceCount) ||
        !momentum.coefficients.allocate(coefficientCount) ||
        !momentum.error.allocate(2u) ||
        !viscous.cellGradients.allocate(size_t(fluidNodeCount) * 3u) ||
        !viscous.cellRate.allocate(fluidNodeCount) ||
        !subcycle.cellRates.allocate(fluidNodeCount) ||
        !subcycle.maxRate.allocate(1u) ||
        !subcycle.invalidFlag.allocate(1u) ||
        !subcycle.macroDt.allocate(1u) ||
        !subcycle.timestep.allocate(1u) ||
        !subcycle.iteration.allocate(1u)) {
        clearTopology();
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(
                flow.acceptedFaceFlux.get(), 0,
                size_t(totalFaceCount) * sizeof(float), stream),
            "clear accepted face flux") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                flow.stageFaceFlux.get(), 0,
                size_t(totalFaceCount) * sizeof(float), stream),
            "clear stage face flux") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                momentum.faceMomentumFlux.get(), 0,
                size_t(totalFaceCount) * sizeof(float4), stream),
            "clear momentum face flux") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                momentum.error.get(), 0, sizeof(uint32_t), stream),
            "clear momentum error") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                subcycle.maxRate.get(), 0, sizeof(float), stream),
            "clear subcycle max rate") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                subcycle.invalidFlag.get(), 0, sizeof(uint32_t), stream),
            "clear subcycle invalid flag") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                subcycle.macroDt.get(), 0, sizeof(float), stream),
            "clear subcycle macro dt") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                subcycle.timestep.get(), 0,
                sizeof(cudaSubcycle::SubcycleTimestep), stream),
            "clear subcycle timestep") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                subcycle.iteration.get(), 0, sizeof(uint32_t), stream),
            "clear subcycle iteration")) {
        clearTopology();
        return false;
    }

    if (!reconstruction.build(
            runtime, fragmentCentroids, fragmentVolumes, faceFragmentA,
            faceAreas, faceAreaVectors, faceMoments, faceLoopOffsets, loopVertexOffsets,
            loopVertices, domainFaceCount, loopCount, loopVertexCount,
            stream)) {
        std::cerr << "[CFDSolver] reconstruction build failed\n";
        clearTopology();
        return false;
    }
    if (!buildCompatiblePressureOperator(runtime, stream)) {
        std::cerr << "[CFDSolver] compatible pressure operator build failed\n";
        clearTopology();
        return false;
    }
    if (!buildViscousRates(runtime, stream)) {
        std::cerr << "[CFDSolver] viscous rate build failed\n";
        clearTopology();
        return false;
    }
    if (!cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync topology build")) {
        clearTopology();
        return false;
    }
    return true;
}

bool CFDSolver::setBoundaryConditions(
    const DomainBoundaryConditions& conditions,
    uint64_t mappingHash,
    uint64_t typeHash,
    uint64_t valueHash) {
    for (const BoundaryCondition& condition : conditions) {
        if (static_cast<uint32_t>(condition.type) > BoundaryTypePressureOutlet) {
            failed = true;
            return false;
        }
    }
    bool typesChanged = conditions.size() != boundaryConditions.size();
    if (!typesChanged) {
        for (size_t index = 0u; index < conditions.size(); ++index) {
            if (boundaryConditions[index].type != conditions[index].type) {
                typesChanged = true;
                break;
            }
        }
    }
    if (typeHash != 0u && boundaryTypeHash != 0u && typeHash != boundaryTypeHash) {
        typesChanged = true;
    }
    const bool mappingChanged = mappingHash != 0u && mappingHash != boundaryMappingHash;
    boundaryConditions = conditions;
    boundaryMappingHash = mappingHash;
    boundaryTypeHash = typeHash;
    boundaryValueHash = valueHash;
    if (!initialized || flowStream == nullptr) return true;
    const uint32_t conditionCount = boundaryConditionCount();
    if ((mappingChanged || typesChanged) && runtime != nullptr) {
        waitForIdle();
        if (macrostepExec != nullptr) {
            cudaGraphExecDestroy(macrostepExec);
            macrostepExec = nullptr;
        }
    }
    if (boundaryConditionGpu.size() < conditionCount &&
        !boundaryConditionGpu.allocate(conditionCount)) {
        failed = true;
        return false;
    }
    const std::vector<BoundaryConditionGpu> gpuConditions =
        buildGpuConditionTable(boundaryConditions);
    if (!boundaryConditionGpu.uploadAsync(
            gpuConditions.data(), conditionCount, flowStream)) {
        failed = true;
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaStreamSynchronize(flowStream), "sync boundary conditions")) {
        failed = true;
        return false;
    }
    if ((mappingChanged || typesChanged) && runtime != nullptr) {
        if (!buildCompatiblePressureOperator(*runtime, flowStream)) {
            std::cerr << "[CFDSolver] compatible pressure operator rebuild " "after boundary change failed\n";
            failed = true;
            return false;
        }
        if (!buildViscousRates(*runtime, flowStream)) {
            std::cerr << "[CFDSolver] viscous rebuild after boundary " "change failed\n";
            failed = true;
            return false;
        }
    }
    if (runtime != nullptr && flow.u0.get() != nullptr) {
        if (!initializeFaceFlux(flowStream) ||
            !cudaUtils::cudaCheck(
                cudaStreamSynchronize(flowStream),
                "sync initialized face flux")) {
            failed = true;
            return false;
        }
    }
    return true;
}

bool CFDSolver::configureNumerics(
    uint8_t inTimeScheme,
    uint8_t inMomentumFlux,
    uint8_t inViscosityModel,
    uint8_t inReconstructionScheme) {
    timeIntegration::TimeIntegrationScheme scheme;
    switch (inTimeScheme) {
    case 0u: // CFDTimeScheme::SSPRK3
        scheme = timeIntegration::TimeIntegrationScheme::SSPRK33;
        break;
    case 2u: // CFDTimeScheme::RDPK35
        scheme = timeIntegration::TimeIntegrationScheme::RK35;
        break;
    case 3u: // CFDTimeScheme::SSPRK43
        scheme = timeIntegration::TimeIntegrationScheme::SSPRK43;
        break;
    default:
        std::cerr << "[CFDSolver] unsupported time scheme "
                  << uint32_t(inTimeScheme) << std::endl;
        return false;
    }
    if (inMomentumFlux > 1u || inViscosityModel != 0u ||
        inReconstructionScheme > 1u) {
        std::cerr << "[CFDSolver] unsupported numerics configuration time="
                  << uint32_t(inTimeScheme)
                  << " momentum=" << uint32_t(inMomentumFlux)
                  << " viscosity=" << uint32_t(inViscosityModel)
                  << " reconstruction="
                  << uint32_t(inReconstructionScheme) << std::endl;
        return false;
    }
    const auto mode =
        static_cast<momentumKernels::MomentumFluxMode>(inMomentumFlux);
    const ReconstructionScheme reconScheme =
        inReconstructionScheme == 0u
            ? ReconstructionScheme::Cwenoz3
            : ReconstructionScheme::Ctenoz3;
    const bool reconstructionChanged =
        reconScheme != reconstruction.scheme();
    if (scheme != timeScheme || mode != momentumFluxMode ||
        reconstructionChanged) {
        waitForIdle();
        if (macrostepExec != nullptr) {
            cudaGraphExecDestroy(macrostepExec);
            macrostepExec = nullptr;
        }
        timeScheme = scheme;
        momentumFluxMode = mode;
        reconstruction.setScheme(reconScheme);
    }
    return true;
}

bool CFDSolver::configurePressureSolver(
    uint32_t maxIterations,
    float tolerance) {
    if (maxIterations == 0u) {
        std::cerr << "[CFDSolver] pressure maxIterations is zero\n";
        return false;
    }
    if (!std::isfinite(tolerance) || tolerance <= 0.0f) {
        std::cerr << "[CFDSolver] pressure tolerance invalid=" << tolerance << std::endl;
        return false;
    }
    pressureMaxIterations = maxIterations;
    pressureTolerance = tolerance;
    if (pressure.config.get() == nullptr) return true;
    cudaPcg::PcgConfig config{};
    config.maxIterations = pressureMaxIterations;
    config.tolerance = pressureTolerance;
    config.absoluteTolerance = 0.0f;
    return pressure.config.uploadAsync(&config, 1u, flowStream) &&
           cudaUtils::cudaCheck(
               cudaStreamSynchronize(flowStream),
               "sync pressure solver config");
}
bool CFDSolver::initializeFaceFlux(cudaStream_t stream) {
    if (runtime == nullptr || flow.u0.get() == nullptr ||
        flow.acceptedFaceFlux.get() == nullptr ||
        flow.stageFaceFlux.get() == nullptr || fluidNodeCount == 0u) {
        return true;
    }
    const uint32_t internalCount = runtime->flowFaceCount();
    const uint32_t externalCount = runtime->flowBoundaryFaceCount();
    const uint32_t totalCount = internalCount + externalCount;
    if (totalCount == 0u) return true;
    fluidkernels::launchInitializeFaceFlux(
        internalCount, externalCount, runtime->faceCellsCuda(),
        runtime->faceAreaVectorsCuda(), runtime->boundaryFacesCuda(),
        boundaryConditionGpu.get(), boundaryConditionCount(),
        flow.u0.get(), flow.acceptedFaceFlux.get(), stream);
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch initialize face flux")) {
        return false;
    }
    return cudaUtils::cudaCheck(
        cudaMemcpyAsync(
            flow.stageFaceFlux.get(), flow.acceptedFaceFlux.get(),
            size_t(totalCount) * sizeof(float),
            cudaMemcpyDeviceToDevice, stream),
        "copy initial stage face flux");
}

bool CFDSolver::initializeVelocity(const glm::vec3& initialVelocity) {
    if (!std::isfinite(initialVelocity.x) || !std::isfinite(initialVelocity.y) ||
        !std::isfinite(initialVelocity.z)) {
        failed = true;
        return false;
    }
    if (!initialized || flowStream == nullptr) return true;
    failed = true;
    cudaStream_t stream = flowStream;
    if (fluidNodeCount > 0u && flow.u0.get() != nullptr) {
        fluidkernels::launchInitializeVelocity(
            fluidNodeCount, glm::vec4(initialVelocity, 0.0f),
            flow.u0.get(), stream);
        if (!cudaUtils::cudaCheck(
                cudaGetLastError(), "launch initialize solver velocity")) {
            return false;
        }
    }
    if (externalVelocityGradients != nullptr && fluidNodeCount > 0u) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(externalVelocityGradients, 0,
                                size_t(fluidNodeCount) * 3u * sizeof(float4),
                                stream),
                "zero external velocity gradients")) {
            return false;
        }
    }
    if (externalCanonicalFaceFlux != nullptr && externalCanonicalFaceCount > 0u) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(externalCanonicalFaceFlux, 0,
                                size_t(externalCanonicalFaceCount) * sizeof(float),
                                stream),
                "zero external face flux")) {
            return false;
        }
    }
    if (externalCanonicalBoundaryFlux != nullptr &&
        externalCanonicalBoundaryFaceCount > 0u) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(externalCanonicalBoundaryFlux, 0,
                                size_t(externalCanonicalBoundaryFaceCount) * sizeof(float),
                                stream),
                "zero external boundary flux")) {
            return false;
        }
    }
    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(
                momentum.error.get(), 0, sizeof(uint32_t), stream),
            "clear initial projection error")) {
        return false;
    }
    if (fluidNodeCount > 0u && faceCount > 0u) {
        if (!projectCompatibleVelocity(
                flow.u0.get(), flow.stageFaceFlux.get(), stream) ||
            !projectionSucceeded()) {
            return false;
        }
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(
                    flow.acceptedFaceFlux.get(), flow.stageFaceFlux.get(),
                    size_t(faceCount + boundaryFaceCount) * sizeof(float),
                    cudaMemcpyDeviceToDevice, stream),
                "copy projected initial face flux")) {
            return false;
        }
        if (!publishCompletedState()) {
            return false;
        }
    }
    if (fluidNodeCount > 0u && pressure.x.get() != nullptr) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(
                    pressure.x.get(), 0,
                    size_t(fluidNodeCount) * sizeof(float), stream),
                "clear initial pressure solution")) {
            return false;
        }
    }
    if (!cudaUtils::cudaCheck(cudaStreamSynchronize(stream),
                              "sync initialize velocity")) {
        return false;
    }
    failed = false;
    return true;
}

bool CFDSolver::projectionSucceeded() {
    if (!initialized || flowStream == nullptr ||
        pressure.successFlag.get() == nullptr ||
        pressure.error.get() == nullptr ||
        momentum.error.get() == nullptr) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaStreamSynchronize(flowStream),
            "sync projection status")) {
        return false;
    }
    int success = 0;
    uint32_t pressureErrors[2] = {0u, 0xffffffffu};
    uint32_t momentumError = 0u;
    if (!pressure.successFlag.download(&success, 1u) ||
        !pressure.error.download(pressureErrors, 2u) ||
        !momentum.error.download(&momentumError, 1u)) {
        return false;
    }
    const uint32_t pressureError = pressureErrors[0];
    const uint32_t failureCell = pressureErrors[1];
    const bool valid =
        success != 0 &&
        pressureError == 0u &&
        momentumError == 0u;
    if (!valid) {
        cudaPcg::PcgStatus status{};
        const bool statusRead = pressure.status.download(&status, 1u);
        std::cerr
            << "[CFDProjection] failed"
            << " success=" << success
            << " pressureError=" << pressureError
            << " momentumError=" << momentumError
            << " failureCell="
            << (failureCell == 0xffffffffu ? -1 : int(failureCell));
        if (statusRead) {
            std::cerr
                << " iterations=" << status.iterationCount
                << " residual0=" << status.residual0
                << " residual=" << status.residual
                << " converged=" << status.converged
                << " exhausted=" << status.exhausted
                << " failed=" << status.failed
                << " rhsNorm=" << status.rhsNorm
                << " target=" << pressureTolerance * status.rhsNorm
                << " restarts=" << status.restartCount
                << " vCycles=" << status.vCycleCount
                << " recursiveResidual=" << status.recursiveResidual
                << " trueResidual=" << status.trueResidual
                << " verify=" << status.verifyResidual;
        }
        std::cerr << std::endl;
    }
    return valid;
}

bool CFDSolver::publishCompletedState() {
    if (externalVelocityGradients != nullptr) {
        if (!reconstruction.reconstruct(
                flow.u0.get(), momentum.coefficients.get(),
                momentum.error.get(), flowStream)) {
            std::cerr << "[CFDSolver] velocity reconstruction failed during publication"
                      << std::endl;
            return false;
        }
        uint32_t coefficientError = 0u;
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(
                    &coefficientError, momentum.error.get(),
                    sizeof(uint32_t), cudaMemcpyDeviceToHost, flowStream),
                "read final velocity reconstruction error") ||
            !cudaUtils::cudaCheck(
                cudaStreamSynchronize(flowStream),
                "sync final velocity reconstruction")) {
            return false;
        }
        if (coefficientError != 0u) {
            std::cerr << "[CFDSolver] velocity reconstruction failed during publication"
                      << " (coefficientError=" << coefficientError
                      << ", invalidCoefficient="
                      << ((coefficientError & ErrorInvalidCoefficient) != 0u ? 1 : 0)
                      << ")" << std::endl;
            return false;
        }
    }
    if (externalVelocity != nullptr) {
        fluidkernels::publishVelocity(
            fluidNodeCount, flow.u0.get(), externalVelocity, flowStream);
    }
    if (externalCanonicalFaceFlux != nullptr && faceCount > 0u) {
        fluidkernels::publishFaceFluxes(
            faceCount, runtime->faceGlobalIndexCuda(),
            flow.acceptedFaceFlux.get(), externalCanonicalFaceFlux,
            flowStream);
    }
    if (externalCanonicalBoundaryFlux != nullptr && boundaryFaceCount > 0u) {
        fluidkernels::publishFaceFluxes(
            boundaryFaceCount, runtime->boundaryGlobalIndexCuda(),
            flow.acceptedFaceFlux.get() + faceCount,
            externalCanonicalBoundaryFlux, flowStream);
    }
    if (externalVelocityGradients != nullptr) {
        fluidkernels::publishVelocityGradients(
            fluidNodeCount, reconstruction.cellGeometry().get(),
            momentum.coefficients.get(), externalVelocityGradients,
            flowStream);
    }
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "enqueue CFD publication");
}

CFDSolver::StepOutcome CFDSolver::stepCfd(
    float kinematicViscosity,
    float macroDt,
    float targetCourant) {
    if (!initialized || runtime == nullptr || fluidNodeCount == 0u ||
        faceCount == 0u || failed) {
        return StepOutcome::Failed;
    }
    if (!(macroDt > 0.0f) || !std::isfinite(macroDt) ||
        !(targetCourant > 0.0f) || !std::isfinite(targetCourant) ||
        !std::isfinite(kinematicViscosity) || kinematicViscosity < 0.0f ||
        subcycle.cellRates.get() == nullptr ||
        subcycle.maxRate.get() == nullptr ||
        subcycle.invalidFlag.get() == nullptr ||
        subcycle.macroDt.get() == nullptr ||
        subcycle.timestep.get() == nullptr ||
        subcycle.iteration.get() == nullptr ||
        viscous.cellRate.get() == nullptr ||
        flow.acceptedFaceFlux.get() == nullptr ||
        flow.stageFaceFlux.get() == nullptr) {
        std::cerr << "[CFDSolver] step rejected: invalid solver state or inputs" << std::endl;
        failed = true;
        return StepOutcome::Failed;
    }
    if (!cudaUtils::cudaCheck(cudaEventRecord(stepStart, flowStream), "record step start event")) {
        failed = true;
        return StepOutcome::Failed;
    }

    if (macrostepExec != nullptr &&
        (kinematicViscosity != macrostepGraphViscosity ||
         pressureTolerance != macrostepGraphTolerance ||
         targetCourant != macrostepGraphCourant)) {
        cudaGraphExecDestroy(macrostepExec);
        macrostepExec = nullptr;
    }
    if (macrostepExec == nullptr &&
        !buildMacrostepGraph(kinematicViscosity, targetCourant, flowStream)) {
        std::cerr << "[CFDTime] macrostep graph unavailable" << std::endl;
        failed = true;
        return StepOutcome::Failed;
    }

    const uint32_t zeroIteration = 0u;
    if (!subcycle.macroDt.uploadAsync(&macroDt, 1u, flowStream) ||
        !subcycle.iteration.uploadAsync(&zeroIteration, 1u, flowStream) ||
        !cudaUtils::cudaCheck(cudaMemsetAsync(pressure.successFlag.get(), 0, sizeof(int), flowStream), "reset macrostep pressure gate") ||
        !cudaUtils::cudaCheck(cudaMemsetAsync( pressure.error.get(), 0, 2u * sizeof(uint32_t), flowStream), "reset macrostep pressure errors") ||
        !cudaUtils::cudaCheck(cudaMemsetAsync( momentum.error.get(), 0, 2u * sizeof(uint32_t), flowStream), "reset macrostep momentum errors")) {
        failed = true;
        return StepOutcome::Failed;
    }
    if (!cudaUtils::cudaCheck(cudaGraphLaunch(macrostepExec, flowStream), "launch macrostep graph") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(flowStream), "sync macrostep graph")) {
        failed = true;
        return StepOutcome::Failed;
    }

    float remaining = 0.0f;
    uint32_t iterations = 0u;
    int success = 0;
    uint32_t pressureErrors[2] = {0u, 0xffffffffu};
    uint32_t momentumErrors[2] = {0u, 0xffffffffu};
    if (!subcycle.macroDt.download(&remaining, 1u) ||
        !subcycle.iteration.download(&iterations, 1u) ||
        !pressure.successFlag.download(&success, 1u) ||
        !pressure.error.download(pressureErrors, 2u) ||
        !momentum.error.download(momentumErrors, 2u)) {
        failed = true;
        return StepOutcome::Failed;
    }
    if (iterations == 0u || iterations > MaxCfdSubsteps ||
        remaining != 0.0f || success == 0 ||
        pressureErrors[0] != 0u || momentumErrors[0] != 0u) {
        std::cerr << "[CFDSolver] macrostep failed"
                  << " substeps=" << iterations
                  << " remaining=" << remaining
                  << " success=" << success
                  << " pressureError=" << pressureErrors[0]
                  << " momentumError=" << momentumErrors[0]
                  << " momentumFailureIndex=" << momentumErrors[1]
                  << std::endl;

        cudaSubcycle::SubcycleTimestep timestep{};
        float maxRate = 0.0f;
        uint32_t invalidFlag = 0u;

        subcycle.timestep.download(&timestep, 1u);
        subcycle.maxRate.download(&maxRate, 1u);
        subcycle.invalidFlag.download(&invalidFlag, 1u);

        std::cerr
            << "[CFDStability]"
            << " status=" << uint32_t(timestep.status)
            << " maxRate=" << maxRate
            << " invalidFlag=" << invalidFlag
            << " targetCourant=" << targetCourant
            << " maxSubsteps=" << MaxCfdSubsteps
            << std::endl;

        std::vector<float> rates(fluidNodeCount);

        if (subcycle.cellRates.download(
                rates.data(), rates.size())) {

            const auto worst =
                std::max_element(rates.begin(), rates.end());

            const uint32_t cell =
                uint32_t(worst - rates.begin());

            float volume = 0.0f;
            float viscousRate = 0.0f;
            glm::vec4 velocity{0.0f};
            glm::vec4 centroid{0.0f};

            if (cudaMemcpy(
                    &volume,
                    runtime->cellVolumesCuda() + cell,
                    sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(
                    &viscousRate,
                    viscous.cellRate.get() + cell,
                    sizeof(float),
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(
                    &velocity,
                    flow.u0.get() + cell,
                    sizeof(glm::vec4),
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
                cudaMemcpy(
                    &centroid,
                    runtime->cellCentroidsCuda() + cell,
                    sizeof(glm::vec4),
                    cudaMemcpyDeviceToHost) == cudaSuccess) {

                const double viscous =
                    double(kinematicViscosity) *
                    double(viscousRate) / double(ViscousCfl);

                const double advective =
                    double(*worst) - viscous;

                std::cerr
                    << "[CFDStabilityCell]"
                    << " cell=" << cell
                    << " volume=" << volume
                    << " advective=" << advective
                    << " viscous=" << viscous
                    << " velocity=" << glm::length(glm::vec3(velocity))
                    << " position=("
                    << centroid.x << ", "
                    << centroid.y << ", "
                    << centroid.z << ")"
                    << std::endl;
            }
        }

        failed = true;
        return StepOutcome::Failed;
    }
    if (!publishCompletedState()) {
        std::cerr << "[CFDSolver] state publication failed after macrostep"
                  << " (substeps=" << iterations << ")" << std::endl;
        failed = true;
        return StepOutcome::Failed;
    }
    if (!cudaUtils::cudaCheck(cudaEventRecord(stepEnd, flowStream), "record step end event") ||
        !cudaUtils::cudaCheck(cudaEventSynchronize(stepEnd), "sync step end event") ||
        !cudaUtils::cudaCheck(cudaEventElapsedTime(&lastStepGpuMs, stepStart, stepEnd), "measure step time")) {
        failed = true;
        return StepOutcome::Failed;
    }
    return StepOutcome::Completed;
}

} // namespace cfd

