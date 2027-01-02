#include "../../CFDSolver.hpp"
#include "../CFDSolverKernels.cuh"
#include "CFDSubcycleRates.cuh"
#include "CFDTimeIntegration.cuh"

#include "schemes/Rk35.cuh"
#include "schemes/SspRk33.cuh"
#include "schemes/SspRk43.cuh"

#include "../../../cuda/CudaCheck.cuh"
#include "../../../cuda/CudaGraphBuilder.cuh"

#include <algorithm>
#include <cmath>

namespace cfd {
namespace {

constexpr uint32_t CopyBlockSize = 256u;

__global__ void copyVec4ForGraphKernel(
    glm::vec4* __restrict__ destination,
    const glm::vec4* __restrict__ source,
    uint32_t count) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) destination[index] = source[index];
}

__global__ void copyFloatForGraphKernel(
    float* __restrict__ destination,
    const float* __restrict__ source,
    uint32_t count) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) destination[index] = source[index];
}

} // namespace
} // namespace cfd

namespace cfd::timeIntegration {

static __global__ void substepSuccessGateKernel(
    cudaGraphConditionalHandle handle,
    const cudaSubcycle::SubcycleTimestep* __restrict__ timestep,
    const int* __restrict__ successFlag,
    const uint32_t* __restrict__ pressureError,
    const uint32_t* __restrict__ momentumError) {
    if (threadIdx.x != 0) return;
    const bool ok =
        timestep != nullptr && timestep->status == cudaSubcycle::SubcycleStatus::Ok &&
        successFlag != nullptr && *successFlag != 0 &&
        pressureError != nullptr && pressureError[0] == 0u &&
        momentumError != nullptr && momentumError[0] == 0u;
    cudaGraphSetConditional(handle, ok ? 1u : 0u);
}

static __global__ void continueSubcycleKernel(
    cudaGraphConditionalHandle handle,
    const float* __restrict__ remaining,
    const uint32_t* __restrict__ iteration,
    uint32_t maxSubsteps,
    const cudaSubcycle::SubcycleTimestep* __restrict__ timestep,
    const int* __restrict__ successFlag,
    const uint32_t* __restrict__ pressureError,
    const uint32_t* __restrict__ momentumError) {
    if (threadIdx.x != 0) return;
    const bool ok =
        remaining != nullptr && *remaining > 0.0f &&
        iteration != nullptr && *iteration < maxSubsteps &&
        timestep != nullptr && timestep->status == cudaSubcycle::SubcycleStatus::Ok &&
        successFlag != nullptr && *successFlag != 0 &&
        pressureError != nullptr && pressureError[0] == 0u &&
        momentumError != nullptr && momentumError[0] == 0u;
    cudaGraphSetConditional(handle, ok ? 1u : 0u);
}

} // namespace cfd::timeIntegration

namespace cfd::validation {

__device__ inline void recordFailure(
    uint32_t* error,
    uint32_t code,
    uint32_t id) {
    atomicOr(error, code);
    atomicMin(&error[1], id);
}

__global__ void validateBoundaryStateKernel(
    uint32_t boundaryFaceCount,
    uint32_t faceCount,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const float* __restrict__ faceFlux,
    float relativeTolerance,
    uint32_t* __restrict__ error) {
    const uint32_t boundaryIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (boundaryIndex >= boundaryFaceCount) return;
    const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
    const uint32_t face = faceCount + boundaryIndex;
    const float flux = faceFlux[face];
    if (!isfinite(flux)) {
        recordFailure(error, ErrorInvalidBoundaryState, face);
        return;
    }
    const uint32_t conditionIndex = boundary.boundaryCondition;
    if (conditionIndex >= boundaryConditionCount) {
        recordFailure(error, ErrorInvalidBoundaryState, face);
        return;
    }
    const BoundaryConditionGpu& condition = boundaryConditions[conditionIndex];
    if (condition.type == BoundaryTypePressureOutlet) return;
    const double area = double(boundary.area);
    if (!(area > 0.0) || !isfinite(area)) {
        recordFailure(error, ErrorInvalidBoundaryState, face);
        return;
    }
    const double3 normal = make_double3(
        double(boundary.areaVector.x) / area,
        double(boundary.areaVector.y) / area,
        double(boundary.areaVector.z) / area);
    double expected = 0.0;
    if (condition.type == BoundaryTypeVelocityInlet) {
        expected = area * (double(condition.velocity.x) * normal.x +
                           double(condition.velocity.y) * normal.y +
                           double(condition.velocity.z) * normal.z);
    } else if (condition.type != BoundaryTypeNoSlipWall) {
        recordFailure(error, ErrorInvalidBoundaryState, face);
        return;
    }
    const double tolerance = double(relativeTolerance) * fmax(1.0, fabs(expected)) + 1.0e-8;
    if (fabs(double(flux) - expected) > tolerance) {
        recordFailure(error, ErrorBoundaryFlux, face);
    }
}

} // namespace cfd::validation

namespace cfd {

bool CFDSolver::submitFlowValidation(cudaStream_t stream) {
    if (runtime == nullptr || flow.uA.get() == nullptr ||
        flow.stageFaceFlux.get() == nullptr ||
        momentum.error.get() == nullptr ||
        boundaryConditionGpu.size() < boundaryConditionCount() ||
        boundaryConditionCount() == 0u ||
        stream == nullptr) {
        return false;
    }
    const uint32_t faceCount = runtime->flowFaceCount();
    const uint32_t boundaryFaceCount = runtime->flowBoundaryFaceCount();
    constexpr uint32_t BlockSize = 256u;
    const float tolerance = std::max(1.0e-6f, pressureTolerance * 10.0f);
    if (boundaryFaceCount > 0u) {
        const uint32_t boundaryBlocks = (boundaryFaceCount + BlockSize - 1u) / BlockSize;
        validation::validateBoundaryStateKernel<<<
            boundaryBlocks, BlockSize, 0u, stream>>>(
            boundaryFaceCount, faceCount, runtime->boundaryFacesCuda(),
            boundaryConditionGpu.get(), boundaryConditionCount(),
            flow.stageFaceFlux.get(), tolerance,
            momentum.error.get());
    }
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch final state validation");
}

bool CFDSolver::buildMacrostepGraph(
    float viscosity,
    float targetCourant,
    cudaStream_t stream) {
    if (macrostepExec != nullptr) return true;

    if (!cudaUtils::cudaCheck(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
            "begin macrostep rate capture")) {
        return false;
    }
    bool rateOk = true;
    rateOk = rateOk && cudaUtils::cudaCheck(
        cudaMemsetAsync(subcycle.maxRate.get(), 0, sizeof(float), stream),
        "capture macrostep max rate clear");
    rateOk = rateOk && cudaUtils::cudaCheck(
        cudaMemsetAsync(subcycle.invalidFlag.get(), 0, sizeof(uint32_t),
                        stream),
        "capture macrostep invalid clear");
    if (rateOk) {
        subcycleRates::launchComputeCellRates(
            fluidNodeCount, runtime->incidenceOffsetsCuda(),
            runtime->incidenceFacesCuda(),
            flow.acceptedFaceFlux.get(), viscous.cellRate.get(),
            runtime->cellVolumesCuda(), viscosity, targetCourant, ViscousCfl,
            subcycle.cellRates.get(), subcycle.invalidFlag.get(), stream);
        cudaSubcycle::reduceMaxRateKernel<<<64u, 256u, 0u, stream>>>(
            fluidNodeCount, subcycle.cellRates.get(),
            subcycle.maxRate.get(), subcycle.invalidFlag.get());
        const float stabilityFactor =
            timeScheme == timeIntegration::TimeIntegrationScheme::SSPRK43
                ? timeIntegration::SspRk43StabilityFactor
                : 1.0f;
        cudaSubcycle::adaptiveSubcyclePlannerKernel<<<1u, 1u, 0u, stream>>>(
            subcycle.maxRate.get(), subcycle.invalidFlag.get(),
            subcycle.macroDt.get(), subcycle.iteration.get(),
            MaxCfdSubsteps, stabilityFactor, subcycle.timestep.get());
        rateOk = cudaUtils::cudaCheck(
            cudaGetLastError(), "capture macrostep planner");
    }
    cudaGraph_t rateGraph = nullptr;
    const cudaError_t rateEnd = cudaStreamEndCapture(stream, &rateGraph);
    if (!rateOk || rateEnd != cudaSuccess || rateGraph == nullptr) {
        if (rateGraph != nullptr) cudaGraphDestroy(rateGraph);
        return false;
    }

    const uint32_t cellCount = runtime->getFluidNodeCount();
    const uint32_t faceCount = runtime->flowFaceCount();
    const uint32_t boundaryFaceCount = runtime->flowBoundaryFaceCount();
    const size_t cellBytes = size_t(cellCount) * sizeof(glm::vec4);

    if (!cudaUtils::cudaCheck(
            cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed),
            "begin substep pre capture")) {
        cudaGraphDestroy(rateGraph);
        return false;
    }
    bool preOk = true;
    const uint32_t cellCopyBlocks =
        (cellCount + CopyBlockSize - 1u) / CopyBlockSize;
    copyVec4ForGraphKernel<<<
        cellCopyBlocks, CopyBlockSize, 0u, stream>>>(
        flow.uA.get(), flow.u0.get(), cellCount);
    preOk = preOk && cudaUtils::cudaCheck(
        cudaGetLastError(), "capture substep initial copy");
    if (timeScheme == timeIntegration::TimeIntegrationScheme::RK35) {
        preOk = preOk && cudaUtils::cudaCheck(cudaMemsetAsync(flow.uB.get(), 0, cellBytes, stream), "capture substep accumulator clear");
    }
    preOk = preOk && cudaUtils::cudaCheck(cudaMemsetAsync(momentum.error.get(), 0, 2u * sizeof(uint32_t),stream), "capture substep error clear");
    preOk = preOk && cudaUtils::cudaCheck(cudaMemsetAsync(momentum.error.get() + 1u, 0xff, sizeof(uint32_t), stream), "capture substep failure id");
    switch (timeScheme) {
    case timeIntegration::TimeIntegrationScheme::RK35:
        for (uint32_t stageIndex = 0u;
             stageIndex < timeIntegration::RK35StageCount && preOk;
             ++stageIndex) {
            const timeIntegration::RKStage& coefficients = timeIntegration::RK35Stages[stageIndex];
            const bool firstStage = stageIndex == 0u;
            const float* stageFlux = firstStage
                ? flow.acceptedFaceFlux.get()
                : flow.stageFaceFlux.get();
            preOk = (firstStage || buildVelocityFaceFlux(flow.uA.get(), flow.stageFaceFlux.get(), stream)) &&
                    evaluateMomentum(
                        flow.uA.get(), stageFlux,
                        momentum.rhs.get(), viscosity, stream) &&
                    timeIntegration::launchRK35Stage(
                        cellCount, flow.u0.get(), flow.uA.get(),
                        flow.uB.get(), momentum.rhs.get(),
                        subcycle.timestep.get(), coefficients, stream);
        }
        break;
    case timeIntegration::TimeIntegrationScheme::SSPRK33:
        for (uint32_t stageIndex = 0u;
             stageIndex < timeIntegration::SspRk33StageCount && preOk;
             ++stageIndex) {
            const bool firstStage = stageIndex == 0u;
            const float* stageFlux = firstStage
                ? flow.acceptedFaceFlux.get()
                : flow.stageFaceFlux.get();
            preOk = (firstStage || buildVelocityFaceFlux(flow.uA.get(), flow.stageFaceFlux.get(), stream)) &&
                    evaluateMomentum(flow.uA.get(), stageFlux, momentum.rhs.get(), viscosity, stream) &&
                    timeIntegration::launchSspRk33Stage(
                        cellCount, flow.u0.get(), flow.uA.get(),
                        momentum.rhs.get(), subcycle.timestep.get(),
                        timeIntegration::SspRk33Weights[stageIndex], stream);
        }
        break;
    case timeIntegration::TimeIntegrationScheme::SSPRK43:
        for (uint32_t stageIndex = 0u;
             stageIndex < timeIntegration::SspRk43StageCount && preOk;
             ++stageIndex) {
            const bool firstStage = stageIndex == 0u;
            const float* stageFlux = firstStage
                ? flow.acceptedFaceFlux.get()
                : flow.stageFaceFlux.get();
            preOk = (firstStage || buildVelocityFaceFlux(flow.uA.get(), flow.stageFaceFlux.get(), stream)) &&
                    evaluateMomentum(flow.uA.get(), stageFlux, momentum.rhs.get(), viscosity, stream) &&
                    timeIntegration::launchSspRk43Stage(
                        cellCount, flow.u0.get(), flow.uA.get(),
                        momentum.rhs.get(), subcycle.timestep.get(),
                        timeIntegration::SspRk43Weights[stageIndex], stream);
        }
        break;
    default:
        preOk = false;
        break;
    }
    if (preOk) {
        preOk = prepareCompatibleVelocityProjection(flow.uA.get(), stream);
    }
    cudaGraph_t preGraph = nullptr;
    const cudaError_t preEnd = cudaStreamEndCapture(stream, &preGraph);
    if (!preOk || preEnd != cudaSuccess || preGraph == nullptr) {
        if (preGraph != nullptr) cudaGraphDestroy(preGraph);
        cudaGraphDestroy(rateGraph);
        return false;
    }

    if (!cudaUtils::cudaCheck( cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed), "begin substep post capture")) {
        cudaGraphDestroy(preGraph);
        cudaGraphDestroy(rateGraph);
        return false;
    }
    bool postOk = finishCompatibleVelocityProjection(flow.uA.get(), flow.stageFaceFlux.get(), stream);
    if (postOk) postOk = submitFlowValidation(stream);
    cudaGraph_t postGraph = nullptr;
    const cudaError_t postEnd = cudaStreamEndCapture(stream, &postGraph);
    if (!postOk || postEnd != cudaSuccess || postGraph == nullptr) {
        if (postGraph != nullptr) cudaGraphDestroy(postGraph);
        cudaGraphDestroy(preGraph);
        cudaGraphDestroy(rateGraph);
        return false;
    }

    cudaGraph_t macroGraph = nullptr;
    if (!cudaUtils::cudaCheck(cudaGraphCreate(&macroGraph, 0u), "create macrostep graph")) {
        cudaGraphDestroy(preGraph);
        cudaGraphDestroy(postGraph);
        cudaGraphDestroy(rateGraph);
        return false;
    }
    cudaGraphConditionalHandle whileHandle = {};
    cudaGraphBuilder::WhileLoop loop{};
    bool ok = cudaGraphBuilder::createConditionalHandle(macroGraph, 1u, whileHandle) == cudaSuccess &&
              cudaGraphBuilder::addWhileLoop(macroGraph, nullptr, whileHandle, loop) == cudaSuccess;
    cudaGraph_t body = loop.body;
    cudaGraphNode_t rateNode = nullptr;
    if (ok) {
        ok = cudaGraphAddChildGraphNode(&rateNode, body, nullptr, 0u, rateGraph) == cudaSuccess;
    }
    cudaGraphConditionalHandle plannerHandle = {};
    cudaGraph_t plannerBody = nullptr;
    cudaGraphNode_t plannerIfNode = nullptr;
    if (ok) {
        ok = cudaGraphBuilder::createConditionalHandle(body, 0u, plannerHandle) == cudaSuccess &&
             cudaGraphBuilder::appendKernel(
                 body, rateNode, (void*)cudaSubcycle::plannerGateKernel,
                 dim3(1), dim3(1), plannerHandle,
                 subcycle.timestep.get(), subcycle.invalidFlag.get()) == cudaSuccess &&
             cudaGraphBuilder::addIf(body, &rateNode, plannerHandle, plannerBody, &plannerIfNode) == cudaSuccess;
    }
    cudaGraphNode_t preNode = nullptr;
    cudaGraphNode_t pcgNode = nullptr;
    cudaGraphNode_t postNode = nullptr;
    if (ok) {
        ok = cudaGraphAddChildGraphNode(
                 &preNode, plannerBody, nullptr, 0u, preGraph) ==
                 cudaSuccess;
    }
    if (ok) {
        ok = pressure.amg.valid() &&
             cudaPcg::appendPcgNode(
                 plannerBody, &pcgNode, &preNode, 1u, cellCount,
                 pressure.x.get(),
                 pressure.bSolver.get(), pressure.Ap.get(), pressure.r.get(),
                 pressure.z.get(), pressure.p.get(),
                 pressure.factorizedOperator(runtime->cellVolumesCuda()),
                 pressure.status.get(),
                 pressure.config.get(), pressure.amg.levelsCuda(),
                 pressure.amg.levelCount()) == cudaSuccess;
    }
    if (ok) {
        ok = cudaGraphAddChildGraphNode(
                 &postNode, plannerBody, &pcgNode, 1u, postGraph) ==
                 cudaSuccess;
    }
    cudaGraphConditionalHandle successHandle = {};
    cudaGraph_t acceptBody = nullptr;
    if (ok) {
        ok = cudaGraphBuilder::createConditionalHandle(
                 plannerBody, 0u, successHandle) == cudaSuccess &&
             cudaGraphBuilder::appendKernel(
                 plannerBody, postNode,
                 (void*)timeIntegration::substepSuccessGateKernel, dim3(1),
                 dim3(1), successHandle, subcycle.timestep.get(),
                 pressure.successFlag.get(), pressure.error.get(),
                 momentum.error.get()) == cudaSuccess &&
             cudaGraphBuilder::addIf(
                 plannerBody, &postNode, successHandle, acceptBody) ==
                 cudaSuccess;
    }
    if (ok) {
        const uint32_t totalFaceCount = faceCount + boundaryFaceCount;
        const uint32_t faceCopyBlocks =
            (totalFaceCount + CopyBlockSize - 1u) / CopyBlockSize;
        cudaGraphNode_t commitPrev = nullptr;
        ok = cudaGraphBuilder::appendKernel(
                 acceptBody, commitPrev,
                 (void*)copyVec4ForGraphKernel, dim3(cellCopyBlocks),
                 dim3(CopyBlockSize), flow.u0.get(), flow.uA.get(),
                 cellCount) == cudaSuccess &&
             cudaGraphBuilder::appendKernel(
                 acceptBody, commitPrev,
                 (void*)copyFloatForGraphKernel, dim3(faceCopyBlocks),
                 dim3(CopyBlockSize), flow.acceptedFaceFlux.get(),
                 flow.stageFaceFlux.get(), totalFaceCount) == cudaSuccess &&
             cudaGraphBuilder::appendKernel(
                 acceptBody, commitPrev,
                 (void*)cudaSubcycle::advanceSubcycleStateKernel, dim3(1),
                 dim3(1), subcycle.macroDt.get(), subcycle.iteration.get(),
                 subcycle.timestep.get()) == cudaSuccess;
    }
    if (ok) {
        ok = cudaGraphBuilder::appendKernel(
                 body, plannerIfNode,
                 (void*)timeIntegration::continueSubcycleKernel, dim3(1),
                 dim3(1), whileHandle, subcycle.macroDt.get(),
                 subcycle.iteration.get(), MaxCfdSubsteps,
                 subcycle.timestep.get(), pressure.successFlag.get(),
                 pressure.error.get(), momentum.error.get()) == cudaSuccess;
    }
    cudaGraphExec_t exec = nullptr;
    if (ok) {
        ok = cudaUtils::cudaCheck(
            cudaGraphInstantiateWithFlags(
                &exec, macroGraph, 0ull),
            "instantiate macrostep graph");
    }
    cudaGraphDestroy(preGraph);
    cudaGraphDestroy(postGraph);
    cudaGraphDestroy(rateGraph);
    cudaGraphDestroy(macroGraph);
    if (!ok || exec == nullptr) {
        if (exec != nullptr) cudaGraphExecDestroy(exec);
        return false;
    }
    macrostepExec = exec;
    macrostepGraphViscosity = viscosity;
    macrostepGraphTolerance = pressureTolerance;
    macrostepGraphCourant = targetCourant;
    return true;
}

} // namespace cfd
