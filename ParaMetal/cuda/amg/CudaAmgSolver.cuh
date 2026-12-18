#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace cudaAmg {
struct AmgLevel;
bool launchGatherPermute(
    float* destination,
    const float* source,
    const uint32_t* sourceIndex,
    uint32_t count,
    cudaStream_t stream);
}

namespace cudaSpmv {
struct FactorizedOperator {
    const uint32_t* rowOffsets = nullptr;
    const uint32_t* neighbors = nullptr;
    const float3* halfAreas = nullptr;
    const double3* outletAreas = nullptr;
    const float* volumes = nullptr;
    const uint32_t* gaugeMask = nullptr;
    double3* work = nullptr;
    const uint32_t* physicalToSolver = nullptr;
};
}

namespace cudaPcg {

constexpr uint32_t BlockSize = 256;

struct PcgStatus {
    float rz;
    float rzNew;
    float pAp;
    float residual0;
    float residual;
    float rhsNorm;
    float alpha;
    float beta;
    int converged;
    int failed;
    int exhausted;
    int iterationCount;
    int verifyResidual;
    int restartCount;
    float recursiveResidual;
    float trueResidual;
    uint32_t vCycleCount;
    uint64_t solverCycles;
};

struct PcgConfig {
    uint32_t maxIterations;
    float    tolerance;
    float    absoluteTolerance;
};

cudaError_t appendPcgNode(
    cudaGraph_t graph,
    cudaGraphNode_t* outNode,
    const cudaGraphNode_t* dependencies,
    size_t dependencyCount,
    uint32_t nodeCount,
    float* d_x,
    const float* d_b,
    float* d_Ap,
    float* d_r,
    float* d_z,
    float* d_p,
    cudaSpmv::FactorizedOperator factorized,
    PcgStatus* d_status,
    PcgConfig* d_config,
    const cudaAmg::AmgLevel* d_amgLevels,
    uint32_t amgLevelCount);

cudaGraphExec_t buildPcgGraphExec(
    uint32_t nodeCount,
    float* d_x,
    const float* d_b,
    float* d_Ap,
    float* d_r,
    float* d_z,
    float* d_p,
    cudaSpmv::FactorizedOperator factorized,
    PcgStatus* d_status,
    PcgConfig* d_config,
    const cudaAmg::AmgLevel* d_amgLevels,
    uint32_t amgLevelCount);

} // namespace cudaPcg
