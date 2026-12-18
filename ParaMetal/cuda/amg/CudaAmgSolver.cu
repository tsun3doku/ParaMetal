#include "CudaAmgSolver.cuh"
#include "../CudaCheck.cuh"
#include "CudaAmgSpmv.cuh"
#include "CudaAmgCycle.cuh"

#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cmath>
#include <algorithm>

namespace cg = cooperative_groups;

namespace cudaPcg {

static __device__ __forceinline__ void warpReducePair(float& a, float& b) {
    for (int offset = warpSize / 2; offset > 0; offset /= 2) {
        a += __shfl_down_sync(0xffffffff, a, offset);
        b += __shfl_down_sync(0xffffffff, b, offset);
    }
}

static __device__ __forceinline__ void blockReducePair(float& a, float& b) {
    __shared__ float sharedA[32];
    __shared__ float sharedB[32];
    int lane = threadIdx.x % warpSize;
    int wid = threadIdx.x / warpSize;
    warpReducePair(a, b);
    if (lane == 0) { sharedA[wid] = a; sharedB[wid] = b; }
    __syncthreads();
    const int nWarps = blockDim.x / warpSize;
    a = (threadIdx.x < nWarps) ? sharedA[lane] : 0.0f;
    b = (threadIdx.x < nWarps) ? sharedB[lane] : 0.0f;
    if (wid == 0) warpReducePair(a, b);
}



static __device__ __forceinline__ void spmvRowsGridStride(
    uint32_t nodeCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columnIndices,
    const float* __restrict__ values,
    const float* __restrict__ input,
    float* __restrict__ output,
    PcgStatus* __restrict__ status,
    uint32_t lane,
    uint32_t subwarp,
    uint32_t globalSubwarp,
    uint32_t totalSubwarps) {
    __shared__ float sharedPAp[BlockSize / cudaSpmv::SubwarpSize];
    float localPAp = 0.0f;
    for (uint32_t row = globalSubwarp; row < nodeCount; row += totalSubwarps) {
        const float sum = cudaSpmv::rowProduct(row, rowOffsets, columnIndices, values, input, lane);
        if (lane == 0) {
            output[row] = sum;
            localPAp += input[row] * sum;
        }
    }
    if (lane == 0) sharedPAp[subwarp] = localPAp;
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t subwarpsPerBlock = blockDim.x / cudaSpmv::SubwarpSize;
        float totalPAp = 0.0f;
        for (uint32_t i = 0; i < subwarpsPerBlock; ++i) {
            totalPAp += sharedPAp[i];
        }
        atomicAdd(&status->pAp, totalPAp);
    }
}

__global__ void amgPcgPersistentKernel(
    uint32_t nodeCount,
    float* __restrict__ x,
    const float* __restrict__ b,
    float* __restrict__ Ap,
    float* __restrict__ r,
    float* __restrict__ z,
    float* __restrict__ p,
    cudaSpmv::FactorizedOperator factorized,
    PcgStatus* __restrict__ status,
    const PcgConfig* __restrict__ config,
    const cudaAmg::AmgLevel* __restrict__ amgLevels,
    uint32_t amgLevelCount) {
    auto grid = cg::this_grid();
    const cudaAmg::AmgLevel& fine = amgLevels[0];
    const int* __restrict__ rowOffsets = fine.rowOffsets;
    const int* __restrict__ columnIndices = fine.columns;
    const float* __restrict__ values = fine.values;
    const bool leader = (blockIdx.x == 0 && threadIdx.x == 0);
    const unsigned long long solveStartCycle = leader ? clock64() : 0ull;

    const uint32_t lane = threadIdx.x % cudaSpmv::SubwarpSize;
    const uint32_t subwarp = threadIdx.x / cudaSpmv::SubwarpSize;
    const uint32_t subwarpsPerBlock = blockDim.x / cudaSpmv::SubwarpSize;
    const uint32_t totalSubwarps = gridDim.x * subwarpsPerBlock;
    const uint32_t globalSubwarp = blockIdx.x * subwarpsPerBlock + subwarp;
    const uint32_t threadCount = blockDim.x * gridDim.x;
    const uint32_t globalThread = blockIdx.x * blockDim.x + threadIdx.x;

    if (leader) {
        status->converged = 0;
        status->failed = 0;
        status->exhausted = 0;
        status->iterationCount = 0;
        status->rz = 0.0f;
        status->rzNew = 0.0f;
        status->pAp = 0.0f;
        status->residual0 = 0.0f;
        status->residual = 0.0f;
        status->rhsNorm = 0.0f;
        status->alpha = 0.0f;
        status->beta = 0.0f;
        status->verifyResidual = 0;
        status->restartCount = 0;
        status->recursiveResidual = 0.0f;
        status->trueResidual = 0.0f;
        status->vCycleCount = 0u;
        status->solverCycles = 0ull;
    }
    grid.sync();

    if (factorized.rowOffsets != nullptr) {
        cudaSpmv::applyTransposeDivergence(
            factorized, nodeCount, x, globalThread, threadCount);
        grid.sync();
    }
    float localR2 = 0.0f;
    float localB2 = 0.0f;
    if (factorized.rowOffsets != nullptr) {
        for (uint32_t physical = globalThread; physical < nodeCount;
             physical += threadCount) {
            const uint32_t solverRow = factorized.physicalToSolver[physical];
            const double bi = double(b[solverRow]);
            const double ri = bi -
                cudaSpmv::factorizedRowProduct(factorized, x, physical);
            r[solverRow] = float(ri);
            localR2 += float(ri * ri);
            localB2 += float(bi * bi);
        }
    } else {
        for (uint32_t row = globalSubwarp; row < nodeCount;
             row += totalSubwarps) {
            const double ri = cudaSpmv::rowResidual(
                row, rowOffsets, columnIndices, values, x, b, lane);
            if (lane == 0u) {
                r[row] = float(ri);
                localR2 += float(ri * ri);
                localB2 += float(double(b[row]) * double(b[row]));
            }
        }
    }
    blockReducePair(localR2, localB2);
    if (threadIdx.x == 0) {
        atomicAdd(&status->residual0, localR2);
        atomicAdd(&status->rhsNorm, localB2);
    }
    grid.sync();

    if (leader) {
        if (!isfinite(status->residual0) || !isfinite(status->rhsNorm)) {
            status->failed = 1;
            status->converged = 1;
        } else {
            status->residual0 = sqrtf(status->residual0);
            status->rhsNorm = sqrtf(status->rhsNorm);
            status->residual = status->residual0;
            const float target = fmaxf(
                config->absoluteTolerance,
                config->tolerance * status->rhsNorm);
            if (status->residual0 <= target) {
                status->converged = 1;
            }
        }
    }
    grid.sync();

    float unused = 0.0f;

    if (!status->converged) {
        if (globalThread == 0u) status->vCycleCount += 1u;
        cudaAmg::vCycle(
            amgLevels, amgLevelCount, r, z, globalThread, threadCount, grid);
        float localRz = 0.0f;
        for (uint32_t i = globalThread; i < nodeCount; i += threadCount) {
            const float zi = z[i];
            p[i] = zi;
            localRz += r[i] * zi;
        }
        blockReducePair(localRz, unused);
        if (threadIdx.x == 0) {
            atomicAdd(&status->rz, localRz);
        }
        grid.sync();
    }

    for (;;) {
        if (status->converged) break;
        if (static_cast<uint32_t>(status->iterationCount) >=
            config->maxIterations) {
            if (leader) status->exhausted = 1;
            break;
        }

        spmvRowsGridStride(
            nodeCount, rowOffsets, columnIndices, values, p, Ap, status,
            lane, subwarp, globalSubwarp, totalSubwarps);
        grid.sync();

        if (leader && !status->converged) {
            const float denom = status->pAp;
            if (!(denom > 0.0f) || !isfinite(denom) ||
                !(status->rz > 0.0f) || !isfinite(status->rz)) {
                status->failed = 1;
                status->converged = 1;
                status->alpha = 0.0f;
            } else {
                const float alpha = status->rz / denom;
                if (!isfinite(alpha)) {
                    status->failed = 1;
                    status->converged = 1;
                    status->alpha = 0.0f;
                } else {
                    status->alpha = alpha;
                    status->rzNew = 0.0f;
                    status->residual = 0.0f;
                    status->pAp = 0.0f;
                }
            }
        }
        grid.sync();

        if (!status->converged) {
            const float alpha = status->alpha;
            float localR2 = 0.0f;
            for (uint32_t i = globalThread; i < nodeCount; i += threadCount) {
                const float xi = x[i] + alpha * p[i];
                const float ri = r[i] - alpha * Ap[i];
                x[i] = xi;
                r[i] = ri;
                localR2 += ri * ri;
            }
            blockReducePair(localR2, unused);
            if (threadIdx.x == 0) {
                atomicAdd(&status->residual, localR2);
            }
        }
        grid.sync();

        if (leader && !status->converged) {
            const float residual2 = status->residual;
            const float target = fmaxf(
                config->absoluteTolerance,
                config->tolerance * status->rhsNorm);
            if (!isfinite(residual2) || residual2 < 0.0f) {
                status->failed = 1;
                status->converged = 1;
                ++status->iterationCount;
            } else {
                const bool reachedLimit =
                    uint32_t(status->iterationCount + 1) >=
                    config->maxIterations;
                if (sqrtf(residual2) <= target || reachedLimit) {
                    status->recursiveResidual = sqrtf(residual2);
                    status->residual = 0.0f;
                    status->verifyResidual = 1;
                }
            }
        }
        grid.sync();

        if (status->verifyResidual != 0) {
            if (factorized.rowOffsets != nullptr) {
                cudaSpmv::applyTransposeDivergence(
                    factorized, nodeCount, x, globalThread, threadCount);
                grid.sync();
            }
            float trueR2 = 0.0f;
            if (factorized.rowOffsets != nullptr) {
                for (uint32_t physical = globalThread; physical < nodeCount;
                     physical += threadCount) {
                    const uint32_t solverRow =
                        factorized.physicalToSolver[physical];
                    const double bi = double(b[solverRow]);
                    const double ri = bi -
                        cudaSpmv::factorizedRowProduct(
                            factorized, x, physical);
                    r[solverRow] = float(ri);
                    trueR2 += float(ri * ri);
                }
            } else {
                for (uint32_t row = globalSubwarp; row < nodeCount;
                     row += totalSubwarps) {
                    const double ri = cudaSpmv::rowResidual(
                        row, rowOffsets, columnIndices, values, x, b, lane);
                    if (lane == 0u) {
                        r[row] = float(ri);
                        trueR2 += float(ri * ri);
                    }
                }
            }
            blockReducePair(trueR2, unused);
            if (threadIdx.x == 0) {
                atomicAdd(&status->residual, trueR2);
            }
            grid.sync();

            if (leader) {
                const float target = fmaxf(
                    config->absoluteTolerance,
                    config->tolerance * status->rhsNorm);
                const float trueNorm = sqrtf(status->residual);
                status->trueResidual = trueNorm;
                if (!isfinite(trueNorm)) {
                    status->failed = 1;
                    status->converged = 1;
                    ++status->iterationCount;
                    status->verifyResidual = 0;
                } else if (trueNorm <= target) {
                    status->residual = trueNorm;
                    status->converged = 1;
                    ++status->iterationCount;
                    status->verifyResidual = 0;
                } else if (status->restartCount == 0 &&
                           uint32_t(status->iterationCount + 1) <
                               config->maxIterations) {
                    status->residual = trueNorm;
                    status->restartCount = 1;
                    status->rz = 0.0f;
                    status->rzNew = 0.0f;
                    status->verifyResidual = 2;
                    ++status->iterationCount;
                } else {
                    status->residual = trueNorm;
                    status->exhausted = 1;
                    ++status->iterationCount;
                    status->verifyResidual = 0;
                }
            }
            grid.sync();

            if (status->verifyResidual == 2) {
                if (globalThread == 0u) status->vCycleCount += 1u;
                cudaAmg::vCycle(
                    amgLevels, amgLevelCount, r, z, globalThread,
                    threadCount, grid);
                float restartRz = 0.0f;
                for (uint32_t i = globalThread; i < nodeCount;
                     i += threadCount) {
                    const float zi = z[i];
                    p[i] = zi;
                    restartRz += r[i] * zi;
                }
                blockReducePair(restartRz, unused);
                if (threadIdx.x == 0) {
                    atomicAdd(&status->rz, restartRz);
                }
                if (leader) {
                    status->verifyResidual = 0;
                }
                grid.sync();
                continue;
            }
            if (status->converged || status->exhausted) break;
        }
        grid.sync();

        if (!status->converged) {
            if (globalThread == 0u) status->vCycleCount += 1u;
            cudaAmg::vCycle(
                amgLevels, amgLevelCount, r, z, globalThread, threadCount,
                grid);
            float localAmgRzNew = 0.0f;
            for (uint32_t i = globalThread; i < nodeCount; i += threadCount) {
                localAmgRzNew += r[i] * z[i];
            }
            blockReducePair(localAmgRzNew, unused);
            if (threadIdx.x == 0) {
                atomicAdd(&status->rzNew, localAmgRzNew);
            }
            grid.sync();
        }

        if (leader && !status->converged) {
            status->iterationCount += 1;
            if (!isfinite(status->residual) || !isfinite(status->rzNew)) {
                status->failed = 1;
                status->converged = 1;
            } else {
                status->residual = sqrtf(status->residual);
                if (!(status->rzNew > 0.0f)) {
                    status->failed = 1;
                    status->converged = 1;
                } else {
                    const float rzOld = status->rz;
                    const float beta = status->rzNew / rzOld;
                    if (!isfinite(beta)) {
                        status->failed = 1;
                        status->converged = 1;
                    } else {
                        status->beta = beta;
                        status->rz = status->rzNew;
                    }
                }
            }
        }
        grid.sync();

        if (status->converged) break;

        const float beta = status->beta;
        for (uint32_t i = globalThread; i < nodeCount; i += threadCount) {
            p[i] = z[i] + beta * p[i];
        }
        grid.sync();
    }

    if (leader) {
        status->solverCycles = clock64() - solveStartCycle;
    }
}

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
    uint32_t amgLevelCount) {
    if (graph == nullptr || outNode == nullptr || nodeCount == 0u ||
        d_amgLevels == nullptr || amgLevelCount == 0u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t rowsPerBlock = BlockSize / cudaSpmv::SubwarpSize;
    const uint32_t rowBlocks = (nodeCount + rowsPerBlock - 1) / rowsPerBlock;
    int device = 0;
    int smCount = 0;
    int blocksPerSm = 0;
    if (!cudaUtils::cudaCheck(cudaGetDevice(&device), "CudaPcg get device") ||
        !cudaUtils::cudaCheck(cudaDeviceGetAttribute(&smCount, cudaDevAttrMultiProcessorCount, device), "CudaPcg sm count") ||
        !cudaUtils::cudaCheck(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocksPerSm, amgPcgPersistentKernel, BlockSize, 0), "AMG-PCG occupancy")) {
        return cudaErrorUnknown;
    }
    const uint32_t coResidentBlocks = static_cast<uint32_t>(smCount) * static_cast<uint32_t>(blocksPerSm);
    const uint32_t gridBlocks = std::min(rowBlocks, coResidentBlocks);

    void* kernelArgs[] = {
        &nodeCount,
        &d_x,
        &d_b,
        &d_Ap,
        &d_r,
        &d_z,
        &d_p,
        &factorized,
        &d_status,
        &d_config,
        &d_amgLevels,
        &amgLevelCount,
    };
    cudaKernelNodeParams params{};
    params.func = (void*)amgPcgPersistentKernel;
    params.gridDim = dim3(gridBlocks);
    params.blockDim = dim3(BlockSize);
    params.sharedMemBytes = 0u;
    params.kernelParams = kernelArgs;
    params.extra = nullptr;
    cudaGraphNode_t node = nullptr;
    cudaError_t result = cudaGraphAddKernelNode(&node, graph, dependencies, dependencyCount, &params);
    if (result != cudaSuccess) return result;
    cudaKernelNodeAttrValue attribute{};
    attribute.cooperative = 1;
    result = cudaGraphKernelNodeSetAttribute(node, cudaKernelNodeAttributeCooperative, &attribute);
    if (result != cudaSuccess) return result;
    *outNode = node;
    return cudaSuccess;
}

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
    uint32_t amgLevelCount) {
    if (nodeCount == 0) return nullptr;

    cudaGraph_t graph = nullptr;
    if (!cudaUtils::cudaCheck(cudaGraphCreate(&graph, 0u), "CudaPcg create graph")) {
        return nullptr;
    }
    cudaGraphNode_t node = nullptr;
    const cudaError_t result = appendPcgNode(
        graph, &node, nullptr, 0u, nodeCount,
        d_x, d_b, d_Ap, d_r, d_z, d_p, factorized,
        d_status, d_config, d_amgLevels, amgLevelCount);
    if (result != cudaSuccess) {
        cudaGraphDestroy(graph);
        return nullptr;
    }
    cudaGraphExec_t exec = nullptr;
    const bool ok = cudaUtils::cudaCheck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "CudaPcg instantiate");
    cudaGraphDestroy(graph);
    return ok ? exec : nullptr;
}

} // namespace cudaPcg

namespace cudaAmg {

__global__ void gatherPermuteKernel(
    const float* __restrict__ source,
    float* __restrict__ destination,
    const uint32_t* __restrict__ sourceIndex,
    uint32_t count) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < count) {
        destination[index] = source[sourceIndex[index]];
    }
}

bool launchGatherPermute(
    float* destination,
    const float* source,
    const uint32_t* sourceIndex,
    uint32_t count,
    cudaStream_t stream) {
    if (destination == nullptr || source == nullptr ||
        sourceIndex == nullptr || count == 0u) {
        return false;
    }
    const uint32_t blocks =
        (count + cudaPcg::BlockSize - 1u) / cudaPcg::BlockSize;
    gatherPermuteKernel<<<blocks, cudaPcg::BlockSize, 0u, stream>>>(
        source, destination, sourceIndex, count);
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch gather permutation");
}

} // namespace cudaAmg
