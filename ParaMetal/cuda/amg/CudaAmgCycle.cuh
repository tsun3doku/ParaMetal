#pragma once

#include "CudaAmgHierarchy.cuh"
#include "CudaAmgSpmv.cuh"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace cudaAmg {

namespace cg = cooperative_groups;

constexpr float ChebyshevUpper = 1.0f;
constexpr float ChebyshevLower = 0.25f;

constexpr float ChebyshevCenter =
    0.5f * (ChebyshevUpper + ChebyshevLower);

constexpr float ChebyshevRadius =
    0.5f * (ChebyshevUpper - ChebyshevLower);

constexpr float ChebyshevWeight0 =
    1.0f / (ChebyshevCenter +
            ChebyshevRadius * 0.70710678118f);

constexpr float ChebyshevWeight1 =
    1.0f / (ChebyshevCenter -
            ChebyshevRadius * 0.70710678118f);

__device__ inline void computeResidual(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const float* __restrict__ rhs,
    const float* __restrict__ solution,
    float* __restrict__ residual,
    uint32_t globalThread,
    uint32_t threadCount) {
    const uint32_t lane = globalThread % cudaSpmv::SubwarpSize;
    const uint32_t globalSubwarp = globalThread / cudaSpmv::SubwarpSize;
    const uint32_t totalSubwarps = threadCount / cudaSpmv::SubwarpSize;
    for (uint32_t row = globalSubwarp; row < rowCount;
         row += totalSubwarps) {
        const float product = cudaSpmv::rowProduct(row, rowOffsets, columns, values, solution, lane);
        if (lane == 0u) {
            residual[row] = rhs[row] - product;
        }
    }
}

__device__ inline void smooth(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const float* __restrict__ invAbsRowSum,
    const float* __restrict__ rhs,
    float* __restrict__ solution,
    float* __restrict__ residual,
    const uint32_t* __restrict__ aggregate,
    uint32_t globalThread,
    uint32_t threadCount,
    cg::grid_group grid,
    float weight) {
    computeResidual(rowCount, rowOffsets, columns, values, rhs, solution, residual, globalThread, threadCount);
    grid.sync();
    for (uint32_t row = globalThread; row < rowCount; row += threadCount) {
        if (aggregate[row] != InvalidAggregate) {
            solution[row] +=
                weight * invAbsRowSum[row] * residual[row];
        }
    }
    grid.sync();
}

__device__ inline void restrictResidual(
    const AmgLevel& fine,
    const AmgLevel& coarse,
    const float* __restrict__ fineResidual,
    float* __restrict__ coarseRhs,
    uint32_t globalThread,
    uint32_t threadCount) {
    for (uint32_t row = globalThread;
         row < coarse.rowCount;
         row += threadCount) {
        float sum = 0.0f;
        for (uint32_t member = fine.aggregateOffsets[row];
             member < fine.aggregateOffsets[row + 1u];
             ++member) {
            sum += fineResidual[fine.aggregateMembers[member]];
        }
        coarseRhs[row] = sum;
    }
}

__device__ inline void prolongateCorrection(
    const AmgLevel& fine,
    float* __restrict__ fineCorrection,
    const float* __restrict__ coarseCorrection,
    uint32_t globalThread,
    uint32_t threadCount) {
    for (uint32_t row = globalThread; row < fine.rowCount; row += threadCount) {
        const uint32_t aggregate = fine.aggregate[row];
        if (aggregate != InvalidAggregate) {
            fineCorrection[row] += coarseCorrection[aggregate];
        }
    }
}

__device__ inline void applyCoarseInverse(
    const double* __restrict__ inverse,
    uint32_t rowCount,
    const float* __restrict__ rhs,
    float* __restrict__ solution) {
    if (blockIdx.x != 0u || inverse == nullptr) return;
    for (uint32_t row = threadIdx.x; row < rowCount;
         row += blockDim.x) {
        double sum0 = 0.0;
        double sum1 = 0.0;
        double sum2 = 0.0;
        double sum3 = 0.0;
        uint32_t column = 0u;
        for (; column + 4u <= rowCount; column += 4u) {
            sum0 += inverse[size_t(column) * rowCount + row] *
                    double(rhs[column]);
            sum1 += inverse[size_t(column + 1u) * rowCount + row] *
                    double(rhs[column + 1u]);
            sum2 += inverse[size_t(column + 2u) * rowCount + row] *
                    double(rhs[column + 2u]);
            sum3 += inverse[size_t(column + 3u) * rowCount + row] *
                    double(rhs[column + 3u]);
        }
        for (; column < rowCount; ++column) {
            sum0 += inverse[size_t(column) * rowCount + row] *
                    double(rhs[column]);
        }
        solution[row] = float((sum0 + sum1) + (sum2 + sum3));
    }
}

__device__ inline void solveCoarsest(
    const double* __restrict__ inverse,
    uint32_t rowCount,
    const float* __restrict__ rhs,
    float* __restrict__ solution) {
    applyCoarseInverse(inverse, rowCount, rhs, solution);
}

__device__ inline void solveDiagonal(
    const AmgLevel& level,
    const float* __restrict__ rhs,
    float* __restrict__ solution,
    uint32_t globalThread,
    uint32_t threadCount) {
    for (uint32_t row = globalThread; row < level.rowCount;
         row += threadCount) {
        solution[row] = level.invAbsRowSum[row] * rhs[row];
    }
}

__device__ inline void vCycle(
    const AmgLevel* __restrict__ levels,
    uint32_t levelCount,
    const float* __restrict__ fineRhs,
    float* __restrict__ fineCorrection,
    uint32_t globalThread,
    uint32_t threadCount,
    cg::grid_group grid) {
    const uint32_t last = levelCount - 1u;
    if (last == 0u) {
        if (levels[0].diagonalOnly) {
            solveDiagonal(
                levels[0], fineRhs, fineCorrection, globalThread,
                threadCount);
        } else {
            solveCoarsest(
                levels[0].coarseInverse, levels[0].rowCount, fineRhs,
                fineCorrection);
        }
        grid.sync();
        return;
    }

    for (uint32_t level = 0u; level < last; ++level) {
        const AmgLevel& fine = levels[level];
        const AmgLevel& coarse = levels[level + 1u];
        float* correction = level == 0u ? fineCorrection : fine.correction;
        const float* rhs = level == 0u ? fineRhs : fine.rhs;

        for (uint32_t row = globalThread; row < fine.rowCount;
             row += threadCount) {
            const bool isolated =
                fine.aggregate[row] == InvalidAggregate;
            correction[row] =
                (isolated ? 1.0f : ChebyshevWeight0) *
                fine.invAbsRowSum[row] * rhs[row];
        }
        grid.sync();
        smooth(
            fine.rowCount, fine.rowOffsets, fine.columns, fine.values,
            fine.invAbsRowSum, rhs, correction, fine.residual,
            fine.aggregate, globalThread, threadCount, grid,
            ChebyshevWeight1);
        computeResidual(
            fine.rowCount, fine.rowOffsets, fine.columns, fine.values, rhs,
            correction, fine.residual, globalThread, threadCount);
        grid.sync();
        restrictResidual(
            fine, coarse, fine.residual, coarse.rhs, globalThread,
            threadCount);
        grid.sync();
    }

    if (levels[last].diagonalOnly) {
        solveDiagonal(
            levels[last], levels[last].rhs, levels[last].correction,
            globalThread, threadCount);
    } else {
        solveCoarsest(
            levels[last].coarseInverse, levels[last].rowCount,
            levels[last].rhs, levels[last].correction);
    }
    grid.sync();

    for (uint32_t level = last; level > 0u; --level) {
        const AmgLevel& fine = levels[level - 1u];
        const AmgLevel& coarse = levels[level];
        float* correction =
            level - 1u == 0u ? fineCorrection : fine.correction;

        prolongateCorrection(
            fine, correction, coarse.correction, globalThread, threadCount);
        grid.sync();
        const float* rhs = level - 1u == 0u ? fineRhs : fine.rhs;
        smooth(
            fine.rowCount, fine.rowOffsets, fine.columns, fine.values,
            fine.invAbsRowSum, rhs, correction, fine.residual,
            fine.aggregate, globalThread, threadCount, grid,
            ChebyshevWeight1);
        smooth(
            fine.rowCount, fine.rowOffsets, fine.columns, fine.values,
            fine.invAbsRowSum, rhs, correction, fine.residual,
            fine.aggregate, globalThread, threadCount, grid,
            ChebyshevWeight0);
    }
}

} // namespace cudaAmg
