#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include "CudaAmgSolver.cuh"

namespace cudaSpmv {

constexpr uint32_t SubwarpSize = 8u;

__device__ __forceinline__ uint32_t solverIndex(
    const FactorizedOperator& op,
    uint32_t physicalRow) {
    return op.physicalToSolver[physicalRow];
}

__device__ __forceinline__ double constrainedPressure(
    const FactorizedOperator& op,
    const float* pressure,
    uint32_t physicalRow) {
    return op.gaugeMask[physicalRow] != 0u
        ? 0.0
        : double(pressure[solverIndex(op, physicalRow)]);
}

__device__ __forceinline__ void applyTransposeDivergence(
    const FactorizedOperator& op,
    uint32_t rowCount,
    const float* input,
    uint32_t globalThread,
    uint32_t threadCount) {
    for (uint32_t row = globalThread; row < rowCount; row += threadCount) {
        const double pi = constrainedPressure(op, input, row);
        const double3 outlet = op.outletAreas[row];
        double3 sum = make_double3(outlet.x * pi, outlet.y * pi, outlet.z * pi);
        for (uint32_t e = op.rowOffsets[row]; e < op.rowOffsets[row + 1u]; ++e) {
            const uint32_t column = op.neighbors[e];
            const float3 area = op.halfAreas[e];
            const double delta = pi - constrainedPressure(op, input, column);
            sum.x += double(area.x) * delta;
            sum.y += double(area.y) * delta;
            sum.z += double(area.z) * delta;
        }
        const double invVolume = 1.0 / double(op.volumes[row]);
        op.work[row] = make_double3(sum.x * invVolume, sum.y * invVolume, sum.z * invVolume);
    }
}

__device__ __forceinline__ double factorizedRowProduct(
    const FactorizedOperator& op,
    const float* input,
    uint32_t row) {
    if (op.gaugeMask[row] != 0u) {
        return double(input[solverIndex(op, row)]);
    }
    const double3 qi = op.work[row];
    const double3 outlet = op.outletAreas[row];
    double sum = outlet.x * qi.x + outlet.y * qi.y + outlet.z * qi.z;
    for (uint32_t e = op.rowOffsets[row]; e < op.rowOffsets[row + 1u]; ++e) {
        const uint32_t column = op.neighbors[e];
        const float3 area = op.halfAreas[e];
        const double3 qj = op.work[column];
        sum += double(area.x) * (qi.x + qj.x) +
               double(area.y) * (qi.y + qj.y) +
               double(area.z) * (qi.z + qj.z);
    }
    return sum;
}

__device__ __forceinline__ float rowProduct(
    uint32_t row,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const float* __restrict__ input,
    uint32_t lane) {
    const int begin = rowOffsets[row];
    const int end = rowOffsets[row + 1u];
    const int alignedBegin = begin & ~(int(SubwarpSize) - 1);
    constexpr int stride = int(SubwarpSize);

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    int entry = alignedBegin + int(lane);
    if (alignedBegin != begin) {
        if (entry >= begin && entry < end) {
            sum0 += values[entry] * input[columns[entry]];
        }
        entry += stride;
    }

    float sum2 = 0.0f;
    float sum3 = 0.0f;

    for (; end - entry > 3 * stride; entry += 4 * stride) {
        const int c0 = columns[entry];
        const int c1 = columns[entry + stride];
        const int c2 = columns[entry + 2 * stride];
        const int c3 = columns[entry + 3 * stride];

        const float a0 = values[entry];
        const float a1 = values[entry + stride];
        const float a2 = values[entry + 2 * stride];
        const float a3 = values[entry + 3 * stride];

        const float x0 = input[c0];
        const float x1 = input[c1];
        const float x2 = input[c2];
        const float x3 = input[c3];

        sum0 = fmaf(a0, x0, sum0);
        sum1 = fmaf(a1, x1, sum1);
        sum2 = fmaf(a2, x2, sum2);
        sum3 = fmaf(a3, x3, sum3);
    }

    if (end - entry > stride) {
        const int c0 = columns[entry];
        const int c1 = columns[entry + stride];
        const float a0 = values[entry];
        const float a1 = values[entry + stride];
        const float x0 = input[c0];
        const float x1 = input[c1];
        sum0 = fmaf(a0, x0, sum0);
        sum1 = fmaf(a1, x1, sum1);
        entry += 2 * stride;
    }

    if (entry < end) {
        sum2 += values[entry] * input[columns[entry]];
    }

    float sum = (sum0 + sum1) + (sum2 + sum3);

    const uint32_t mask =
        ((1u << SubwarpSize) - 1u) <<
        ((threadIdx.x & 31u) & ~(SubwarpSize - 1u));
#pragma unroll
    for (int offset = int(SubwarpSize) / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset, SubwarpSize);
    }
    return sum;
}

__device__ __forceinline__ double rowResidual(
    uint32_t row,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const float* __restrict__ x,
    const float* __restrict__ b,
    uint32_t lane) {
    double sum = 0.0;
    const int begin = rowOffsets[row];
    const int end = rowOffsets[row + 1u];
    for (int entry = begin + int(lane); entry < end;
         entry += int(SubwarpSize)) {
        sum += double(values[entry]) * double(x[columns[entry]]);
    }

    const uint32_t mask =
        ((1u << SubwarpSize) - 1u) <<
        ((threadIdx.x & 31u) & ~(SubwarpSize - 1u));
#pragma unroll
    for (int offset = int(SubwarpSize) / 2; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(mask, sum, offset, SubwarpSize);
    }
    return double(b[row]) - sum;
}

} // namespace cudaSpmv
