#pragma once

#include "../../CFDReconstruction.hpp"

namespace cfd::reconstructionKernels {

void* cwenoZ3();
void* ctenoZ3();

} // namespace cfd::reconstructionKernels
namespace cfd::reconKernel {

constexpr double SmoothnessEpsilon = 1.0e-6;

__device__ inline float quadraticSmoothnessIndicator(
    const float coefficients[ReconQuadraticUnknownCount],
    const float q[6]) {
    const float hxx = 2.0f * coefficients[3];
    const float hxy = coefficients[4];
    const float hxz = coefficients[5];
    const float hyy = 2.0f * coefficients[6];
    const float hyz = coefficients[7];
    const float hzz = 2.0f * coefficients[8];

    const float m00 = hxx * hxx + hxy * hxy + hxz * hxz;
    const float m01 = hxx * hxy + hxy * hyy + hxz * hyz;
    const float m02 = hxx * hxz + hxy * hyz + hxz * hzz;
    const float m11 = hxy * hxy + hyy * hyy + hyz * hyz;
    const float m12 = hxy * hxz + hyy * hyz + hyz * hzz;
    const float m22 = hxz * hxz + hyz * hyz + hzz * hzz;

    return coefficients[0] * coefficients[0] +
           coefficients[1] * coefficients[1] +
           coefficients[2] * coefficients[2] +
           m00 * q[0] + 2.0f * m01 * q[1] + 2.0f * m02 * q[2] +
           m11 * q[3] + 2.0f * m12 * q[4] + m22 * q[5] +
           hxx * hxx + hyy * hyy + hzz * hzz +
           2.0f * (hxy * hxy + hxz * hxz + hyz * hyz);
}

__device__ inline float linearSmoothnessIndicator(
    const float coefficients[ReconLinearUnknownCount]) {
    const float x = coefficients[0];
    const float y = coefficients[1];
    const float z = coefficients[2];
    return fmaf(x, x, fmaf(y, y, z * z));
}

__device__ inline void fitCentralPolynomial(
    uint32_t cell,
    uint32_t cellCount,
    const float4* __restrict__ cellAverages,
    const uint32_t* __restrict__ centralCount,
    const uint32_t* __restrict__ centralNeighbor,
    const float* __restrict__ centralOp,
    float optimal[3u][ReconQuadraticUnknownCount]) {
    const float4 center = __ldg(cellAverages + cell);
#pragma unroll
    for (uint32_t c = 0u; c < 3u; ++c) {
        for (uint32_t u = 0u; u < ReconQuadraticUnknownCount; ++u) {
            optimal[c][u] = 0.0f;
        }
    }

    const uint32_t centralSlots = centralCount[cell];
    const uint32_t* centralNeighborRow = centralNeighbor + cell;
    const float* centralOpRow = centralOp + cell;
#pragma unroll 2
    for (uint32_t slot = 0u; slot < centralSlots; ++slot) {
        const uint32_t neighborIdx = centralNeighborRow[slot * cellCount];
        const float4 value = __ldg(cellAverages + neighborIdx);
        const float diff[3u] = {
            value.x - center.x,
            value.y - center.y,
            value.z - center.z,
        };
        const float* op = centralOpRow + slot * cellCount;
#pragma unroll
        for (uint32_t u = 0u; u < ReconQuadraticUnknownCount; ++u) {
            const float w = op[u * (ReconCentralNeighborLimit * cellCount)];
#pragma unroll
            for (uint32_t c = 0u; c < 3u; ++c) optimal[c][u] += w * diff[c];
        }
    }
}

__device__ inline void fitDirectionalCandidates(
    uint32_t cell,
    uint32_t cellCount,
    const float4* __restrict__ cellAverages,
    uint32_t candidateCount,
    const uint32_t* __restrict__ directionalNeighbor,
    const float* __restrict__ directionalOp,
    float candidate[3u]
                   [ReconDirectionalCandidateLimit]
                   [ReconLinearUnknownCount]) {
    const float4 center = __ldg(cellAverages + cell);

    for (uint32_t cand = 0u; cand < candidateCount; ++cand) {
        float gradient[3u][ReconLinearUnknownCount] = {};

        const uint32_t* neighborRow = directionalNeighbor + cand * ReconLinearUnknownCount * cellCount + cell;
        const float* opRow = directionalOp + cand * ReconLinearUnknownCount * ReconLinearUnknownCount * cellCount + cell;

#pragma unroll
        for (uint32_t slot = 0u; slot < ReconLinearUnknownCount; ++slot) {
            const uint32_t neighborIdx = neighborRow[slot * cellCount];
            const float4 value = __ldg(cellAverages + neighborIdx);
            const float diff[3u] = {
                value.x - center.x,
                value.y - center.y,
                value.z - center.z,
            };

#pragma unroll
            for (uint32_t u = 0u; u < ReconLinearUnknownCount; ++u) {
                const float w = opRow[
                    (u * ReconLinearUnknownCount + slot) * cellCount];
#pragma unroll
                for (uint32_t c = 0u; c < 3u; ++c) {
                    gradient[c][u] += w * diff[c];
                }
            }
        }

#pragma unroll
        for (uint32_t c = 0u; c < 3u; ++c) {
#pragma unroll
            for (uint32_t u = 0u; u < ReconLinearUnknownCount; ++u) {
                candidate[c][cand][u] = gradient[c][u];
            }
        }
    }
}

__device__ inline void buildCentralAndSmoothness(
    const float optimal[ReconQuadraticUnknownCount],
    const float candidate[ReconDirectionalCandidateLimit][ReconLinearUnknownCount],
    uint32_t candidateCount,
    const float* __restrict__ moments,
    uint32_t cell,
    uint32_t cellCount,
    float lambda0,
    float lambdaS,
    float central[ReconQuadraticUnknownCount],
    float indicators[1u + ReconDirectionalCandidateLimit],
    float& outTau) {
    for (uint32_t u = 0u; u < ReconQuadraticUnknownCount; ++u) {
        float dirSum = 0.0f;
        if (u < ReconLinearUnknownCount) {
            for (uint32_t k = 0u; k < candidateCount; ++k) dirSum += candidate[k][u];
        }
        central[u] = (optimal[u] - lambdaS * dirSum) / lambda0;
    }

    float q[6];
#pragma unroll
    for (uint32_t u = 0u; u < 6u; ++u) {
        q[u] = moments[u * cellCount + cell];
    }
    indicators[0] = quadraticSmoothnessIndicator(central, q);
    float tauSum = 0.0f;
    for (uint32_t k = 0u; k < candidateCount; ++k) {
        indicators[1u + k] = linearSmoothnessIndicator(candidate[k]);
        tauSum += fabsf(indicators[1u + k] - indicators[0]);
    }
    outTau = tauSum / float(candidateCount);
}

__device__ inline bool writePolynomial(
    const float poly[ReconQuadraticUnknownCount],
    float* __restrict__ out) {
    for (uint32_t u = 0u; u < ReconQuadraticUnknownCount; ++u) {
        const float v = poly[u];
        if (!isfinite(v)) return false;
        out[u] = v;
    }
    return true;
}

__device__ inline void zeroInvalidCellCoefficients(
    uint32_t cell,
    float* __restrict__ outCoefficients,
    uint32_t* __restrict__ error) {
    for (uint32_t c = 0u; c < 3u; ++c) {
        float* dst = outCoefficients + (size_t(cell) * 3u + c) * ReconQuadraticUnknownCount;
        for (uint32_t u = 0u; u < ReconQuadraticUnknownCount; ++u) dst[u] = 0.0f;
    }
    atomicOr(error, ErrorInvalidCoefficient);
}


} // namespace cfd::reconKernel
