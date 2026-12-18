#include "../CFDReconstructionKernels.cuh"

namespace cfd::reconstructionKernels {
using namespace reconKernel;

constexpr float CwenozCentralWeight = 0.9f;
constexpr float CwenozSmoothnessEpsilon = 1.0e-6f;

__global__ void cwenoz3Kernel(
    uint32_t cellCount,
    const float4* __restrict__ cellAverages,
    const uint32_t* __restrict__ centralCount,
    const uint32_t* __restrict__ centralNeighbor,
    const float* __restrict__ centralOp,
    const uint32_t* __restrict__ directionalCount,
    const uint32_t* __restrict__ directionalNeighbor,
    const float* __restrict__ directionalOp,
    const float* __restrict__ runtimeMoments,
    float* __restrict__ outCoefficients,
    uint32_t* __restrict__ error) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;

    if (centralCount[cell] < ReconQuadraticUnknownCount) {
        zeroInvalidCellCoefficients(cell, outCoefficients, error);
        return;
    }

    const uint32_t candidateCount = min(directionalCount[cell], ReconDirectionalCandidateLimit);
    float optimal[3u][ReconQuadraticUnknownCount];
    fitCentralPolynomial(
        cell, cellCount, cellAverages,
        centralCount, centralNeighbor, centralOp, optimal);

    float candidates[3u]
                   [ReconDirectionalCandidateLimit]
                   [ReconLinearUnknownCount];
    fitDirectionalCandidates(
        cell, cellCount, cellAverages, candidateCount,
        directionalNeighbor, directionalOp, candidates);

#pragma unroll
    for (uint32_t c = 0u; c < 3u; ++c) {
        const auto& candidate = candidates[c];

        float* dst = outCoefficients +
            (size_t(cell) * 3u + c) * ReconQuadraticUnknownCount;
        if (candidateCount == 0u) {
            if (!writePolynomial(optimal[c], dst)) {
                zeroInvalidCellCoefficients(cell, outCoefficients, error);
                return;
            }
            continue;
        }

        const float lambda0 = CwenozCentralWeight;
        const float lambdaS = (1.0f - lambda0) / float(candidateCount);

        float central[ReconQuadraticUnknownCount];
        float indicators[1u + ReconDirectionalCandidateLimit];
        float tau = 0.0f;
        buildCentralAndSmoothness(
            optimal[c], candidate, candidateCount, runtimeMoments, cell,
            cellCount, lambda0, lambdaS, central, indicators, tau);

        const float ratio0 = tau / (indicators[0] + CwenozSmoothnessEpsilon);
        const float alpha0 = lambda0 * fmaf(ratio0, ratio0, 1.0f);
        float alphaSum = alpha0;
        float x = alpha0 * central[0];
        float y = alpha0 * central[1];
        float z = alpha0 * central[2];
        for (uint32_t k = 0u; k < candidateCount; ++k) {
            const float ratio = tau / (indicators[k + 1u] + CwenozSmoothnessEpsilon);
            const float alpha = lambdaS * fmaf(ratio, ratio, 1.0f);
            alphaSum += alpha;
            x += alpha * candidate[k][0];
            y += alpha * candidate[k][1];
            z += alpha * candidate[k][2];
        }
        if (!(alphaSum > 0.0f) || !isfinite(alphaSum)) {
            zeroInvalidCellCoefficients(cell, outCoefficients, error);
            return;
        }

        const float invAlphaSum = 1.0f / alphaSum;
        float final[ReconQuadraticUnknownCount];
        final[0] = x * invAlphaSum;
        final[1] = y * invAlphaSum;
        final[2] = z * invAlphaSum;
#pragma unroll
        for (uint32_t u = ReconLinearUnknownCount;
             u < ReconQuadraticUnknownCount; ++u) {
            final[u] = alpha0 * central[u] * invAlphaSum;
        }
        if (!writePolynomial(final, dst)) {
            zeroInvalidCellCoefficients(cell, outCoefficients, error);
            return;
        }
    }
}

void* cwenoZ3() {
    return reinterpret_cast<void*>(cwenoz3Kernel);
}
} // namespace cfd::reconstructionKernels
