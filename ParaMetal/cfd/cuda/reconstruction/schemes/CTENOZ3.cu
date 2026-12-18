#include "../CFDReconstructionKernels.cuh"

namespace cfd::reconstructionKernels {
using namespace reconKernel;

constexpr double CtenozCentralWeightPrime = 1.0e4;
constexpr double TenoCutoff = 1.0e-6;

__global__ void ctenoz3Kernel(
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

        const double lambda0 = 1.0 - 1.0 / CtenozCentralWeightPrime;
        const double lambdaS = (1.0 - lambda0) / double(candidateCount);

        float central[ReconQuadraticUnknownCount];
        float indicators[1u + ReconDirectionalCandidateLimit];
        float tau = 0.0f;
        buildCentralAndSmoothness(
            optimal[c], candidate, candidateCount, runtimeMoments, cell,
            cellCount, lambda0, lambdaS, central, indicators, tau);

        double ratio[1u + ReconDirectionalCandidateLimit];
        double gammaSum = 0.0;
        for (uint32_t s = 0u; s <= candidateCount; ++s) {
            const double r = tau / (indicators[s] + SmoothnessEpsilon);
            ratio[s] = r;
            const double base = 1.0 + r;
            const double b2 = base * base;
            gammaSum += b2 * b2 * b2;
        }

        const double barrier = TenoCutoff * gammaSum;
        uint32_t accepted = 0u;
        for (uint32_t s = 0u; s <= candidateCount; ++s) {
            const double base = 1.0 + ratio[s];
            const double b2 = base * base;
            if (b2 * b2 * b2 >= barrier) accepted |= (1u << s);
        }
        if (accepted == 0u) {
            uint32_t smoothest = 1u;
            for (uint32_t s = 2u; s <= candidateCount; ++s) {
                if (indicators[s] < indicators[smoothest]) smoothest = s;
            }
            accepted = 1u << smoothest;
        }

        double alpha0 = 0.0;
        if ((accepted & 1u) != 0u) {
            const double r0 = ratio[0];
            alpha0 = lambda0 * (1.0 + r0 * r0);
        }
        double alphaSum = alpha0;
        double x = alpha0 * double(central[0]);
        double y = alpha0 * double(central[1]);
        double z = alpha0 * double(central[2]);
        for (uint32_t k = 0u; k < candidateCount; ++k) {
            if ((accepted & (1u << (k + 1u))) == 0u) continue;
            const double r = ratio[k + 1u];
            const double alpha = lambdaS * (1.0 + r * r);
            alphaSum += alpha;
            x += alpha * double(candidate[k][0]);
            y += alpha * double(candidate[k][1]);
            z += alpha * double(candidate[k][2]);
        }
        if (!(alphaSum > 0.0) || !isfinite(alphaSum)) {
            zeroInvalidCellCoefficients(cell, outCoefficients, error);
            return;
        }

        const double invAlphaSum = 1.0 / alphaSum;
        float final[ReconQuadraticUnknownCount];
        final[0] = float(x * invAlphaSum);
        final[1] = float(y * invAlphaSum);
        final[2] = float(z * invAlphaSum);
#pragma unroll
        for (uint32_t u = ReconLinearUnknownCount;
             u < ReconQuadraticUnknownCount; ++u) {
            final[u] = float(alpha0 * double(central[u]) * invAlphaSum);
        }
        if (!writePolynomial(final, dst)) {
            zeroInvalidCellCoefficients(cell, outCoefficients, error);
            return;
        }
    }
}

void* ctenoZ3() {
    return reinterpret_cast<void*>(ctenoz3Kernel);
}
} // namespace cfd::reconstructionKernels
