#include "GMLS.cuh"
#include "CudaCheck.cuh"

#include <cmath>

static_assert(sizeof(glm::dvec3) == sizeof(double3), "glm::dvec3 must match double3");
static_assert(sizeof(glm::vec4) == sizeof(float4), "glm::vec4 must match float4");

namespace gmls {

constexpr uint32_t BlockSize = 64u;

struct LocalWorkspace {
    double matrix[MaxSupport][4];
    double sqrtWeight[MaxSupport];
    double diagonal[4];
    double tau[4];
    uint32_t permutation[4];
    double vector[MaxSupport];
};

__device__ inline double wendlandC2(double normalizedRadius) {
    if (!(normalizedRadius < 1.0)) {
        return 0.0;
    }
    const double oneMinusRadius = 1.0 - fmax(0.0, normalizedRadius);
    const double squared = oneMinusRadius * oneMinusRadius;
    return squared * squared * ((4.0 * normalizedRadius) + 1.0);
}

__device__ inline void zeroTargetWeights(
    uint32_t begin,
    uint32_t end,
    bool computeGradients,
    GMLSValueWeight* valueWeights,
    GMLSGradientWeight* gradientWeights) {
    for (uint32_t i = begin; i < end; ++i) {
        valueWeights[i].weight = 0.0f;
        if (computeGradients) {
            gradientWeights[i].cellIndex = 0u;
            gradientWeights[i].dxWeight = 0.0f;
            gradientWeights[i].dyWeight = 0.0f;
            gradientWeights[i].dzWeight = 0.0f;
        }
    }
}

__device__ inline void setStatus(
    uint32_t target,
    TargetStatus status,
    uint32_t* targetStatus) {
    targetStatus[target] = static_cast<uint32_t>(status);
}

__device__ inline bool isFiniteFloat4(const float4& value) {
    return isfinite(value.x) && isfinite(value.y) &&
           isfinite(value.z) && isfinite(value.w);
}

__global__ void computeWeightsKernel(
    const double3* __restrict__ targetPositions,
    const float4* __restrict__ samplePositions,
    const double* __restrict__ targetKernelRadii,
    const uint32_t* __restrict__ supportOffsets,
    const uint32_t* __restrict__ supportSampleIndices,
    uint32_t supportCount,
    uint32_t targetCount,
    uint32_t sampleCount,
    WeightOptions options,
    GMLSValueWeight* __restrict__ valueWeights,
    GMLSGradientWeight* __restrict__ gradientWeights,
    uint32_t* __restrict__ targetStatus,
    uint32_t* __restrict__ structuralError) {
    const uint32_t target = blockIdx.x * blockDim.x + threadIdx.x;
    if (target >= targetCount) return;

    const uint32_t begin = supportOffsets[target];
    const uint32_t end = supportOffsets[target + 1u];
    if (begin > end || end > supportCount) {
        setStatus(target, TargetStatus::InvalidSupportRange, targetStatus);
        atomicOr(structuralError, StructuralErrorInvalidSupportRange);
        return;
    }

    const uint32_t count = end - begin;
    if (count > MaxSupport) {
        setStatus(target, TargetStatus::UnsupportedSupportSize, targetStatus);
        atomicOr(structuralError, StructuralErrorUnsupportedSupportSize);
        return;
    }

    const double3 targetPosition = targetPositions[target];
    if (!isfinite(targetPosition.x) || !isfinite(targetPosition.y) || !isfinite(targetPosition.z)) {
        zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
        setStatus(target, TargetStatus::NonFiniteInput, targetStatus);
        atomicOr(structuralError, StructuralErrorNonFiniteInput);
        return;
    }

    double maxDistanceSquared = 0.0;
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t sampleIndex = supportSampleIndices[i];
        if (sampleIndex >= sampleCount) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::InvalidSampleIndex, targetStatus);
            atomicOr(structuralError, StructuralErrorInvalidSampleIndex);
            return;
        }
        const float4 sample = samplePositions[sampleIndex];
        if (!isFiniteFloat4(sample)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::NonFiniteInput, targetStatus);
            atomicOr(structuralError, StructuralErrorNonFiniteInput);
            return;
        }
        const double dx = double(sample.x) - targetPosition.x;
        const double dy = double(sample.y) - targetPosition.y;
        const double dz = double(sample.z) - targetPosition.z;
        maxDistanceSquared = fmax(maxDistanceSquared, dx * dx + dy * dy + dz * dz);
    }

    double kernelRadius = 0.0;
    if (targetKernelRadii != nullptr) {
        kernelRadius = targetKernelRadii[target];
        if (!isfinite(kernelRadius) || !(kernelRadius > 0.0)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::NonFiniteInput, targetStatus);
            atomicOr(structuralError, StructuralErrorNonFiniteInput);
            return;
        }
    } else {
        kernelRadius = fmax(sqrt(maxDistanceSquared) * options.kernelRadiusScale,
                            options.minKernelRadius);
        if (!isfinite(kernelRadius) || !(kernelRadius > 0.0)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::NonFiniteInput, targetStatus);
            atomicOr(structuralError, StructuralErrorNonFiniteInput);
            return;
        }
    }
    if (count < 4u) {
        zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
        setStatus(target, TargetStatus::RankDeficient, targetStatus);
        return;
    }

    const double inverseRadius = 1.0 / kernelRadius;

    LocalWorkspace workspace;
    for (uint32_t r = 0u; r < count; ++r) {
        const uint32_t sampleIndex = supportSampleIndices[begin + r];
        const float4 sample = samplePositions[sampleIndex];
        const double dx = (double(sample.x) - targetPosition.x) * inverseRadius;
        const double dy = (double(sample.y) - targetPosition.y) * inverseRadius;
        const double dz = (double(sample.z) - targetPosition.z) * inverseRadius;
        const double radius = sqrt(dx * dx + dy * dy + dz * dz);
        const double kernel = wendlandC2(radius);
        const double sqrtKernel = sqrt(fmax(0.0, kernel));
        if (!isfinite(sqrtKernel)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::NonFiniteInput, targetStatus);
            atomicOr(structuralError, StructuralErrorNonFiniteInput);
            return;
        }
        workspace.sqrtWeight[r] = sqrtKernel;
        workspace.matrix[r][0] = sqrtKernel;
        workspace.matrix[r][1] = sqrtKernel * dx;
        workspace.matrix[r][2] = sqrtKernel * dy;
        workspace.matrix[r][3] = sqrtKernel * dz;
    }

    for (uint32_t k = 0u; k < 4u; ++k) {
        workspace.permutation[k] = k;
    }

    bool rankDeficient = false;
    for (uint32_t k = 0u; k < 4u; ++k) {
        uint32_t bestColumn = k;
        double bestNormSquared = -1.0;
        for (uint32_t j = k; j < 4u; ++j) {
            double normSquared = 0.0;
            for (uint32_t r = k; r < count; ++r) {
                normSquared += workspace.matrix[r][j] * workspace.matrix[r][j];
            }
            if (!isfinite(normSquared)) {
                rankDeficient = true;
                break;
            }
            if (normSquared > bestNormSquared) {
                bestNormSquared = normSquared;
                bestColumn = j;
            }
        }
        if (rankDeficient) break;

        if (bestColumn != k) {
            for (uint32_t r = 0u; r < count; ++r) {
                const double swap = workspace.matrix[r][k];
                workspace.matrix[r][k] = workspace.matrix[r][bestColumn];
                workspace.matrix[r][bestColumn] = swap;
            }
            const uint32_t permutationSwap = workspace.permutation[k];
            workspace.permutation[k] = workspace.permutation[bestColumn];
            workspace.permutation[bestColumn] = permutationSwap;
        }

        if (!(bestNormSquared > 0.0) || !isfinite(bestNormSquared)) {
            rankDeficient = true;
            break;
        }
        const double columnNorm = sqrt(bestNormSquared);
        const double x0 = workspace.matrix[k][k];
        const double alpha = (x0 >= 0.0) ? -columnNorm : columnNorm;
        const double v0 = x0 - alpha;
        double vNormSquared = v0 * v0;
        for (uint32_t r = k + 1u; r < count; ++r) {
            vNormSquared += workspace.matrix[r][k] * workspace.matrix[r][k];
        }
        if (!(vNormSquared > 0.0) || !isfinite(vNormSquared)) {
            rankDeficient = true;
            break;
        }

        const double tau = 2.0 / vNormSquared;
        workspace.diagonal[k] = alpha;
        workspace.tau[k] = tau;
        workspace.matrix[k][k] = v0;

        for (uint32_t j = k + 1u; j < 4u; ++j) {
            double dot = v0 * workspace.matrix[k][j];
            for (uint32_t r = k + 1u; r < count; ++r) {
                dot += workspace.matrix[r][k] * workspace.matrix[r][j];
            }
            const double factor = tau * dot;
            workspace.matrix[k][j] -= factor * v0;
            for (uint32_t r = k + 1u; r < count; ++r) {
                workspace.matrix[r][j] -= factor * workspace.matrix[r][k];
            }
        }
    }

    if (rankDeficient) {
        zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
        setStatus(target, TargetStatus::RankDeficient, targetStatus);
        return;
    }

    double maxDiagonal = 0.0;
    for (uint32_t k = 0u; k < 4u; ++k) {
        const double absolute = fabs(workspace.diagonal[k]);
        if (!isfinite(absolute) || !(absolute > 0.0)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::RankDeficient, targetStatus);
            return;
        }
        maxDiagonal = fmax(maxDiagonal, absolute);
    }
    for (uint32_t k = 0u; k < 4u; ++k) {
        if (fabs(workspace.diagonal[k]) <= options.rankTolerance * maxDiagonal) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::RankDeficient, targetStatus);
            return;
        }
    }

    double normRSquared = 0.0;
    for (uint32_t i = 0u; i < 4u; ++i) {
        normRSquared += workspace.diagonal[i] * workspace.diagonal[i];
        for (uint32_t j = i + 1u; j < 4u; ++j) {
            normRSquared += workspace.matrix[i][j] * workspace.matrix[i][j];
        }
    }
    double inverseNormSquared = 0.0;
    for (uint32_t column = 0u; column < 4u; ++column) {
        double x[4] = {0.0, 0.0, 0.0, 0.0};
        for (int i = 3; i >= 0; --i) {
            double sum = (uint32_t(i) == column) ? 1.0 : 0.0;
            for (uint32_t j = uint32_t(i) + 1u; j < 4u; ++j) {
                sum -= workspace.matrix[uint32_t(i)][j] * x[j];
            }
            x[uint32_t(i)] = sum / workspace.diagonal[uint32_t(i)];
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            inverseNormSquared += x[i] * x[i];
        }
    }
    if (!(normRSquared > 0.0) || !isfinite(normRSquared) ||
        !(inverseNormSquared > 0.0) || !isfinite(inverseNormSquared)) {
        zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
        setStatus(target, TargetStatus::IllConditioned, targetStatus);
        return;
    }
    const double conditionNumber = sqrt(normRSquared * inverseNormSquared);
    const double maxCondition = (options.conditioningTolerance > 0.0)
        ? 1.0 / options.conditioningTolerance
        : INFINITY;
    if (!(conditionNumber <= maxCondition) || !isfinite(conditionNumber)) {
        zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
        setStatus(target, TargetStatus::IllConditioned, targetStatus);
        return;
    }

    const uint32_t functionalCount = options.computeGradients ? 4u : 1u;
    for (uint32_t functional = 0u; functional < functionalCount; ++functional) {
        double permutedFunctional[4];
        for (uint32_t k = 0u; k < 4u; ++k) {
            permutedFunctional[k] = (workspace.permutation[k] == functional) ? 1.0 : 0.0;
        }

        double y[4] = {0.0, 0.0, 0.0, 0.0};
        for (uint32_t i = 0u; i < 4u; ++i) {
            double sum = permutedFunctional[i];
            for (uint32_t j = 0u; j < i; ++j) {
                sum -= workspace.matrix[j][i] * y[j];
            }
            y[i] = sum / workspace.diagonal[i];
        }

        for (uint32_t i = 0u; i < 4u; ++i) {
            workspace.vector[i] = y[i];
        }
        for (uint32_t r = 4u; r < count; ++r) {
            workspace.vector[r] = 0.0;
        }

        for (int k = 3; k >= 0; --k) {
            const uint32_t ku = uint32_t(k);
            const double v0 = workspace.matrix[ku][ku];
            const double tau = workspace.tau[ku];
            double dot = v0 * workspace.vector[ku];
            for (uint32_t r = ku + 1u; r < count; ++r) {
                dot += workspace.matrix[r][ku] * workspace.vector[r];
            }
            const double factor = tau * dot;
            workspace.vector[ku] -= factor * v0;
            for (uint32_t r = ku + 1u; r < count; ++r) {
                workspace.vector[r] -= factor * workspace.matrix[r][ku];
            }
        }

        double reproduction[4] = {0.0, 0.0, 0.0, 0.0};
        double storageReproduction[4] = {0.0, 0.0, 0.0, 0.0};
        double storageL1 = 0.0;
        double valueL1 = 0.0;
        double gradientL1 = 0.0;
        for (uint32_t r = 0u; r < count; ++r) {
            const uint32_t supportIndex = begin + r;
            const uint32_t sampleIndex = supportSampleIndices[supportIndex];
            const float4 sample = samplePositions[sampleIndex];
            const double dx = (double(sample.x) - targetPosition.x) * inverseRadius;
            const double dy = (double(sample.y) - targetPosition.y) * inverseRadius;
            const double dz = (double(sample.z) - targetPosition.z) * inverseRadius;
            const double basis[4] = {1.0, dx, dy, dz};

            const double rawWeight = workspace.sqrtWeight[r] * workspace.vector[r];
            if (!isfinite(rawWeight)) {
                zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
                setStatus(target, TargetStatus::NonFiniteInput, targetStatus);
                atomicOr(structuralError, StructuralErrorNonFiniteInput);
                return;
            }
            for (uint32_t c = 0u; c < 4u; ++c) {
                reproduction[c] += rawWeight * basis[c];
            }

            float storedWeight = 0.0f;
            double effectiveStoredWeight = 0.0;
            if (functional == 0u) {
                storedWeight = float(rawWeight);
                if (!isfinite(storedWeight)) {
                    zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
                    setStatus(target, TargetStatus::ReproductionFailed, targetStatus);
                    atomicOr(structuralError, StructuralErrorReproductionFailed);
                    return;
                }
                effectiveStoredWeight = double(storedWeight);
                valueWeights[supportIndex].cellIndex = sampleIndex;
                valueWeights[supportIndex].weight = storedWeight;
                valueL1 += fabs(double(storedWeight));
                if (options.computeGradients) {
                    gradientWeights[supportIndex].cellIndex = sampleIndex;
                }
            } else {
                storedWeight = float(rawWeight * inverseRadius);
                if (!isfinite(storedWeight)) {
                    zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
                    setStatus(target, TargetStatus::ReproductionFailed, targetStatus);
                    atomicOr(structuralError, StructuralErrorReproductionFailed);
                    return;
                }
                effectiveStoredWeight = double(storedWeight) * kernelRadius;
                if (functional == 1u) {
                    gradientWeights[supportIndex].dxWeight = storedWeight;
                } else if (functional == 2u) {
                    gradientWeights[supportIndex].dyWeight = storedWeight;
                } else {
                    gradientWeights[supportIndex].dzWeight = storedWeight;
                }
                gradientL1 += fabs(rawWeight);
            }
            storageL1 += fabs(effectiveStoredWeight);
            for (uint32_t c = 0u; c < 4u; ++c) {
                storageReproduction[c] += effectiveStoredWeight * basis[c];
            }
        }

        if (functional == 0u && !(valueL1 <= options.maxValueWeightL1)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::IllConditioned, targetStatus);
            return;
        }
        if (functional > 0u && !(gradientL1 <= options.maxGradientWeightL1)) {
            zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
            setStatus(target, TargetStatus::IllConditioned, targetStatus);
            return;
        }

        for (uint32_t c = 0u; c < 4u; ++c) {
            const double expected = (c == functional) ? 1.0 : 0.0;
            if (!(fabs(reproduction[c] - expected) <= options.solverReproductionTolerance)) {
                zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
                setStatus(target, TargetStatus::ReproductionFailed, targetStatus);
                atomicOr(structuralError, StructuralErrorReproductionFailed);
                return;
            }
            const double storageTolerance = fmin(
                options.maxStorageReproductionError,
                options.storageReproductionTolerance * fmax(1.0, storageL1));
            if (!(fabs(storageReproduction[c] - expected) <= storageTolerance)) {
                zeroTargetWeights(begin, end, options.computeGradients, valueWeights, gradientWeights);
                setStatus(target, TargetStatus::ReproductionFailed, targetStatus);
                atomicOr(structuralError, StructuralErrorReproductionFailed);
                return;
            }
        }
    }

    setStatus(target, TargetStatus::Ok, targetStatus);
}

bool computeWeightsCuda(
    const WeightInputs& inputs,
    const WeightOutputs& outputs,
    cudaStream_t stream) {
    if (outputs.targetStatus == nullptr || outputs.structuralError == nullptr) {
        return false;
    }
    if (inputs.targetCount == 0u) {
        return cudaUtils::cudaCheck(
            cudaMemsetAsync(outputs.structuralError, 0, sizeof(uint32_t), stream),
            "clear GMLS structural error");
    }
    if (inputs.sampleCount == 0u) {
        return false;
    }
    if (inputs.targetPositions == nullptr || inputs.samplePositions == nullptr ||
        inputs.supportOffsets == nullptr || inputs.supportSampleIndices == nullptr ||
        outputs.valueWeights == nullptr ||
        (inputs.options.computeGradients && outputs.gradientWeights == nullptr)) {
        return false;
    }
    if (!(inputs.options.kernelRadiusScale > 0.0) ||
        !(inputs.options.minKernelRadius > 0.0) ||
        !(inputs.options.rankTolerance > 0.0) ||
        !(inputs.options.conditioningTolerance > 0.0) ||
        !(inputs.options.solverReproductionTolerance > 0.0) ||
        !(inputs.options.storageReproductionTolerance > 0.0) ||
        !(inputs.options.maxStorageReproductionError > 0.0) ||
        !std::isfinite(inputs.options.maxStorageReproductionError) ||
        !(inputs.options.maxValueWeightL1 > 0.0) ||
        !std::isfinite(inputs.options.maxValueWeightL1) ||
        !(inputs.options.maxGradientWeightL1 > 0.0) ||
        !std::isfinite(inputs.options.maxGradientWeightL1)) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(outputs.structuralError, 0, sizeof(uint32_t), stream),
            "clear GMLS structural error")) {
        return false;
    }

    const uint32_t blocks = (inputs.targetCount + BlockSize - 1u) / BlockSize;
    computeWeightsKernel<<<blocks, BlockSize, 0, stream>>>(
        reinterpret_cast<const double3*>(inputs.targetPositions),
        reinterpret_cast<const float4*>(inputs.samplePositions),
        inputs.targetKernelRadii,
        inputs.supportOffsets,
        inputs.supportSampleIndices,
        inputs.supportCount,
        inputs.targetCount,
        inputs.sampleCount,
        inputs.options,
        outputs.valueWeights,
        outputs.gradientWeights,
        outputs.targetStatus,
        outputs.structuralError);
    return cudaUtils::cudaCheck(cudaGetLastError(), "launch GMLS weight computation");
}

} // namespace gmls
