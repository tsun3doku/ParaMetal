#include "HeatGmls.hpp"

#include "../cuda/CudaBuffer.cuh"
#include "../cuda/CudaCheck.cuh"

#include <algorithm>
#include <iostream>

namespace heat {

bool computeGmlsWeightsCuda(
    const std::vector<glm::dvec3>& targetPositions,
    const std::vector<glm::vec4>& samplePositions,
    const std::vector<uint32_t>& supportOffsets,
    const std::vector<uint32_t>& supportSampleIndices,
    double minKernelRadius,
    bool computeGradients,
    GmlsWeightResult& outResult) {
    outResult = {};
    if (targetPositions.empty()) {
        return true;
    }
    if (samplePositions.empty() ||
        supportOffsets.size() != targetPositions.size() + 1u ||
        supportOffsets.front() != 0u ||
        supportOffsets.back() != supportSampleIndices.size()) {
        return false;
    }
    for (size_t i = 1u; i < supportOffsets.size(); ++i) {
        if (supportOffsets[i] < supportOffsets[i - 1u]) {
            return false;
        }
    }

    const size_t targetCount = targetPositions.size();
    const size_t sampleCount = samplePositions.size();
    const size_t totalSupport = supportSampleIndices.size();

    cudaUtils::CudaBuffer<glm::dvec3> deviceTargets;
    cudaUtils::CudaBuffer<glm::vec4> deviceSamples;
    cudaUtils::CudaBuffer<uint32_t> deviceOffsets;
    cudaUtils::CudaBuffer<uint32_t> deviceSampleIndices;
    cudaUtils::CudaBuffer<gmls::GMLSValueWeight> deviceValueWeights;
    cudaUtils::CudaBuffer<gmls::GMLSGradientWeight> deviceGradientWeights;
    cudaUtils::CudaBuffer<uint32_t> deviceStatus;
    cudaUtils::CudaBuffer<uint32_t> deviceError;
    if (!deviceTargets.allocate(targetCount) ||
        !deviceTargets.upload(targetPositions.data(), targetCount) ||
        !deviceSamples.allocate(sampleCount) ||
        !deviceSamples.upload(samplePositions.data(), sampleCount) ||
        !deviceOffsets.allocate(supportOffsets.size()) ||
        !deviceOffsets.upload(supportOffsets.data(), supportOffsets.size()) ||
        !deviceSampleIndices.allocate(std::max<size_t>(1u, totalSupport)) ||
        (totalSupport > 0u &&
         !deviceSampleIndices.upload(supportSampleIndices.data(), totalSupport)) ||
        !deviceValueWeights.allocate(std::max<size_t>(1u, totalSupport)) ||
        !deviceStatus.allocate(targetCount) ||
        !deviceError.allocate(1u) ||
        (computeGradients &&
         !deviceGradientWeights.allocate(std::max<size_t>(1u, totalSupport)))) {
        return false;
    }

    gmls::WeightInputs inputs{};
    inputs.targetPositions = reinterpret_cast<const glm::dvec3*>(deviceTargets.get());
    inputs.samplePositions = deviceSamples.get();
    inputs.supportOffsets = deviceOffsets.get();
    inputs.supportSampleIndices = deviceSampleIndices.get();
    inputs.supportCount = static_cast<uint32_t>(totalSupport);
    inputs.targetCount = static_cast<uint32_t>(targetCount);
    inputs.sampleCount = static_cast<uint32_t>(sampleCount);
    inputs.options.computeGradients = computeGradients;
    inputs.options.minKernelRadius = minKernelRadius;

    gmls::WeightOutputs outputs{};
    outputs.valueWeights = deviceValueWeights.get();
    outputs.gradientWeights = computeGradients ? deviceGradientWeights.get() : nullptr;
    outputs.targetStatus = deviceStatus.get();
    outputs.structuralError = deviceError.get();
    if (!gmls::computeWeightsCuda(inputs, outputs)) {
        return false;
    }

    uint32_t structuralError = 0u;
    if (!deviceError.download(&structuralError, 1u)) {
        return false;
    }
    const uint32_t nonReproductionErrors =
        structuralError & ~gmls::StructuralErrorReproductionFailed;
    if (nonReproductionErrors != 0u) {
        std::cerr << "[HeatGmls] structural GMLS error mask=" << nonReproductionErrors
                  << std::endl;
        return false;
    }

    outResult.valueWeights.resize(totalSupport);
    outResult.gradientWeights.resize(computeGradients ? totalSupport : 0u);
    outResult.targetStatus.resize(targetCount);
    if (!deviceStatus.download(outResult.targetStatus.data(), targetCount)) {
        return false;
    }
    if (totalSupport > 0u &&
        (!deviceValueWeights.download(outResult.valueWeights.data(), totalSupport) ||
         (computeGradients &&
          !deviceGradientWeights.download(outResult.gradientWeights.data(), totalSupport)))) {
        return false;
    }
    return true;
}

} // namespace heat
