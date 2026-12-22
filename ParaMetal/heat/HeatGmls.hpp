#pragma once

#include "../cuda/GMLS.cuh"

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace heat {

struct GmlsWeightResult {
    std::vector<gmls::GMLSValueWeight> valueWeights;
    std::vector<gmls::GMLSGradientWeight> gradientWeights;
    std::vector<uint32_t> targetStatus;
};

bool computeGmlsWeightsCuda(
    const std::vector<glm::dvec3>& targetPositions,
    const std::vector<glm::vec4>& samplePositions,
    const std::vector<uint32_t>& supportOffsets,
    const std::vector<uint32_t>& supportSampleIndices,
    double minKernelRadius,
    bool computeGradients,
    GmlsWeightResult& outResult);

} // namespace heat
