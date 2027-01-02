#pragma once

#include "VEMGeometry.hpp"
#include "VEMDiffusion.hpp"

#include <vector>
#include <cstdint>
#include <string>
#include <glm/glm.hpp>

namespace vem {

struct VEMMesh {
    std::vector<FaceGeometry> faceIncidences;
    std::vector<uint32_t> faceBoundaryElements;
    std::vector<CellGeometry> cells;
    std::vector<TraceCoupling> traceCouplings;
    std::vector<uint32_t> faceSideToTrace;
    std::vector<uint64_t> perfectContinuityPairs;
    uint32_t totalTraceCount = 0;
};

bool validateMesh(
    const VEMMesh& mesh,
    const std::vector<float>& cellConductivity,
    std::string* reason = nullptr);

class VEMMeshBuilder {
public:
    static VEMMesh buildFromArrays(
        const std::vector<uint32_t>& fragmentInstanceIds,
        const std::vector<glm::dvec3>& fragmentCentroids,
        const std::vector<double>& fragmentVolumes,
        const std::vector<uint32_t>& faceFragmentA,
        const std::vector<uint32_t>& faceFragmentB,
        const std::vector<double>& faceAreas,
        const std::vector<glm::dvec3>& faceAreaVectors,
        const std::vector<glm::dvec3>& faceMoments,
        const std::vector<uint8_t>& faceTypes,
        const std::vector<uint32_t>& faceBoundaryElements,
        const std::vector<uint32_t>& boundaryConditionByElement,
        const std::vector<uint32_t>& contactFaceA,
        const std::vector<uint32_t>& contactFragmentA,
        const std::vector<uint32_t>& contactFaceB,
        const std::vector<uint32_t>& contactFragmentB,
        const std::vector<double>& contactAreas);
};

} // namespace vem

