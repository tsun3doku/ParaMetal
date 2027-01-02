#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "CFDGpuStructs.hpp"

namespace cfd {

enum class BoundaryType : uint8_t {
    NoSlipWall,
    VelocityInlet,
    PressureOutlet
};

constexpr uint32_t BoundaryTypeNoSlipWall = static_cast<uint32_t>(BoundaryType::NoSlipWall);
constexpr uint32_t BoundaryTypeVelocityInlet = static_cast<uint32_t>(BoundaryType::VelocityInlet);
constexpr uint32_t BoundaryTypePressureOutlet = static_cast<uint32_t>(BoundaryType::PressureOutlet);

struct BoundaryCondition {
    BoundaryType type = BoundaryType::NoSlipWall;
    glm::vec3 velocity{0.0f};
    float pressureReference = 0.0f;
};

using DomainBoundaryConditions = std::vector<BoundaryCondition>;

inline uint32_t boundaryConditionCount(const DomainBoundaryConditions& domainBcs) {
    return static_cast<uint32_t>(domainBcs.size() + 1u);
}

inline uint32_t embeddedWallBoundaryIndex(const DomainBoundaryConditions& domainBcs) {
    return static_cast<uint32_t>(domainBcs.size());
}

inline BoundaryConditionGpu toGpu(const BoundaryCondition& bc) {
    BoundaryConditionGpu g{};
    g.type = static_cast<uint32_t>(bc.type);
    g.velocity = bc.velocity;
    g.pressureReference = bc.pressureReference;
    return g;
}

inline DomainBoundaryConditions fromFlatArrays(
    const std::vector<uint32_t>& domainBoundaryTypes,
    const std::vector<glm::vec3>& domainBoundaryVelocities) {
    DomainBoundaryConditions conditions;
    if (domainBoundaryTypes.size() != domainBoundaryVelocities.size()) {
        return conditions;
    }
    conditions.reserve(domainBoundaryTypes.size());
    for (size_t i = 0; i < domainBoundaryTypes.size(); ++i) {
        BoundaryCondition condition;
        condition.type = static_cast<BoundaryType>(domainBoundaryTypes[i]);
        condition.velocity = domainBoundaryVelocities[i];
        conditions.push_back(condition);
    }
    return conditions;
}

inline std::vector<BoundaryConditionGpu> buildGpuConditionTable(
    const DomainBoundaryConditions& domainBcs) {
    std::vector<BoundaryConditionGpu> table;
    table.reserve(domainBcs.size() + 1u);
    for (const BoundaryCondition& condition : domainBcs) {
        table.push_back(toGpu(condition));
    }
    table.push_back(toGpu({BoundaryType::NoSlipWall, glm::vec3(0.0f)}));
    return table;
}

} // namespace cfd
