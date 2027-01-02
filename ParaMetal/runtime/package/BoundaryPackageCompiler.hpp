#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "domain/BoundaryData.hpp"

struct VoronoiPackage;
struct PackageCompileContext;
struct VoronoiData;

namespace runtimepackage {

struct ResolvedBoundaryConditions {
    std::vector<BoundaryData::Face> conditions;
    std::vector<uint32_t> conditionByElement;
    uint64_t mappingHash = 0;
    uint64_t typeHash = 0;
    uint64_t valueHash = 0;
};

bool resolveBoundaryConditions(
    const PackageCompileContext& context,
    const VoronoiData& voronoi,
    const VoronoiPackage& domainPackage,
    const BoundaryData* boundary,
    ResolvedBoundaryConditions& out,
    std::vector<std::string>& errors);

}
