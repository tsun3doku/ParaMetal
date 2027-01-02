#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace heat {

enum class BoundaryType : uint32_t {
    Adiabatic = 0,
    Dirichlet = 1, // Fixed temperature
    Neumann   = 2, // Fixed heat flux
    Robin     = 3  // Convective (HTC)
};

struct BoundaryCondition {
    BoundaryType type = BoundaryType::Adiabatic;
    float temperatureC = 20.0f;
    float heatFlux = 0.0f;
    float htc = 0.0f;
    float inflowTemperatureC = 20.0f;
};

using DomainBoundaryConditions = std::vector<BoundaryCondition>;

inline DomainBoundaryConditions createDefaultDomainBoundaries(float ambientTempC = 20.0f) {
    DomainBoundaryConditions b(1);
    b[0].type = BoundaryType::Adiabatic;
    b[0].temperatureC = ambientTempC;
    b[0].heatFlux = 0.0f;
    b[0].htc = 0.0f;
    return b;
}

inline DomainBoundaryConditions fromFlatArrays(
    const std::vector<uint32_t>& types,
    const std::vector<float>& temperaturesC,
    const std::vector<float>& heatFluxes,
    const std::vector<float>& heatTransferCoefficients,
    const std::vector<float>& inflowTemperaturesC) {
    const size_t count = types.size();
    DomainBoundaryConditions b(count);
    for (size_t i = 0; i < count; ++i) {
        b[i].type = static_cast<BoundaryType>(types[i]);
        if (i < temperaturesC.size()) b[i].temperatureC = temperaturesC[i];
        if (i < heatFluxes.size()) b[i].heatFlux = heatFluxes[i];
        if (i < heatTransferCoefficients.size()) b[i].htc = heatTransferCoefficients[i];
        if (i < inflowTemperaturesC.size()) b[i].inflowTemperatureC = inflowTemperaturesC[i];
    }
    return b;
}

} // namespace heat
