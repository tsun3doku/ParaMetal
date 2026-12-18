 #pragma once

#include "nodegraph/NodeGraphCoreTypes.hpp"

#include <cstdint>
#include <glm/glm.hpp>

//                                                      [ Invariant:
//                                                        - Payloads are node graph authored data
//                                                        - They may contain authored values and NodeDataHandle values
//                                                        - They must not contain runtime objects/ids, scene objects,
//                                                          backend/controller objects or GPU resources
//                                                        - This header must not be included in any backend ]

enum class CFDTimeScheme : uint8_t {
    SSPRK3 = 0,
    AB2 = 1,
    RDPK35 = 2,
    SSPRK43 = 3
};

enum class CFDMomentumFlux : uint8_t {
    Upwind = 0,
    Central = 1
};

enum class CFDViscosityModel : uint8_t {
    ExplicitConstant = 0
};

enum class CFDReconstructionScheme : uint8_t {
    CWENOZ3 = 0,
    CTENOZ3 = 1
};

struct CFDData {
    NodeDataHandle domainVoronoiHandle{};
    NodeDataHandle fluidHandle{};
    NodeDataHandle boundaryHandle{};

    bool hasFluid = false;
    bool active = false;

    float fixedTimeStep = 1.0f / 60.0f;
    float targetCourant = 0.5f;
    int pressureIterations = 0;
    float pressureTolerance = 0.0f;
    float simulationDuration = 10.0f;

    CFDTimeScheme timeScheme = CFDTimeScheme::SSPRK43;
    CFDMomentumFlux momentumFlux = CFDMomentumFlux::Upwind;
    CFDViscosityModel viscosityModel = CFDViscosityModel::ExplicitConstant;
    CFDReconstructionScheme reconstructionScheme = CFDReconstructionScheme::CWENOZ3;

    glm::vec3 initialVelocity{0.0f};
};
