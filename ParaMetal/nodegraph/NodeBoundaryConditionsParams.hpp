#pragma once

#include "NodeGraphTypes.hpp"
#include "domain/BoundaryData.hpp"
#include "heat/HeatSystemPresets.hpp"

struct NodeGraphNode;

struct BoundaryConditionsNodeParams {
    BoundaryData::Face condition{};
};

BoundaryConditionsNodeParams readBoundaryConditionsNodeParams(const NodeGraphNode& node);

namespace nodegraphparams::boundaryconditions {
constexpr uint32_t FlowType = 1;
constexpr uint32_t VelocityX = 2;
constexpr uint32_t VelocityY = 3;
constexpr uint32_t VelocityZ = 4;
constexpr uint32_t ThermalType = 5;
constexpr uint32_t Temperature = 6;
constexpr uint32_t HeatFlux = 7;
constexpr uint32_t Htc = 8;
constexpr uint32_t InflowTemperature = 9;
}
