#include "NodeBoundaryConditionsParams.hpp"

#include "nodegraph/NodeParamUtils.hpp"

BoundaryConditionsNodeParams readBoundaryConditionsNodeParams(const NodeGraphNode& node) {
    BoundaryConditionsNodeParams params{};
    BoundaryData::Face& values = params.condition;
    values.flowType = static_cast<BoundaryData::FlowType>(
        NodeParamUtils::readEnumParam(node, nodegraphparams::boundaryconditions::FlowType, 0));
    values.velocity.x = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::VelocityX, 0.0));
    values.velocity.y = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::VelocityY, 0.0));
    values.velocity.z = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::VelocityZ, 0.0));
    values.thermalType = static_cast<BoundaryData::ThermalType>(
        NodeParamUtils::readEnumParam(node, nodegraphparams::boundaryconditions::ThermalType, 0));
    values.temperatureC = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::Temperature,
            HeatSimDefaults::ambientTemperatureC));
    values.heatFlux = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::HeatFlux, 0.0));
    values.htc = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::Htc, 0.0));
    values.inflowTemperatureC = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::boundaryconditions::InflowTemperature, 20.0));
    return params;
}
