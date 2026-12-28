#include "HeatFluidRuntime.hpp"

HeatFluidRuntime::HeatFluidRuntime() = default;

HeatFluidRuntime::~HeatFluidRuntime() {
    cleanup();
}

void HeatFluidRuntime::setMaterialProperties(float density, float specificHeat, float conductivity, float initialTemperatureC) {
    this->density = density;
    this->specificHeat = specificHeat;
    this->conductivity = conductivity;
    this->initialTemperatureC = initialTemperatureC;
}

bool HeatFluidRuntime::setNodeCount(uint32_t count) {
    nodeCount = count;
    return true;
}

void HeatFluidRuntime::cleanup() {
    nodeCount = 0;
}
