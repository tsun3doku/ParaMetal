#pragma once

#include "heat/HeatSystemPresets.hpp"
#include <glm/glm.hpp>

#include <cstdint>
#include <vulkan/vulkan.h>

class VulkanDevice;
class MemoryAllocator;

class HeatFluidRuntime {
public:
    HeatFluidRuntime();
    ~HeatFluidRuntime();

    HeatFluidRuntime(const HeatFluidRuntime&) = delete;
    HeatFluidRuntime& operator=(const HeatFluidRuntime&) = delete;

    void setMaterialProperties(float density, float specificHeat, float conductivity, float initialTemperatureC);

    float getDensity() const { return density; }
    float getSpecificHeat() const { return specificHeat; }
    float getConductivity() const { return conductivity; }
    float getInitialTemperatureC() const { return initialTemperatureC; }
    void setInitialTemperatureC(float temperatureC) { initialTemperatureC = temperatureC; }

    uint32_t getNodeCount() const { return nodeCount; }

    bool setNodeCount(uint32_t count);
    void cleanup();

private:
    float density = HeatSimDefaults::fluidDensity;
    float specificHeat = HeatSimDefaults::fluidSpecificHeat;
    float conductivity = HeatSimDefaults::fluidConductivity;
    float initialTemperatureC = HeatSimDefaults::ambientTemperatureC;

    uint32_t nodeCount = 0;
};
