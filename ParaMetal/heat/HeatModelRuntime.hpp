#pragma once

#include "util/Units.hpp"

#include "heat/HeatGpuStructs.hpp"
#include "vulkan/VulkanExternalBuffer.hpp"
#include "cuda/CudaExternalBuffer.hpp"
#include "heat/HeatSystemPresets.hpp"

#include <cstdint>
#include <array>
#include <vector>

#include <vulkan/vulkan.h>
#include <memory>

class HeatSystemPlayback;
class VulkanDevice;
class MemoryAllocator;
class CommandPool;

class HeatModelRuntime {
public:
    HeatModelRuntime(
        VulkanDevice& vulkanDevice,
        MemoryAllocator& memoryAllocator,
        const std::vector<glm::vec3>& surfacePositions,
        const std::vector<glm::vec3>& surfaceNormals,
        const std::vector<uint32_t>& surfaceTriangleIndices,
        float initialTemperatureC);
    ~HeatModelRuntime();

    void setMaterialProperties(float density, float specificHeat, float conductivity);
    void setWorldUnit(units::LengthUnit unit) { worldUnit = unit; }
    float getMetersPerWorldUnit() const { return units::physics::metersPerWorldUnit(worldUnit); }
    void setInitialTemperatureC(float temperatureC) { initialTemperatureC = temperatureC; }

    void cleanup();
    bool isInitialized() const { return initialized; }

    float getDensity() const { return density; }
    float getSpecificHeat() const { return specificHeat; }
    float getConductivity() const { return conductivity; }
    float getInitialTemperatureC() const { return initialTemperatureC; }
    void setPrescribedTemperature(bool enabled, float temperatureC) {
        prescribedTemperatureEnabled = enabled;
        prescribedTemperatureC = temperatureC;
    }
    bool hasPrescribedTemperature() const { return prescribedTemperatureEnabled; }
    float getPrescribedTemperatureC() const { return prescribedTemperatureC; }
    float getVolumetricPowerDensity() const { return volumetricPowerDensity; }

    size_t getSurfaceVertexCount() const { return surfacePositions.size(); }

    bool allocateGMLSSurfaceBuffers(size_t stencilCount, size_t valueWeightCount, size_t gradientWeightCount);
    heat::GMLSSurfaceStencil* gmlsStencilDevice() const;
    gmls::GMLSValueWeight* gmlsValueWeightDevice() const;
    gmls::GMLSGradientWeight* gmlsGradientWeightDevice() const;
    void clearGMLSSurfaceBuffers();

    bool allocateSurfaceBuffers(CommandPool& uploadPool);
    void clearSurfaceBuffers();

    bool updateAllDescriptors(
        VkDescriptorSetLayout surfaceLayout,
        VkDescriptorSetLayout gradientLayout,
        VkDescriptorPool surfacePool,
        bool forceReallocate = false);

    VkDescriptorSet getSurfaceComputeSet(bool isB) const {
        return surfaceComputeSets[isB ? 1u : 0u];
    }
    VkDescriptorSet getSurfaceGradientComputeSet(bool isB) const {
        return surfaceGradientComputeSets[isB ? 1u : 0u];
    }
    VkDescriptorSet getSurfaceHistoryComputeSet(uint32_t slot) const {
        return surfaceHistoryComputeSets[slot];
    }
    VkDescriptorSet getSurfaceGradientHistorySet(uint32_t slot) const {
        return surfaceGradientHistorySets[slot];
    }

    const std::vector<glm::vec3>& getSurfacePositions() const { return surfacePositions; }
    const std::vector<glm::vec3>& getSurfaceNormals() const { return surfaceNormals; }
    const std::vector<uint32_t>& getSurfaceTriangleIndices() const { return surfaceTriangleIndices; }

    bool initializePlayback(uint32_t frameCapacity);
    void cleanupPlayback();
    HeatSystemPlayback* getPlayback() const { return playback.get(); }

    bool ensureSimulationBuffers(uint32_t nodeCount);
    VkBuffer getTempBufferA() const { return tempBufferA.getBuffer(); }
    VkBuffer getTempBufferB() const { return tempBufferB.getBuffer(); }
    const VulkanExternalBuffer& getExternalTempBufferA() const { return tempBufferA; }
    const VulkanExternalBuffer& getExternalTempBufferB() const { return tempBufferB; }
    CudaExternalBuffer& getCudaTempBufferA() { return cudaTempBufferA; }
    CudaExternalBuffer& getCudaTempBufferB() { return cudaTempBufferB; }
    uint32_t getSimNodeCount() const { return simNodeCount; }

    VkBuffer getSurfaceBuffer() const { return surfaceBuffer; }
    VkDeviceSize getSurfaceBufferOffset() const { return surfaceBufferOffset; }
    VkBuffer getSurfaceGradientBuffer() const { return surfaceGradientBuffer; }
    VkDeviceSize getSurfaceGradientBufferOffset() const { return surfaceGradientBufferOffset; }

    bool setVolumetricPowerDensity(float powerDensity);
    void updateHistoryDescriptorOffset(uint32_t displayFrame, uint32_t currentFrame);

private:
    void cleanupSimulationBuffers();

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    std::vector<glm::vec3> surfacePositions;
    std::vector<glm::vec3> surfaceNormals;
    std::vector<uint32_t> surfaceTriangleIndices;

    float density = HeatSimDefaults::density;
    float specificHeat = HeatSimDefaults::specificHeat;
    float conductivity = HeatSimDefaults::conductivity;
    units::LengthUnit worldUnit = units::defaultLengthUnit();
    float initialTemperatureC = HeatSimDefaults::ambientTemperatureC;
    float volumetricPowerDensity = 0.0f;
    VulkanExternalBuffer gmlsStencilBuffer;
    VulkanExternalBuffer gmlsValueWeightBuffer;
    VulkanExternalBuffer gmlsGradientWeightBuffer;
    CudaExternalBuffer cudaGmlsStencilBuffer;
    CudaExternalBuffer cudaGmlsValueWeightBuffer;
    CudaExternalBuffer cudaGmlsGradientWeightBuffer;
    size_t gmlsStencilCount = 0;
    size_t gmlsSurfaceWeightCount = 0;
    size_t gmlsSurfaceGradientWeightCount = 0;

    std::array<VkDescriptorSet, 2> surfaceComputeSets{};
    std::array<VkDescriptorSet, 2> surfaceGradientComputeSets{};
    std::array<VkDescriptorSet, 2> surfaceHistoryComputeSets{};
    std::array<VkDescriptorSet, 2> surfaceGradientHistorySets{};

    VulkanExternalBuffer tempBufferA;
    VulkanExternalBuffer tempBufferB;
    CudaExternalBuffer cudaTempBufferA;
    CudaExternalBuffer cudaTempBufferB;
    uint32_t simNodeCount = 0;
    VkBuffer surfaceBuffer = VK_NULL_HANDLE;
    VkDeviceSize surfaceBufferOffset = 0;
    VkBuffer surfaceGradientBuffer = VK_NULL_HANDLE;
    VkDeviceSize surfaceGradientBufferOffset = 0;
    bool prescribedTemperatureEnabled = false;
    float prescribedTemperatureC = HeatSimDefaults::ambientTemperatureC;
    bool initialized = false;

    std::unique_ptr<HeatSystemPlayback> playback;
};
