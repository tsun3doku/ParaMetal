#pragma once

#include "cfd/CFDSystem.hpp"
#include <unordered_map>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <cstdint>

struct CFDProduct;

namespace cfd {

class CFDSystemComputeController {
public:
    struct Config {
        const uint32_t* inFragmentOwnerModelIds = nullptr;
        const glm::dvec3* inFragmentCentroids = nullptr;
        const double* inFragmentVolumes = nullptr;

        const uint32_t* inFaceFragmentA = nullptr;
        const uint32_t* inFaceFragmentB = nullptr;
        const double* inFaceAreas = nullptr;
        const glm::dvec3* inFaceAreaVectors = nullptr;
        const glm::dvec3* inFaceMoments = nullptr;
        const uint8_t* inFaceTypes = nullptr;
        const uint32_t* inFaceBoundaryElements = nullptr;

        const uint32_t* inBoundaryFaceIndices = nullptr;
        const uint32_t* inFaceLoopOffsets = nullptr;
        const uint32_t* inLoopVertexOffsets = nullptr;
        const glm::dvec3* inLoopVertices = nullptr;
        const uint32_t* inFragmentToFluid = nullptr;
        const uint32_t* inFluidToFragment = nullptr;
        const uint32_t* inFragmentFaceOffsets = nullptr;
        const uint32_t* inFragmentFaceSides = nullptr;

        uint32_t inFragmentCount = 0;
        uint32_t inFaceCount = 0;
        uint32_t inLoopCount = 0;
        uint32_t inLoopVertexCount = 0;
        uint32_t inBoundaryFaceCount = 0;
        uint32_t inSpaceFragmentCount = 0;

        float kinematicViscosity = 1.516e-5f;
        glm::vec3 initialVelocity{0.0f};
        std::vector<uint32_t> domainBoundaryTypes;
        std::vector<glm::vec3> domainBoundaryVelocities;
        std::vector<uint32_t> boundaryConditionByElement;
        uint64_t boundaryMappingHash = 0;
        uint64_t boundaryTypeHash = 0;
        uint64_t boundaryValueHash = 0;
        float fixedTimeStep = 1.0f / 60.0f;
        float targetCourant = 0.5f;
        int pressureIterations = 0;
        float pressureTolerance = 0.0f;
        float simulationDuration = 10.0f;
        bool generateStreamlines = false;
        uint8_t timeScheme = 3u;
        uint8_t momentumFlux = 0u;
        uint8_t viscosityModel = 0u;
        uint8_t reconstructionScheme = 0u;
        uint64_t computeHash = 0;
        uint64_t geometryHash = 0;
    };

    CFDSystemComputeController(
        VulkanDevice& device,
        MemoryAllocator& allocator,
        CommandPool& cmdPool,
        SimulationHistoryBudget& historyBudget,
        uint32_t maxFramesInFlight);
    ~CFDSystemComputeController();

    bool apply(uint64_t socketKey, const Config& config);
    bool remove(uint64_t socketKey);

    void releaseWaits();

    bool buildProduct(uint64_t socketKey, CFDProduct& outProduct);
    bool hasSystem(uint64_t socketKey) const;
    const CFDSystem* getSystem(uint64_t socketKey) const;
    CFDSystem* getSystem(uint64_t socketKey);
    bool requestStreamlineReconstruction(uint64_t socketKey);
    bool readStreamlinePolylines(
        uint64_t socketKey,
        std::vector<mesh::Polyline>& polylines,
        std::string& outError);
    uint64_t getCurrentComputeHash(uint64_t socketKey) const {
        const auto it = configuredHashes.find(socketKey);
        return it != configuredHashes.end() ? it->second.second : 0;
    }
    uint64_t getCurrentGeometryHash(uint64_t socketKey) const {
        const auto it = configuredHashes.find(socketKey);
        return it != configuredHashes.end() ? it->second.first : 0;
    }

    bool hasAnyRetiring() const;
    void clearAllRetiring();
    bool commitPending(uint64_t socketKey);
    void cancelCandidate(uint64_t socketKey);
    void quiescedClear() noexcept;

private:
    bool retireCurrent(uint64_t socketKey);

    struct GenerationSlot {
        std::unique_ptr<CFDSystem> current;
        std::unique_ptr<CFDSystem> retiring;
        std::unique_ptr<CFDSystem> candidate;
    };

    bool getBuildHashes(
        uint64_t socketKey,
        uint64_t& geometryHash,
        uint64_t& simulationHash) const;

    VulkanDevice& vulkanDevice;
    MemoryAllocator& memoryAllocator;
    CommandPool& commandPool;
    SimulationHistoryBudget& historyBudget;
    uint32_t maxFramesInFlight;

    std::unordered_map<uint64_t, GenerationSlot> generationSlots;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> configuredHashes;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> pendingHashes;
    std::unordered_map<uint64_t, std::pair<uint64_t, uint64_t>> failedHashes;
};

} // namespace cfd

