#pragma once

#include "hash/HashBuilder.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <cuda_runtime.h>
#include <glm/vec3.hpp>
#include <glm/vec4.hpp>
#include <glm/glm.hpp>
#include <unordered_map>
#include <unordered_set>
#include <vulkan/vulkan.h>

namespace render {
class CFDOverlayRenderer;
}

class CFDDisplayController {
public:
    struct Config {
        bool showStreamlines = false;
        bool showVelocityPalette = false;
        bool showSlice = false;
        int sliceAxis = 0;
        float slicePosition = 0.5f;
        bool showSliceWireframe = false;
        bool showEmbeddedWalls = false;
        const void* boundaryFacesCuda = nullptr;
        const uint32_t* boundarySourceFaceCuda = nullptr;
        uint32_t flowBoundaryFaceCount = 0;
        uint32_t embeddedWallBoundary = 0;
        uint64_t surfaceGeometryHash = 0;
        const uint32_t* inFaceLoopOffsetsCuda = nullptr;
        const uint32_t* inLoopVertexOffsetsCuda = nullptr;
        const glm::dvec3* inLoopVerticesCuda = nullptr;
        uint32_t inFaceCount = 0;
        uint32_t inLoopCount = 0;
        uint32_t inLoopVertexCount = 0;
        const uint32_t* sliceFaceFragmentACuda = nullptr;
        const uint32_t* sliceFaceFragmentBCuda = nullptr;
        const glm::dvec3* sliceFaceAreaVectorCuda = nullptr;
        const uint32_t* sliceFragmentToSpaceIndexCuda = nullptr;
        uint32_t sliceFragmentCount = 0;
        uint64_t sliceGeometryHash = 0;
        bool authoredActive = false;
        bool active = false;
        float canonicalToWorldScale = 1.0f;

        glm::vec3 domainMin{0.0f};
        glm::vec3 domainMax{0.0f};
        bool hasGlobalDomain = false;

        VkBuffer streamlineVertexBuffer = VK_NULL_HANDLE;
        VkDeviceSize streamlineVertexBufferOffset = 0;
        uint32_t streamlineVertexCount = 0;

        uint32_t fluidNodeCount = 0;
        VkBuffer velocityBuffer = VK_NULL_HANDLE;
        VkDeviceSize velocityBufferOffset = 0;
        VkBuffer gradientBuffer = VK_NULL_HANDLE;
        VkDeviceSize gradientBufferOffset = 0;
        VkBuffer centroidBuffer = VK_NULL_HANDLE;
        VkDeviceSize centroidBufferOffset = 0;
        const glm::vec4* fluidCentroidsCuda = nullptr;
        const uint2* faceCellsCuda = nullptr;
        const uint32_t* cellIncidenceOffsetsCuda = nullptr;
        const uint32_t* cellIncidenceFacesCuda = nullptr;
        uint32_t flowFaceCount = 0;

        uint64_t displayHash = 0;

        bool anyVisible() const {
            return showStreamlines || showVelocityPalette || showSlice || showEmbeddedWalls;
        }

        bool isValid() const {
            return hasGlobalDomain || streamlineVertexBuffer != VK_NULL_HANDLE;
        }
    };

    void setOverlayRenderer(render::CFDOverlayRenderer* updatedOverlayRenderer);
    void apply(uint64_t socketKey, const Config& config);
    void remove(uint64_t socketKey);
    void finalizeSync();

private:
    render::CFDOverlayRenderer* overlayRenderer = nullptr;
    std::unordered_map<uint64_t, Config> configsBySocket;
    std::unordered_set<uint64_t> syncedSockets;
};

inline uint64_t buildCFDDisplayHash(const CFDDisplayController::Config& config, uint64_t productDisplayHash) {
    uint64_t hash = HashBuilder::start();
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showStreamlines ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showVelocityPalette ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showSlice ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.sliceAxis));
    HashBuilder::combinePod(hash, config.slicePosition);
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showSliceWireframe ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showEmbeddedWalls ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.authoredActive ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.active ? 1u : 0u));
    HashBuilder::combinePod(hash, config.canonicalToWorldScale);
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.embeddedWallBoundary));
    HashBuilder::combine(hash, productDisplayHash);
    return hash;
}

