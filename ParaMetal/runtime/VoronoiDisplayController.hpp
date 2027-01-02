#pragma once

#include "hash/HashBuilder.hpp"
#include "runtime/package/RuntimePackages.hpp"
#include "runtime/RuntimeProducts.hpp"
#include "util/StencilValues.hpp"

#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace render {
class VoronoiDisplayRenderer;
}

class VoronoiDisplayController {
public:
    struct Config {
        bool showDomainVoronoi = false;
        bool showEmbeddedVoronoi = false;
        bool showPoints = false;
        uint32_t seedCount = 0;
        VkBuffer seedPositionBuffer = VK_NULL_HANDLE;
        VkDeviceSize seedPositionBufferOffset = 0;
        VkBuffer pointVertexBuffer = VK_NULL_HANDLE;
        VkDeviceSize pointVertexBufferOffset = 0;

        uint32_t surfaceVertexCount = 0;
        uint32_t domainRuntimeModelId = 0;
        uint32_t domainSurfaceVertexCount = 0;
        std::vector<uint32_t> embeddedRuntimeModelIds;
        std::vector<uint32_t> embeddedSurfaceVertexCounts;
        VkBuffer surfaceVertexBuffer = VK_NULL_HANDLE;
        VkDeviceSize surfaceVertexBufferOffset = 0;
        VkBuffer cellNeighborOffsetsBuffer = VK_NULL_HANDLE;
        VkDeviceSize cellNeighborOffsetsBufferOffset = 0;
        VkBuffer cellNeighborsBuffer = VK_NULL_HANDLE;
        VkDeviceSize cellNeighborsBufferOffset = 0;
        float canonicalToWorldScale = 1.0f;

        uint64_t displayHash = 0;

        bool anyVisible() const {
            return showDomainVoronoi || showEmbeddedVoronoi || showPoints;
        }

        bool isValid() const {
            if (!anyVisible()) return false;

            if (showPoints &&
                (seedCount == 0 || pointVertexBuffer == VK_NULL_HANDLE)) {
                return false;
            }

            if (showDomainVoronoi || showEmbeddedVoronoi) {
                if (seedCount == 0 ||
                    seedPositionBuffer == VK_NULL_HANDLE ||
                    surfaceVertexBuffer == VK_NULL_HANDLE ||
                    cellNeighborOffsetsBuffer == VK_NULL_HANDLE ||
                    cellNeighborsBuffer == VK_NULL_HANDLE) {
                    return false;
                }
                if (embeddedRuntimeModelIds.size() !=
                    embeddedSurfaceVertexCounts.size()) {
                    return false;
                }
                uint64_t totalVertexCount = domainSurfaceVertexCount;
                for (uint32_t count : embeddedSurfaceVertexCounts) {
                    totalVertexCount += uint64_t(count);
                }
                if (totalVertexCount != uint64_t(surfaceVertexCount)) {
                    return false;
                }
                if (domainSurfaceVertexCount > 0u &&
                    (domainRuntimeModelId == 0u || domainRuntimeModelId > stencil::MaxModelId)) {
                    return false;
                }
                for (size_t i = 0u; i < embeddedSurfaceVertexCounts.size(); ++i) {
                    if (embeddedSurfaceVertexCounts[i] == 0u) {
                        continue;
                    }
                    const uint32_t runtimeModelId = embeddedRuntimeModelIds[i];
                    if (runtimeModelId == 0u || runtimeModelId > stencil::MaxModelId) {
                        return false;
                    }
                }
            }

            return true;
        }
    };

    void setDisplayRenderer(render::VoronoiDisplayRenderer* updatedDisplayRenderer);
    void apply(uint64_t socketKey, const Config& config);
    void remove(uint64_t socketKey);
    void finalizeSync();

private:
    render::VoronoiDisplayRenderer* displayRenderer = nullptr;
    std::unordered_map<uint64_t, Config> configsBySocket;
    std::unordered_set<uint64_t> syncedSockets;
};

inline uint64_t buildDisplayHash(const VoronoiDisplayController::Config& config, uint64_t productDisplayHash) {
    uint64_t hash = HashBuilder::start();
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showDomainVoronoi ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showEmbeddedVoronoi ? 1u : 0u));
    HashBuilder::combinePod(hash, static_cast<uint64_t>(config.showPoints ? 1u : 0u));
    HashBuilder::combine(hash, static_cast<uint64_t>(config.seedCount));
    HashBuilder::combine(hash, static_cast<uint64_t>(config.domainRuntimeModelId));
    HashBuilder::combine(hash, static_cast<uint64_t>(config.embeddedRuntimeModelIds.size()));
    for (uint32_t runtimeModelId : config.embeddedRuntimeModelIds) {
        HashBuilder::combine(hash, static_cast<uint64_t>(runtimeModelId));
    }
    HashBuilder::combineFloat(hash, config.canonicalToWorldScale);
    HashBuilder::combine(hash, productDisplayHash);
    return hash;
}
