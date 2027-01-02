#include "VoronoiDisplayRenderer.hpp"

#include <algorithm>
#include <glm/mat4x4.hpp>
#include <iostream>

#include "renderers/PointRenderer.hpp"
#include "renderers/VoronoiRenderer.hpp"
#include "util/StencilValues.hpp"
#include "voronoi/VoronoiGpuStructs.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/UniformBufferManager.hpp"
#include "vulkan/VulkanDevice.hpp"

namespace render {

VoronoiDisplayRenderer::VoronoiDisplayRenderer(VulkanDevice& device, MemoryAllocator& allocator, UniformBufferManager& uniformBufferManager, CommandPool& renderCommandPool)
    : voronoiRenderer(std::make_unique<VoronoiRenderer>(device, allocator, uniformBufferManager, renderCommandPool)),
      pointRenderer(std::make_unique<PointRenderer>(device, uniformBufferManager)) {
}

VoronoiDisplayRenderer::~VoronoiDisplayRenderer() {
    cleanup();
}

bool VoronoiDisplayRenderer::initializeSurface(VkRenderPass renderPass, uint32_t surfaceSubpass, uint32_t maxFramesInFlight) {
    if (!voronoiRenderer) {
        return false;
    }
    if (surfaceInitialized) {
        return true;
    }
    if (!voronoiRenderer->initialize(renderPass, surfaceSubpass, maxFramesInFlight)) {
        return false;
    }

    surfaceInitialized = true;
    rebuildBindings();
    return true;
}

bool VoronoiDisplayRenderer::initializePoints(VkRenderPass renderPass, uint32_t overlaySubpass, uint32_t maxFramesInFlight) {
    if (!pointRenderer) {
        return false;
    }
    if (pointsInitialized) {
        return true;
    }
    if (!pointRenderer->initialize(renderPass, overlaySubpass, maxFramesInFlight)) {
        return false;
    }

    pointsInitialized = true;
    rebuildBindings();
    return true;
}

void VoronoiDisplayRenderer::apply(uint64_t socketKey, const VoronoiDisplayController::Config& config) {
    if (socketKey == 0 || !config.anyVisible() || !config.isValid()) {
        remove(socketKey);
        return;
    }

    configsBySocket[socketKey] = config;
    rebuildBindings();
}

void VoronoiDisplayRenderer::remove(uint64_t socketKey) {
    if (socketKey == 0) {
        return;
    }

    configsBySocket.erase(socketKey);
    rebuildBindings();
}

void VoronoiDisplayRenderer::rebuildBindings() {
    voronoiBindings.clear();
    suppressedModelIds.clear();
    if (!surfaceInitialized) {
        return;
    }

    const auto isValidSourceModelId = [](uint32_t runtimeModelId) {
        return runtimeModelId != 0u && runtimeModelId <= stencil::MaxModelId;
    };

    const auto appendBinding = [&](uint64_t socketKey,
                                   const VoronoiDisplayController::Config& config,
                                   uint32_t runtimeModelId,
                                   uint32_t vertexCount,
                                   uint32_t firstVertex) {
        if (vertexCount == 0u) {
            return;
        }
        if (!isValidSourceModelId(runtimeModelId)) {
            std::cerr << "[VoronoiDisplayRenderer] invalid source runtime model id="
                      << runtimeModelId << " socketKey=" << socketKey << std::endl;
            return;
        }

        VoronoiRenderer::RenderBinding binding{};
        binding.socketKey = socketKey;
        binding.runtimeModelId = runtimeModelId;
        binding.vertexCount = vertexCount;
        binding.seedBuffer = config.seedPositionBuffer;
        binding.seedOffset = config.seedPositionBufferOffset;
        binding.neighborOffsetsBuffer = config.cellNeighborOffsetsBuffer;
        binding.neighborOffsetsOffset = config.cellNeighborOffsetsBufferOffset;
        binding.neighborBuffer = config.cellNeighborsBuffer;
        binding.neighborOffset = config.cellNeighborsBufferOffset;
        binding.vertexBuffer = config.surfaceVertexBuffer;
        binding.vertexOffset = config.surfaceVertexBufferOffset + VkDeviceSize(firstVertex) * sizeof(voronoi::VoronoiSurfaceVertex);
        binding.canonicalToWorldScale = config.canonicalToWorldScale;
        voronoiBindings.push_back(binding);
    };

    for (const auto& [socketKey, config] : configsBySocket) {
        if ((!config.showDomainVoronoi && !config.showEmbeddedVoronoi) ||
            !config.isValid()) {
            continue;
        }

        uint32_t firstVertex = 0u;
        if (config.showDomainVoronoi) {
            appendBinding(socketKey, config, config.domainRuntimeModelId, config.domainSurfaceVertexCount, firstVertex);
        }
        firstVertex += config.domainSurfaceVertexCount;
        for (size_t i = 0u; i < config.embeddedSurfaceVertexCounts.size(); ++i) {
            const uint32_t vertexCount = config.embeddedSurfaceVertexCounts[i];
            if (config.showEmbeddedVoronoi) {
                appendBinding(socketKey, config, config.embeddedRuntimeModelIds[i], vertexCount, firstVertex);
            }
            firstVertex += vertexCount;
        }
    }

    std::unordered_map<uint32_t, uint64_t> replacementSocketByModelId;
    std::unordered_set<uint32_t> conflictingModelIds;
    for (const VoronoiRenderer::RenderBinding& binding : voronoiBindings) {
        const auto [it, inserted] = replacementSocketByModelId.emplace(binding.runtimeModelId, binding.socketKey);
        if (!inserted && it->second != binding.socketKey) {
            conflictingModelIds.insert(binding.runtimeModelId);
        }
    }
    if (!conflictingModelIds.empty()) {
        for (uint32_t runtimeModelId : conflictingModelIds) {
            std::cerr << "[VoronoiDisplayRenderer] conflicting Voronoi replacements for runtime model id="
                      << runtimeModelId << "; leaving source surface visible" << std::endl;
        }
        voronoiBindings.erase(
            std::remove_if(voronoiBindings.begin(), voronoiBindings.end(),
                           [&](const VoronoiRenderer::RenderBinding& binding) {
                               return conflictingModelIds.find(binding.runtimeModelId) !=
                                   conflictingModelIds.end();
                           }),
            voronoiBindings.end());
    }

    size_t writeIndex = 0u;
    uint64_t currentSocketKey = 0u;
    bool hasCurrentSocket = false;
    uint32_t acceptedSocketCount = 0u;
    uint64_t lastRejectedSocketKey = 0u;
    bool hasRejectedSocket = false;
    for (size_t readIndex = 0u; readIndex < voronoiBindings.size(); ++readIndex) {
        const VoronoiRenderer::RenderBinding& binding = voronoiBindings[readIndex];
        const bool newSocket = !hasCurrentSocket || binding.socketKey != currentSocketKey;
        if (newSocket) {
            if (acceptedSocketCount >= VoronoiRenderer::MaxDescriptorSets) {
                if (!hasRejectedSocket || binding.socketKey != lastRejectedSocketKey) {
                    std::cerr << "[VoronoiDisplayRenderer] descriptor capacity reached; leaving source surfaces visible for socketKey="
                              << binding.socketKey << std::endl;
                    hasRejectedSocket = true;
                    lastRejectedSocketKey = binding.socketKey;
                }
                continue;
            }
            currentSocketKey = binding.socketKey;
            hasCurrentSocket = true;
            ++acceptedSocketCount;
        }
        if (writeIndex != readIndex) {
            voronoiBindings[writeIndex] = binding;
        }
        ++writeIndex;
        suppressedModelIds.insert(binding.runtimeModelId);
    }
    voronoiBindings.resize(writeIndex);
}

void VoronoiDisplayRenderer::renderSurface(VkCommandBuffer commandBuffer, uint32_t frameIndex) {
    if (!surfaceInitialized || !voronoiRenderer) {
        return;
    }

    voronoiRenderer->render(commandBuffer, frameIndex, voronoiBindings);
}

void VoronoiDisplayRenderer::renderPoints(VkCommandBuffer commandBuffer, uint32_t frameIndex, VkExtent2D extent) {
    if (!pointsInitialized || !pointRenderer) {
        return;
    }

    for (const auto& [socketKey, config] : configsBySocket) {
        (void)socketKey;
        if (!config.showPoints || config.pointVertexBuffer == VK_NULL_HANDLE || config.seedCount == 0) {
            continue;
        }

        pointRenderer->render(
            commandBuffer,
            frameIndex,
            config.pointVertexBuffer,
            config.pointVertexBufferOffset,
            config.seedCount,
            glm::mat4(1.0f),
            extent);
    }
}

void VoronoiDisplayRenderer::cleanup() {
    configsBySocket.clear();
    voronoiBindings.clear();
    suppressedModelIds.clear();
    surfaceInitialized = false;
    pointsInitialized = false;
    if (voronoiRenderer) {
        voronoiRenderer->cleanup();
    }
    if (pointRenderer) {
        pointRenderer->cleanup();
    }
}

} // namespace render
