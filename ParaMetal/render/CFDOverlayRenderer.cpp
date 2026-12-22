#include "CFDOverlayRenderer.hpp"

#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/UniformBufferManager.hpp"
#include "vulkan/VulkanDevice.hpp"

#include <algorithm>
#include <cmath>

namespace render {

CFDOverlayRenderer::CFDOverlayRenderer(
    VulkanDevice& device,
    MemoryAllocator& allocator,
    UniformBufferManager& uniformBufferManager,
    CommandPool& commandPool)
    : vulkanDevice(device),
      commandPool(commandPool),
      memoryAllocator(allocator),
      boxRenderer(std::make_unique<HeatBoxRenderer>(device, allocator, uniformBufferManager)),
      interfaceRenderer(std::make_unique<CFDInterfaceRenderer>(device, uniformBufferManager)) {
}

CFDOverlayRenderer::~CFDOverlayRenderer() {
    cleanup();
}

void CFDOverlayRenderer::initialize(VkRenderPass renderPass, uint32_t subpass, uint32_t updatedMaxFramesInFlight) {
    if (initialized) {
        return;
    }

    maxFramesInFlight = updatedMaxFramesInFlight;
    if (boxRenderer) {
        boxRenderer->initialize(renderPass, subpass, maxFramesInFlight);
    }
    if (interfaceRenderer) interfaceRenderer->initialize(renderPass, subpass, maxFramesInFlight);
    initialized = true;
    rebuildBindings();
}

void CFDOverlayRenderer::apply(uint64_t socketKey, const CFDDisplayController::Config& config) {
    if (socketKey == 0 || !config.anyVisible() || !config.isValid()) {
        remove(socketKey);
        return;
    }

    configsBySocket[socketKey] = config;
    rebuildBindings();
}

void CFDOverlayRenderer::remove(uint64_t socketKey) {
    if (socketKey == 0) {
        return;
    }

    configsBySocket.erase(socketKey);
    rebuildBindings();
}

void CFDOverlayRenderer::rebuildBindings() {
    streamlineBindings.clear();
    sliceBindings.clear();
    interfaceBindings.clear();
    boxBindings.clear();

    velocityPaletteVisible = false;

    for (const auto& [socketKey, config] : configsBySocket) {
        if (!config.active) continue;

        if (config.showVelocityPalette || config.showSlice) {
            velocityPaletteVisible = true;
        }

        if (config.showSlice &&
            config.hasGlobalDomain &&
            std::isfinite(config.slicePosition) &&
            config.velocityBuffer != VK_NULL_HANDLE &&
            config.fluidCentroidsCuda != nullptr &&
            config.faceCellsCuda != nullptr &&
            config.cellIncidenceOffsetsCuda != nullptr &&
            config.cellIncidenceFacesCuda != nullptr &&
            config.sliceFaceFragmentACuda != nullptr &&
            config.sliceFragmentToSpaceIndexCuda != nullptr) {
            CFDSliceRenderer::RenderBinding binding{};
            binding.bindingKey = socketKey;
            binding.velocityBuffer = config.velocityBuffer;
            binding.velocityBufferOffset = config.velocityBufferOffset;
            binding.fluidNodeCount = config.fluidNodeCount;
            binding.domainMin = config.globalDomainCorners[0];
            binding.domainMax = config.globalDomainCorners[0];
            for (const glm::vec3& corner : config.globalDomainCorners) {
                binding.domainMin = glm::min(binding.domainMin, corner);
                binding.domainMax = glm::max(binding.domainMax, corner);
            }
            binding.planeAxis = static_cast<uint32_t>(std::clamp(config.sliceAxis, 0, 2));
            binding.planeFraction = std::clamp(config.slicePosition, 0.0f, 1.0f);
            binding.showWireframe = config.showSliceWireframe;
            binding.faceFragmentACuda = config.sliceFaceFragmentACuda;
            binding.faceFragmentBCuda = config.sliceFaceFragmentBCuda;
            binding.faceAreaVectorCuda = config.sliceFaceAreaVectorCuda;
            binding.faceLoopOffsetsCuda = config.inFaceLoopOffsetsCuda;
            binding.loopVertexOffsetsCuda = config.inLoopVertexOffsetsCuda;
            binding.loopVerticesCuda = config.inLoopVerticesCuda;
            binding.fragmentToSpaceIndexCuda = config.sliceFragmentToSpaceIndexCuda;
            binding.nodeCentroidsCuda = config.fluidCentroidsCuda;
            binding.faceCellsCuda = config.faceCellsCuda;
            binding.cellIncidenceOffsetsCuda = config.cellIncidenceOffsetsCuda;
            binding.cellIncidenceFacesCuda = config.cellIncidenceFacesCuda;
            binding.flowFaceCount = config.flowFaceCount;
            binding.fragmentCount = config.sliceFragmentCount;
            binding.faceCount = config.inFaceCount;
            binding.loopCount = config.inLoopCount;
            binding.loopVertexCount = config.inLoopVertexCount;
            binding.sliceGeometryHash = config.sliceGeometryHash;

            sliceBindings.push_back(binding);
        }

        if (config.showEmbeddedWalls &&
            config.flowBoundaryFaceCount > 0 &&
            config.boundaryFacesCuda && config.boundarySourceFaceCuda &&
            config.inFaceLoopOffsetsCuda && config.inLoopVertexOffsetsCuda &&
            config.inLoopVerticesCuda && config.inFaceCount > 0 &&
            config.inLoopCount > 0 && config.inLoopVertexCount > 0) {
            CFDInterfaceRenderer::RenderBinding binding{};
            binding.bindingKey = socketKey;
            binding.geometryHash = config.surfaceGeometryHash;
            binding.boundaryFacesCuda = static_cast<const cfd::CFDBoundaryFaceGpu*>(config.boundaryFacesCuda);
            binding.boundarySourceFacesCuda = config.boundarySourceFaceCuda;
            binding.boundaryFaceCount = config.flowBoundaryFaceCount;
            binding.faceLoopOffsetsCuda = config.inFaceLoopOffsetsCuda;
            binding.loopVertexOffsetsCuda = config.inLoopVertexOffsetsCuda;
            binding.loopVerticesCuda = config.inLoopVerticesCuda;
            binding.faceCount = config.inFaceCount;
            binding.loopCount = config.inLoopCount;
            binding.loopVertexCount = config.inLoopVertexCount;
            interfaceBindings.push_back(binding);
        }

        if (config.showStreamlines &&
            config.streamlineVertexBuffer != VK_NULL_HANDLE &&
            config.streamlineVertexCount != 0) {
            StreamlineRenderer::RenderBinding binding{};
            binding.bindingKey = socketKey;
            binding.vertexBuffer = config.streamlineVertexBuffer;
            binding.vertexBufferOffset = config.streamlineVertexBufferOffset;
            binding.vertexCount = config.streamlineVertexCount;

            streamlineBindings.push_back(binding);
        }

        if (config.hasGlobalDomain) {
            HeatBoxRenderer::RenderBinding binding{};
            binding.corners = config.globalDomainCorners;
            binding.outline = config.showDomainBox;

            boxBindings.push_back(binding);
        }
    }
}

void CFDOverlayRenderer::renderOverlay(VkCommandBuffer commandBuffer, uint32_t frameIndex) {
    if (!initialized) {
        return;
    }

    if (boxRenderer) {
        boxRenderer->render(commandBuffer, frameIndex, boxBindings, boundaryHighlight);
    }
    if (interfaceRenderer) interfaceRenderer->render(commandBuffer, frameIndex, interfaceBindings);
}

void CFDOverlayRenderer::setBoundaryFaceHighlight(
    int selectedFace,
    int hoverFace,
    const std::array<glm::vec3, 8>& corners,
    bool valid) {
    boundaryHighlight.selectedFace = selectedFace;
    boundaryHighlight.hoverFace = hoverFace;
    boundaryHighlight.corners = corners;
    boundaryHighlight.boundsValid = valid;
}

void CFDOverlayRenderer::cleanup() {
    configsBySocket.clear();
    streamlineBindings.clear();
    sliceBindings.clear();
    interfaceBindings.clear();
    boxBindings.clear();
    maxFramesInFlight = 0;
    initialized = false;
    velocityPaletteVisible = false;
    if (boxRenderer) {
        boxRenderer->cleanup();
    }
    if (interfaceRenderer) interfaceRenderer->cleanup();
}

} // namespace render
