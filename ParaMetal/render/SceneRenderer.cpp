#include <array>
#include <iostream>
#include <unordered_map>
#include <vector>

#include "framegraph/FrameGraph.hpp"
#include "framegraph/FrameGraphPasses.hpp"
#include "framegraph/FrameGraphResources.hpp"
#include "scene/IBLSystem.hpp"
#include "vulkan/CommandBufferManager.hpp"
#include "scene/ModelRegistry.hpp"
#include "SceneRenderer.hpp"
#include "vulkan/UniformBufferManager.hpp"
#include "framegraph/VkFrameGraphRuntime.hpp"
#include "vulkan/VulkanDevice.hpp"

#include "GeometryPass.hpp"
#include "SurfacePass.hpp"
#include "LightingPass.hpp"
#include "VolumePass.hpp"
#include "OverlayPass.hpp"
#include "PickPass.hpp"
#include "BlendPass.hpp"
#include "HeatOverlayRenderer.hpp"
#include "CFDOverlayRenderer.hpp"
#include "renderers/SimVolumeRenderer.hpp"
#include "VoronoiDisplayRenderer.hpp"
#include "renderers/IntrinsicRenderer.hpp"
#include "renderers/GizmoRenderer.hpp"
#include "renderers/NavigationGizmoRenderer.hpp"
#include "renderers/ScreenTextRenderer.hpp"
#include "scene/Model.hpp"
#include "scene/SubselectionPickService.hpp"

SceneRenderer::SceneRenderer(VulkanDevice& device, MemoryAllocator& allocator, FrameGraph& graph, VkFrameGraphRuntime& runtime, ModelRegistry& manager, UniformBufferManager& ubo, uint32_t framesInFlight, CommandPool& commandPool,
                             IBLSystem& iblSystem)
    : vulkanDevice(device),
      memoryAllocator(allocator),
      frameGraph(graph),
      frameGraphRuntime(runtime),
      modelRegistry(manager),
      uniformBufferManager(ubo),
      renderCommandPool(commandPool),
      iblSystem(iblSystem),
      maxFramesInFlight(framesInFlight) {
    ready = false;
    if (!initializePasses() || !createPasses()) {
        cleanup();
        std::cerr << "[SceneRenderer] Initialization failed" << std::endl;
        return;
    }
    createGpuTimingQueryPool();
    ready = true;
}

SceneRenderer::~SceneRenderer() {
    destroyGpuTimingQueryPool();
}

bool SceneRenderer::initializePasses() {
    const framegraph::PassId geometryPassId = frameGraph.getPassId(framegraph::passes::Geometry);
    const framegraph::PassId surfacePassId = frameGraph.getPassId(framegraph::passes::Surface);
    const framegraph::PassId lightingPassId = frameGraph.getPassId(framegraph::passes::Lighting);
    const framegraph::PassId volumePassId = frameGraph.getPassId(framegraph::passes::Volume);
    const framegraph::PassId overlayPassId = frameGraph.getPassId(framegraph::passes::Overlay);
    const framegraph::PassId pickPassId = frameGraph.getPassId(framegraph::passes::Pick);
    const framegraph::PassId blendPassId = frameGraph.getPassId(framegraph::passes::Blend);

    const framegraph::ResourceId albedoResolveId = frameGraph.getResourceId(framegraph::resources::AlbedoResolve);
    const framegraph::ResourceId normalResolveId = frameGraph.getResourceId(framegraph::resources::NormalResolve);
    const framegraph::ResourceId positionResolveId = frameGraph.getResourceId(framegraph::resources::PositionResolve);
    const framegraph::ResourceId materialResolveId = frameGraph.getResourceId(framegraph::resources::MaterialResolve);
    const framegraph::ResourceId depthResolveId = frameGraph.getResourceId(framegraph::resources::DepthResolve);
    const framegraph::ResourceId depthMsaaId = frameGraph.getResourceId(framegraph::resources::DepthMSAA);
    const framegraph::ResourceId lineResolveId = frameGraph.getResourceId(framegraph::resources::LineResolve);
    const framegraph::ResourceId lightingResolveId = frameGraph.getResourceId(framegraph::resources::LightingResolve);
    const framegraph::ResourceId volumeResolveId = frameGraph.getResourceId(framegraph::resources::VolumeResolve);

    if (!geometryPassId.isValid() ||
        !surfacePassId.isValid() ||
        !lightingPassId.isValid() ||
        !volumePassId.isValid() ||
        !overlayPassId.isValid() ||
        !pickPassId.isValid() ||
        !blendPassId.isValid()) {
        std::cerr << "[SceneRenderer] Failed to resolve pass ids" << std::endl;
        return false;
    }
    if (!albedoResolveId.isValid() ||
        !normalResolveId.isValid() ||
        !positionResolveId.isValid() ||
        !materialResolveId.isValid() ||
        !depthResolveId.isValid() ||
        !depthMsaaId.isValid() ||
        !lineResolveId.isValid() ||
        !lightingResolveId.isValid() ||
        !volumeResolveId.isValid()) {
        std::cerr << "[SceneRenderer] Failed to resolve resource ids" << std::endl;
        return false;
    }

    intrinsicRenderer = std::make_unique<IntrinsicRenderer>(
        vulkanDevice,
        memoryAllocator,
        uniformBufferManager,
        renderCommandPool);
    if (!intrinsicRenderer) {
        std::cerr << "[SceneRenderer] Failed to create intrinsic renderer" << std::endl;
        return false;
    }
    intrinsicRenderer->setModelRegistry(&modelRegistry);

    voronoiDisplayRenderer = std::make_unique<render::VoronoiDisplayRenderer>(
        vulkanDevice,
        memoryAllocator,
        uniformBufferManager,
        renderCommandPool);
    if (!voronoiDisplayRenderer) {
        std::cerr << "[SceneRenderer] Failed to create Voronoi renderer" << std::endl;
        return false;
    }

    auto geometry = std::make_unique<render::GeometryPass>(
        vulkanDevice,
        frameGraphRuntime,
        modelRegistry,
        *intrinsicRenderer,
        uniformBufferManager,
        maxFramesInFlight,
        geometryPassId,
        *voronoiDisplayRenderer);
    geometryPass = geometry.get();
    addPass(std::move(geometry));

    heatOverlayRenderer = std::make_unique<render::HeatOverlayRenderer>(
        vulkanDevice,
        memoryAllocator,
        uniformBufferManager,
        renderCommandPool);
    cfdOverlayRenderer = std::make_unique<render::CFDOverlayRenderer>(
        vulkanDevice,
        memoryAllocator,
        uniformBufferManager,
        renderCommandPool);
    gizmoRenderer = std::make_unique<GizmoRenderer>(
        vulkanDevice,
        frameGraphRuntime.getRenderPass(),
        framegraph::toIndex(overlayPassId),
        renderCommandPool);
    screenTextRenderer = std::make_unique<ScreenTextRenderer>(
        vulkanDevice,
        memoryAllocator,
        maxFramesInFlight,
        frameGraphRuntime.getRenderPass(),
        framegraph::toIndex(overlayPassId),
        renderCommandPool);
    navigationGizmoRenderer = std::make_unique<NavigationGizmoRenderer>(
        vulkanDevice,
        memoryAllocator,
        renderCommandPool,
        frameGraphRuntime.getRenderPass(),
        framegraph::toIndex(overlayPassId));
    if (!heatOverlayRenderer || !cfdOverlayRenderer || !voronoiDisplayRenderer || !intrinsicRenderer || !gizmoRenderer ||
        !screenTextRenderer || !screenTextRenderer->isReady() ||
        !navigationGizmoRenderer || !navigationGizmoRenderer->isReady()) {
        std::cerr << "[SceneRenderer] Failed to create surface visualization renderers" << std::endl;
        return false;
    }
    heatOverlayRenderer->setTextRenderer(screenTextRenderer.get());

    auto surface = std::make_unique<render::SurfacePass>(
        frameGraphRuntime,
        *heatOverlayRenderer,
        surfacePassId,
        maxFramesInFlight);
    surfacePass = surface.get();
    addPass(std::move(surface));

    auto lighting = std::make_unique<render::LightingPass>(
        vulkanDevice,
        frameGraphRuntime,
        uniformBufferManager,
        maxFramesInFlight,
        lightingPassId,
        albedoResolveId,
        normalResolveId,
        positionResolveId,
        materialResolveId,
        iblSystem);
    lightingPass = lighting.get();
    addPass(std::move(lighting));

    auto volume = std::make_unique<render::VolumePass>(
        vulkanDevice,
        memoryAllocator,
        frameGraphRuntime,
        uniformBufferManager,
        renderCommandPool,
        maxFramesInFlight,
        volumePassId);
    volumePass = volume.get();
    addPass(std::move(volume));

    auto overlay = std::make_unique<render::OverlayPass>(
        vulkanDevice,
        memoryAllocator,
        frameGraphRuntime,
        modelRegistry,
        uniformBufferManager,
        *geometryPass,
        *heatOverlayRenderer,
        *cfdOverlayRenderer,
        *voronoiDisplayRenderer,
        *intrinsicRenderer,
        *gizmoRenderer,
        *screenTextRenderer,
        *navigationGizmoRenderer,
        maxFramesInFlight,
        renderCommandPool,
        overlayPassId,
        depthResolveId,
        depthMsaaId);
    overlayPass = overlay.get();
    addPass(std::move(overlay));

    auto pick = std::make_unique<render::PickPass>(
        vulkanDevice,
        frameGraphRuntime,
        modelRegistry,
        *geometryPass,
        *gizmoRenderer,
        *intrinsicRenderer,
        pickPassId);
    pickPass = pick.get();
    addPass(std::move(pick));

    auto blend = std::make_unique<render::BlendPass>(
        vulkanDevice,
        memoryAllocator,
        renderCommandPool,
        frameGraphRuntime,
        maxFramesInFlight,
        blendPassId,
        lineResolveId,
        lightingResolveId,
        volumeResolveId);
    blendPass = blend.get();
    addPass(std::move(blend));
    return true;
}

void SceneRenderer::addPass(std::unique_ptr<render::Pass> pass) {
    if (!pass) {
        return;
    }
    passes.push_back(std::move(pass));
}

void SceneRenderer::rebuildOrderedPasses() {
    orderedPasses.clear();
    if (passes.empty()) {
        return;
    }

    std::unordered_map<std::string, render::Pass*> passByName;
    passByName.reserve(passes.size());
    for (const auto& pass : passes) {
        if (pass) {
            passByName.emplace(pass->name(), pass.get());
        }
    }

    const auto& graphPasses = frameGraph.getFrameGraphResult().orderedPasses;
    for (const framegraph::PassDescription& passDesc : graphPasses) {
        auto it = passByName.find(passDesc.name);
        if (it == passByName.end()) {
            continue;
        }
        orderedPasses.push_back(it->second);
        passByName.erase(it);
    }
}

bool SceneRenderer::createPasses() {
    rebuildOrderedPasses();
    for (render::Pass* pass : orderedPasses) {
        if (!pass->create()) {
            std::cerr << "[SceneRenderer] Pass creation failed: "
                      << pass->name() << std::endl;
            return false;
        }
    }
    return true;
}

void SceneRenderer::resizePasses(VkExtent2D extent) {
    rebuildOrderedPasses();
    for (render::Pass* pass : orderedPasses) {
        pass->resize(extent);
    }
}

void SceneRenderer::updatePassDescriptors() {
    rebuildOrderedPasses();
    for (render::Pass* pass : orderedPasses) {
        pass->updateDescriptors();
    }
}

void SceneRenderer::recordPasses(
    const render::FrameContext& frameContext,
    const render::SceneView& sceneView,
    const render::RenderFlags& flags,
    VkQueryPool passTimingQueryPool,
    uint32_t passTimingQueryBase) {
    renderServices.excludedRuntimeModelIds = voronoiDisplayRenderer
        ? &voronoiDisplayRenderer->suppressedRuntimeModelIds()
        : nullptr;
    for (size_t passIndex = 0; passIndex < orderedPasses.size(); ++passIndex) {
        render::Pass* pass = orderedPasses[passIndex];
        if (passIndex > 0) {
            VkSubpassBeginInfo nextSubpassBeginInfo{};
            nextSubpassBeginInfo.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO;
            nextSubpassBeginInfo.contents = VK_SUBPASS_CONTENTS_INLINE;

            VkSubpassEndInfo nextSubpassEndInfo{};
            nextSubpassEndInfo.sType = VK_STRUCTURE_TYPE_SUBPASS_END_INFO;
            vkCmdNextSubpass2(frameContext.commandBuffer, &nextSubpassBeginInfo, &nextSubpassEndInfo);
        }

        if (passTimingQueryPool != VK_NULL_HANDLE) {
            const uint32_t startQuery = passTimingQueryBase + static_cast<uint32_t>(passIndex * 2);
            vkCmdWriteTimestamp(
                frameContext.commandBuffer,
                VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                passTimingQueryPool,
                startQuery);
        }

        pass->record(frameContext, sceneView, flags, renderServices);

        if (passTimingQueryPool != VK_NULL_HANDLE) {
            const uint32_t endQuery = passTimingQueryBase + static_cast<uint32_t>(passIndex * 2 + 1);
            vkCmdWriteTimestamp(
                frameContext.commandBuffer,
                VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                passTimingQueryPool,
                endQuery);
        }
    }
}

void SceneRenderer::destroyPasses() {
    for (auto it = orderedPasses.rbegin(); it != orderedPasses.rend(); ++it) {
        (*it)->destroy();
    }
    orderedPasses.clear();
    passes.clear();
    geometryPass = nullptr;
    surfacePass = nullptr;
    lightingPass = nullptr;
    volumePass = nullptr;
    overlayPass = nullptr;
    pickPass = nullptr;
    blendPass = nullptr;
}

void SceneRenderer::resize(VkExtent2D extent) {
    resizePasses(extent);
}

void SceneRenderer::updateDescriptorSets() {
    updatePassDescriptors();
}

IntrinsicRenderer* SceneRenderer::getIntrinsicRenderer() const {
    return intrinsicRenderer.get();
}

SubselectionRenderer* SceneRenderer::getSubselectionRenderer() const {
    return overlayPass ? overlayPass->getSubselectionRenderer() : nullptr;
}

render::HeatOverlayRenderer* SceneRenderer::getHeatOverlayRenderer() const {
    return heatOverlayRenderer.get();
}

render::CFDOverlayRenderer* SceneRenderer::getCFDOverlayRenderer() const {
    return cfdOverlayRenderer.get();
}

render::PointOverlayRenderer* SceneRenderer::getPointOverlayRenderer() const {
    return overlayPass ? overlayPass->getPointOverlayRenderer() : nullptr;
}

render::VoronoiDisplayRenderer* SceneRenderer::getVoronoiDisplayRenderer() const {
    return voronoiDisplayRenderer.get();
}

render::SimVolumeRenderer* SceneRenderer::getHeatVolumeRenderer() const {
    return volumePass ? volumePass->getHeatVolumeRenderer() : nullptr;
}

void SceneRenderer::setHeatPaletteRange(float minimum, float maximum) {
    if (heatOverlayRenderer) {
        heatOverlayRenderer->setPaletteRange(minimum, maximum);
    }

    if (volumePass) {
        if (auto* renderer = volumePass->getHeatVolumeRenderer()) {
            renderer->setRange(minimum, maximum);
        }
    }
}

void SceneRenderer::setHeatPalette(int palette) {
    if (heatOverlayRenderer) {
        heatOverlayRenderer->setPalette(palette);
    }

    if (volumePass) {
        if (auto* renderer = volumePass->getHeatVolumeRenderer()) {
            renderer->setPalette(static_cast<uint32_t>(palette));
        }
    }
}

void SceneRenderer::setVelocityPaletteRange(float minimum, float maximum) {
    if (overlayPass) {
        overlayPass->setVelocityPaletteRange(minimum, maximum);
    }
}

void SceneRenderer::setVelocityPalette(int palette) {
    if (overlayPass) {
        overlayPass->setVelocityPalette(static_cast<uint32_t>(palette));
    }
}

void SceneRenderer::setStreamlineCull(float worldDistance) {
    if (overlayPass) {
        overlayPass->setStreamlineCull(worldDistance);
    }
}

bool SceneRenderer::isHeatPaletteVisible() const {
    return heatOverlayRenderer && heatOverlayRenderer->isPaletteVisible();
}

bool SceneRenderer::isVelocityPaletteVisible() const {
    return cfdOverlayRenderer && cfdOverlayRenderer->isVelocityPaletteVisible();
}

void SceneRenderer::setTimingOverlayLines(const std::vector<std::string>& lines) {
    if (overlayPass) {
        overlayPass->setTimingOverlayLines(lines);
    }
}

void SceneRenderer::updateGrid(
    uint32_t frameIndex,
    const render::SceneView& sceneView,
    const glm::vec3& sceneExtent) {
    if (overlayPass) overlayPass->updateGrid(frameIndex, sceneView, sceneExtent);
}

VkDescriptorSetLayout SceneRenderer::getGbufferDescriptorSetLayout() const {
    if (!geometryPass) {
        return VK_NULL_HANDLE;
    }
    return geometryPass->getDescriptorSetLayout();
}

void SceneRenderer::setWorldUnit(units::LengthUnit unit) {
    if (overlayPass) overlayPass->setWorldUnit(unit);
}

void SceneRenderer::setRenderServices(
    ModelSelection& modelSelection,
    GizmoController& gizmoController,
    NavigationGizmoController& navigationGizmoController,
    WireframeRenderer& wireframeRenderer) {
    renderServices.modelSelection = &modelSelection;
    renderServices.gizmoController = &gizmoController;
    renderServices.navigationGizmoController = &navigationGizmoController;
    renderServices.wireframeRenderer = &wireframeRenderer;
}

void SceneRenderer::setDisplayedModelIds(
    const std::vector<uint32_t>& modelIds) {
    displayedModelIds = modelIds;
    renderServices.displayedModelIds = &displayedModelIds;
}

void SceneRenderer::setSubselectionPickState(const SubselectionPickState& state) {
    subselectionPickState = state;
    renderServices.subselectionPick = &subselectionPickState;
}

void SceneRenderer::setSubselectionPickService(SubselectionPickService* service) {
    subselectionPickService = service;
}

void SceneRenderer::prepareFrame(uint32_t frameIndex, VkExtent2D extent) {
    if (intrinsicRenderer) {
        intrinsicRenderer->prepareFrame(
            frameIndex,
            glm::vec2(
                static_cast<float>(extent.width),
                static_cast<float>(extent.height)));
    }

    if (!subselectionPickService) {
        return;
    }

    const SubselectionPickRequest* request =
        subselectionPickService->pendingRequest(frameIndex);
    if (!request ||
        request->binding != SurfaceBinding::Source ||
        request->elementType == MeshElementType::Face) {
        return;
    }

    const Model* model = modelRegistry.getModel(request->runtimeModelId);
    if (!model ||
        model->getGeometryIdentity() != request->pickGeometryIdentity) {
        return;
    }

    PickGeometryBinding binding{};
    binding.vertexBuffer = model->getVertexBuffer();
    binding.vertexOffset = model->getVertexBufferOffset();
    binding.vertexRange = sizeof(Vertex) * model->getVertexCount();
    binding.vertexCount = static_cast<uint32_t>(model->getVertexCount());
    binding.indexBuffer = model->getIndexBuffer();
    binding.indexOffset = model->getIndexBufferOffset();
    binding.indexRange = sizeof(uint32_t) * model->getIndices().size();
    binding.indexCount = static_cast<uint32_t>(model->getIndices().size());
    binding.runtimeModelId = request->runtimeModelId;
    binding.geometryIdentity = model->getGeometryIdentity();
    subselectionPickService->prepareComputePick(frameIndex, binding);
}

bool SceneRenderer::recordExternalCommandBuffer(
    VkCommandBuffer commandBuffer,
    const render::RenderFrameRequest& frameRequest,
    bool insertComputeToGraphicsBarrier,
    VkPipelineStageFlags computeToGraphicsDstStageMask) {
    return recordCommands(
        commandBuffer,
        frameRequest,
        insertComputeToGraphicsBarrier,
        computeToGraphicsDstStageMask);
}

bool SceneRenderer::recordCommands(
    VkCommandBuffer commandBuffer,
    const render::RenderFrameRequest& frameRequest,
    bool insertComputeToGraphicsBarrier,
    VkPipelineStageFlags computeToGraphicsDstStageMask) {
    if (!ready) {
        return false;
    }
    const uint32_t currentFrame = frameRequest.frameIndex;
    const uint32_t imageIndex = frameRequest.imageIndex;
    const VkExtent2D extent = frameRequest.extent;
    if (commandBuffer == VK_NULL_HANDLE) {
        std::cerr << "[SceneRenderer] Null command buffer" << std::endl;
        return false;
    }

    uint32_t timingQueryBase = 0;
    if (gpuTimingQueryPool != VK_NULL_HANDLE) {
        if (currentFrame < gpuTimingValidFrames.size()) {
            gpuTimingValidFrames[currentFrame] = 0;
        }
        timingQueryBase = currentFrame * gpuTimingQueriesPerFrame;
        vkCmdResetQueryPool(commandBuffer, gpuTimingQueryPool, timingQueryBase, gpuTimingQueriesPerFrame);
        vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, gpuTimingQueryPool, timingQueryBase);
    }

    recordComputeToGraphicsBarrier(
        commandBuffer,
        insertComputeToGraphicsBarrier ? computeToGraphicsDstStageMask : 0);

    VkRenderPassBeginInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassInfo.renderPass = frameGraphRuntime.getRenderPass();
    renderPassInfo.framebuffer = frameGraphRuntime.getFramebuffer(currentFrame, imageIndex);
    if (renderPassInfo.framebuffer == VK_NULL_HANDLE) {
        std::cerr << "[SceneRenderer] Invalid framebuffer" << std::endl;
        return false;
    }
    renderPassInfo.renderArea.offset = { 0, 0 };
    renderPassInfo.renderArea.extent = extent;

    VkSubpassBeginInfo subpassBeginInfo{};
    subpassBeginInfo.sType = VK_STRUCTURE_TYPE_SUBPASS_BEGIN_INFO;
    subpassBeginInfo.contents = VK_SUBPASS_CONTENTS_INLINE;

    const auto& frameGraphResult = frameGraphRuntime.getFrameGraphResult();
    const auto& resources = frameGraphResult.resources;
    const auto& attachmentOrder = frameGraphResult.attachmentResourceOrder;
    std::vector<VkClearValue> clearValues(attachmentOrder.size());

    for (size_t attachmentIndex = 0; attachmentIndex < attachmentOrder.size(); ++attachmentIndex) {
        VkClearValue clearValue{};

        const uint32_t resourceIndex = framegraph::toIndex(attachmentOrder[attachmentIndex]);
        if (resourceIndex >= resources.size()) {
            clearValues[attachmentIndex] = clearValue;
            continue;
        }

        const framegraph::ResourceDefinition& resource = resources[resourceIndex];
        const bool isDepthStencil = framegraph::hasAny(
            resource.viewAspect,
            framegraph::ImageAspect::Depth | framegraph::ImageAspect::Stencil);

        if (isDepthStencil) {
            clearValue.depthStencil = { 1.0f, 0 };
        } else {
            clearValue.color = { { 0.0f, 0.0f, 0.0f, 0.0f } };
        }

        clearValues[attachmentIndex] = clearValue;
    }

    renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
    renderPassInfo.pClearValues = clearValues.empty() ? nullptr : clearValues.data();

    vkCmdBeginRenderPass2(commandBuffer, &renderPassInfo, &subpassBeginInfo);

    VkViewport viewport{};
    viewport.x = 0.0f;
    viewport.y = 0.0f;
    viewport.width = static_cast<float>(extent.width);
    viewport.height = static_cast<float>(extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

    VkRect2D scissor{};
    scissor.offset = { 0, 0 };
    scissor.extent = extent;
    vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

    render::FrameContext frameContext{};
    frameContext.commandBuffer = commandBuffer;
    frameContext.currentFrame = currentFrame;
    frameContext.extent = extent;

    if (subselectionPickService) {
        const SubselectionPickRequest* request =
            subselectionPickService->pendingRequest(currentFrame);
        if (request) {
            const glm::mat4 currentViewProjection =
                frameRequest.sceneView.proj * frameRequest.sceneView.view;
            bool valid =
                currentViewProjection == request->viewProjection &&
                subselectionPickState.modelMatrix == request->modelMatrix &&
                request->viewport.x == extent.width &&
                request->viewport.y == extent.height;

            if (valid && request->binding == SurfaceBinding::Source) {
                const Model* model =
                    modelRegistry.getModel(request->runtimeModelId);
                valid = model &&
                    model->getGeometryIdentity() ==
                        request->pickGeometryIdentity;
            } else if (valid) {
                valid = intrinsicRenderer &&
                    intrinsicRenderer->surfaceMatches(
                        request->displaySocketKey,
                        request->pickGeometryIdentity);
            }

            if (!valid) {
                subselectionPickService->cancelFrameRequest(currentFrame);
            }
        }
    }

    recordPasses(
        frameContext,
        frameRequest.sceneView,
        frameRequest.flags,
        gpuTimingQueryPool,
        timingQueryBase + 2);

    vkCmdEndRenderPass(commandBuffer);

    if (gpuTimingQueryPool != VK_NULL_HANDLE) {
        vkCmdWriteTimestamp(commandBuffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, gpuTimingQueryPool, timingQueryBase + 1);
        if (currentFrame < gpuTimingValidFrames.size()) {
            gpuTimingValidFrames[currentFrame] = 1;
        }
    }

    if (subselectionPickService) {
        const SubselectionPickRequest* request =
            subselectionPickService->pendingRequest(currentFrame);
        if (request &&
            request->binding == SurfaceBinding::Source &&
            request->elementType != MeshElementType::Face) {
            bool dispatched = false;
            const Model* model = modelRegistry.getModel(request->runtimeModelId);
            const glm::mat4 currentViewProjection =
                frameRequest.sceneView.proj * frameRequest.sceneView.view;
            if (model &&
                model->getGeometryIdentity() == request->pickGeometryIdentity &&
                currentViewProjection == request->viewProjection &&
                subselectionPickState.modelMatrix == request->modelMatrix &&
                request->viewport.x == extent.width &&
                request->viewport.y == extent.height) {
                PickGeometryBinding binding{};
                binding.vertexBuffer = model->getVertexBuffer();
                binding.vertexOffset = model->getVertexBufferOffset();
                binding.vertexRange =
                    sizeof(Vertex) * model->getVertexCount();
                binding.vertexCount =
                    static_cast<uint32_t>(model->getVertexCount());
                binding.indexBuffer = model->getIndexBuffer();
                binding.indexOffset = model->getIndexBufferOffset();
                binding.indexRange =
                    sizeof(uint32_t) * model->getIndices().size();
                binding.indexCount =
                    static_cast<uint32_t>(model->getIndices().size());
                binding.runtimeModelId = request->runtimeModelId;
                binding.geometryIdentity = model->getGeometryIdentity();
                dispatched = subselectionPickService->recordComputePick(
                    commandBuffer, currentFrame, binding);
            }
            if (!dispatched) {
                subselectionPickService->cancelFrameRequest(currentFrame);
            }
        } else {
            subselectionPickService->recordReadback(commandBuffer, currentFrame);
        }
    }

    return true;
}

void SceneRenderer::cleanup() {
    ready = false;
    renderServices = {};
    destroyGpuTimingQueryPool();
    destroyPasses();
    geometryPass = nullptr;
    surfacePass = nullptr;
    lightingPass = nullptr;
    overlayPass = nullptr;
    pickPass = nullptr;
    blendPass = nullptr;
    heatOverlayRenderer.reset();
    cfdOverlayRenderer.reset();
    voronoiDisplayRenderer.reset();
    intrinsicRenderer.reset();
    if (gizmoRenderer) {
        gizmoRenderer->cleanup();
        gizmoRenderer.reset();
    }
    if (navigationGizmoRenderer) {
        navigationGizmoRenderer->cleanup();
        navigationGizmoRenderer.reset();
    }
    if (screenTextRenderer) {
        screenTextRenderer->cleanup();
        screenTextRenderer.reset();
    }
}

void SceneRenderer::createGpuTimingQueryPool() {
    destroyGpuTimingQueryPool();

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(vulkanDevice.getPhysicalDevice(), &properties);
    gpuTimestampPeriod = properties.limits.timestampPeriod;
    gpuTimingPassNames = frameGraph.getPassNames();
    gpuTimingQueriesPerFrame = 2 + static_cast<uint32_t>(gpuTimingPassNames.size() * 2);
    gpuTimingValidFrames.assign(maxFramesInFlight, 0);

    if (gpuTimestampPeriod <= 0.0f || maxFramesInFlight == 0 || gpuTimingQueriesPerFrame == 0) {
        return;
    }

    VkQueryPoolCreateInfo queryInfo{};
    queryInfo.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queryInfo.queryCount = maxFramesInFlight * gpuTimingQueriesPerFrame;

    if (vkCreateQueryPool(vulkanDevice.getDevice(), &queryInfo, nullptr, &gpuTimingQueryPool) != VK_SUCCESS) {
        gpuTimingQueryPool = VK_NULL_HANDLE;
        gpuTimingValidFrames.clear();
    }
}

void SceneRenderer::destroyGpuTimingQueryPool() {
    if (gpuTimingQueryPool != VK_NULL_HANDLE) {
        vkDestroyQueryPool(vulkanDevice.getDevice(), gpuTimingQueryPool, nullptr);
        gpuTimingQueryPool = VK_NULL_HANDLE;
    }
    gpuTimingPassNames.clear();
    gpuTimingQueriesPerFrame = 0;
    gpuTimingValidFrames.clear();
}

bool SceneRenderer::getGpuTimingStats(uint32_t frameIndex, GpuTimingStats& outStats) const {
    outStats.totalMs = 0.0f;
    outStats.passTimings.clear();

    if (gpuTimingQueryPool == VK_NULL_HANDLE ||
        frameIndex >= maxFramesInFlight ||
        gpuTimestampPeriod <= 0.0f ||
        gpuTimingQueriesPerFrame < 2 ||
        frameIndex >= gpuTimingValidFrames.size() ||
        gpuTimingValidFrames[frameIndex] == 0) {
        return false;
    }

    std::vector<uint64_t> timestamps(gpuTimingQueriesPerFrame, 0);
    const VkResult result = vkGetQueryPoolResults(
        vulkanDevice.getDevice(),
        gpuTimingQueryPool,
        frameIndex * gpuTimingQueriesPerFrame,
        gpuTimingQueriesPerFrame,
        sizeof(uint64_t) * timestamps.size(),
        timestamps.data(),
        sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);

    if (result != VK_SUCCESS || timestamps[1] <= timestamps[0]) {
        return false;
    }

    outStats.totalMs = static_cast<float>(timestamps[1] - timestamps[0]) * gpuTimestampPeriod * 1e-6f;
    outStats.passTimings.reserve(gpuTimingPassNames.size());

    for (size_t passIndex = 0; passIndex < gpuTimingPassNames.size(); ++passIndex) {
        const uint32_t queryStart = 2 + static_cast<uint32_t>(passIndex * 2);
        const uint32_t queryEnd = queryStart + 1;
        if (queryEnd >= timestamps.size()) {
            break;
        }

        float passMs = 0.0f;
        if (timestamps[queryEnd] > timestamps[queryStart]) {
            passMs = static_cast<float>(timestamps[queryEnd] - timestamps[queryStart]) * gpuTimestampPeriod * 1e-6f;
        }

        outStats.passTimings.push_back({ gpuTimingPassNames[passIndex], passMs });
    }

    return true;
}

void SceneRenderer::recordComputeToGraphicsBarrier(VkCommandBuffer commandBuffer, VkPipelineStageFlags dstStageMask) {
    if (commandBuffer == VK_NULL_HANDLE || dstStageMask == 0) {
        return;
    }

    VkAccessFlags dstAccessMask = 0;
    if ((dstStageMask & VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT) != 0) {
        dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    }
    if ((dstStageMask & (VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
            VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
            VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
            VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)) != 0) {
        dstAccessMask |= VK_ACCESS_SHADER_READ_BIT;
    }
    if ((dstStageMask & VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT) != 0) {
        dstAccessMask |= VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
    }
    if ((dstStageMask & VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT) != 0) {
        dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
    }
    if ((dstStageMask & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0) {
        dstAccessMask |= VK_ACCESS_TRANSFER_READ_BIT;
    }
    if ((dstStageMask & (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT)) != 0) {
        dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT;
    }
    if (dstAccessMask == 0) {
        dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
    }

    VkMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = dstAccessMask;
    vkCmdPipelineBarrier(
        commandBuffer,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        dstStageMask,
        0,
        1, &barrier,
        0, nullptr,
        0, nullptr);
}
