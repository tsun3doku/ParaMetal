#include "SurfacePass.hpp"

#include "HeatOverlayRenderer.hpp"
#include "framegraph/FrameGraphPasses.hpp"
#include "framegraph/FrameGraphTypes.hpp"
#include "framegraph/VkFrameGraphRuntime.hpp"

namespace render {

SurfacePass::SurfacePass(
    VkFrameGraphRuntime& frameGraphRuntime,
    HeatOverlayRenderer& heatOverlayRenderer,
    framegraph::PassId passId,
    uint32_t maxFramesInFlight)
    : frameGraphRuntime(frameGraphRuntime),
      heatOverlayRenderer(heatOverlayRenderer),
      passId(passId),
      maxFramesInFlight(maxFramesInFlight) {
}

const char* SurfacePass::name() const {
    return framegraph::passes::Surface.data();
}

bool SurfacePass::create() {
    heatOverlayRenderer.initializeSurface(
        frameGraphRuntime.getRenderPass(),
        framegraph::toIndex(passId),
        maxFramesInFlight);
    ready = true;
    return true;
}

void SurfacePass::resize(VkExtent2D extent) {
    (void)extent;
}

void SurfacePass::updateDescriptors() {
}

void SurfacePass::record(const FrameContext& context, const SceneView& view, const RenderFlags& flags, RenderServices& services) {
    (void)view;
    (void)flags;
    (void)services;
    if (!ready) {
        return;
    }

    VkCommandBuffer commandBuffer = context.commandBuffer;
    const uint32_t frameIndex = context.currentFrame;

    heatOverlayRenderer.renderSurface(commandBuffer, frameIndex, context.extent);
}

void SurfacePass::destroy() {
    ready = false;
}

} // namespace render
