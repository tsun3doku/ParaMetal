#pragma once

#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "FramePass.hpp"
#include "FrameUpdateStage.hpp"

struct WindowRuntimeState;
class VulkanDevice;
class ViewportTarget;
class SceneRenderer;
class FrameSync;
class FrameStats;
class CameraController;
class SceneContext;
class InteractionContext;
class ModelSelection;
class SceneController;
class SubselectionPickService;
class VkFrameGraphRuntime;

class FrameController {
public:
    FrameController(
        const WindowRuntimeState& windowState,
        VulkanDevice& vulkanDevice,
        ViewportTarget& viewportTarget,
        VkFrameGraphRuntime& frameGraphRuntime,
        SceneRenderer& sceneRenderer,
        FrameSync& frameSync,
        FrameStats& frameStats,
        SceneContext& scene,
        InteractionContext& interaction,
        ModelSelection& modelSelection,
        SubselectionPickService& subselectionPickService,
        const SceneController& sceneController,
        std::atomic<bool>& isOperating,
        std::atomic<bool>& isShuttingDown);

    bool drawFrame(
        VkCommandBuffer commandBuffer,
        uint32_t frameIndex,
        const render::RenderFlags& flags);

private:
    const WindowRuntimeState& windowState;
    ViewportTarget& viewportTarget;
    SceneRenderer& sceneRenderer;
    FrameSync& frameSync;
    FrameStats& frameStats;
    CameraController& cameraController;
    InteractionContext& interaction;
    std::atomic<bool>& isOperating;
    std::atomic<bool>& isShuttingDown;

    FrameUpdateStage frameUpdateStage;

    std::vector<std::string> buildFrameTimingLines(uint32_t frameIndex, std::optional<float> computeGpuMs);
    void updateTimingOverlay(std::vector<std::string>& timingLines, const render::RenderFlags& flags);

    VulkanDevice& vulkanDevice;
    VkFrameGraphRuntime& frameGraphRuntime;
};
