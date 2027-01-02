#pragma once

#include <vulkan/vulkan.h>
#include "scene/SceneView.hpp"
#include "scene/SubselectionPickState.hpp"

#include <unordered_set>
#include <vector>

class ModelSelection;
class GizmoController;
class NavigationGizmoController;
class WireframeRenderer;

namespace render {

struct FrameContext {
    VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
    uint32_t currentFrame = 0;
    VkExtent2D extent{};
};

struct RenderFlags {
    int wireframeMode = 0;
    bool drawTimingOverlay = false;
    bool drawGrid = false;
    int backgroundMode = 0;
    bool drawNavigationCube = true;
    bool drawAxisLabels = true;
};

struct RenderServices {
    ModelSelection* modelSelection = nullptr;
    GizmoController* gizmoController = nullptr;
    NavigationGizmoController* navigationGizmoController = nullptr;
    WireframeRenderer* wireframeRenderer = nullptr;
    const SubselectionPickState* subselectionPick = nullptr;
    const std::vector<uint32_t>* displayedModelIds = nullptr;
    const std::unordered_set<uint32_t>* excludedRuntimeModelIds = nullptr;
};

class Pass {
public:
    virtual ~Pass() = default;

    virtual const char* name() const = 0;
    virtual bool create() = 0;
    virtual void resize(VkExtent2D extent) = 0;
    virtual void updateDescriptors() = 0;
    virtual void record(const FrameContext& context, const SceneView& view, const RenderFlags& flags, RenderServices& services) = 0;
    virtual void destroy() = 0;
};

}
