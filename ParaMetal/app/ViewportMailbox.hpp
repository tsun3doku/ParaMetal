#pragma once

#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

#include "AppTypes.hpp"
#include "UiRuntimeTypes.hpp"
#include "mesh/MeshElementType.hpp"
#include "nodegraph/NodeGraphState.hpp"
#include "nodegraph/NodeInteraction.hpp"
#include "project/ProjectFile.hpp"
#include "render/WindowRuntimeState.hpp"

struct ExportProductsRequest {
    int nodeId = 0;
    uint64_t requestId = 0;
    uint64_t graphRevision = 0;
};

class ViewportMailbox final {
public:
    static constexpr uint32_t noPendingScrubFrame = std::numeric_limits<uint32_t>::max();

    ViewportMailbox() = default;
    ViewportMailbox(const ViewportMailbox&) = delete;
    ViewportMailbox& operator=(const ViewportMailbox&) = delete;

    WindowRuntimeState& runtimeState() { return state; }

    void requestWireframeMode(app::WireframeMode mode);
    void requestGridEnabled(bool enabled);
    void requestBackgroundMode(app::BackgroundMode mode);
    void requestNavigationCubeVisible(bool visible);
    void requestAxisLabelsVisible(bool visible);
    void requestFocusWorldOrigin();
    void requestProjectionMode(CameraProjectionMode mode);
    void requestCameraFov(float degrees);
    void requestCameraZoomSpeed(float speed);
    void requestCameraPanSpeed(float speed);
    void requestCameraNearClip(float meters);
    void requestCullLinesOnly(bool linesOnly);
    void requestTimelinePlaying(bool playing);
    void requestTimelineReset();
    void requestTimelineScrub(uint32_t frame);
    void requestTimelineStep(int delta);
    void requestTimelineRange(uint32_t frameCount, float fps);
    void requestSelection(
        const std::vector<NodeGraphNodeId>& nodeIds,
        int primaryNodeId);
    void requestHeatPaletteRange(float minimum, float maximum);
    void requestHeatPalette(int palette);
    void requestVelocityPaletteRange(float minimum, float maximum);
    void requestVelocityPalette(int palette);
    void requestWorldUnit(int unit);
    void requestProbePicking(int nodeId, int probeIndex = 0);
    void requestInspectionTarget(int nodeId);
    void requestBoundaryFaceEditing(int nodeId, bool armed);
    void requestNodeAction(const NodeActionMessage& message);
    void requestViewportMeshSelection(bool active);
    void requestSubselectionElementType(int elementType);
    void requestExport(int nodeId);
    void requestExportProducts(int nodeId, uint64_t requestId, uint64_t graphRevision);
    void replaceGraphState(const NodeGraphState& graphState);
    void applyViewportProjectState(const ProjectFile::Viewport& viewport);
    void requestCurrentViewportProjectState();
    void appendGraphDelta(const NodeGraphDelta& delta);

    bool takeProbePicking(int& outNodeId, int& outProbeIndex);
    bool takeInspectionTarget(int& outNodeId);
    bool takeBoundaryFaceEditing(int& outNodeId, bool& outArmed, bool force = false);
    void takeNodeActions(std::vector<NodeActionMessage>& outMessages);
    void clearNodeActions();
    bool takeViewportMeshSelection(bool& outActive, bool force = false);
    bool takeSubselectionElementType(int& outElementType, bool force = false);
    bool takeWireframeMode(app::WireframeMode& mode, bool force = false);
    bool takeGridEnabled(bool& enabled, bool force = false);
    bool takeBackgroundMode(app::BackgroundMode& mode, bool force = false);
    bool takeNavigationCubeVisible(bool& visible, bool force = false);
    bool takeAxisLabelsVisible(bool& visible, bool force = false);
    bool takeFocusWorldOrigin();
    bool takeProjectionMode(CameraProjectionMode& mode);
    bool takeCameraFov(float& degrees);
    bool takeCameraZoomSpeed(float& speed);
    bool takeCameraPanSpeed(float& speed);
    bool takeCameraCull(float& meters, bool& linesOnly, bool force = false);
    bool takeTimelinePlaying(bool& playing, bool force = false);
    bool takeTimelineReset();
    int takeTimelineStep();
    uint32_t takeTimelineScrub();
    bool takeTimelineRange(uint32_t& frameCount, float& fps, bool force = false);
    bool takeSelection(
        std::vector<NodeGraphNodeId>& nodeIds,
        int& primaryNodeId,
        bool force = false);
    bool takeHeatPaletteRange(float& minimum, float& maximum, bool force = false);
    bool takeHeatPalette(int& palette, bool force = false);
    bool takeVelocityPaletteRange(float& minimum, float& maximum, bool force = false);
    bool takeVelocityPalette(int& palette, bool force = false);
    bool takeWorldUnit(int& unit, bool force = false);
    bool takeAppliedViewportProjectState(ProjectFile::Viewport& viewport);
    bool takeCurrentViewportProjectState();
    std::vector<int> takePendingExports();
    std::vector<ExportProductsRequest> takePendingExportProducts();

    const NodeGraphState* graphReplacement(bool force = false) const;
    void graphReplacementApplied();
    const std::vector<NodeGraphDelta>& graphDeltas() const { return pendingGraphDeltas; }
    void graphDeltasApplied() { pendingGraphDeltas.clear(); }

private:
    WindowRuntimeState state;
    std::mutex exportMutex;
    std::vector<int> pendingExportNodes;
    std::vector<ExportProductsRequest> pendingExportProductRequests;

    app::WireframeMode requestedWireframeMode = app::WireframeMode::Off;
    bool wireframeDirty = false;
    bool requestedGridEnabled = app::RenderSettings{}.gridEnabled;
    bool gridDirty = false;
    app::BackgroundMode requestedBackgroundMode = app::RenderSettings{}.backgroundMode;
    bool backgroundModeDirty = false;
    bool requestedNavigationCubeVisible = app::RenderSettings{}.navigationCubeVisible;
    bool navigationCubeVisibleDirty = false;
    bool requestedAxisLabelsVisible = app::RenderSettings{}.axisLabelsVisible;
    bool axisLabelsVisibleDirty = false;
    bool focusWorldOriginPending = false;
    CameraProjectionMode requestedProjectionMode = CameraProjectionMode::Perspective;
    bool projectionModeDirty = false;
    float requestedCameraFov = Camera::DefaultFov;
    bool cameraFovDirty = false;
    float requestedCameraZoomSpeed = Camera::DefaultZoomSpeed;
    bool cameraZoomSpeedDirty = false;
    float requestedCameraPanSpeed = Camera::DefaultPanSpeed;
    bool cameraPanSpeedDirty = false;
    float requestedCameraNearClip = Camera::DefaultNearClip;
    bool requestedCullLinesOnly = false;
    bool cameraCullDirty = false;

    bool requestedTimelinePlaying = false;
    bool timelinePlayingDirty = false;
    bool timelineResetPending = false;
    int requestedTimelineStep = 0;
    std::atomic<uint32_t> pendingScrubFrame{noPendingScrubFrame};
    uint32_t requestedTimelineFrameCount = 251;
    float requestedTimelineFps = 60.0f;
    bool timelineRangeDirty = false;

    std::vector<NodeGraphNodeId> requestedSelectedNodes;
    int requestedPrimaryNode = 0;
    bool selectionDirty = false;
    int requestedProbePickingNode = 0;
    int requestedProbePickingIndex = 0;
    bool probePickingDirty = false;
    int requestedInspectionTargetNode = 0;
    bool inspectionTargetDirty = false;
    int requestedBoundaryFaceNode = 0;
    bool requestedBoundaryFaceArmed = false;
    bool boundaryFaceDirty = false;
    std::vector<NodeActionMessage> pendingNodeActions;
    bool requestedViewportMeshSelection = false;
    bool viewportMeshSelectionDirty = false;
    int requestedSubselectionElementType = static_cast<int>(MeshElementType::Face);
    bool subselectionElementTypeDirty = false;

    float requestedHeatPaletteMin = 0.0f;
    float requestedHeatPaletteMax = 100.0f;
    bool heatPaletteRangeDirty = false;
    int requestedHeatPalette = 4;
    bool heatPaletteDirty = false;
    float requestedVelocityPaletteMin = 0.0f;
    float requestedVelocityPaletteMax = 1.0f;
    bool velocityPaletteRangeDirty = false;
    int requestedVelocityPalette = 4;
    bool velocityPaletteDirty = false;
    int requestedWorldUnit = static_cast<int>(units::defaultLengthUnit());
    bool worldUnitDirty = false;

    ProjectFile::Viewport appliedViewportProjectState;
    bool viewportProjectStateDirty = false;
    bool currentViewportProjectStateRequested = false;

    NodeGraphState cachedGraphState;
    std::vector<NodeGraphDelta> pendingGraphDeltas;
    bool graphStateInitialized = false;
    bool graphStateDirty = false;
};
