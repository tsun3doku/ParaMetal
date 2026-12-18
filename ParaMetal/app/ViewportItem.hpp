#pragma once

#include <QtQuick/QQuickRhiItem>

#include "ViewportMailbox.hpp"
#include "project/ProjectFile.hpp"

class QHoverEvent;
class RuntimeNotifier;
class RuntimeSystems;

class ViewportItem : public QQuickRhiItem {
    Q_OBJECT

public:
    explicit ViewportItem(QQuickItem* parent = nullptr);
    void bindRuntime(RuntimeSystems& runtime, RuntimeNotifier& notifier);

public slots:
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
    void requestNodeAction(
        int nodeId,
        qulonglong nodeInstanceId,
        int actionId);
    void requestNodeActionComplete();
    void requestNodeActionCancel();
    void requestNodeActionClearSelection();
    void requestViewportMeshSelection(bool active);
    Q_INVOKABLE void requestSubselectionElementType(int elementType);
    void requestExport(int nodeId);
    void requestExportProducts(int nodeId, qulonglong requestId, qulonglong graphRevision);
    void applyViewportProjectState(const ProjectFile::Viewport& viewport);
    void requestCurrentViewportProjectState();
    void initializeGraph(const NodeGraphState& graphState);
    void queueGraphDelta(const NodeGraphDelta& delta);

signals:
    void projectViewportStateReady(const ProjectFile::Viewport& state);

protected:
    QQuickRhiItemRenderer* createRenderer() override;
    void keyPressEvent(QKeyEvent* event) override;
    void keyReleaseEvent(QKeyEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void hoverMoveEvent(QHoverEvent* event) override;
    void hoverLeaveEvent(QHoverEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void focusOutEvent(QFocusEvent* event) override;

private:
    QPointF devicePixelPosition(const QPointF& position) const;
    void pushMouseMoveEvent(const QPointF& position);

    ViewportMailbox mailbox;
    RuntimeSystems* runtime = nullptr;
    RuntimeNotifier* notifier = nullptr;
};
