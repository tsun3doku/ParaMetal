#include "App.h"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "GraphHost.hpp"
#include "NodeGraphCanvasItem.hpp"
#include "UiRuntimeTypes.hpp"
#include "ViewportItem.hpp"
#include "ui/UiFontRegistry.hpp"
#include "ui/UiPaletteQml.hpp"
#include "ui/UiTypographyQml.hpp"

#include <QtCore/QCoreApplication>
#include <QtCore/QFileInfo>
#include <QtGui/QSurfaceFormat>
#include <QtQuick/QQuickGraphicsConfiguration>
#include <QtQuick/QQuickWindow>
#include <QtQml/QQmlContext>
#include <QtQml/QQmlEngine>
#include <QtQml/QJSEngine>

static int& prepareQt(int& argc) {
    qputenv("QT_QUICK_CONTROLS_STYLE", "Basic");
    QQuickWindow::setGraphicsApi(QSGRendererInterface::Vulkan);
    return argc;
}

App::App(int& argc, char** argv)
    : application(prepareQt(argc), argv) {
    QGuiApplication::setApplicationName("ParaMetal");
    QGuiApplication::setOrganizationName("ParaMetal");
    ui::UiFontRegistry::installBundledFonts(application);
}

App::~App() {
    graphThread.stop();
}

int App::run() {
    const int initializationResult = initializePresentation();
    if (initializationResult != 0) return initializationResult;

    graphThread.start();
    window.show();
    return application.exec();
}

int App::initializePresentation() {
    QQuickGraphicsConfiguration graphicsConfiguration;
    graphicsConfiguration.setDeviceExtensions({
        QByteArrayLiteral("VK_KHR_external_memory"),
        QByteArrayLiteral("VK_KHR_external_memory_win32"),
        QByteArrayLiteral("VK_KHR_external_semaphore"),
        QByteArrayLiteral("VK_KHR_external_semaphore_win32")
    });

    qmlRegisterType<ViewportItem>("ParaMetal", 1, 0, "ViewportItem");
    qmlRegisterType<NodeGraphCanvasItem>("ParaMetal", 1, 0, "NodeGraphCanvasItem");
    qmlRegisterSingletonType<ui::UiPaletteQml>(
        "ParaMetal", 1, 0, "UiPalette",
        [](QQmlEngine*, QJSEngine*) -> QObject* {
            return new ui::UiPaletteQml;
        });
    qmlRegisterSingletonType<ui::UiTypographyQml>(
        "ParaMetal", 1, 0, "UiTypography",
        [](QQmlEngine*, QJSEngine*) -> QObject* {
            return new ui::UiTypographyQml;
        });

    qRegisterMetaType<ViewportUiState>();
    qRegisterMetaType<HeatPaletteUiState>();
    qRegisterMetaType<TimelineUiState>();
    qRegisterMetaType<ProjectFile::ProjectState>();
    qRegisterMetaType<GraphPastePayload>();
    qRegisterMetaType<PythonResult>();
    qRegisterMetaType<NodeGraphState>();
    qRegisterMetaType<NodeGraphDelta>();
    qRegisterMetaType<NodeGraphNodeId>();
    qRegisterMetaType<NodeGraphSocketId>();
    qRegisterMetaType<NodeGraphEdgeId>();
    qRegisterMetaType<NodeGraphParamValue>();
    qRegisterMetaType<std::vector<NodeGraphParamValue>>();
    qRegisterMetaType<std::vector<NodeTypeDefinition>>();
    qRegisterMetaType<std::vector<NodeGraphNodeId>>();

    QSurfaceFormat surfaceFormat = window.format();
    surfaceFormat.setSwapInterval(1);
    window.setFormat(surfaceFormat);
    window.setGraphicsConfiguration(graphicsConfiguration);
    window.setResizeMode(QQuickView::SizeRootObjectToView);
    window.setTitle("ParaMetal");
    window.resize(1600, 900);
    window.setMinimumSize(QSize(700, 400));
    GraphHost* graphHost = graphThread.host();
    Q_ASSERT(graphHost);
    projectController = std::make_unique<ProjectController>(*graphHost, &application);
    window.rootContext()->setContextProperty(QStringLiteral("ui"), &uiModel);
    window.rootContext()->setContextProperty(QStringLiteral("project"), projectController.get());
    window.rootContext()->setContextProperty(QStringLiteral("runtimeStatus"), &runtimeNotifier);

    const QString qmlPath = QCoreApplication::applicationDirPath() + QStringLiteral("/qml/Main.qml");
    if (!QFileInfo::exists(qmlPath)) return 2;

    window.setSource(QUrl::fromLocalFile(qmlPath));
    if (window.status() == QQuickView::Error) {
        const auto errors = window.errors();
        for (const auto& error : errors) {
            qCritical().noquote() << error.toString();
        }
        return 3;
    }

    ViewportItem* viewport = window.rootObject()->findChild<ViewportItem*>(QStringLiteral("viewportItem"));
    if (!viewport) return 4;
    NodeGraphCanvasItem* canvas = window.rootObject()->findChild<NodeGraphCanvasItem*>(QStringLiteral("nodeGraphCanvas"));
    if (!canvas) return 5;

    QObject::connect(canvas, &NodeGraphCanvasItem::nodeClickedByUser,
                     uiModel.nodeInspector(), &NodeGraphInspectorModel::recordUserSelection);

    viewport->bindRuntime(runtimeSystems, runtimeNotifier);
    // Presentation telemetry: the composition root wires the window's swap
    // signal into the runtime, keeping the UI layer unaware of frame timing.
    QObject::connect(&window, &QQuickWindow::frameSwapped, [this] {
        runtimeSystems.noteFramePresented();
    });
    connectUi(*viewport, *graphHost);
    connectRuntime(*graphHost);
    connectGraph(*viewport, *graphHost);
    return 0;
}

void App::connectUi(ViewportItem& viewport, GraphHost& graphHost) {
    QObject::connect(uiModel.viewport(), &ViewportUiModel::wireframeModeRequested,
                     &viewport, &ViewportItem::requestWireframeMode);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::gridEnabledRequested,
                     &viewport, &ViewportItem::requestGridEnabled);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::backgroundModeRequested,
                     &viewport, &ViewportItem::requestBackgroundMode);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::navigationCubeVisibleRequested,
                     &viewport, &ViewportItem::requestNavigationCubeVisible);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::axisLabelsVisibleRequested,
                     &viewport, &ViewportItem::requestAxisLabelsVisible);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::focusWorldOriginRequested,
                     &viewport, &ViewportItem::requestFocusWorldOrigin);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::projectionModeRequested,
                     &viewport, &ViewportItem::requestProjectionMode);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::cameraFovRequested,
                     &viewport, &ViewportItem::requestCameraFov);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::cameraZoomSpeedRequested,
                     &viewport, &ViewportItem::requestCameraZoomSpeed);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::cameraPanSpeedRequested,
                     &viewport, &ViewportItem::requestCameraPanSpeed);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::nearClipRequested,
                     &viewport, &ViewportItem::requestCameraNearClip);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::cullLinesOnlyRequested,
                     &viewport, &ViewportItem::requestCullLinesOnly);
    QObject::connect(uiModel.heatPalette(), &HeatPaletteUiModel::paletteRequested,
                     &viewport, &ViewportItem::requestHeatPalette);
    QObject::connect(uiModel.heatPalette(), &HeatPaletteUiModel::rangeRequested,
                     &viewport, &ViewportItem::requestHeatPaletteRange);
    QObject::connect(uiModel.velocityPalette(), &VelocityPaletteUiModel::paletteRequested,
                     &viewport, &ViewportItem::requestVelocityPalette);
    QObject::connect(uiModel.velocityPalette(), &VelocityPaletteUiModel::rangeRequested,
                     &viewport, &ViewportItem::requestVelocityPaletteRange);
    QObject::connect(uiModel.timeline(), &TimelineUiModel::playingRequested,
                     &viewport, &ViewportItem::requestTimelinePlaying);
    QObject::connect(uiModel.timeline(), &TimelineUiModel::resetRequested,
                     &viewport, &ViewportItem::requestTimelineReset);
    QObject::connect(uiModel.timeline(), &TimelineUiModel::scrubRequested,
                     &viewport, &ViewportItem::requestTimelineScrub);
    QObject::connect(uiModel.timeline(), &TimelineUiModel::stepRequested,
                     &viewport, &ViewportItem::requestTimelineStep);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::selectionRequested,
                     &viewport, &ViewportItem::requestSelection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::viewportSelectionRecorded,
                     uiModel.nodeInspector(), &NodeGraphInspectorModel::recordUserSelection);
    QObject::connect(uiModel.nodeInspector(), &NodeGraphInspectorModel::inspectionTargetRequested,
                     &viewport, &ViewportItem::requestInspectionTarget);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::probePickingRequested,
                     &viewport, &ViewportItem::requestProbePicking);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::boundaryFaceEditingRequested,
                     &viewport, &ViewportItem::requestBoundaryFaceEditing);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::boundaryFaceEditingRequested,
                     uiModel.boundaryFace(), &BoundaryFaceUiModel::applyEditingNode);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::nodeActionRequested,
                     &viewport, &ViewportItem::requestNodeAction);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::nodeActionCompleteRequested,
                     &viewport, &ViewportItem::requestNodeActionComplete);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::nodeActionCancelRequested,
                     &viewport, &ViewportItem::requestNodeActionCancel);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::nodeActionClearRequested,
                     &viewport, &ViewportItem::requestNodeActionClearSelection);
    QObject::connect(uiModel.viewport(), &ViewportUiModel::meshSelectionRequested,
                     &viewport, [&viewport, model = uiModel.nodeGraph()](bool active) {
                         if (!active) {
                             viewport.requestViewportMeshSelection(false);
                             return;
                         }
                         if (!model->triggerPrimaryNodeAction()) {
                             viewport.requestViewportMeshSelection(true);
                         }
                     });
    QObject::connect(uiModel.viewport(), &ViewportUiModel::meshSelectionElementTypeRequested,
                     &viewport, &ViewportItem::requestSubselectionElementType);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::exportRequested,
                     &graphHost, &GraphHost::requestExport, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::exportProductsRequested,
                     &graphHost, &GraphHost::requestExportProducts, Qt::QueuedConnection);

    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::resetRequested,
                     &graphHost, &GraphHost::resetGraph, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::addNodeRequested,
                     &graphHost, &GraphHost::addNode, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::removeNodeRequested,
                     &graphHost, &GraphHost::removeNode, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::moveNodeRequested,
                     &graphHost, &GraphHost::moveNode, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::setNodeTitleRequested,
                     &graphHost, &GraphHost::setNodeTitle, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::toggleNodeDisplayRequested,
                     &graphHost, &GraphHost::toggleNodeDisplay, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::toggleNodeFrozenRequested,
                     &graphHost, &GraphHost::toggleNodeFrozen, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::connectSocketsRequested,
                     &graphHost, &GraphHost::connectSockets, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::removeConnectionRequested,
                     &graphHost, &GraphHost::removeConnection, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::setParameterRequested,
                     &graphHost, &GraphHost::setParameter, Qt::QueuedConnection);
    QObject::connect(uiModel.nodeGraph(), &NodeGraphUiModel::pasteRequested,
                     &graphHost, &GraphHost::pasteFragment, Qt::QueuedConnection);
    QObject::connect(uiModel.console(), &ConsoleUiModel::executeRequested,
                     &graphHost, &GraphHost::executePython, Qt::QueuedConnection);
    QObject::connect(projectController.get(), &ProjectController::pathChanged,
                     &window, [this]() {
                         const QString path = projectController->path();
                         window.setTitle(path.isEmpty()
                             ? QStringLiteral("ParaMetal")
                             : QStringLiteral("%1 - ParaMetal").arg(QFileInfo(path).fileName()));
                     }, Qt::QueuedConnection);
}

void App::connectRuntime(GraphHost& graphHost) {
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::viewportStateChanged,
                     uiModel.viewport(), &ViewportUiModel::applyState, Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::heatPaletteVisibilityChanged,
                     uiModel.heatPalette(), &HeatPaletteUiModel::applyVisibility, Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::velocityPaletteVisibilityChanged,
                     uiModel.velocityPalette(), &VelocityPaletteUiModel::applyVisibility, Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::boundaryFaceSelectionChanged,
                     uiModel.boundaryFace(), &BoundaryFaceUiModel::applySelectedFace, Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::subselectionStateChanged,
                     uiModel.viewport(), &ViewportUiModel::applySubselectionState,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::modelSelectionStateChanged,
                     uiModel.viewport(), &ViewportUiModel::applyModelSelection,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::timelineStateChanged,
                     uiModel.timeline(), &TimelineUiModel::applyState, Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::graphSelectionChanged,
                     uiModel.nodeGraph(),
                     [model = uiModel.nodeGraph(),
                      inspector = uiModel.nodeInspector()](NodeGraphNodeId id) {
                         const int nodeId = static_cast<int>(id.value);
                         model->setRuntimeSelectedNodeId(nodeId);
                         if (nodeId > 0) inspector->recordUserSelection(nodeId);
                     }, Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::viewportSelectionRequested,
                     uiModel.nodeGraph(), &NodeGraphUiModel::applyViewportSelection,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::nodeParametersRequested,
                     &graphHost, [&graphHost](NodeGraphNodeId nodeId,
                                              qulonglong originInstanceId,
                                              const std::vector<NodeGraphParamValue>& parameters) {
                         graphHost.applyRuntimeParameters(
                             nodeId, originInstanceId, parameters);
                     }, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::runtimeParametersApplied,
                     &runtimeNotifier, &RuntimeNotifier::publishRuntimeParametersResult,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::runtimeParametersApplied,
                     uiModel.nodeInspector(), &NodeGraphInspectorModel::applyRuntimeParametersResult,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::exportProductsReady,
                     uiModel.nodeInspector(), &NodeGraphInspectorModel::applyExportProducts,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::nodeInspectionChanged,
                     uiModel.nodeInspector(), &NodeGraphInspectorModel::applyNodeInspection,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::nodeActionCompleted,
                     uiModel.nodeInspector(), &NodeGraphInspectorModel::applyNodeActionCompleted,
                     Qt::QueuedConnection);
    QObject::connect(&runtimeNotifier, &RuntimeNotifier::probePickingCompleted,
                     uiModel.nodeGraph(), &NodeGraphUiModel::cancelProbePicking,
                     Qt::QueuedConnection);
}

void App::connectGraph(ViewportItem& viewport, GraphHost& graphHost) {
    QObject::connect(&graphHost, &GraphHost::initialized, &uiModel,
        [this, &viewport](const NodeGraphState& state,
                         const std::vector<NodeTypeDefinition>& definitions,
                         const QString& pythonVersion) {
            uiModel.nodeGraph()->initializeGraph(state, definitions);
            uiModel.console()->setPythonVersion(pythonVersion);
            viewport.initializeGraph(state);
        }, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::graphChanged,
                     uiModel.nodeGraph(), &NodeGraphUiModel::applyDelta, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::graphChanged,
                     &viewport, &ViewportItem::queueGraphDelta, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::graphReplaced,
                     &viewport, &ViewportItem::initializeGraph, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::graphReplaced,
                     uiModel.nodeGraph(), &NodeGraphUiModel::replaceGraphState, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::nodesPasted,
                     uiModel.nodeGraph(), &NodeGraphUiModel::handleNodesPasted, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::pythonFinished,
                     uiModel.console(), &ConsoleUiModel::applyResult, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::timelineRangeChanged,
                     &viewport, &ViewportItem::requestTimelineRange, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::exportRequested,
                     &viewport, &ViewportItem::requestExport, Qt::QueuedConnection);
    QObject::connect(&graphHost, &GraphHost::exportProductsRequested,
                     &viewport, &ViewportItem::requestExportProducts, Qt::QueuedConnection);
    QObject::connect(projectController.get(), &ProjectController::viewportStateRequested,
                     &viewport, &ViewportItem::requestCurrentViewportProjectState,
                     Qt::QueuedConnection);
    QObject::connect(&viewport, &ViewportItem::projectViewportStateReady,
                     projectController.get(), &ProjectController::onViewportStateReady,
                     Qt::QueuedConnection);
    QObject::connect(projectController.get(), &ProjectController::viewportStateApplied,
                     &viewport, &ViewportItem::applyViewportProjectState,
                     Qt::QueuedConnection);
    QObject::connect(projectController.get(), &ProjectController::worldUnitRequested,
                     &viewport, &ViewportItem::requestWorldUnit,
                     Qt::QueuedConnection);
}
