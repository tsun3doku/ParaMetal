#include "ProjectController.hpp"

#include "app/GraphHost.hpp"

#include <QCoreApplication>
#include <QFileInfo>
#include <QMetaObject>

ProjectController::ProjectController(GraphHost& graphHost, QObject* parent)
    : QObject(parent), host(graphHost) {
    connect(&host, &GraphHost::graphStateReady,
            this, &ProjectController::onGraphStateReady, Qt::QueuedConnection);
    connect(&host, &GraphHost::graphStateLoaded,
            this, &ProjectController::onGraphStateLoaded, Qt::QueuedConnection);
    connect(&host, &GraphHost::graphChanged, this, [this](const NodeGraphDelta&) {
        setModified(true);
    }, Qt::QueuedConnection);
}

void ProjectController::newProjectFromTemplate(const QString& templateId) {
    if (templateId != QStringLiteral("cht") &&
        templateId != QStringLiteral("cfd")) {
        emit error(QStringLiteral("Unknown startup template."));
        return;
    }

    const QString path =
        QCoreApplication::applicationDirPath() +
        QStringLiteral("/startup/") +
        templateId + QStringLiteral(".pm");
    requestLoad(path, PendingOperation::NewFromTemplate);
}

void ProjectController::newEmptyProject() {
    if (busyState) { emit error(QStringLiteral("A project operation is already in progress.")); return; }
    QMetaObject::invokeMethod(&host, "newEmptyProject", Qt::QueuedConnection);
    projectWorldUnit = units::defaultLengthUnit();
    emit worldUnitChanged();
    emit worldUnitRequested(worldUnit());
    emit viewportStateApplied(ProjectFile::Viewport{});
    setPath({});
    setModified(false);
}

void ProjectController::open(const QUrl& url) {
    if (!url.isLocalFile()) {
        emit error(QStringLiteral("The selected project is not a local file."));
        return;
    }
    requestLoad(url.toLocalFile(), PendingOperation::Open);
}

void ProjectController::requestLoad(const QString& path, PendingOperation operation) {
    if (busyState) { emit error(QStringLiteral("A project operation is already in progress.")); return; }
    const QString absolutePath = QFileInfo(path).absoluteFilePath();
    if (!QFileInfo(absolutePath).isFile()) {
        emit error(QStringLiteral("Project file does not exist: %1").arg(absolutePath));
        return;
    }
    ProjectFile::ProjectState state{};
    QString loadError;
    if (!ProjectFile::load(state, absolutePath, &loadError)) {
        emit error(loadError);
        return;
    }
    pendingOperation = operation;
    busyState = true;
    emit busyChanged();
    pendingPath = absolutePath;
    pendingLoadedViewport = state.viewport;
    pendingLoadedWorldUnit = state.worldUnit;
    QMetaObject::invokeMethod(&host, "loadGraphState", Qt::QueuedConnection,
                              Q_ARG(NodeGraphState, state.graph));
}

void ProjectController::save() {
    if (busyState) { emit error(QStringLiteral("A project operation is already in progress.")); return; }
    if (projectPath.isEmpty()) {
        emit saveAsRequired();
        return;
    }
    requestSave(projectPath);
}

void ProjectController::saveAs(const QUrl& url) {
    if (busyState) { emit error(QStringLiteral("A project operation is already in progress.")); return; }
    if (!url.isLocalFile()) {
        emit error(QStringLiteral("The selected save location is not a local file."));
        return;
    }
    QString savePath = QFileInfo(url.toLocalFile()).absoluteFilePath();
    if (QFileInfo(savePath).suffix().isEmpty()) savePath += QStringLiteral(".pm");
    requestSave(savePath);
}

void ProjectController::requestSave(const QString& path) {
    pendingOperation = PendingOperation::Save;
    busyState = true;
    emit busyChanged();
    pendingPath = path;
    graphStatePending = true;
    viewportStatePending = true;
    emit viewportStateRequested();
    QMetaObject::invokeMethod(&host, "requestGraphState", Qt::QueuedConnection);
}

void ProjectController::onGraphStateReady(const NodeGraphState& state) {
    if (pendingOperation != PendingOperation::Save) return;
    pendingGraphState = state;
    graphStatePending = false;
    finishSaveIfReady();
}

void ProjectController::onViewportStateReady(const ProjectFile::Viewport& state) {
    if (pendingOperation != PendingOperation::Save) return;
    pendingViewportState = state;
    viewportStatePending = false;
    finishSaveIfReady();
}

void ProjectController::finishSaveIfReady() {
    if (pendingOperation != PendingOperation::Save || graphStatePending || viewportStatePending) return;
    ProjectFile::ProjectState projectState{};
    projectState.graph = pendingGraphState;
    projectState.viewport = pendingViewportState;
    projectState.worldUnit = projectWorldUnit;
    QString saveError;
    if (!ProjectFile::save(projectState, pendingPath, &saveError) ||
        !QFileInfo(pendingPath).isFile() || QFileInfo(pendingPath).size() == 0) {
        if (saveError.isEmpty()) saveError = QStringLiteral("Project save did not produce a valid file.");
        pendingOperation = PendingOperation::None;
        busyState = false;
        emit busyChanged();
        emit error(saveError);
        return;
    }
    setPath(pendingPath);
    setModified(false);
    pendingOperation = PendingOperation::None;
    busyState = false;
    emit busyChanged();
}

void ProjectController::setWorldUnit(int unit) {
    if (unit < static_cast<int>(units::LengthUnit::Millimeter) ||
        unit > static_cast<int>(units::LengthUnit::Meter)) return;
    const auto next = static_cast<units::LengthUnit>(unit);
    if (next == projectWorldUnit) return;
    projectWorldUnit = next;
    setModified(true);
    emit worldUnitChanged();
    emit worldUnitRequested(unit);
}

void ProjectController::onGraphStateLoaded(bool success, const QString& errorMessage) {
    if (pendingOperation != PendingOperation::Open &&
        pendingOperation != PendingOperation::NewFromTemplate) return;
    const PendingOperation operation = pendingOperation;
    if (!success) {
        pendingOperation = PendingOperation::None;
        pendingPath.clear();
        pendingLoadedViewport = {};
        pendingLoadedWorldUnit = units::defaultLengthUnit();
        busyState = false;
        emit busyChanged();
        emit error(errorMessage);
        return;
    }
    setPath(
        operation == PendingOperation::Open
            ? pendingPath
            : QString{});
    setModified(false);
    projectWorldUnit = pendingLoadedWorldUnit;
    emit worldUnitChanged();
    emit worldUnitRequested(worldUnit());
    emit viewportStateApplied(pendingLoadedViewport);
    pendingPath.clear();
    pendingLoadedViewport = {};
    pendingLoadedWorldUnit = units::defaultLengthUnit();
    pendingOperation = PendingOperation::None;
    busyState = false;
    emit busyChanged();
    emit projectLoaded();
}

void ProjectController::setPath(const QString& path) {
    if (projectPath == path) return;
    projectPath = path;
    emit pathChanged();
}

void ProjectController::setModified(bool modified) {
    if (projectModified == modified) return;
    projectModified = modified;
    emit modifiedChanged();
}
