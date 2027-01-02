#include "NodeGraphCanvasItem.hpp"

#include "NodeGraphUiModel.hpp"
#include "nodegraph/NodeGraphValidator.hpp"
#include "nodegraph/NodeGraphRegistry.hpp"
#include "nodegraph/NodeCFD.hpp"
#include "nodegraph/NodeHeatSolve.hpp"
#include "nodegraph/ui/scene/NodeGraphSceneStyle.hpp"
#include "ui/UiPalette.hpp"
#include "ui/UiTypography.hpp"

#include <QtCore/QAbstractItemModel>
#include <QtCore/QDir>
#include <QtCore/QHash>
#include <QtCore/QVariantMap>
#include <QtGui/QCursor>
#include <QtGui/QFontMetricsF>
#include <QtGui/QHoverEvent>
#include <QtGui/QKeyEvent>
#include <QtGui/QLinearGradient>
#include <QtGui/QMouseEvent>
#include <QtGui/QPainter>
#include <QtGui/QRadialGradient>
#include <QtGui/QWheelEvent>
#include <QtQuick/QQuickWindow>

#include <algorithm>
#include <cmath>
#include <limits>

static constexpr qreal simulationRingBitmapMinScale = 0.5;
static constexpr qreal simulationRingBitmapMaxScale = 4.0;
static constexpr qreal simulationRingBitmapScaleStep = 0.25;
static constexpr int edgeCutSampleCount = 24;

static qreal graphCross(const QPointF& a, const QPointF& b) {
    return a.x() * b.y() - a.y() * b.x();
}

static bool graphSegmentsCross(const QPointF& p1, const QPointF& p2, const QPointF& q1, const QPointF& q2) {
    const QPointF r = p2 - p1;
    const QPointF s = q2 - q1;
    const qreal denominator = graphCross(r, s);
    if (std::fabs(denominator) < 1e-9) return false;
    const QPointF delta = q1 - p1;
    const qreal t = graphCross(delta, s) / denominator;
    const qreal u = graphCross(delta, r) / denominator;
    return t >= 0.0 && t <= 1.0 && u >= 0.0 && u <= 1.0;
}

static bool cutCrossesEdgePath(const QPointF& cutStart, const QPointF& cutEnd, const QPainterPath& path) {
    QPointF previous = path.pointAtPercent(0.0);
    for (int sample = 1; sample <= edgeCutSampleCount; ++sample) {
        const QPointF current = path.pointAtPercent(static_cast<qreal>(sample) / edgeCutSampleCount);
        if (graphSegmentsCross(previous, current, cutStart, cutEnd)) return true;
        previous = current;
    }
    return false;
}

static QColor graphBlendColor(const QColor& first, const QColor& second, qreal amount) {
    const qreal factor = std::clamp(amount, 0.0, 1.0);
    return QColor(
        static_cast<int>(first.red() + (second.red() - first.red()) * factor),
        static_cast<int>(first.green() + (second.green() - first.green()) * factor),
        static_cast<int>(first.blue() + (second.blue() - first.blue()) * factor),
        static_cast<int>(first.alpha() + (second.alpha() - first.alpha()) * factor));
}

static QString graphIconFolder(const QString& typeId) {
    if (typeId == QStringLiteral("heat_solve")) return QStringLiteral("HeatSystem");
    if (typeId == QStringLiteral("heat_probe")) return QStringLiteral("HeatProbe");
    if (typeId == QStringLiteral("model") || typeId == QStringLiteral("box")) return QStringLiteral("Model");
    if (typeId == QStringLiteral("heat_model")) return QStringLiteral("HeatModel");
    if (typeId == QStringLiteral("fluid")) return QStringLiteral("Fluid");
    if (typeId == QStringLiteral("cfd")) return QStringLiteral("Cfd");
    if (typeId == QStringLiteral("remesh")) return QStringLiteral("Remesh");
    if (typeId == QStringLiteral("transform")) return QStringLiteral("Transform");
    if (typeId == QStringLiteral("voronoi")) return QStringLiteral("VoronoiSystem");
    if (typeId == QStringLiteral("mesh_points") || typeId == QStringLiteral("points")) return QStringLiteral("Points");
    if (typeId == QStringLiteral("write")) return QStringLiteral("Write");
    if (typeId == QStringLiteral("merge")) return QStringLiteral("Merge");
    return {};
}

static QImage graphIconImage(const QString& typeId) {
    static QHash<QString, QImage> imageCache;
    if (typeId.isEmpty()) return {};
    const auto existing = imageCache.find(typeId);
    if (existing != imageCache.end()) return existing.value();
    const QString folder = graphIconFolder(typeId);
    if (folder.isEmpty()) {
        imageCache.insert(typeId, {});
        return {};
    }
    const QString relative = QStringLiteral("textures/icons/%1/128w/Artboard 1.png").arg(folder);
    const QStringList candidates = {
        QDir::current().filePath(relative),
        QDir::current().filePath(QStringLiteral("ParaMetal/") + relative),
        QDir::current().filePath(QStringLiteral("../") + relative),
        QDir::current().filePath(QStringLiteral("../../") + relative)
    };
    for (const QString& candidate : candidates) {
        QImage image(candidate);
        if (!image.isNull()) {
            image = image.convertToFormat(QImage::Format_ARGB32_Premultiplied);
            imageCache.insert(typeId, image);
            return image;
        }
    }
    imageCache.insert(typeId, {});
    return {};
}

static void paintArcText(
    QPainter& painter,
    const QString& text,
    const QPointF& center,
    qreal radius,
    qreal centerAngleDegrees,
    qreal maxSweepDegrees,
    qreal baselineInset,
    bool reverseDirection) {
    constexpr qreal pi = 3.14159265358979323846;
    QFont arcFont = ui::UiTypography::font(ui::TextRole::Title);
    arcFont.setPixelSize(arcFont.pixelSize() + 3);
    arcFont.setWeight(QFont::Bold);
    arcFont.setLetterSpacing(QFont::AbsoluteSpacing, arcFont.letterSpacing() + 2.5);
    painter.setFont(arcFont);

    const QFontMetricsF metrics(arcFont);
    qreal totalAdvance = 0.0;
    for (const QChar character : text) {
        totalAdvance += metrics.horizontalAdvance(QString(character));
    }

    const qreal direction = reverseDirection ? -1.0 : 1.0;
    const qreal maxSweepRadians = maxSweepDegrees * pi / 180.0;
    const qreal naturalSweepRadians = totalAdvance / radius;
    const qreal usedSweepRadians = std::min(maxSweepRadians, naturalSweepRadians);
    const qreal sweepScale = naturalSweepRadians > 0.0
        ? usedSweepRadians / naturalSweepRadians
        : 1.0;
    const qreal centerAngleRadians = centerAngleDegrees * pi / 180.0;
    const qreal firstAngleRadians = centerAngleRadians - direction * usedSweepRadians * 0.5;
    const qreal baselineOffset = direction > 0.0
        ? baselineInset
        : metrics.ascent() - metrics.descent() - baselineInset;

    qreal advanceBefore = 0.0;
    for (const QChar character : text) {
        const QString glyph(character);
        const qreal advance = metrics.horizontalAdvance(glyph);
        const qreal angle = firstAngleRadians + direction * (advanceBefore + advance * 0.5) / radius * sweepScale;
        const QPointF position(center.x() + std::cos(angle) * radius, center.y() + std::sin(angle) * radius);

        painter.save();
        painter.translate(position);
        painter.rotate(angle * 180.0 / pi + (direction > 0.0 ? 90.0 : -90.0));
        painter.drawText(QPointF(-advance * 0.5, baselineOffset), glyph);
        painter.restore();

        advanceBefore += advance;
    }
}

static qreal simulationRingRadius() {
    return std::hypot(nodegraphscene::nodeWidth * 0.5, nodegraphscene::nodeHeight * 0.5) +
        nodegraphscene::simulationRingPadding;
}

static void paintSimulationRing(
    QPainter& painter,
    const QPointF& center,
    qreal ringRadius,
    const QColor& ringColor) {
    painter.setPen(QPen(ringColor, nodegraphscene::simulationRingWidth,
                        Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
    painter.setBrush(Qt::NoBrush);
    painter.drawEllipse(center, ringRadius, ringRadius);

    painter.setCompositionMode(QPainter::CompositionMode_SourceOver);
    painter.setPen(QColor(22, 22, 24));
    paintArcText(
        painter,
        QStringLiteral("SIMULATION"),
        center,
        ringRadius - nodegraphscene::simulationLabelRadiusInset,
        nodegraphscene::simulationLabelCenterAngle,
        nodegraphscene::simulationLabelMaxSweep,
        nodegraphscene::simulationLabelBaselineInset,
        false);
    paintArcText(
        painter,
        QStringLiteral("NODE"),
        center,
        ringRadius - nodegraphscene::simulationLabelRadiusInset,
        nodegraphscene::simulationNodeLabelCenterAngle,
        nodegraphscene::simulationNodeLabelMaxSweep,
        nodegraphscene::simulationLabelBaselineInset,
        true);
}

static void paintGraphCap(
    QPainter& painter,
    const QPainterPath& path,
    const QColor& activeColor,
    const QColor& inactiveColor,
    bool active,
    bool hovered) {
    const QRectF rect = path.boundingRect();
    const QColor fill = hovered ? graphBlendColor(inactiveColor, activeColor, 0.5) :
                                  (active ? activeColor : inactiveColor);
    if (active) {
        QRadialGradient glow(rect.center(), std::max(rect.width(), rect.height()) * nodegraphscene::capGlowRadiusMultiplier);
        QColor start = activeColor;
        start.setAlpha(nodegraphscene::capGlowAlpha);
        QColor end = activeColor;
        end.setAlpha(0);
        glow.setColorAt(0.0, start);
        glow.setColorAt(1.0, end);
        painter.setPen(Qt::NoPen);
        painter.setBrush(glow);
        painter.drawEllipse(rect.center(), nodegraphscene::capGlowRadius, nodegraphscene::capGlowRadius);
    }
    QLinearGradient gradient(rect.topLeft(), rect.bottomLeft());
    gradient.setColorAt(0.0, fill.lighter(active ? nodegraphscene::capActiveLighten : 100));
    gradient.setColorAt(1.0, fill.darker(active ? nodegraphscene::capActiveDarken : nodegraphscene::capInactiveDarken));
    painter.setPen(Qt::NoPen);
    painter.setBrush(gradient);
    painter.drawPath(path);
}

NodeGraphCanvasItem::NodeGraphCanvasItem(QQuickItem* parent)
    : QQuickPaintedItem(parent) {
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton | Qt::MiddleButton);
    setFocus(true);
    setAntialiasing(true);
    setRenderTarget(QQuickPaintedItem::Image);
}

NodeGraphUiModel* NodeGraphCanvasItem::model() const { return graphModel; }

void NodeGraphCanvasItem::setModel(NodeGraphUiModel* updatedModel) {
    if (graphModel == updatedModel) return;
    if (graphModel) disconnect(graphModel, nullptr, this, nullptr);
    graphModel = updatedModel;
    if (graphModel) {
        connect(graphModel, &QAbstractItemModel::modelReset, this, &NodeGraphCanvasItem::refreshModel);
        connect(graphModel, &QAbstractItemModel::dataChanged, this, &NodeGraphCanvasItem::refreshModel);
        connect(graphModel, &NodeGraphUiModel::edgesChanged, this, &NodeGraphCanvasItem::refreshModel);
    }
    refreshModel();
    emit modelChanged();
}

void NodeGraphCanvasItem::refreshModel() {
    nodes.clear();
    edges.clear();
    nodeIndexById.clear();
    nodeSpriteCache.clear();
    if (graphModel) {
        nodes.reserve(graphModel->rowCount());
        for (int row = 0; row < graphModel->rowCount(); ++row) {
            const QModelIndex index = graphModel->index(row, 0);
            Node node;
            node.id = graphModel->data(index, NodeGraphUiModel::NodeIdRole).toInt();
            node.title = graphModel->data(index, NodeGraphUiModel::TitleRole).toString();
            node.typeId = graphModel->data(index, NodeGraphUiModel::TypeRole).toString();
            node.icon = graphIconImage(node.typeId);
            node.x = graphModel->data(index, NodeGraphUiModel::NodeXRole).toReal();
            node.y = graphModel->data(index, NodeGraphUiModel::NodeYRole).toReal();
            node.displayEnabled = graphModel->data(index, NodeGraphUiModel::DisplayEnabledRole).toBool();
            node.frozen = graphModel->data(index, NodeGraphUiModel::FrozenRole).toBool();
            node.selected = graphModel->data(index, NodeGraphUiModel::SelectedRole).toBool();
            const auto readSockets = [](const QVariantList& source, std::vector<Socket>& destination) {
                destination.reserve(source.size());
                for (const QVariant& value : source) {
                    const QVariantMap map = value.toMap();
                    Socket socket;
                    socket.id = map.value(QStringLiteral("socketId")).toInt();
                    socket.valueType = static_cast<NodeGraphValueType>(map.value(QStringLiteral("valueType")).toInt());
                    const QVariantList accepted = map.value(QStringLiteral("acceptedValueTypes")).toList();
                    socket.acceptedValueTypes.reserve(accepted.size());
                    for (const QVariant& acceptedType : accepted) {
                        socket.acceptedValueTypes.push_back(static_cast<NodeGraphValueType>(acceptedType.toInt()));
                    }
                    destination.push_back(socket);
                }
            };
            readSockets(graphModel->data(index, NodeGraphUiModel::InputsRole).toList(), node.inputs);
            readSockets(graphModel->data(index, NodeGraphUiModel::OutputsRole).toList(), node.outputs);
            nodeIndexById.insert(node.id, static_cast<int>(nodes.size()));
            nodes.push_back(node);
        }
        for (const QVariant& value : graphModel->edges()) {
            const QVariantMap map = value.toMap();
            edges.push_back({map.value(QStringLiteral("edgeId")).toInt(),
                             map.value(QStringLiteral("fromNode")).toInt(),
                             map.value(QStringLiteral("fromSocket")).toInt(),
                             map.value(QStringLiteral("toNode")).toInt(),
                             map.value(QStringLiteral("toSocket")).toInt(),
                             map.value(QStringLiteral("valueType")).toInt()});
        }
    }
    updateSimulationRingAnimation();
    requestRender();
}

void NodeGraphCanvasItem::requestRender() { update(); }

bool NodeGraphCanvasItem::isSimulationNode(const Node& node) {
    return node.typeId == QString::fromLatin1(nodegraphtypes::HeatSolve) ||
        node.typeId == QString::fromLatin1(nodegraphtypes::CFD);
}

void NodeGraphCanvasItem::paintSimulationHighlight(QPainter& painter, const Node& node) const {
    const QPointF center(node.x + nodegraphscene::nodeWidth * 0.5, node.y + nodegraphscene::nodeHeight * 0.5);

    QColor ringColor = nodegraphscene::simulationRingColor();
    if (node.selected || node.id == hoveredNodeId) ringColor = ringColor.lighter(120);

    const qreal imageScale = simulationRingImageScale();
    const QImage& ringImage = simulationRingImage(ringColor);
    const qreal halfExtent = ringImage.width() / (2.0 * imageScale);
    const bool animatedNode = node.id == simulationRingNodeId &&
        (simulationRingSpinning || simulationRingSnapping || simulationRingAngle != 0.0);
    painter.save();
    if (animatedNode && simulationRingAngle != 0.0) {
        painter.translate(center);
        painter.rotate(simulationRingAngle);
        painter.translate(-center);
    }
    painter.drawImage(QRectF(center.x() - halfExtent, center.y() - halfExtent, halfExtent * 2.0, halfExtent * 2.0), ringImage);
    painter.restore();
}

qreal NodeGraphCanvasItem::simulationRingImageScale() const {
    const qreal deviceScale = window() ? window()->devicePixelRatio() : 1.0;
    const qreal requested = zoomValue * deviceScale;
    const qreal clamped = std::clamp(requested,
        simulationRingBitmapMinScale, simulationRingBitmapMaxScale);
    return std::round(clamped / simulationRingBitmapScaleStep) * simulationRingBitmapScaleStep;
}

const QImage& NodeGraphCanvasItem::simulationRingImage(const QColor& ringColor) const {
    const qreal imageScale = simulationRingImageScale();
    const quint64 key = (static_cast<quint64>(ringColor.rgba()) << 16) ^
        static_cast<quint64>(std::lround(imageScale * 100.0));
    const auto existing = simulationRingImageCache.find(key);
    if (existing != simulationRingImageCache.end()) {
        return existing.value();
    }

    const qreal ringRadius = simulationRingRadius();
    const qreal halfExtent = ringRadius + nodegraphscene::simulationRingWidth;

    const int pixelSize = static_cast<int>(std::ceil(halfExtent * 2.0 * imageScale)) + 2;
    QImage image(pixelSize, pixelSize, QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);

    QPainter painter(&image);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);
    painter.scale(imageScale, imageScale);
    const QPointF center(pixelSize / (2.0 * imageScale), pixelSize / (2.0 * imageScale));

    paintSimulationRing(painter, center, ringRadius, ringColor);
    painter.end();

    return simulationRingImageCache.insert(key, std::move(image)).value();
}

void NodeGraphCanvasItem::updateSimulationRingAnimation() {
    const Node* hovered = findNode(hoveredNodeId);
    const bool shouldSpin = hovered != nullptr && isSimulationNode(*hovered);
    if (shouldSpin) {
        simulationRingSpinning = true;
        simulationRingSnapping = false;
        simulationRingNodeId = hovered->id;
        simulationRingClock.restart();
        setSimulationRingFrameHook(true);
        requestRender();
        return;
    }

    simulationRingSpinning = false;
    if (simulationRingAngle == 0.0) {
        simulationRingSnapping = false;
        setSimulationRingFrameHook(false);
        return;
    }

    if (!simulationRingSnapping) {
        qreal from = std::fmod(simulationRingAngle, 360.0);
        if (from > 180.0) {
            from -= 360.0;
        }
        simulationRingSnapFrom = from;
        simulationRingSnapElapsedMs = 0.0;
        simulationRingSnapping = true;
    }
    simulationRingClock.restart();
    setSimulationRingFrameHook(true);
}

void NodeGraphCanvasItem::setSimulationRingFrameHook(bool enabled) {
    QQuickWindow* quickWindow = window();
    if (!quickWindow) {
        simulationRingFrameHooked = false;
        return;
    }
    if (enabled == simulationRingFrameHooked) {
        return;
    }
    if (enabled) {
        connect(quickWindow, &QQuickWindow::frameSwapped, this, &NodeGraphCanvasItem::onSimulationRingFrame, Qt::UniqueConnection);
        simulationRingFrameHooked = true;
        simulationRingClock.restart();
    } else {
        disconnect(quickWindow, &QQuickWindow::frameSwapped, this, &NodeGraphCanvasItem::onSimulationRingFrame);
        simulationRingFrameHooked = false;
    }
}

void NodeGraphCanvasItem::onSimulationRingFrame() {
    qreal elapsedMs = simulationRingClock.isValid() ? static_cast<qreal>(simulationRingClock.restart()) : 0.0;
    if (elapsedMs <= 0.0) {
        elapsedMs = 16.0;
    }

    if (simulationRingSpinning) {
        constexpr qreal rotationDegreesPerSecond = 18.0; // one revolution per 20 s
        simulationRingAngle = std::fmod(simulationRingAngle + rotationDegreesPerSecond * elapsedMs / 1000.0, 360.0);
        requestRender();
        return;
    }

    if (simulationRingSnapping) {
        constexpr qreal snapDurationMs = 260.0;
        simulationRingSnapElapsedMs += elapsedMs;
        const qreal t = std::min(simulationRingSnapElapsedMs / snapDurationMs, 1.0);
        const qreal eased = 1.0 - std::pow(1.0 - t, 3.0); // ease-out cubic
        simulationRingAngle = simulationRingSnapFrom * (1.0 - eased);
        if (t >= 1.0) {
            simulationRingAngle = 0.0;
            simulationRingSnapping = false;
            simulationRingNodeId = 0;
            setSimulationRingFrameHook(false);
        }
        requestRender();
    }
}

void NodeGraphCanvasItem::geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) {
    QQuickPaintedItem::geometryChange(newGeometry, oldGeometry);
    if (!panInitialized && newGeometry.width() > 0.0) {
        pan = QPointF(newGeometry.width() * 0.5, 55.0);
        panInitialized = true;
    }
    requestRender();
}

QPointF NodeGraphCanvasItem::graphPosition(const QPointF& position) const { return (position - pan) / zoomValue; }
QPointF NodeGraphCanvasItem::itemPosition(const QPointF& position) const { return pan + position * zoomValue; }

QPointF NodeGraphCanvasItem::socketPosition(const Node& node, bool output, int index) const {
    const std::size_t count = output ? node.outputs.size() : node.inputs.size();
    const QPointF local = output
        ? nodegraphscene::outputSocketPosition(static_cast<std::size_t>(index), count)
        : nodegraphscene::inputSocketPosition(static_cast<std::size_t>(index), count);
    return QPointF(node.x, node.y) + local;
}

QPointF NodeGraphCanvasItem::socketPositionById(const Node& node, bool output, int socketId) const {
    const auto& sockets = output ? node.outputs : node.inputs;
    for (int index = 0; index < static_cast<int>(sockets.size()); ++index) {
        if (sockets[index].id == socketId) return socketPosition(node, output, index);
    }
    const QRectF nodeRect(node.x, node.y, nodegraphscene::nodeWidth, nodegraphscene::nodeHeight);
    return output ? nodegraphscene::outputAnchor(nodeRect) : nodegraphscene::inputAnchor(nodeRect);
}

const NodeGraphCanvasItem::Node* NodeGraphCanvasItem::findNode(int nodeId) const {
    const auto it = nodeIndexById.find(nodeId);
    if (it == nodeIndexById.end() || it.value() < 0 ||
        static_cast<size_t>(it.value()) >= nodes.size()) {
        return nullptr;
    }
    return &nodes[static_cast<size_t>(it.value())];
}

NodeGraphCanvasItem::Node* NodeGraphCanvasItem::findNode(int nodeId) {
    const auto it = nodeIndexById.find(nodeId);
    if (it == nodeIndexById.end() || it.value() < 0 ||
        static_cast<size_t>(it.value()) >= nodes.size()) {
        return nullptr;
    }
    return &nodes[static_cast<size_t>(it.value())];
}

int NodeGraphCanvasItem::nodeIndexAt(const QPointF& position) const {
    for (int index = static_cast<int>(nodes.size()) - 1; index >= 0; --index) {
        if (QRectF(nodes[index].x, nodes[index].y, nodegraphscene::nodeWidth, nodegraphscene::nodeHeight).contains(position)) return index;
    }
    return -1;
}

int NodeGraphCanvasItem::socketIndexAt(const Node& node, bool output, const QPointF& position) const {
    const auto& sockets = output ? node.outputs : node.inputs;
    const qreal hitRadius = std::max(nodegraphscene::socketRadius * zoomValue + nodegraphscene::socketHoverPadding, 9.0);
    for (int index = 0; index < static_cast<int>(sockets.size()); ++index) {
        if (QLineF(itemPosition(socketPosition(node, output, index)), position).length() <= hitRadius) return index;
    }
    return -1;
}

int NodeGraphCanvasItem::edgeIndexAt(const QPointF& position) const {
    QPainterPathStroker stroker;
    const qreal hitWidth = std::max(nodegraphscene::edgeHoveredWidth / std::max(zoomValue, 0.001), 10.0 / std::max(zoomValue, 0.001));
    stroker.setWidth(hitWidth);
    stroker.setCapStyle(Qt::RoundCap);
    stroker.setJoinStyle(Qt::RoundJoin);
    for (int index = static_cast<int>(edges.size()) - 1; index >= 0; --index) {
        const Edge& edge = edges[index];
        const Node* from = findNode(edge.fromNode);
        const Node* to = findNode(edge.toNode);
        if (!from || !to) continue;
        if (stroker.createStroke(nodegraphscene::buildEdgePath(
                socketPositionById(*from, true, edge.fromSocket),
                socketPositionById(*to, false, edge.toSocket))).contains(position)) {
            return index;
        }
    }
    return -1;
}

void NodeGraphCanvasItem::updateCutEdges() {
    cutEdgeIds.clear();
    for (const Edge& edge : edges) {
        if (edge.id == unpluggedEdgeId) continue;
        const Node* from = findNode(edge.fromNode);
        const Node* to = findNode(edge.toNode);
        if (!from || !to) continue;
        const QPainterPath path = nodegraphscene::buildEdgePath(
            socketPositionById(*from, true, edge.fromSocket),
            socketPositionById(*to, false, edge.toSocket));
        if (cutCrossesEdgePath(cutStart, cutEnd, path)) cutEdgeIds.push_back(edge.id);
    }
}

void NodeGraphCanvasItem::updateHover(const QPointF& position) {
    const int index = nodeIndexAt(position);
    const int nodeId = index >= 0 ? nodes[index].id : 0;
    int cap = 0;
    int socketNodeId = 0;
    int socketId = 0;
    bool socketOutput = false;
    bool socketCompatible = true;
    const QPointF item = itemPosition(position);
    const Node* source = interaction == Interaction::Connect ? findNode(interactionNodeId) : nullptr;
    const Socket* sourceSocket = nullptr;
    if (source) {
        const auto& sourceSockets = connectionFromOutput ? source->outputs : source->inputs;
        for (const Socket& socket : sourceSockets) {
            if (socket.id == interactionSocketId) { sourceSocket = &socket; break; }
        }
    }
    for (const Node& node : nodes) {
        const bool targetOutput = source ? !connectionFromOutput : false;
        int socketIndex = socketIndexAt(node, targetOutput, item);
        bool foundOutput = source ? targetOutput : false;
        if (!source && socketIndex < 0) {
            socketIndex = socketIndexAt(node, true, item);
            foundOutput = true;
        }
        if (socketIndex >= 0) {
            const Socket& socket = (foundOutput ? node.outputs : node.inputs)[socketIndex];
            socketNodeId = node.id;
            socketId = socket.id;
            socketOutput = foundOutput;
            if (source && sourceSocket) {
                socketCompatible = socketTypesCompatible(*sourceSocket, socket) &&
                    node.id != source->id;
                for (const Edge& edge : edges) {
                    if (edge.id == unpluggedEdgeId) continue;
                    const bool sameDirection = connectionFromOutput &&
                        edge.fromNode == source->id && edge.fromSocket == interactionSocketId &&
                        edge.toNode == node.id && edge.toSocket == socket.id;
                    const bool reverseDirection = !connectionFromOutput &&
                        edge.fromNode == node.id && edge.fromSocket == socket.id &&
                        edge.toNode == source->id && edge.toSocket == interactionSocketId;
                    if (sameDirection || reverseDirection) socketCompatible = false;
                }
            }
            break;
        }
    }
    if (index >= 0) {
        const QPointF local = position - QPointF(nodes[index].x, nodes[index].y);
        const nodegraphscene::NodeHitRegion region = nodegraphscene::hitRegionAt(local);
        if (region == nodegraphscene::NodeHitRegion::LeftCap) cap = 1;
        else if (region == nodegraphscene::NodeHitRegion::RightCap) cap = 2;
    }
    const int edgeIndex = socketNodeId == 0 && cap == 0 ? edgeIndexAt(position) : -1;
    if (nodeId != hoveredNodeId || cap != hoveredCap ||
        socketNodeId != hoveredSocketNodeId || socketId != hoveredSocketId ||
        socketOutput != hoveredSocketOutput || socketCompatible != hoveredSocketCompatible ||
        edgeIndex != hoveredEdgeIndex) {
        hoveredNodeId = nodeId;
        hoveredCap = cap;
        hoveredSocketNodeId = socketNodeId;
        hoveredSocketId = socketId;
        hoveredSocketOutput = socketOutput;
        hoveredSocketCompatible = socketCompatible;
        hoveredEdgeIndex = edgeIndex;
        setCursor(QCursor(cap != 0 || socketNodeId != 0 || edgeIndex >= 0
                              ? Qt::PointingHandCursor : Qt::ArrowCursor));
        requestRender();
    }
    updateSimulationRingAnimation();
}

bool NodeGraphCanvasItem::socketTypesCompatible(const Socket& source, const Socket& target) {
    return NodeGraphValidator::socketTypesAccept(
        source.valueType,
        source.acceptedValueTypes,
        target.valueType,
        target.acceptedValueTypes);
}

void NodeGraphCanvasItem::hoverMoveEvent(QHoverEvent* event) {
    if (event) { updateHover(graphPosition(event->position())); event->accept(); }
}

void NodeGraphCanvasItem::hoverLeaveEvent(QHoverEvent* event) {
    hoveredNodeId = 0;
    hoveredCap = 0;
    hoveredSocketNodeId = 0;
    hoveredSocketId = 0;
    hoveredSocketOutput = false;
    hoveredSocketCompatible = true;
    hoveredEdgeIndex = -1;
    unsetCursor();
    updateSimulationRingAnimation();
    requestRender();
    if (event) event->accept();
}

void NodeGraphCanvasItem::mousePressEvent(QMouseEvent* event) {
    if (!event) return;
    forceActiveFocus();
    pressItemPosition = lastItemPosition = event->position();
    if (event->button() == Qt::MiddleButton) {
        interaction = Interaction::Pan;
        event->accept();
        return;
    }
    const QPointF graph = graphPosition(event->position());
    int nodeIndex = nodeIndexAt(graph);
    if (nodeIndex < 0) {
        for (int index = static_cast<int>(nodes.size()) - 1; index >= 0; --index) {
            if (socketIndexAt(nodes[index], false, event->position()) >= 0 ||
                socketIndexAt(nodes[index], true, event->position()) >= 0) {
                nodeIndex = index;
                break;
            }
        }
    }
    if (event->button() == Qt::LeftButton && event->modifiers().testFlag(Qt::ControlModifier)) {
        const int edgeIndex = edgeIndexAt(graph);
        if (edgeIndex >= 0 && graphModel) {
            graphModel->removeConnection(edges[edgeIndex].id);
            event->accept();
            return;
        }
    }
    if (event->button() == Qt::RightButton) {
        interaction = Interaction::EdgeCut;
        cutStart = cutEnd = graph;
        cutEdgeIds.clear();
        requestRender();
        event->accept();
        return;
    }
    if (event->button() != Qt::LeftButton || !graphModel) return;
    if (nodeIndex < 0) {
        interaction = Interaction::BoxSelect;
        selectionStart = graph;
        selectionEnd = graph;
        selectionAdditive = event->modifiers().testFlag(Qt::ShiftModifier) ||
                            event->modifiers().testFlag(Qt::ControlModifier);
        if (!selectionAdditive) {
            graphModel->setSelectedNodeId(0);
        }
        requestRender();
        event->accept();
        return;
    }
    Node& node = nodes[nodeIndex];
    int socketIndex = socketIndexAt(node, false, event->position());
    bool output = false;
    if (socketIndex < 0) { socketIndex = socketIndexAt(node, true, event->position()); output = true; }
    if (socketIndex >= 0) {
        interaction = Interaction::Connect;
        connectionEnd = event->position();
        unpluggedEdgeId = 0;
        unpluggedOriginalToNode = 0;
        unpluggedOriginalToSocket = 0;

        if (output) {
            interactionNodeId = node.id;
            interactionSocketId = node.outputs[socketIndex].id;
            connectionFromOutput = true;
        } else {
            const int inputSocketId = node.inputs[socketIndex].id;
            std::vector<const Edge*> incomingEdges;
            for (const Edge& edge : edges) {
                if (edge.toNode == node.id && edge.toSocket == inputSocketId) {
                    incomingEdges.push_back(&edge);
                }
            }

            if (!incomingEdges.empty()) {
                const Edge* edgeToUnplug = incomingEdges.back();
                if (incomingEdges.size() > 1) {
                    qreal bestDist = std::numeric_limits<qreal>::max();
                    for (const Edge* candidate : incomingEdges) {
                        const Node* from = findNode(candidate->fromNode);
                        if (!from) continue;
                        const QPainterPath path = nodegraphscene::buildEdgePath(
                            socketPositionById(*from, true, candidate->fromSocket),
                            socketPositionById(node, false, candidate->toSocket));
                        for (qreal t = 0.5; t <= 1.0; t += 0.05) {
                            const qreal d = QLineF(path.pointAtPercent(t), graph).length();
                            if (d < bestDist) {
                                bestDist = d;
                                edgeToUnplug = candidate;
                            }
                        }
                    }
                }

                interactionNodeId = edgeToUnplug->fromNode;
                interactionSocketId = edgeToUnplug->fromSocket;
                connectionFromOutput = true;
                unpluggedEdgeId = edgeToUnplug->id;
                unpluggedOriginalToNode = edgeToUnplug->toNode;
                unpluggedOriginalToSocket = edgeToUnplug->toSocket;
            } else {
                interactionNodeId = node.id;
                interactionSocketId = inputSocketId;
                connectionFromOutput = false;
            }
        }
        updateHover(graphPosition(event->position()));
    } else {
        const nodegraphscene::NodeHitRegion region = nodegraphscene::hitRegionAt(graph - QPointF(node.x, node.y));
        if (region == nodegraphscene::NodeHitRegion::LeftCap) graphModel->toggleNodeFrozen(node.id);
        else if (region == nodegraphscene::NodeHitRegion::RightCap) graphModel->toggleNodeDisplay(node.id);
        else {
            const int nodeId = node.id;
            const bool additive = event->modifiers().testFlag(Qt::ShiftModifier) ||
                                  event->modifiers().testFlag(Qt::ControlModifier);
            const bool wasSelected = graphModel->isNodeSelected(nodeId);
            if (additive || !wasSelected) {
                graphModel->setNodeSelected(nodeId, additive);
            }
            dragSelectionOrigins.clear();
            if (additive && wasSelected) {
                interaction = Interaction::None;
            } else {
                for (const Node& selectedNode : nodes) {
                    if (graphModel->isNodeSelected(selectedNode.id)) {
                        dragSelectionOrigins.emplace_back(selectedNode.id,
                            QPointF(selectedNode.x, selectedNode.y));
                    }
                }
                interaction = Interaction::MoveNode;
            }
            interactionNodeId = nodeId;
            if (graphModel->isNodeSelected(nodeId)) {
                emit nodeClickedByUser(nodeId);
            }
        }
    }
    requestRender();
    event->accept();
}

void NodeGraphCanvasItem::mouseMoveEvent(QMouseEvent* event) {
    if (!event) return;
    const QPointF delta = event->position() - lastItemPosition;
    lastItemPosition = event->position();
    if (interaction == Interaction::Pan) {
        pan += delta;
    } else if (interaction == Interaction::MoveNode) {
        const QPointF total = (event->position() - pressItemPosition) / zoomValue;
        for (const auto& [nodeId, origin] : dragSelectionOrigins) {
            if (Node* node = findNode(nodeId)) {
                node->x = origin.x() + total.x();
                node->y = origin.y() + total.y();
            }
        }
    } else if (interaction == Interaction::Connect) {
        connectionEnd = event->position();
        updateHover(graphPosition(event->position()));
    } else if (interaction == Interaction::BoxSelect) {
        selectionEnd = graphPosition(event->position());
    } else if (interaction == Interaction::EdgeCut) {
        cutEnd = graphPosition(event->position());
        updateCutEdges();
    } else {
        updateHover(graphPosition(event->position()));
    }
    requestRender();
    event->accept();
}

void NodeGraphCanvasItem::finishConnection(const QPointF& position) {
    const Node* source = findNode(interactionNodeId);
    if (!source) return;
    int targetNode = 0;
    int targetSocket = 0;
    qreal best = 11.0;
    const Socket* sourceSocket = nullptr;
    const auto& sourceSockets = connectionFromOutput ? source->outputs : source->inputs;
    for (const Socket& socket : sourceSockets) {
        if (socket.id == interactionSocketId) { sourceSocket = &socket; break; }
    }
    if (!sourceSocket) return;
    for (const Node& node : nodes) {
        const auto& sockets = connectionFromOutput ? node.inputs : node.outputs;
        for (int index = 0; index < static_cast<int>(sockets.size()); ++index) {
            if (!socketTypesCompatible(*sourceSocket, sockets[index])) continue;
            if (node.id == source->id) continue;
            bool alreadyConnected = false;
            for (const Edge& edge : edges) {
                if (edge.id == unpluggedEdgeId) continue;
                const bool sameDirection = connectionFromOutput &&
                    edge.fromNode == source->id && edge.fromSocket == interactionSocketId &&
                    edge.toNode == node.id && edge.toSocket == sockets[index].id;
                const bool reverseDirection = !connectionFromOutput &&
                    edge.fromNode == node.id && edge.fromSocket == sockets[index].id &&
                    edge.toNode == source->id && edge.toSocket == interactionSocketId;
                alreadyConnected = sameDirection || reverseDirection;
                if (alreadyConnected) break;
            }
            if (alreadyConnected) continue;
            const qreal distance = QLineF(itemPosition(socketPosition(node, !connectionFromOutput, index)), position).length();
            if (distance < best) { best = distance; targetNode = node.id; targetSocket = sockets[index].id; }
        }
    }
    if (unpluggedEdgeId > 0 && graphModel) {
        if (targetNode > 0) {
            if (targetNode == unpluggedOriginalToNode && targetSocket == unpluggedOriginalToSocket) {
                // Dropped back onto the original socket: keep connection intact
            } else {
                // Re-routed to a different compatible socket
                graphModel->removeConnection(unpluggedEdgeId);
                if (connectionFromOutput) graphModel->connectSockets(source->id, interactionSocketId, targetNode, targetSocket);
                else graphModel->connectSockets(targetNode, targetSocket, source->id, interactionSocketId);
            }
        } else {
            // Dropped in empty space: if user dragged away from original socket, disconnect it
            const qreal dragDistance = QLineF(pressItemPosition, position).length();
            if (dragDistance > 6.0) {
                graphModel->removeConnection(unpluggedEdgeId);
            }
        }
    } else if (targetNode > 0 && graphModel) {
        if (connectionFromOutput) graphModel->connectSockets(source->id, interactionSocketId, targetNode, targetSocket);
        else graphModel->connectSockets(targetNode, targetSocket, source->id, interactionSocketId);
    }
}

void NodeGraphCanvasItem::mouseReleaseEvent(QMouseEvent* event) {
    if (!event) return;
    if (interaction == Interaction::EdgeCut) {
        cutEnd = graphPosition(event->position());
        updateCutEdges();
        if (QLineF(pressItemPosition, event->position()).length() <= 6.0) {
            const Node* node = findNode(nodeIndexAt(cutStart));
            if (node) emit nodeMenuRequested(node->id);
            else emit createMenuRequested(cutStart.x(), cutStart.y());
        } else if (graphModel) {
            for (int edgeId : cutEdgeIds) graphModel->removeConnection(edgeId);
        }
    } else if (interaction == Interaction::MoveNode) {
        for (const auto& selection : dragSelectionOrigins) {
            if (const Node* node = findNode(selection.first)) graphModel->moveNode(node->id, node->x, node->y);
        }
    } else if (interaction == Interaction::Connect) {
        finishConnection(event->position());
    } else if (interaction == Interaction::BoxSelect && graphModel) {
        const QRectF selection = QRectF(selectionStart, selectionEnd).normalized();
        std::vector<int> selectedNodeIds;
        for (const Node& node : nodes) {
            const QRectF nodeRect(node.x, node.y, nodegraphscene::nodeWidth, nodegraphscene::nodeHeight);
            if (selection.intersects(nodeRect) &&
                (!selectionAdditive || !graphModel->isNodeSelected(node.id))) {
                selectedNodeIds.push_back(node.id);
            }
        }
        if (selectedNodeIds.empty()) {
            if (!selectionAdditive) graphModel->setSelectedNodeId(0);
        } else {
            bool additive = selectionAdditive;
            for (int nodeId : selectedNodeIds) {
                graphModel->setNodeSelected(nodeId, additive);
                additive = true;
            }
        }
    }
    interaction = Interaction::None;
    selectionAdditive = false;
    dragSelectionOrigins.clear();
    interactionNodeId = 0;
    interactionSocketId = 0;
    unpluggedEdgeId = 0;
    unpluggedOriginalToNode = 0;
    unpluggedOriginalToSocket = 0;
    cutEdgeIds.clear();
    requestRender();
    event->accept();
}

void NodeGraphCanvasItem::wheelEvent(QWheelEvent* event) {
    if (!event || event->angleDelta().y() == 0) return;
    const QPointF before = graphPosition(event->position());
    zoomValue = std::clamp(zoomValue * (event->angleDelta().y() > 0 ? 1.1 : 1.0 / 1.1), 0.35, 1.8);
    pan = event->position() - before * zoomValue;
    requestRender();
    event->accept();
}

void NodeGraphCanvasItem::keyPressEvent(QKeyEvent* event) {
    if (!event || !graphModel) return;
    if (event->key() == Qt::Key_Escape && (interaction == Interaction::Connect || interaction == Interaction::EdgeCut)) {
        interaction = Interaction::None;
        interactionNodeId = 0;
        interactionSocketId = 0;
        unpluggedEdgeId = 0;
        unpluggedOriginalToNode = 0;
        unpluggedOriginalToSocket = 0;
        cutEdgeIds.clear();
        requestRender();
        event->accept();
        return;
    }
    if (event->key() == Qt::Key_Delete) graphModel->removeSelectedNodes();
    else if (event->matches(QKeySequence::Copy)) graphModel->copySelectedNodes();
    else if (event->matches(QKeySequence::Paste)) graphModel->pasteCopiedNodes();
    else { QQuickPaintedItem::keyPressEvent(event); return; }
    event->accept();
}

void NodeGraphCanvasItem::paint(QPainter* painter) {
    if (!painter) return;
    painter->setRenderHint(QPainter::Antialiasing, true);
    painter->setRenderHint(QPainter::TextAntialiasing, true);
    painter->setRenderHint(QPainter::SmoothPixmapTransform, true);
    painter->setRenderHint(QPainter::LosslessImageRendering, true);
    painter->setCompositionMode(QPainter::CompositionMode_SourceOver);
    painter->translate(pan);
    painter->scale(zoomValue, zoomValue);

    const QRectF visibleGraph = QRectF(
        graphPosition(QPointF(0.0, 0.0)),
        graphPosition(QPointF(width(), height()))).normalized();

    const QRectF frameRect = nodegraphscene::outerFrameRect();
    const qreal highlightMargin = frameRect.width() + nodegraphscene::simulationRingPadding * 2.0 +
        nodegraphscene::simulationRingWidth * 2.0;
    for (const Node& node : nodes) {
        if (!isSimulationNode(node)) {
            continue;
        }
        const QRectF bounds(node.x - highlightMargin, node.y - highlightMargin, highlightMargin * 2.0, highlightMargin * 2.0);
        if (visibleGraph.intersects(bounds)) {
            paintSimulationHighlight(*painter, node);
        }
    }

    for (int edgeIndex = 0; edgeIndex < static_cast<int>(edges.size()); ++edgeIndex) {
        const Edge& edge = edges[edgeIndex];
        if (edge.id == unpluggedEdgeId) continue;
        const Node* from = findNode(edge.fromNode);
        const Node* to = findNode(edge.toNode);
        if (!from || !to) continue;
        const QPointF start = socketPositionById(*from, true, edge.fromSocket);
        const QPointF end = socketPositionById(*to, false, edge.toSocket);
        const qreal coarseMargin = nodegraphscene::edgeMaxTangent + nodegraphscene::edgeDefaultWidth * 2.0;
        const QRectF coarseBounds = QRectF(start, end).normalized().adjusted(
            -coarseMargin, -coarseMargin, coarseMargin, coarseMargin);
        if (!coarseBounds.intersects(visibleGraph)) {
            continue;
        }
        const QPainterPath path = nodegraphscene::buildEdgePath(start, end);
        if (!path.boundingRect().adjusted(-8.0, -8.0, 8.0, 8.0).intersects(visibleGraph)) {
            continue;
        }
        const bool cut = std::find(cutEdgeIds.cbegin(), cutEdgeIds.cend(), edge.id) != cutEdgeIds.cend();
        const bool hovered = edgeIndex == hoveredEdgeIndex;
        QColor color = cut
            ? nodegraphscene::edgeCutColor()
            : nodegraphscene::valueTypeColor(static_cast<NodeGraphValueType>(edge.valueType)).lighter(135);
        if (hovered && !cut) color = color.lighter(nodegraphscene::edgeHoverLightenFactor);
        QPen pen(color, hovered || cut ? nodegraphscene::edgeHoveredWidth : nodegraphscene::edgeDefaultWidth,
                 Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin);
        painter->setPen(pen);
        painter->setBrush(Qt::NoBrush);
        painter->drawPath(path);
    }

    if (interaction == Interaction::Connect) {
        if (const Node* source = findNode(interactionNodeId)) {
            const QPointF start = socketPositionById(*source, connectionFromOutput, interactionSocketId);
            const QPointF end = graphPosition(connectionEnd);
            const auto& sourceSockets = connectionFromOutput ? source->outputs : source->inputs;
            const Socket* sourceSocket = nullptr;
            for (const Socket& socket : sourceSockets) {
                if (socket.id == interactionSocketId) {
                    sourceSocket = &socket;
                    break;
                }
            }
            QColor previewColor = nodegraphscene::dragPreviewColor();
            if (sourceSocket && sourceSocket->valueType != NodeGraphValueType::None) {
                previewColor = nodegraphscene::valueTypeColor(sourceSocket->valueType).lighter(135);
            }
            QPen pen(previewColor, nodegraphscene::edgeDefaultWidth,
                     Qt::DashLine, Qt::RoundCap, Qt::RoundJoin);
            painter->setPen(pen);
            painter->setBrush(Qt::NoBrush);
            painter->drawPath(nodegraphscene::buildEdgePath(
                start, end,
                connectionFromOutput ? NodeGraphSocketDirection::Output : NodeGraphSocketDirection::Input,
                connectionFromOutput ? NodeGraphSocketDirection::Input : NodeGraphSocketDirection::Output));
        }
    }

    if (interaction == Interaction::BoxSelect) {
        const QRectF selection = QRectF(selectionStart, selectionEnd).normalized();
        painter->setPen(QPen(nodegraphscene::selectedBorderColor(), 1.0, Qt::SolidLine));
        painter->setBrush(QColor(94, 124, 255, 45));
        painter->drawRect(selection);
    }

    const qreal cacheMargin = 16.0;
    const QRectF frame = nodegraphscene::outerFrameRect();
    for (const Node& node : nodes) {
        const QRectF nodeBounds(
            node.x + frame.left() - cacheMargin,
            node.y + frame.top() - cacheMargin,
            frame.width() + cacheMargin * 2.0,
            frame.height() + cacheMargin * 2.0);
        if (!visibleGraph.intersects(nodeBounds)) continue;

        const quint64 key = nodePaintKey(node);
        auto spriteIt = nodeSpriteCache.find(node.id);
        if (spriteIt == nodeSpriteCache.end() || spriteIt->key != key) {
            CachedNodeSprite sprite;
            sprite.key = key;
            sprite.image = renderNodeImage(node);
            spriteIt = nodeSpriteCache.insert(node.id, std::move(sprite));
        }
        if (spriteIt != nodeSpriteCache.end()) {
            painter->drawImage(nodeBounds, spriteIt->image);
        }

        const QString title = node.title.isEmpty() ? node.typeId : node.title;
        QFont titleFont = ui::UiTypography::font(ui::TextRole::NodeTitle);
        painter->setFont(titleFont);
        painter->setPen(nodegraphscene::titleColor());
        const QFontMetricsF metrics(titleFont);
        const QRectF titleBounds = metrics.boundingRect(title);
        const QPointF titlePosition = nodegraphscene::titlePosition(titleBounds);
        painter->drawText(QPointF(node.x + titlePosition.x(), node.y + titlePosition.y() + metrics.ascent()), title);
    }

    if (interaction == Interaction::EdgeCut) {
        painter->setPen(QPen(nodegraphscene::edgeCutColor(), nodegraphscene::edgeCutWidth,
                             Qt::SolidLine, Qt::RoundCap, Qt::RoundJoin));
        painter->setBrush(Qt::NoBrush);
        painter->drawLine(cutStart, cutEnd);
    }
}

void NodeGraphCanvasItem::paintNodeContent(QPainter& painter, const Node& node) const {
    painter.save();
    const QRectF shellRect = nodegraphscene::outerFrameRect();
    const QRectF centerRect = nodegraphscene::centerPanelRect();
    QPainterPath shellPath;
    shellPath.addRoundedRect(shellRect, nodegraphscene::roundCorners, nodegraphscene::roundCorners);

    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(0, 0, 0, nodegraphscene::nodeShadowAlpha));
    painter.drawRoundedRect(
        shellRect.translated(nodegraphscene::nodeShadowOffsetX, nodegraphscene::nodeShadowOffsetY),
        nodegraphscene::roundCorners, nodegraphscene::roundCorners);

    painter.setPen(Qt::NoPen);
    painter.setBrush(nodegraphscene::nodeShellColor());
    painter.drawPath(shellPath);
    painter.save();
    painter.setClipPath(shellPath);
    paintGraphCap(painter, nodegraphscene::leftCapPath(),
                  nodegraphscene::frozenCapActiveColor(), nodegraphscene::frozenCapInactiveColor(),
                  node.frozen, node.id == hoveredNodeId && hoveredCap == 1);
    paintGraphCap(painter, nodegraphscene::rightCapPath(),
                  nodegraphscene::displayCapActiveColor(), nodegraphscene::displayCapInactiveColor(),
                  node.displayEnabled, node.id == hoveredNodeId && hoveredCap == 2);
    QLinearGradient centerGradient(centerRect.topLeft(), centerRect.bottomLeft());
    centerGradient.setColorAt(0.0, nodegraphscene::nodeCenterFillColor());
    centerGradient.setColorAt(1.0, nodegraphscene::nodeCenterFillColor().darker(nodegraphscene::centerGradientDarken));
    painter.setPen(Qt::NoPen);
    painter.setBrush(centerGradient);
    painter.drawPath(nodegraphscene::centerPanelPath());
    painter.setPen(QPen(nodegraphscene::nodeShellOutlineColor(), nodegraphscene::capBorderWidth));
    painter.drawLine(QLineF(centerRect.topLeft(), centerRect.bottomLeft()));
    painter.drawLine(QLineF(centerRect.topRight(), centerRect.bottomRight()));
    painter.restore();

    painter.setBrush(Qt::NoBrush);
    painter.setPen(QPen(node.selected ? nodegraphscene::selectedBorderColor() : nodegraphscene::nodeShellOutlineColor(),
                        node.selected ? nodegraphscene::selectedBorderWidth : nodegraphscene::nodeOuterBorderWidth));
    painter.drawPath(shellPath);

    if (!node.icon.isNull()) {
        const QRectF bounds = nodegraphscene::iconRect();
        const QSizeF sourceSize = node.icon.size();
        const qreal scale = std::min(bounds.width() / sourceSize.width(), bounds.height() / sourceSize.height());
        const QSizeF size(sourceSize.width() * scale, sourceSize.height() * scale);
        const QRectF target(bounds.center().x() - size.width() * 0.5,
                            bounds.center().y() - size.height() * 0.5,
                            size.width(), size.height());
        painter.drawImage(target, node.icon);
    }

    const auto paintSockets = [this, &painter, &node](bool output) {
        const auto& sockets = output ? node.outputs : node.inputs;
        for (int index = 0; index < static_cast<int>(sockets.size()); ++index) {
            const QPointF center = output
                ? nodegraphscene::outputSocketPosition(static_cast<std::size_t>(index), sockets.size())
                : nodegraphscene::inputSocketPosition(static_cast<std::size_t>(index), sockets.size());
            const bool hovered = node.id == hoveredSocketNodeId &&
                sockets[index].id == hoveredSocketId && output == hoveredSocketOutput;
            QColor fill = nodegraphscene::valueTypeColor(sockets[index].valueType);
            if (output && isSimulationNode(node)) {
                fill = nodegraphscene::valueTypeColor(NodeGraphValueType::Simulation);
            }
            if (hovered) fill = hoveredSocketCompatible ? fill.lighter(nodegraphscene::edgeHoverLightenFactor) : QColor(220, 75, 75);
            painter.setPen(QPen(hovered ? (hoveredSocketCompatible ? nodegraphscene::titleColor() : QColor(255, 120, 120)) : nodegraphscene::socketBorderColor(),
                                hovered ? nodegraphscene::socketHoveredBorderWidth : nodegraphscene::socketBorderWidth));
            painter.setBrush(fill);
            const qreal radius = hovered ? nodegraphscene::socketHoveredRadius : nodegraphscene::socketRadius;
            painter.drawEllipse(center, radius, radius);
        }
    };
    paintSockets(false);
    paintSockets(true);
    painter.restore();
}

static qreal nodeImageScale(qreal zoom, qreal deviceScale) {
    const qreal requested = std::max(0.01, zoom * deviceScale);
    return std::clamp(std::round(requested / 0.1) * 0.1, 0.1, 8.0);
}

QImage NodeGraphCanvasItem::renderNodeImage(const Node& node) const {
    const qreal deviceScale = window() ? window()->devicePixelRatio() : 1.0;
    const qreal pixelScale = nodeImageScale(zoomValue, deviceScale);
    constexpr qreal margin = 16.0;
    const QRectF frame = nodegraphscene::outerFrameRect();
    const QSize pixelSize(
        std::max(1, static_cast<int>(std::ceil((frame.width() + margin * 2.0) * pixelScale))),
        std::max(1, static_cast<int>(std::ceil((frame.height() + margin * 2.0) * pixelScale))));

    QImage image(pixelSize, QImage::Format_ARGB32_Premultiplied);
    image.fill(Qt::transparent);
    QPainter painter(&image);
    painter.setRenderHint(QPainter::Antialiasing, true);
    painter.setRenderHint(QPainter::TextAntialiasing, true);
    painter.setRenderHint(QPainter::SmoothPixmapTransform, true);
    painter.setRenderHint(QPainter::LosslessImageRendering, true);
    painter.setCompositionMode(QPainter::CompositionMode_SourceOver);
    painter.scale(pixelScale, pixelScale);
    painter.translate(margin - frame.left(), margin - frame.top());
    paintNodeContent(painter, node);
    painter.end();
    return image;
}

quint64 NodeGraphCanvasItem::nodePaintKey(const Node& node) const {
    quint64 key = 1469598103934665603ull;
    const auto mix = [&key](quint64 value) {
        key ^= value;
        key *= 1099511628211ull;
    };

    const qreal deviceScale = window() ? window()->devicePixelRatio() : 1.0;
    mix(static_cast<quint64>(std::llround(nodeImageScale(zoomValue, deviceScale) * 100.0)));
    mix(static_cast<quint64>(qHash(node.title)));
    mix(static_cast<quint64>(qHash(node.typeId)));
    mix(static_cast<quint64>(node.icon.cacheKey()));
    mix(node.displayEnabled ? 1u : 0u);
    mix(node.frozen ? 1u : 0u);
    mix(node.selected ? 1u : 0u);
    mix(node.id == hoveredNodeId ? static_cast<quint64>(hoveredCap + 1) : 0u);
    if (node.id == hoveredSocketNodeId) {
        mix(static_cast<quint64>(hoveredSocketId + 1));
        mix(hoveredSocketOutput ? 1u : 0u);
        mix(hoveredSocketCompatible ? 1u : 0u);
    } else {
        mix(0u);
    }

    for (const Socket& socket : node.inputs) {
        mix(static_cast<quint64>(socket.id));
        mix(static_cast<quint64>(socket.valueType));
        mix(static_cast<quint64>(nodegraphscene::valueTypeColor(socket.valueType).rgba()));
    }
    for (const Socket& socket : node.outputs) {
        mix(static_cast<quint64>(socket.id));
        mix(static_cast<quint64>(socket.valueType));
        mix(static_cast<quint64>(nodegraphscene::valueTypeColor(socket.valueType).rgba()));
    }

    mix(static_cast<quint64>(nodegraphscene::nodeShellColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::nodeCenterFillColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::nodeShellOutlineColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::selectedBorderColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::titleColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::socketBorderColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::frozenCapActiveColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::frozenCapInactiveColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::displayCapActiveColor().rgba()));
    mix(static_cast<quint64>(nodegraphscene::displayCapInactiveColor().rgba()));
    return key;
}