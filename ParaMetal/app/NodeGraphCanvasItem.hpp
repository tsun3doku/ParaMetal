#pragma once

#include "NodeGraphUiModel.hpp"
#include "nodegraph/NodeGraphTypes.hpp"

#include <QtCore/QElapsedTimer>
#include <QtCore/QHash>
#include <QtGui/QColor>
#include <QtQuick/QQuickPaintedItem>
#include <QtGui/QImage>

#include <cstdint>
#include <utility>
#include <vector>

class QHoverEvent;
class QKeyEvent;
class QMouseEvent;
class QPainter;
class QWheelEvent;

class NodeGraphCanvasItem : public QQuickPaintedItem {
    Q_OBJECT
    Q_PROPERTY(NodeGraphUiModel* model READ model WRITE setModel NOTIFY modelChanged)

public:
    explicit NodeGraphCanvasItem(QQuickItem* parent = nullptr);

    NodeGraphUiModel* model() const;
    void setModel(NodeGraphUiModel* model);

signals:
    void modelChanged();
    void createMenuRequested(qreal graphX, qreal graphY);
    void nodeMenuRequested(int nodeId);
    void nodeClickedByUser(int nodeId);

protected:
    void paint(QPainter* painter) override;
    void geometryChange(const QRectF& newGeometry, const QRectF& oldGeometry) override;
    void hoverMoveEvent(QHoverEvent* event) override;
    void hoverLeaveEvent(QHoverEvent* event) override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void mouseReleaseEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;
    void keyPressEvent(QKeyEvent* event) override;

private:
    struct Socket {
        int id = 0;
        NodeGraphValueType valueType = NodeGraphValueType::None;
        std::vector<NodeGraphValueType> acceptedValueTypes;
    };

    struct Node {
        int id = 0;
        QString title;
        QString typeId;
        QImage icon;
        qreal x = 0.0;
        qreal y = 0.0;
        std::vector<Socket> inputs;
        std::vector<Socket> outputs;
        bool displayEnabled = false;
        bool frozen = false;
        bool selected = false;
    };

    struct Edge {
        int id = 0;
        int fromNode = 0;
        int fromSocket = 0;
        int toNode = 0;
        int toSocket = 0;
        int valueType = 0;
    };

    struct CachedNodeSprite {
        quint64 key = 0;
        QImage image;
    };

    enum class Interaction : uint8_t {
        None,
        Pan,
        MoveNode,
        Connect,
        BoxSelect,
        EdgeCut
    };

    void refreshModel();
    void requestRender();
    QPointF graphPosition(const QPointF& itemPosition) const;
    QPointF itemPosition(const QPointF& graphPosition) const;
    int nodeIndexAt(const QPointF& graphPosition) const;
    int socketIndexAt(const Node& node, bool output, const QPointF& itemPosition) const;
    QPointF socketPosition(const Node& node, bool output, int index) const;
    QPointF socketPositionById(const Node& node, bool output, int socketId) const;
    const Node* findNode(int nodeId) const;
    Node* findNode(int nodeId);
    void updateHover(const QPointF& graphPosition);
    static bool isSimulationNode(const Node& node);
    void paintSimulationHighlight(QPainter& painter, const Node& node) const;
    void paintNodeContent(QPainter& painter, const Node& node) const;
    QImage renderNodeImage(const Node& node) const;
    quint64 nodePaintKey(const Node& node) const;
    const QImage& simulationRingImage(const QColor& ringColor) const;
    qreal simulationRingImageScale() const;
    void updateSimulationRingAnimation();
    void onSimulationRingFrame();
    void setSimulationRingFrameHook(bool enabled);
    static bool socketTypesCompatible(const Socket& source, const Socket& target);
    int edgeIndexAt(const QPointF& graphPosition) const;
    void finishConnection(const QPointF& itemPosition);
    void updateCutEdges();

    NodeGraphUiModel* graphModel = nullptr;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    qreal zoomValue = 0.54;
    QPointF pan;
    bool panInitialized = false;
    Interaction interaction = Interaction::None;
    QPointF pressItemPosition;
    QPointF lastItemPosition;
    std::vector<std::pair<int, QPointF>> dragSelectionOrigins;
    int interactionNodeId = 0;
    int interactionSocketId = 0;
    bool connectionFromOutput = false;
    QPointF connectionEnd;
    int unpluggedEdgeId = 0;
    int unpluggedOriginalToNode = 0;
    int unpluggedOriginalToSocket = 0;
    QPointF selectionStart;
    QPointF selectionEnd;
    bool selectionAdditive = false;
    QPointF cutStart;
    QPointF cutEnd;
    std::vector<int> cutEdgeIds;
    int hoveredNodeId = 0;
    int hoveredCap = 0;
    int hoveredSocketNodeId = 0;
    int hoveredSocketId = 0;
    bool hoveredSocketOutput = false;
    bool hoveredSocketCompatible = true;
    int hoveredEdgeIndex = -1;
    QElapsedTimer simulationRingClock;
    qreal simulationRingAngle = 0.0;
    qreal simulationRingSnapFrom = 0.0;
    qreal simulationRingSnapElapsedMs = 0.0;
    int simulationRingNodeId = 0;
    bool simulationRingSpinning = false;
    bool simulationRingSnapping = false;
    bool simulationRingFrameHooked = false;
    mutable QHash<quint64, QImage> simulationRingImageCache;
    QHash<int, CachedNodeSprite> nodeSpriteCache;
    QHash<int, int> nodeIndexById;
};
