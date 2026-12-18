#pragma once

#include "UiRuntimeTypes.hpp"
#include "nodegraph/NodeGraphState.hpp"
#include "nodegraph/NodeGraphEditor.hpp"
#include "nodegraph/NodeWriteParams.hpp"

#include <QAbstractListModel>
#include <QStringList>
#include <QVariantList>
#include <QVariantMap>

#include <cstdint>
#include <vector>

class NodeGraphUiModel final : public QAbstractListModel {
    Q_OBJECT
    Q_PROPERTY(QVariantList edges READ edges NOTIFY edgesChanged)
    Q_PROPERTY(QVariantList nodeCategories READ nodeCategories NOTIFY nodeCategoriesChanged)
    Q_PROPERTY(int selectedNodeId READ selectedNodeId WRITE setSelectedNodeId NOTIFY selectedNodeChanged)
    Q_PROPERTY(QVariantList serialPorts READ serialPorts NOTIFY serialPortsChanged)
    Q_PROPERTY(bool probePickingActive READ isProbePickingActive NOTIFY probePickingActiveChanged)
    Q_PROPERTY(bool boundaryFaceSelectionActive READ isBoundaryFaceSelectionActive NOTIFY boundaryFaceSelectionActiveChanged)

public:
    bool isProbePickingActive() const { return m_probePickingActive; }
    bool isBoundaryFaceSelectionActive() const { return boundaryFaceSelectionActive; }
    enum Role {
        NodeIdRole = Qt::UserRole + 1,
        TitleRole,
        TypeRole,
        NodeXRole,
        NodeYRole,
        InputsRole,
        OutputsRole,
        DisplayEnabledRole,
        FrozenRole,
        SelectedRole
    };
    Q_ENUM(Role)

    explicit NodeGraphUiModel(QObject* parent = nullptr);
    ~NodeGraphUiModel() override;

    int rowCount(const QModelIndex& parent = QModelIndex()) const override;
    QVariant data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

    QVariantList edges() const;
    QVariantList nodeCategories() const;
    int selectedNodeId() const;
    bool isNodeSelected(int nodeId) const;
    QVariantList serialPorts() const;

    void setRuntimeSelectedNodeId(int nodeId);
    void applyViewportSelection(
        qulonglong graphInstanceId,
        NodeGraphNodeId nodeId,
        qulonglong nodeInstanceId,
        bool additive);
    bool triggerPrimaryNodeAction();

    WriteProductSelection currentWriteSelection(int nodeId) const;
    void setWriteSelection(int nodeId, const WriteProductSelection& selection);
    uint64_t graphRevision() const;

public slots:
    void initializeGraph(const NodeGraphState& state, const std::vector<NodeTypeDefinition>& definitions);
    void replaceGraphState(const NodeGraphState& state);
    void applyDelta(const NodeGraphDelta& delta);
    void handleNodesPasted(const std::vector<NodeGraphNodeId>& nodeIds);

public:
    Q_INVOKABLE void moveNode(int nodeId, qreal x, qreal y);
    Q_INVOKABLE void setNodeTitle(int nodeId, const QString& title);
    Q_INVOKABLE void removeNode(int nodeId);
    Q_INVOKABLE void startProbePicking(int nodeId, int probeIndex = 0);
    Q_INVOKABLE void cancelProbePicking();
    Q_INVOKABLE void setBoundaryFaceSelectionActive(bool active);
    Q_INVOKABLE void triggerNodeAction(int nodeId, int actionId);
    Q_INVOKABLE void completeNodeAction();
    Q_INVOKABLE void cancelNodeAction();
    Q_INVOKABLE void clearNodeActionSelection();
    Q_INVOKABLE void removeSelectedNodes();
    Q_INVOKABLE void resetToDefaultGraph();
    Q_INVOKABLE int addNode(const QString& typeId, qreal x, qreal y);
    Q_INVOKABLE void toggleNodeDisplay(int nodeId);
    Q_INVOKABLE void toggleNodeFrozen(int nodeId);
    Q_INVOKABLE void setSelectedNodeId(int nodeId);
    Q_INVOKABLE void setNodeSelected(int nodeId, bool additive);
    Q_INVOKABLE void copySelectedNodes();
    Q_INVOKABLE void pasteCopiedNodes();
    Q_INVOKABLE bool connectSockets(int fromNode, int fromSocket, int toNode, int toSocket);
    Q_INVOKABLE void removeConnection(int edgeId);
    Q_INVOKABLE void setNodeParameterValue(int nodeId, int parameterId, const QVariant& value);
    Q_INVOKABLE void setHeatMaterialPreset(int nodeId, const QString& presetName);
    Q_INVOKABLE void refreshSerialPorts();
    Q_INVOKABLE void exportNode(int nodeId);
    Q_INVOKABLE QString nodeTitle(int nodeId) const;
    Q_INVOKABLE QString nodeType(int nodeId) const;
    Q_INVOKABLE QString nodeDescription(int nodeId) const;
    Q_INVOKABLE QVariantList nodeParameters(int nodeId) const;
    Q_INVOKABLE QVariantList nodeActions(int nodeId) const;
    Q_INVOKABLE bool containsNode(int nodeId) const;
    Q_INVOKABLE qulonglong graphInstanceId() const;
    Q_INVOKABLE QString nodeWriteFile(int nodeId) const;
    Q_INVOKABLE void selectExportProduct(int nodeId, const QVariantMap& row);
    Q_INVOKABLE void setExportProductFormat(int nodeId, const QString& format);
    Q_INVOKABLE void requestExportProducts(int nodeId);

signals:
    void edgesChanged();
    void nodeCategoriesChanged();
    void selectedNodeChanged();
    void selectionRequested(
        const std::vector<NodeGraphNodeId>& nodeIds,
        int primaryNodeId);
    void probePickingRequested(int nodeId, int probeIndex);
    void boundaryFaceEditingRequested(int nodeId, bool armed);
    void boundaryFaceSelectionActiveChanged();
    void nodeActionRequested(int nodeId, qulonglong nodeInstanceId, int actionId);
    void nodeActionCompleteRequested();
    void nodeActionCancelRequested();
    void nodeActionClearRequested();
    void probePickingActiveChanged();
    void serialPortsChanged();
    void resetRequested();
    void addNodeRequested(const QString& typeId, float x, float y);
    void removeNodeRequested(NodeGraphNodeId nodeId);
    void moveNodeRequested(NodeGraphNodeId nodeId, float x, float y);
    void setNodeTitleRequested(NodeGraphNodeId nodeId, const QString& title);
    void toggleNodeDisplayRequested(NodeGraphNodeId nodeId);
    void toggleNodeFrozenRequested(NodeGraphNodeId nodeId);
    void connectSocketsRequested(NodeGraphNodeId fromNode, NodeGraphSocketId fromSocket,
                                 NodeGraphNodeId toNode, NodeGraphSocketId toSocket);
    void removeConnectionRequested(NodeGraphEdgeId edgeId);
    void setParameterRequested(NodeGraphNodeId nodeId, const NodeGraphParamValue& parameter);
    void pasteRequested(const GraphPastePayload& payload);
    void exportRequested(int nodeId);
    void exportProductsRequested(int nodeId, qulonglong requestId, qulonglong graphRevision);
    void nodeDataChanged(int nodeId);
    void graphResetApplied();
    void graphTopologyChanged();
    void viewportSelectionRecorded(int nodeId);

private:
    QVariantList socketList(NodeGraphNodeId nodeId, const std::vector<NodeGraphSocket>& sockets) const;
    void refresh();
    void rebuildNodeCategories();
    void syncBoundaryFaceEditing(bool force);
    std::vector<NodeGraphNodeId> runtimeSelectionIds() const;
    void notifySelectionChanged(bool requestRuntimeSelection);

    uint64_t revision = UINT64_MAX;
    std::vector<NodeGraphNode> nodes;
    NodeGraphState graphState;
    QVariantList edgeItems;
    QVariantList categoryItems;
    std::vector<uint32_t> selectedIds;
    std::vector<NodeGraphEditor::CopiedNode> copiedNodes;
    std::vector<NodeGraphEditor::CopiedEdge> copiedEdges;
    std::vector<NodeTypeDefinition> typeDefinitions;
    int selectedId = 0;
    int boundaryEditingNode = 0;
    bool boundaryFaceSelectionActive = false;
    QVariantList serialPortItems;
    bool m_probePickingActive = false;
    uint64_t nextExportProductsRequestId = 1;
};
