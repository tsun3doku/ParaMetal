#include "NodeGraphInspectorModel.hpp"

#include "NodeGraphUiModel.hpp"

#include <algorithm>

namespace {
constexpr int kMaxHistoryEntries = 10;
}

NodeGraphInspectorModel::NodeGraphInspectorModel(NodeGraphUiModel* graphModel_,
                                                 QObject* parent)
    : QAbstractListModel(parent),
      graphModel(graphModel_) {
    if (!graphModel) return;
    connect(graphModel, &NodeGraphUiModel::graphResetApplied,
            this, &NodeGraphInspectorModel::onGraphResetApplied);
    connect(graphModel, &NodeGraphUiModel::nodeDataChanged,
            this, &NodeGraphInspectorModel::onNodeDataChanged);
    connect(graphModel, &NodeGraphUiModel::graphTopologyChanged,
            this, &NodeGraphInspectorModel::onGraphTopologyChanged);
    connect(graphModel, &NodeGraphUiModel::nodeActionRequested,
            this, [this](int nodeId, qulonglong, int) {
                onNodeActionRequested(nodeId);
            });
    connect(graphModel, &NodeGraphUiModel::exportProductsRequested,
            this, [this](int nodeId, qulonglong requestId, qulonglong graphRevision) {
                if (nodeId <= 0 || nodeId != m_activeNodeId) return;
                m_expectedExportNodeId = nodeId;
                m_expectedExportRequestId = requestId;
                m_expectedExportRevision = graphRevision;
            });
}

int NodeGraphInspectorModel::rowCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : m_recentNodeIds.size();
}

QVariant NodeGraphInspectorModel::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() < 0 ||
        index.row() >= m_recentNodeIds.size() || !graphModel) {
        return {};
    }
    const int nodeId = m_recentNodeIds[index.row()];
    switch (role) {
    case NodeIdRole: return nodeId;
    case TitleRole: return graphModel->nodeTitle(nodeId);
    case TypeIdRole: return graphModel->nodeType(nodeId);
    case ActiveRole: return nodeId == m_activeNodeId;
    default: return {};
    }
}

QHash<int, QByteArray> NodeGraphInspectorModel::roleNames() const {
    return {
        {NodeIdRole, "nodeId"},
        {TitleRole, "title"},
        {TypeIdRole, "typeId"},
        {ActiveRole, "active"}
    };
}

QString NodeGraphInspectorModel::activeTitle() const {
    return graphModel && m_activeNodeId > 0
        ? graphModel->nodeTitle(m_activeNodeId) : QString{};
}

QString NodeGraphInspectorModel::activeTypeId() const {
    return graphModel && m_activeNodeId > 0
        ? graphModel->nodeType(m_activeNodeId) : QString{};
}

QString NodeGraphInspectorModel::activeDescription() const {
    return graphModel ? graphModel->nodeDescription(m_activeNodeId) : QString{};
}

QVariantList NodeGraphInspectorModel::activeParameters() const {
    return graphModel && m_activeNodeId > 0
        ? graphModel->nodeParameters(m_activeNodeId) : QVariantList{};
}

QVariantList NodeGraphInspectorModel::activeActions() const {
    return graphModel && m_activeNodeId > 0
        ? graphModel->nodeActions(m_activeNodeId) : QVariantList{};
}

QStringList NodeGraphInspectorModel::activeExportProductLabels() const {
    QStringList labels;
    labels.reserve(m_activeExportProducts.size());
    for (const QVariant& value : m_activeExportProducts) {
        labels.push_back(value.toMap().value(QStringLiteral("displayLabel")).toString());
    }
    return labels;
}

int NodeGraphInspectorModel::activeExportProductIndex() const {
    if (!graphModel || m_activeNodeId <= 0) return -1;
    const WriteProductSelection selection = graphModel->currentWriteSelection(m_activeNodeId);
    if (selection.empty()) return -1;
    for (int i = 0; i < m_activeExportProducts.size(); ++i) {
        const QVariantMap row = m_activeExportProducts[i].toMap();
        if (row.value(QStringLiteral("producerNodeId")).toInt() == static_cast<int>(selection.producerNodeId) &&
            row.value(QStringLiteral("outputSocketId")).toInt() == static_cast<int>(selection.outputSocketId) &&
            row.value(QStringLiteral("productId")).toString() == QString::fromStdString(selection.productId)) {
            return i;
        }
    }
    return -1;
}

QVariantMap NodeGraphInspectorModel::selectedExportRow() const {
    const int index = activeExportProductIndex();
    return index >= 0 && index < m_activeExportProducts.size()
        ? m_activeExportProducts[index].toMap() : QVariantMap{};
}

QStringList NodeGraphInspectorModel::activeExportProductFormats() const {
    return selectedExportRow().value(QStringLiteral("supportedFormats")).toStringList();
}

QString NodeGraphInspectorModel::activeExportProductFormat() const {
    if (!graphModel || m_activeNodeId <= 0) return {};
    return QString::fromStdString(graphModel->currentWriteSelection(m_activeNodeId).format);
}

bool NodeGraphInspectorModel::activeExportProductAvailable() const {
    const QVariantMap row = selectedExportRow();
    return !row.isEmpty() && row.value(QStringLiteral("available")).toBool() &&
        activeExportProductFormats().contains(activeExportProductFormat());
}

QString NodeGraphInspectorModel::activeExportProductStatus() const {
    const QVariantMap row = selectedExportRow();
    return row.isEmpty() || row.value(QStringLiteral("available")).toBool()
        ? QString{} : row.value(QStringLiteral("unavailableReason")).toString();
}

QString NodeGraphInspectorModel::activeWriteFile() const {
    return graphModel && m_activeNodeId > 0
        ? graphModel->nodeWriteFile(m_activeNodeId) : QString{};
}

QVariantMap NodeGraphInspectorModel::activeExportProductRow(int index) const {
    return index >= 0 && index < m_activeExportProducts.size()
        ? m_activeExportProducts[index].toMap() : QVariantMap{};
}

void NodeGraphInspectorModel::recordUserSelection(int nodeId) {
    if (!graphModel || nodeId <= 0 || !graphModel->containsNode(nodeId)) return;
    if (!m_recentNodeIds.contains(nodeId)) {
        beginInsertRows(QModelIndex(), 0, 0);
        m_recentNodeIds.prepend(nodeId);
        endInsertRows();
        if (m_recentNodeIds.size() > kMaxHistoryEntries) {
            const int last = m_recentNodeIds.size() - 1;
            beginRemoveRows(QModelIndex(), last, last);
            m_recentNodeIds.removeLast();
            endRemoveRows();
        }
    }
    activateNode(nodeId);
}

void NodeGraphInspectorModel::activateNode(int nodeId) {
    if (!graphModel) return;
    if (nodeId < 0) nodeId = 0;
    if (nodeId > 0 && !graphModel->containsNode(nodeId)) return;
    if (nodeId == m_activeNodeId) return;

    const int oldNodeId = m_activeNodeId;
    m_activeNodeId = nodeId;
    notifyActiveRowsChanged(oldNodeId, nodeId);
    clearActiveRuntimeData();

    emit activeNodeChanged();
    emit activeDataChanged();
    emit activeStatusChanged();
    emit activeExportProductsChanged();
    emit inspectionTargetRequested(nodeId);

    if (nodeId > 0 && graphModel->nodeType(nodeId) == QStringLiteral("write")) {
        graphModel->requestExportProducts(nodeId);
    }
}

void NodeGraphInspectorModel::removeHistory(int nodeId) {
    const int row = m_recentNodeIds.indexOf(nodeId);
    if (row < 0) return;
    const bool wasActive = nodeId == m_activeNodeId;
    const int fallback = wasActive
        ? (m_recentNodeIds.size() > 1
            ? m_recentNodeIds[row == 0 ? 1 : 0]
            : 0)
        : m_activeNodeId;

    beginRemoveRows(QModelIndex(), row, row);
    m_recentNodeIds.removeAt(row);
    endRemoveRows();

    if (wasActive) {
        activateNode(fallback);
    }
}

void NodeGraphInspectorModel::clearHistory() {
    const int oldActive = m_activeNodeId;
    if (!m_recentNodeIds.isEmpty()) {
        beginResetModel();
        m_recentNodeIds.clear();
        endResetModel();
    }
    if (m_activeNodeId != 0) {
        activateNode(0);
    } else {
        clearActiveRuntimeData();
        emit activeDataChanged();
        emit activeStatusChanged();
        emit activeExportProductsChanged();
        if (oldActive != 0) emit inspectionTargetRequested(0);
    }
}

void NodeGraphInspectorModel::clearActiveRuntimeData() {
    m_activeInspection.clear();
    m_activeParameterChoices.clear();
    m_inspectionNodeId = 0;
    m_actionStatusText.clear();
    m_actionStatusSuccess = true;
    m_activeExportProducts.clear();
    m_exportProductsErrorText.clear();
    m_expectedExportNodeId = 0;
    m_expectedExportRequestId = 0;
    m_expectedExportRevision = 0;
}

void NodeGraphInspectorModel::notifyActiveRowsChanged(int oldNodeId, int newNodeId) {
    const int oldRow = m_recentNodeIds.indexOf(oldNodeId);
    const int newRow = m_recentNodeIds.indexOf(newNodeId);
    if (oldRow == newRow) {
        if (oldRow >= 0) {
            emit dataChanged(index(oldRow, 0), index(oldRow, 0), {ActiveRole});
        }
        return;
    }
    if (oldRow >= 0) {
        emit dataChanged(index(oldRow, 0), index(oldRow, 0), {ActiveRole});
    }
    if (newRow >= 0) {
        emit dataChanged(index(newRow, 0), index(newRow, 0), {ActiveRole});
    }
}

void NodeGraphInspectorModel::pruneInvalidHistory() {
    if (!graphModel) return;
    for (int i = m_recentNodeIds.size() - 1; i >= 0; --i) {
        if (graphModel->containsNode(m_recentNodeIds[i])) continue;
        beginRemoveRows(QModelIndex(), i, i);
        m_recentNodeIds.removeAt(i);
        endRemoveRows();
    }
    if (m_activeNodeId > 0 && !graphModel->containsNode(m_activeNodeId)) {
        const int fallback = m_recentNodeIds.isEmpty() ? 0 : m_recentNodeIds.front();
        activateNode(fallback);
    }
}

void NodeGraphInspectorModel::onGraphResetApplied() {
    clearHistory();
}

void NodeGraphInspectorModel::onNodeDataChanged(int nodeId) {
    pruneInvalidHistory();
    const int row = m_recentNodeIds.indexOf(nodeId);
    if (row >= 0) {
        emit dataChanged(index(row, 0), index(row, 0), {TitleRole, TypeIdRole});
    }
    if (nodeId > 0 && nodeId == m_activeNodeId && graphModel &&
        graphModel->containsNode(nodeId)) {
        emit activeDataChanged();
        emit activeExportProductsChanged();
    }
    relabelActiveExportProducts();
}

void NodeGraphInspectorModel::onGraphTopologyChanged() {
    if (!graphModel || m_activeNodeId <= 0) return;
    if (graphModel->nodeType(m_activeNodeId) == QStringLiteral("write")) {
        graphModel->requestExportProducts(m_activeNodeId);
    }
}

void NodeGraphInspectorModel::onNodeActionRequested(int nodeId) {
    if (nodeId <= 0 || nodeId != m_activeNodeId) return;
    if (m_actionStatusText.isEmpty() && m_actionStatusSuccess) return;
    m_actionStatusText.clear();
    m_actionStatusSuccess = true;
    emit activeStatusChanged();
}

void NodeGraphInspectorModel::applyNodeInspection(
    qulonglong graphInstanceId,
    int nodeId,
    const QVariantList& fields,
    const QVariantMap& parameterChoices) {
    if (!graphModel || graphInstanceId != graphModel->graphInstanceId() ||
        nodeId <= 0 || nodeId != m_activeNodeId ||
        !graphModel->containsNode(nodeId)) {
        return;
    }
    if (m_inspectionNodeId == nodeId &&
        m_activeInspection == fields &&
        m_activeParameterChoices == parameterChoices) {
        return;
    }
    m_inspectionNodeId = nodeId;
    m_activeInspection = fields;
    m_activeParameterChoices = parameterChoices;
    emit activeDataChanged();
}

void NodeGraphInspectorModel::applyNodeActionCompleted(
    int nodeId,
    bool success,
    const QString& error) {
    if (nodeId <= 0 || nodeId != m_activeNodeId) return;
    const QString status = success
        ? tr("Action applied.")
        : (error.isEmpty() ? tr("Node action failed.") : error);
    if (m_actionStatusText == status && m_actionStatusSuccess == success) return;
    m_actionStatusText = status;
    m_actionStatusSuccess = success;
    emit activeStatusChanged();
}

void NodeGraphInspectorModel::applyRuntimeParametersResult(
    int nodeId,
    bool success,
    const QString& error) {
    if (nodeId <= 0 || nodeId != m_activeNodeId) return;
    const QString status = success
        ? tr("Parameters accepted. Evaluating...")
        : (error.isEmpty() ? tr("Node update failed.") : error);
    if (m_actionStatusText == status && m_actionStatusSuccess == success) return;
    m_actionStatusText = status;
    m_actionStatusSuccess = success;
    emit activeStatusChanged();
}

void NodeGraphInspectorModel::applyExportProducts(
    int nodeId,
    qulonglong requestId,
    qulonglong graphRevision,
    const QVariantList& products,
    const QString& error) {
    if (!graphModel || nodeId <= 0 || nodeId != m_activeNodeId ||
        nodeId != m_expectedExportNodeId ||
        requestId != m_expectedExportRequestId ||
        graphRevision != m_expectedExportRevision) {
        return;
    }
    m_exportProductsErrorText = error;
    if (!error.isEmpty()) {
        emit activeExportProductsChanged();
        return;
    }
    m_activeExportProducts = products;
    assignExportProductLabels();

    if (graphModel->nodeType(m_activeNodeId) == QStringLiteral("write")) {
        WriteProductSelection selection = graphModel->currentWriteSelection(m_activeNodeId);
        if (!selection.empty()) {
            const QVariantMap row = selectedExportRow();
            if (row.isEmpty()) {
                graphModel->setWriteSelection(m_activeNodeId, WriteProductSelection{});
            } else if (!activeExportProductFormats().contains(activeExportProductFormat())) {
                selection.format = row.value(QStringLiteral("defaultFormat")).toString().toStdString();
                graphModel->setWriteSelection(m_activeNodeId, selection);
            }
        }
    }
    emit activeExportProductsChanged();
}

bool NodeGraphInspectorModel::assignExportProductLabels() {
    if (!graphModel) return false;
    QStringList used;
    bool changed = false;
    for (QVariant& value : m_activeExportProducts) {
        QVariantMap row = value.toMap();
        const QString title = graphModel->nodeTitle(
            row.value(QStringLiteral("labelNodeId")).toInt());
        const QString typeName = row.value(QStringLiteral("typeName")).toString();
        QString display = title.isEmpty() ? typeName
            : typeName.isEmpty() ? title : title + QStringLiteral(".") + typeName;
        if (used.contains(display)) {
            display += QStringLiteral(" (#%1)").arg(row.value(QStringLiteral("labelNodeId")).toInt());
        }
        if (used.contains(display)) {
            display = QStringLiteral("%1 (#%2:%3)").arg(title.isEmpty() ? typeName : title)
                .arg(row.value(QStringLiteral("producerNodeId")).toInt())
                .arg(row.value(QStringLiteral("outputSocketId")).toInt());
        }
        used.push_back(display);
        if (row.value(QStringLiteral("displayLabel")).toString() != display) {
            row.insert(QStringLiteral("displayLabel"), display);
            value = row;
            changed = true;
        }
    }
    return changed;
}

void NodeGraphInspectorModel::relabelActiveExportProducts() {
    if (m_activeExportProducts.isEmpty()) return;
    if (assignExportProductLabels()) emit activeExportProductsChanged();
}
