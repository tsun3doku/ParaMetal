#pragma once

#include "nodegraph/NodeWriteParams.hpp"

#include <QAbstractListModel>
#include <QStringList>
#include <QVariantList>
#include <QVariantMap>
#include <QVector>

#include <cstdint>

class NodeGraphUiModel;

class NodeGraphInspectorModel final : public QAbstractListModel {
    Q_OBJECT
    Q_PROPERTY(int activeNodeId READ activeNodeId NOTIFY activeNodeChanged)
    Q_PROPERTY(QString activeTitle READ activeTitle NOTIFY activeDataChanged)
    Q_PROPERTY(QString activeTypeId READ activeTypeId NOTIFY activeNodeChanged)
    Q_PROPERTY(QString activeDescription READ activeDescription NOTIFY activeNodeChanged)
    Q_PROPERTY(QVariantList activeParameters READ activeParameters NOTIFY activeDataChanged)
    Q_PROPERTY(QVariantList activeActions READ activeActions NOTIFY activeDataChanged)
    Q_PROPERTY(QVariantList activeInspection READ activeInspection NOTIFY activeDataChanged)
    Q_PROPERTY(QVariantMap activeParameterChoices READ activeParameterChoices NOTIFY activeDataChanged)
    Q_PROPERTY(QString activeActionStatus READ activeActionStatus NOTIFY activeStatusChanged)
    Q_PROPERTY(bool activeActionStatusSuccess READ activeActionStatusSuccess NOTIFY activeStatusChanged)
    Q_PROPERTY(QStringList activeExportProductLabels READ activeExportProductLabels NOTIFY activeExportProductsChanged)
    Q_PROPERTY(int activeExportProductIndex READ activeExportProductIndex NOTIFY activeExportProductsChanged)
    Q_PROPERTY(QStringList activeExportProductFormats READ activeExportProductFormats NOTIFY activeExportProductsChanged)
    Q_PROPERTY(QString activeExportProductFormat READ activeExportProductFormat NOTIFY activeExportProductsChanged)
    Q_PROPERTY(bool activeExportProductAvailable READ activeExportProductAvailable NOTIFY activeExportProductsChanged)
    Q_PROPERTY(QString activeExportProductStatus READ activeExportProductStatus NOTIFY activeExportProductsChanged)
    Q_PROPERTY(QString activeExportProductsError READ activeExportProductsError NOTIFY activeExportProductsChanged)
    Q_PROPERTY(QString activeWriteFile READ activeWriteFile NOTIFY activeDataChanged)

public:
    enum Role {
        NodeIdRole = Qt::UserRole + 1,
        TitleRole,
        TypeIdRole,
        ActiveRole
    };
    Q_ENUM(Role)

    explicit NodeGraphInspectorModel(NodeGraphUiModel* graphModel,
                                     QObject* parent = nullptr);

    int rowCount(const QModelIndex& parent = QModelIndex()) const override;
    QVariant data(const QModelIndex& index, int role) const override;
    QHash<int, QByteArray> roleNames() const override;

    int activeNodeId() const { return m_activeNodeId; }
    QString activeTitle() const;
    QString activeTypeId() const;
    QString activeDescription() const;
    QVariantList activeParameters() const;
    QVariantList activeActions() const;
    QVariantList activeInspection() const { return m_activeInspection; }
    QVariantMap activeParameterChoices() const { return m_activeParameterChoices; }
    QString activeActionStatus() const { return m_actionStatusText; }
    bool activeActionStatusSuccess() const { return m_actionStatusSuccess; }
    QStringList activeExportProductLabels() const;
    int activeExportProductIndex() const;
    QStringList activeExportProductFormats() const;
    QString activeExportProductFormat() const;
    bool activeExportProductAvailable() const;
    QString activeExportProductStatus() const;
    QString activeExportProductsError() const { return m_exportProductsErrorText; }
    QString activeWriteFile() const;

    Q_INVOKABLE void recordUserSelection(int nodeId);
    Q_INVOKABLE void activateNode(int nodeId);
    Q_INVOKABLE void removeHistory(int nodeId);
    Q_INVOKABLE void clearHistory();
    Q_INVOKABLE QVariantMap activeExportProductRow(int index) const;

public slots:
    void applyNodeInspection(qulonglong graphInstanceId, int nodeId,
                             const QVariantList& fields,
                             const QVariantMap& parameterChoices);
    void applyNodeActionCompleted(int nodeId, bool success, const QString& error);
    void applyRuntimeParametersResult(int nodeId, bool success, const QString& error);
    void applyExportProducts(int nodeId, qulonglong requestId, qulonglong graphRevision,
                             const QVariantList& products, const QString& error);

signals:
    void activeNodeChanged();
    void activeDataChanged();
    void activeStatusChanged();
    void activeExportProductsChanged();
    void inspectionTargetRequested(int nodeId);

private:
    void clearActiveRuntimeData();
    void notifyActiveRowsChanged(int oldNodeId, int newNodeId);
    void pruneInvalidHistory();
    void onGraphResetApplied();
    void onNodeDataChanged(int nodeId);
    void onGraphTopologyChanged();
    void onNodeActionRequested(int nodeId);
    QVariantMap selectedExportRow() const;
    bool assignExportProductLabels();
    void relabelActiveExportProducts();

    NodeGraphUiModel* graphModel = nullptr;
    QVector<int> m_recentNodeIds;
    int m_activeNodeId = 0;
    QVariantList m_activeInspection;
    QVariantMap m_activeParameterChoices;
    int m_inspectionNodeId = 0;
    QString m_actionStatusText;
    bool m_actionStatusSuccess = true;
    QVariantList m_activeExportProducts;
    QString m_exportProductsErrorText;
    int m_expectedExportNodeId = 0;
    uint64_t m_expectedExportRequestId = 0;
    uint64_t m_expectedExportRevision = 0;
};
