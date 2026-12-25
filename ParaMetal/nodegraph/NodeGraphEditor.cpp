#include "NodeGraphEditor.hpp"

#include "NodeGraphRegistry.hpp"
#include "NodeGraphUtils.hpp"
#include "NodeGraph.hpp"
#include "nodegraph/ui/scene/NodeGraphSceneUtils.hpp"

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

NodeGraphEditor::NodeGraphEditor(NodeGraph* graphPtr)
    : bridge(graphPtr) {
}

NodeGraphEditor::NodeGraphEditor(NodeGraph& graphRef)
    : bridge(&graphRef) {
}

void NodeGraphEditor::setGraph(NodeGraph* graphPtr) {
    bridge = graphPtr;
}

NodeGraphNodeId NodeGraphEditor::addNode(const NodeTypeId& typeId, const std::string& title, float x, float y) {
    if (!bridge) {
        return {};
    }

    return bridge->addNode(typeId, title, x, y);
}

bool NodeGraphEditor::removeNode(NodeGraphNodeId nodeId) {
    return bridge && bridge->removeNode(nodeId);
}

bool NodeGraphEditor::moveNode(NodeGraphNodeId nodeId, float x, float y) {
    return bridge && bridge->moveNode(nodeId, x, y);
}

bool NodeGraphEditor::setNodeTitle(NodeGraphNodeId nodeId, const std::string& title) {
    return bridge && bridge->setNodeTitle(nodeId, title);
}

bool NodeGraphEditor::toggleNodeFrozen(NodeGraphNodeId nodeId) {
    return bridge && bridge->toggleNodeFrozen(nodeId);
}

bool NodeGraphEditor::toggleNodeDisplay(NodeGraphNodeId nodeId) {
    return bridge && bridge->toggleNodeDisplay(nodeId);
}

bool NodeGraphEditor::setNodeParameter(NodeGraphNodeId nodeId, const NodeGraphParamValue& parameter) {
    return bridge && bridge->setNodeParameter(nodeId, parameter);
}

bool NodeGraphEditor::setNodeParameters(NodeGraphNodeId nodeId, const std::vector<NodeGraphParamValue>& parameters) {
    return bridge && bridge->setNodeParameters(nodeId, parameters);
}

bool NodeGraphEditor::connectSockets(
    NodeGraphNodeId fromNode,
    NodeGraphSocketId fromSocket,
    NodeGraphNodeId toNode,
    NodeGraphSocketId toSocket,
    std::string& errorMessage,
    bool replaceExistingInput) {
    if (!bridge) {
        errorMessage = "Bridge unavailable.";
        return false;
    }

    if (!bridge->connectSockets(fromNode, fromSocket, toNode, toSocket, errorMessage, replaceExistingInput)) {
        return false;
    }
    return true;
}

bool NodeGraphEditor::removeConnection(NodeGraphEdgeId edgeId) {
    return bridge && bridge->removeConnection(edgeId);
}

bool NodeGraphEditor::disconnectIncomingInput(NodeGraphNodeId nodeId, NodeGraphSocketId socketId) {
    if (!bridge || !nodeId.isValid() || !socketId.isValid()) {
        return false;
    }

    const NodeGraphState state = bridge->state();
    const NodeGraphEdge* existingIncomingEdge = state.edges.incomingEdge(nodeId, socketId);
    if (!existingIncomingEdge || !existingIncomingEdge->id.isValid()) {
        return false;
    }

    return removeConnection(existingIncomingEdge->id);
}

bool NodeGraphEditor::pasteCopiedNodes(
    const std::vector<CopiedNode>& copiedNodes,
    const std::vector<CopiedEdge>& copiedEdges,
    float positionOffset,
    std::vector<NodeGraphNodeId>& outCreatedNodeIds) {
    outCreatedNodeIds.clear();
    if (!bridge || copiedNodes.empty()) {
        return false;
    }

    struct PendingNodeParameters {
        NodeGraphNodeId nodeId{};
        NodeTypeId typeId;
        std::vector<NodeGraphParamValue> parameters;
    };

    std::unordered_map<uint32_t, NodeGraphNodeId> newNodeIdBySourceNodeId;
    std::unordered_map<uint32_t, NodeGraphSocketId> newOutputSocketBySourceOutputSocket;
    std::vector<PendingNodeParameters> pendingNodeParameters;
    pendingNodeParameters.reserve(copiedNodes.size());
    outCreatedNodeIds.reserve(copiedNodes.size());

    for (const CopiedNode& copiedNode : copiedNodes) {
        const NodeGraphNodeId newNodeId = addNode(
            copiedNode.typeId,
            copiedNode.title,
            copiedNode.x + positionOffset,
            copiedNode.y + positionOffset);
        if (!newNodeId.isValid()) {
            continue;
        }

        newNodeIdBySourceNodeId[copiedNode.sourceNodeId.value] = newNodeId;
        outCreatedNodeIds.push_back(newNodeId);

        NodeGraphNode newNode{};
        if (!bridge->getNode(newNodeId, newNode)) {
            continue;
        }

        const std::size_t outputSocketCount = std::min(copiedNode.outputSocketIds.size(), newNode.outputs.size());
        for (std::size_t index = 0; index < outputSocketCount; ++index) {
            newOutputSocketBySourceOutputSocket[copiedNode.outputSocketIds[index].value] = newNode.outputs[index].id;
        }

        const NodeTypeDefinition* nodeDefinition = bridge ? bridge->getRegistry().findNodeType(getNodeTypeId(copiedNode.typeId)) : nullptr;
        PendingNodeParameters pending{};
        pending.nodeId = newNodeId;
        pending.typeId = copiedNode.typeId;
        pending.parameters.reserve(copiedNode.parameters.size());
        for (const NodeGraphParamValue& originalParameter : copiedNode.parameters) {
            NodeGraphParamValue parameter = originalParameter;

            if (nodeDefinition) {
                const NodeGraphParamDefinition* parameterDefinition = findNodeParamDefinition(*nodeDefinition, parameter.id);
                if (parameterDefinition && parameterDefinition->isAction) {
                    parameter = makeNodeGraphParamValue(*parameterDefinition);
                }
            }

            pending.parameters.push_back(std::move(parameter));
        }
        pendingNodeParameters.push_back(std::move(pending));
    }

    for (PendingNodeParameters& pending : pendingNodeParameters) {
        for (const NodeGraphParamValue& parameter : pending.parameters) {
            setNodeParameter(pending.nodeId, parameter);
        }
    }

    if (outCreatedNodeIds.empty()) {
        return false;
    }

    std::vector<CopiedEdge> sortedEdges = copiedEdges;
    const NodeGraphState originalState = bridge->state();
    std::sort(
        sortedEdges.begin(),
        sortedEdges.end(),
        [&originalState](const CopiedEdge& lhs, const CopiedEdge& rhs) {
            const NodeGraphNode* lhsToNode = originalState.node(lhs.toNode);
            const NodeGraphNode* rhsToNode = originalState.node(rhs.toNode);
            const int lhsSocketIndex = lhsToNode ? nodegraphsceneutils::findSocketIndexById(lhsToNode->inputs, lhs.toSocket) : -1;
            const int rhsSocketIndex = rhsToNode ? nodegraphsceneutils::findSocketIndexById(rhsToNode->inputs, rhs.toSocket) : -1;
            if (lhs.toNode.value != rhs.toNode.value) {
                return lhs.toNode.value < rhs.toNode.value;
            }
            return lhsSocketIndex < rhsSocketIndex;
        });

    for (const CopiedEdge& copiedEdge : sortedEdges) {
        const auto fromNodeIt = newNodeIdBySourceNodeId.find(copiedEdge.fromNode.value);
        const auto toNodeIt = newNodeIdBySourceNodeId.find(copiedEdge.toNode.value);
        if (fromNodeIt == newNodeIdBySourceNodeId.end() || toNodeIt == newNodeIdBySourceNodeId.end()) {
            continue;
        }

        const auto fromSocketIt = newOutputSocketBySourceOutputSocket.find(copiedEdge.fromSocket.value);
        if (fromSocketIt == newOutputSocketBySourceOutputSocket.end()) {
            continue;
        }

        NodeGraphSocketId targetInputSocket{};
        const NodeGraphNode* oldTargetNode = originalState.node(copiedEdge.toNode);
        if (!oldTargetNode) {
            continue;
        }

        const int oldInputSocketIndex = nodegraphsceneutils::findSocketIndexById(oldTargetNode->inputs, copiedEdge.toSocket);
        if (oldInputSocketIndex < 0) {
            continue;
        }

        NodeGraphNode newTargetNode{};
        if (!bridge->getNode(toNodeIt->second, newTargetNode)) {
            continue;
        }

        targetInputSocket = nodegraphsceneutils::socketByIndex(newTargetNode.inputs, oldInputSocketIndex);
        if (!targetInputSocket.isValid()) {
            const NodeGraphSocket& oldInputSocket = oldTargetNode->inputs[static_cast<std::size_t>(oldInputSocketIndex)];
            const int oldOrdinal = nodegraphsceneutils::valueTypeOrdinalAtInputIndex(*oldTargetNode, oldInputSocketIndex);
            if (oldOrdinal >= 0) {
                const std::vector<NodeGraphSocketId> matchingSockets =
                    nodegraphsceneutils::matchingInputSocketsByType(newTargetNode, oldInputSocket.valueType);
                if (oldOrdinal < static_cast<int>(matchingSockets.size())) {
                    targetInputSocket = matchingSockets[static_cast<std::size_t>(oldOrdinal)];
                }
            }
        }

        if (!targetInputSocket.isValid()) {
            continue;
        }

        std::string errorMessage;
        connectSockets(
            fromNodeIt->second,
            fromSocketIt->second,
            toNodeIt->second,
            targetInputSocket,
            errorMessage);
    }

    return true;
}
