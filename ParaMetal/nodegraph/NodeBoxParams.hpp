#pragma once

#include "NodeGraphTypes.hpp"
#include <cstdint>

class NodeGraphEditor;
struct NodeGraphNode;

struct BoxNodeParams {
    float sizeX = 1.0f;
    float sizeY = 1.0f;
    float sizeZ = 1.0f;
};

BoxNodeParams readBoxNodeParams(const NodeGraphNode& node);
bool writeBoxNodeParams(NodeGraphEditor& editor, NodeGraphNodeId nodeId, const BoxNodeParams& params);

namespace nodegraphparams::box {
constexpr uint32_t SizeX = 1;
constexpr uint32_t SizeY = 2;
constexpr uint32_t SizeZ = 3;
}
