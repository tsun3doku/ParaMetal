#pragma once

#include "NodeGraphTypes.hpp"
#include <cstdint>

class NodeGraphEditor;
struct NodeGraphNode;

struct SphereNodeParams {
    float radius = 0.5f;
    int segments = 32;
};

SphereNodeParams readSphereNodeParams(const NodeGraphNode& node);
bool writeSphereNodeParams(NodeGraphEditor& editor, NodeGraphNodeId nodeId, const SphereNodeParams& params);

namespace nodegraphparams::sphere {
constexpr uint32_t Radius = 1;
constexpr uint32_t Segments = 2;
}
