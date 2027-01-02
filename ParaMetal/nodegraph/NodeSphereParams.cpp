#include "NodeSphereParams.hpp"

#include "NodeGraphEditor.hpp"
#include "nodegraph/NodeParamUtils.hpp"

SphereNodeParams readSphereNodeParams(const NodeGraphNode& node) {
    SphereNodeParams params{};
    params.radius = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::sphere::Radius, 0.5));
    params.segments = NodeParamUtils::readIntParam(
        node, nodegraphparams::sphere::Segments, 32);
    return params;
}

bool writeSphereNodeParams(
    NodeGraphEditor& editor,
    NodeGraphNodeId nodeId,
    const SphereNodeParams& params) {
    return editor.setNodeParameter(
               nodeId,
               NodeGraphParamValue{
                   nodegraphparams::sphere::Radius, NodeGraphParamType::Float,
                   static_cast<double>(params.radius)}) &&
           editor.setNodeParameter(
               nodeId,
               NodeGraphParamValue{
                   nodegraphparams::sphere::Segments, NodeGraphParamType::Int,
                   0.0, params.segments});
}
