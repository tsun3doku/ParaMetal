#include "NodeBoxParams.hpp"

#include "NodeGraphEditor.hpp"
#include "nodegraph/NodeParamUtils.hpp"

BoxNodeParams readBoxNodeParams(const NodeGraphNode& node) {
    BoxNodeParams params{};
    params.sizeX = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::box::SizeX, 1.0));
    params.sizeY = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::box::SizeY, 1.0));
    params.sizeZ = static_cast<float>(
        NodeParamUtils::readFloatParam(node, nodegraphparams::box::SizeZ, 1.0));
    return params;
}

bool writeBoxNodeParams(
    NodeGraphEditor& editor,
    NodeGraphNodeId nodeId,
    const BoxNodeParams& params) {
    return editor.setNodeParameter(
               nodeId,
               NodeGraphParamValue{
                   nodegraphparams::box::SizeX, NodeGraphParamType::Float,
                   static_cast<double>(params.sizeX)}) &&
           editor.setNodeParameter(
               nodeId,
               NodeGraphParamValue{
                   nodegraphparams::box::SizeY, NodeGraphParamType::Float,
                   static_cast<double>(params.sizeY)}) &&
           editor.setNodeParameter(
               nodeId,
               NodeGraphParamValue{
                   nodegraphparams::box::SizeZ, NodeGraphParamType::Float,
                   static_cast<double>(params.sizeZ)});
}
