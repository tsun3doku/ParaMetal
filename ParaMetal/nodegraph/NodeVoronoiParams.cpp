#include "NodeVoronoiParams.hpp"

#include "NodeGraphEditor.hpp"
#include "NodeGraphRegistry.hpp"
#include "nodegraph/NodeParamUtils.hpp"
#include <algorithm>

VoronoiNodeParams readVoronoiNodeParams(const NodeGraphNode& node) {
    constexpr int voxelResolution = 128;
    constexpr double volumePadding = 0.01;
    constexpr int lloydIterations = int(voronoi::DefaultLloydIterations);
    constexpr double lloydVolumeThreshold =
        voronoi::DefaultLloydVolumeThresholdFraction;
    constexpr double lloydDamping = voronoi::DefaultLloydDamping;
    constexpr double contactRange = voronoi::DefaultContactRange;

    VoronoiNodeParams params{};
    params.voxelResolution = NodeParamUtils::readIntParam(node, nodegraphparams::voronoi::VoxelResolution, voxelResolution);
    params.volumePadding = NodeParamUtils::readFloatParam(node, nodegraphparams::voronoi::VolumePadding, volumePadding);
    params.contactRange = NodeParamUtils::readFloatParam(
        node, nodegraphparams::voronoi::ContactRange, contactRange);
    params.lloydIterations = NodeParamUtils::readIntParam(
        node, nodegraphparams::voronoi::LloydIterations, lloydIterations);
    params.lloydVolumeThreshold = NodeParamUtils::readFloatParam(
        node, nodegraphparams::voronoi::LloydVolumeThreshold,
        lloydVolumeThreshold);
    params.lloydDamping = NodeParamUtils::readFloatParam(
        node, nodegraphparams::voronoi::LloydDamping, lloydDamping);
    if (params.voxelResolution <= 0) { params.voxelResolution = voxelResolution; }
    if (params.volumePadding < 0.0) { params.volumePadding = 0.0; }
    if (params.contactRange < 0.0) { params.contactRange = contactRange; }
    if (params.lloydIterations < 0) { params.lloydIterations = 0; }
    if (params.lloydVolumeThreshold <= 0.0) {
        params.lloydVolumeThreshold = lloydVolumeThreshold;
    }
    if (params.lloydDamping <= 0.0 || params.lloydDamping > 1.0) {
        params.lloydDamping = lloydDamping;
    }
    params.preview.showDomainVoronoi = NodeParamUtils::readBoolParam(
        node, nodegraphparams::voronoi::ShowDomainVoronoi, false);
    params.preview.showEmbeddedVoronoi = NodeParamUtils::readBoolParam(
        node, nodegraphparams::voronoi::ShowEmbeddedVoronoi, false);
    params.preview.showPoints = NodeParamUtils::readBoolParam(node, nodegraphparams::voronoi::ShowPoints, false);
    return params;
}

bool writeVoronoiNodeParams(NodeGraphEditor& editor, NodeGraphNodeId nodeId, const VoronoiNodeParams& params) {
    return editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::VoxelResolution, NodeGraphParamType::Int, 0.0, params.voxelResolution}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::VolumePadding, NodeGraphParamType::Float, params.volumePadding}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::ContactRange, NodeGraphParamType::Float, params.contactRange}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::LloydIterations, NodeGraphParamType::Int, 0.0, params.lloydIterations}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::LloydVolumeThreshold, NodeGraphParamType::Float, params.lloydVolumeThreshold}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::LloydDamping, NodeGraphParamType::Float, params.lloydDamping}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::ShowDomainVoronoi, NodeGraphParamType::Bool, 0.0, 0, params.preview.showDomainVoronoi}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::ShowEmbeddedVoronoi, NodeGraphParamType::Bool, 0.0, 0, params.preview.showEmbeddedVoronoi}) &&
        editor.setNodeParameter(nodeId, NodeGraphParamValue{nodegraphparams::voronoi::ShowPoints, NodeGraphParamType::Bool, 0.0, 0, params.preview.showPoints});
}
