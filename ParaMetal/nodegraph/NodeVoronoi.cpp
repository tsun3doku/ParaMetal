#include "NodeVoronoi.hpp"
#include "NodeGraphDefinitionUtils.hpp"
#include "NodeGraphParamUtils.hpp"
#include "NodeGraphPayloadTypes.hpp"
#include "NodeGraphRegistry.hpp"
#include "NodeGraphCoreTypes.hpp"
#include "NodeGraphUtils.hpp"

#include "hash/HashBuilder.hpp"
#include "hash/HashNodeCache.hpp"
#include "NodePayloadRegistry.hpp"
#include "NodeVoronoiParams.hpp"
#include "domain/GeometryData.hpp"
#include "domain/PointData.hpp"
#include "domain/RemeshData.hpp"
#include "voronoi/VoronoiConfig.hpp"

#include <unordered_set>

static NodeTypeDefinition buildVoronoiNode() {
    return {
        nodegraphtypes::Voronoi,
        "Voronoi",
        NodeGraphNodeCategory::System,
        {
            makeInputSocket("Remeshes", NodeGraphValueType::Remesh, true, false),
            makeInputSocket("Points", NodeGraphValueType::Points, false, true),
            makePolymorphicInputSocket("Domain", {NodeGraphValueType::Mesh, NodeGraphValueType::Remesh}),
            makeOutputSocket("Volume", NodeGraphValueType::Volume, payloadtypes::Voronoi, true),
        },
        {
            {nodegraphparams::voronoi::VoxelResolution, "Voxel Resolution", NodeGraphParamType::Int, 0.0, 128, false, "", false},
            {nodegraphparams::voronoi::VolumePadding, "Volume Grid Padding", NodeGraphParamType::Float, 0.01, 0, false, "", false},
            {nodegraphparams::voronoi::ContactRange, "Maximum Contact Gap", NodeGraphParamType::Float, voronoi::DefaultContactRange, 0, false, "", false},
            {nodegraphparams::voronoi::LloydIterations, "Lloyd Iterations", NodeGraphParamType::Int, 0.0, int(voronoi::DefaultLloydIterations), false, "", false},
            {nodegraphparams::voronoi::LloydVolumeThreshold, "Lloyd Volume Threshold", NodeGraphParamType::Float, voronoi::DefaultLloydVolumeThresholdFraction, 0, false, "", false},
            {nodegraphparams::voronoi::LloydDamping, "Lloyd Damping", NodeGraphParamType::Float, voronoi::DefaultLloydDamping, 0, false, "", false},
            {nodegraphparams::voronoi::ShowDomainVoronoi, "Show Domain Voronoi", NodeGraphParamType::Bool, 0.0, 0, false, "", false},
            {nodegraphparams::voronoi::ShowEmbeddedVoronoi, "Show Embedded Voronoi", NodeGraphParamType::Bool, 0.0, 0, false, "", false},
            {nodegraphparams::voronoi::ShowPoints, "Show Points", NodeGraphParamType::Bool, 0.0, 0, false, "", false},
        },
    };
}

NodeTypeDefinition buildVoronoiDefinition() {
    return buildVoronoiNode();
}

std::unique_ptr<NodeKernel> createVoronoiKernel() {
    return std::make_unique<NodeVoronoi>();
}

const char* NodeVoronoi::typeId() const {
    return nodegraphtypes::Voronoi;
}

void NodeVoronoi::execute(NodeKernelEval& eval) const {
    std::vector<NodeDataHandle> embeddedRemeshHandles;
    NodeDataHandle pointsPayloadHandle;
    NodeDataHandle domainSourceHandle;
    bool active = false;
    NodePayloadRegistry* const payloadRegistry = eval.runtime.payloadRegistry;

    const std::size_t domainSocketIndex = inputIndexOf(eval.node, "Domain");
    const NodeDataBlock* domainData =
        (domainSocketIndex < eval.inputs.size() && !eval.inputs[domainSocketIndex].empty())
            ? eval.inputs[domainSocketIndex].front() : nullptr;
    if (!payloadRegistry || !domainData || domainData->payloadHandle.key == 0) {
        eval.error = "Voronoi requires a connected Domain input.";
        return;
    }
    const bool domainIsMesh = payloadRegistry->resolveGeometry(domainData->payloadHandle) != nullptr;
    const RemeshData* domainRemesh = payloadRegistry->resolveRemesh(domainData->payloadHandle);
    if (!domainIsMesh &&
        (!domainRemesh || !domainRemesh->active ||
         domainRemesh->surfacePositions.empty() ||
         domainRemesh->surfaceTriangleIndices.empty())) {
        eval.error = "Voronoi Domain input is not a completed Mesh or Remesh.";
        return;
    }
    domainSourceHandle = domainData->payloadHandle;

    const std::size_t pointsSocketIndex = inputIndexOf(eval.node, NodeGraphValueType::Points);
    const NodeDataBlock* pointsData =
        (pointsSocketIndex < eval.inputs.size() && !eval.inputs[pointsSocketIndex].empty())
            ? eval.inputs[pointsSocketIndex].front() : nullptr;
    if (pointsData && pointsData->dataType == payloadtypes::Points && pointsData->payloadHandle.key != 0) {
        const PointData* pointData = payloadRegistry ? payloadRegistry->resolvePoints(pointsData->payloadHandle) : nullptr;
        if (pointData && pointData->active &&
            (!pointData->positions.empty() || !pointData->sources.empty())) {
            pointsPayloadHandle = pointsData->payloadHandle;
            active = true;
        }
    }

    if (active) {
        const std::size_t remeshesSocketIndex = inputIndexOf(eval.node, "Remeshes");
        if (remeshesSocketIndex < eval.inputs.size()) {
            for (const NodeDataBlock* remeshData : eval.inputs[remeshesSocketIndex]) {
                if (!remeshData || remeshData->payloadHandle.key == 0) {
                    continue;
                }
                NodeDataHandle remeshHandle{};
                if (payloadRegistry && payloadRegistry->resolveRemesh(
                        remeshData->payloadHandle, &remeshHandle)) {
                    embeddedRemeshHandles.push_back(remeshHandle);
                }
            }
        }
    }

    const VoronoiNodeParams nodeParams = readVoronoiNodeParams(eval.node);

    for (std::size_t outputIndex = 0;
         outputIndex < eval.outputs.size() && outputIndex < eval.node.outputs.size();
         ++outputIndex) {
        NodeDataBlock& outputValue = eval.outputs[outputIndex];
        const NodeGraphSocket& outputSocket = eval.node.outputs[outputIndex];
        outputValue = {};
        outputValue.dataType = outputSocket.contract.producedPayloadType;

        if (!payloadRegistry || outputValue.dataType != payloadtypes::Voronoi) {
            continue;
        }

        VoronoiData voronoiData{};
        voronoiData.voxelResolution = nodeParams.voxelResolution;
        voronoiData.volumePadding = static_cast<float>(nodeParams.volumePadding);
        voronoiData.contactRange = static_cast<float>(nodeParams.contactRange);
        voronoiData.lloydIterations = nodeParams.lloydIterations;
        voronoiData.lloydVolumeThreshold =
            static_cast<float>(nodeParams.lloydVolumeThreshold);
        voronoiData.lloydDamping = static_cast<float>(nodeParams.lloydDamping);
        voronoiData.embeddedRemeshHandles = embeddedRemeshHandles;
        voronoiData.pointsPayloadHandle = pointsPayloadHandle;
        voronoiData.domainSourceHandle = domainSourceHandle;
        voronoiData.active = active;
        const uint64_t payloadKey = NodeSocketKey(eval.node.id, eval.node.outputs[outputIndex].id);
        outputValue.payloadHandle = payloadRegistry->store(payloadKey, voronoiData, eval.outputHashes);
        if (outputValue.payloadHandle.key == 0) {
            eval.error = "Payload publication failed.";
            return;
        }
    }
}

HashValues NodeVoronoi::computeOutputHashes(const NodeKernelHash& hash) const {
    uint64_t hashValue = HashBuilder::start();
    HashBuilder::combineString(hashValue, nodegraphtypes::Voronoi);
    HashNodeCache::combineSocket(hashValue, hash, NodeGraphValueType::Points, HashDomain::Simulation);
    HashNodeCache::combineSocketList(hashValue, hash, "Remeshes", HashDomain::Simulation);
    HashNodeCache::combineSocket(hashValue, hash, "Domain", HashDomain::Simulation);

    const VoronoiNodeParams nodeParams = readVoronoiNodeParams(hash.node);
    HashBuilder::combine(hashValue, static_cast<uint64_t>(nodeParams.voxelResolution));
    HashBuilder::combineFloat(hashValue, static_cast<float>(nodeParams.volumePadding));
    HashBuilder::combineFloat(hashValue, static_cast<float>(nodeParams.contactRange));
    HashBuilder::combine(hashValue, static_cast<uint64_t>(nodeParams.lloydIterations));
    HashBuilder::combineFloat(hashValue, static_cast<float>(nodeParams.lloydVolumeThreshold));
    HashBuilder::combineFloat(hashValue, static_cast<float>(nodeParams.lloydDamping));

    HashValues values{};
    values.full = hashValue;
    values.geometry = hashValue;
    values.simulation = hashValue;
    return values;
}
