#include "NodeBoundaryConditions.hpp"
#include "NodeBoundaryConditionsParams.hpp"
#include "NodeGraphDefinitionUtils.hpp"
#include "NodeGraphParamUtils.hpp"
#include "NodeGraphPayloadTypes.hpp"
#include "NodeGraphRegistry.hpp"
#include "NodeGraphUtils.hpp"

#include "hash/HashBuilder.hpp"
#include "hash/HashNodeCache.hpp"
#include "heat/HeatSystemPresets.hpp"
#include "nodegraph/NodePayloadRegistry.hpp"
#include "domain/GroupData.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

static NodeTypeDefinition buildBoundaryConditionsNode() {
    return {
        nodegraphtypes::BoundaryConditions,
        "Boundary Conditions",
        NodeGraphNodeCategory::System,
        {
            makePolymorphicInputSocket(
                "Group",
                {NodeGraphValueType::Mesh, NodeGraphValueType::Remesh}),
            makeInputSocket("Boundary", NodeGraphValueType::Boundary, false, false),
            makeOutputSocket("Boundary", NodeGraphValueType::Boundary, payloadtypes::Boundary),
        },
        {
            makeEnumParamDefinition(
                nodegraphparams::boundaryconditions::FlowType,
                "Flow",
                "No-Slip Wall",
                {"No-Slip Wall", "Velocity Inlet", "Pressure Outlet"}),
            {nodegraphparams::boundaryconditions::VelocityX, "Velocity X (m/s)", NodeGraphParamType::Float, 0.0, 0, false, "", false},
            {nodegraphparams::boundaryconditions::VelocityY, "Velocity Y (m/s)", NodeGraphParamType::Float, 0.0, 0, false, "", false},
            {nodegraphparams::boundaryconditions::VelocityZ, "Velocity Z (m/s)", NodeGraphParamType::Float, 0.0, 0, false, "", false},
            makeEnumParamDefinition(
                nodegraphparams::boundaryconditions::ThermalType,
                "Thermal",
                "Adiabatic",
                {"Adiabatic", "Dirichlet", "Neumann", "Robin"}),
            {nodegraphparams::boundaryconditions::Temperature, "Temperature (C)", NodeGraphParamType::Float, HeatSimDefaults::ambientTemperatureC, 0, false, "", false},
            {nodegraphparams::boundaryconditions::HeatFlux, "Heat Flux (W/m2)", NodeGraphParamType::Float, 0.0, 0, false, "", false},
            {nodegraphparams::boundaryconditions::Htc, "HTC (W/(m2 K))", NodeGraphParamType::Float, 0.0, 0, false, "", false},
            {nodegraphparams::boundaryconditions::InflowTemperature, "Inflow Temperature (C)", NodeGraphParamType::Float, 20.0, 0, false, "", false},
        },
    };
}

NodeTypeDefinition buildBoundaryConditionsDefinition() {
    return buildBoundaryConditionsNode();
}

std::unique_ptr<NodeKernel> createBoundaryConditionsKernel() {
    return std::make_unique<NodeBoundaryConditions>();
}

const char* NodeBoundaryConditions::typeId() const {
    return nodegraphtypes::BoundaryConditions;
}

void NodeBoundaryConditions::execute(NodeKernelEval& eval) const {
    const BoundaryConditionsNodeParams params = readBoundaryConditionsNodeParams(eval.node);
    NodePayloadRegistry* const payloadRegistry = eval.runtime.payloadRegistry;
    const BoundaryData::Face& condition = params.condition;
    if (static_cast<uint32_t>(condition.flowType) >
            static_cast<uint32_t>(BoundaryData::FlowType::PressureOutlet) ||
        static_cast<uint32_t>(condition.thermalType) >
            static_cast<uint32_t>(BoundaryData::ThermalType::Robin) ||
        !std::isfinite(condition.velocity.x) ||
        !std::isfinite(condition.velocity.y) ||
        !std::isfinite(condition.velocity.z) ||
        !std::isfinite(condition.temperatureC) ||
        !std::isfinite(condition.heatFlux) ||
        !std::isfinite(condition.htc) || condition.htc < 0.0f ||
        !std::isfinite(condition.inflowTemperatureC)) {
        eval.error = "Boundary Conditions contains an invalid physical condition value.";
        return;
    }

    const std::size_t groupSocketIndex = inputIndexOf(eval.node, "Group");
    const NodeDataBlock* groupData =
        (groupSocketIndex < eval.inputs.size() && !eval.inputs[groupSocketIndex].empty())
            ? eval.inputs[groupSocketIndex].front() : nullptr;
    if (!payloadRegistry || !groupData || groupData->payloadHandle.key == 0) {
        eval.error = "Boundary Conditions requires a connected Group input.";
        return;
    }
    const GroupData* group = payloadRegistry->get<GroupData>(groupData->payloadHandle);
    if (!group) {
        eval.error = "Boundary Conditions Group input is not a Group payload.";
        return;
    }
    if (group->group.elementType != MeshElementType::Face ||
        group->group.elements.empty()) {
        eval.error = "Boundary Conditions Group must contain a nonempty face selection.";
        return;
    }

    BoundaryData payload{};
    const std::size_t previousSocketIndex = inputIndexOf(eval.node, "Boundary");
    const NodeDataBlock* previousData =
        (previousSocketIndex < eval.inputs.size() && !eval.inputs[previousSocketIndex].empty())
            ? eval.inputs[previousSocketIndex].front() : nullptr;
    if (previousData && previousData->payloadHandle.key != 0) {
        const BoundaryData* previous = payloadRegistry->get<BoundaryData>(
            previousData->payloadHandle);
        if (!previous) {
            eval.error = "Boundary Conditions previous Boundary input is invalid.";
            return;
        }
        payload = *previous;
    } else if (previousData && previousData->dataType != 0) {
        eval.error = "Boundary Conditions previous Boundary input is invalid.";
        return;
    }

    payload.assignments.push_back({groupData->payloadHandle, params.condition});

    for (std::size_t outputIndex = 0;
         outputIndex < eval.outputs.size() && outputIndex < eval.node.outputs.size();
         ++outputIndex) {
        NodeDataBlock& outputValue = eval.outputs[outputIndex];
        const NodeGraphSocket& outputSocket = eval.node.outputs[outputIndex];
        outputValue = {};
        outputValue.dataType = outputSocket.contract.producedPayloadType;

        if (!payloadRegistry || outputValue.dataType != payloadtypes::Boundary) {
            continue;
        }

        const uint64_t payloadKey = NodeSocketKey(eval.node.id, outputSocket.id);
        outputValue.payloadHandle = payloadRegistry->store(payloadKey, payload, eval.outputHashes);
        if (outputValue.payloadHandle.key == 0) {
            eval.error = "Payload publication failed.";
            return;
        }
    }
}

HashValues NodeBoundaryConditions::computeOutputHashes(const NodeKernelHash& hash) const {
    const BoundaryConditionsNodeParams params = readBoundaryConditionsNodeParams(hash.node);

    uint64_t boundaryHash = HashBuilder::start();
    HashBuilder::combineString(boundaryHash, nodegraphtypes::BoundaryConditions);
    HashNodeCache::combineSocket(boundaryHash, hash, "Group", HashDomain::Simulation);
    HashNodeCache::combineOptionalSocket(boundaryHash, hash, "Boundary", HashDomain::Simulation);
    const BoundaryData::Face& condition = params.condition;
    HashBuilder::combine(boundaryHash, static_cast<uint64_t>(condition.flowType));
    HashBuilder::combinePod(boundaryHash, condition.velocity);
    HashBuilder::combine(boundaryHash, static_cast<uint64_t>(condition.thermalType));
    HashBuilder::combineFloat(boundaryHash, condition.temperatureC);
    HashBuilder::combineFloat(boundaryHash, condition.heatFlux);
    HashBuilder::combineFloat(boundaryHash, condition.htc);
    HashBuilder::combineFloat(boundaryHash, condition.inflowTemperatureC);

    HashValues values{};
    values.full = boundaryHash;
    values.properties = boundaryHash;
    values.simulation = boundaryHash;
    return values;
}
