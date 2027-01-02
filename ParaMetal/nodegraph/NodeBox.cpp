#include "NodeBox.hpp"
#include "NodeBoxParams.hpp"

#include "NodeGraphDefinitionUtils.hpp"
#include "NodeGraphPayloadTypes.hpp"
#include "NodeGraphRegistry.hpp"
#include "NodeGraphUtils.hpp"
#include "NodePayloadRegistry.hpp"
#include "domain/GeometryData.hpp"
#include "hash/HashBuilder.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

#include <glm/vec3.hpp>

namespace {

struct BoxFace {
    uint32_t a;
    uint32_t b;
    uint32_t c;
    uint32_t d;
    float nx;
    float ny;
    float nz;
};

GeometryData makeBoxGeometry(float sizeX, float sizeY, float sizeZ) {
    GeometryData geometry{};
    const float hx = sizeX * 0.5f;
    const float hy = sizeY * 0.5f;
    const float hz = sizeZ * 0.5f;

    const std::array<glm::vec3, 8> corners = {
        glm::vec3(-hx, -hy, -hz),
        glm::vec3( hx, -hy, -hz),
        glm::vec3( hx,  hy, -hz),
        glm::vec3(-hx,  hy, -hz),
        glm::vec3(-hx, -hy,  hz),
        glm::vec3( hx, -hy,  hz),
        glm::vec3( hx,  hy,  hz),
        glm::vec3(-hx,  hy,  hz),
    };
    geometry.vertexPositions.reserve(24);
    for (const glm::vec3& corner : corners) {
        geometry.vertexPositions.push_back(corner.x);
        geometry.vertexPositions.push_back(corner.y);
        geometry.vertexPositions.push_back(corner.z);
    }

    const std::array<BoxFace, 6> faces = {{
        {4, 5, 6, 7,  0.0f,  0.0f,  1.0f},
        {0, 3, 2, 1,  0.0f,  0.0f, -1.0f},
        {1, 2, 6, 5,  1.0f,  0.0f,  0.0f},
        {0, 4, 7, 3, -1.0f,  0.0f,  0.0f},
        {3, 7, 6, 2,  0.0f,  1.0f,  0.0f},
        {0, 1, 5, 4,  0.0f, -1.0f,  0.0f},
    }};

    geometry.triangleIndices.reserve(36);
    geometry.renderPositions.reserve(24 * 3);
    geometry.renderNormals.reserve(24 * 3);
    geometry.renderTexcoords.reserve(24 * 2);
    geometry.renderIndices.reserve(36);

    const std::array<std::array<float, 2>, 4> uv = {{
        {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}
    }};
    const std::array<uint32_t, 4> faceCorners = {{0, 1, 2, 3}};
    uint32_t renderBase = 0;
    for (const BoxFace& face : faces) {
        const std::array<uint32_t, 4> indices = {{face.a, face.b, face.c, face.d}};
        geometry.triangleIndices.push_back(face.a);
        geometry.triangleIndices.push_back(face.b);
        geometry.triangleIndices.push_back(face.c);
        geometry.triangleIndices.push_back(face.a);
        geometry.triangleIndices.push_back(face.c);
        geometry.triangleIndices.push_back(face.d);

        for (uint32_t local = 0; local < 4; ++local) {
            const glm::vec3& position = corners[indices[local]];
            geometry.renderPositions.push_back(position.x);
            geometry.renderPositions.push_back(position.y);
            geometry.renderPositions.push_back(position.z);
            geometry.renderNormals.push_back(face.nx);
            geometry.renderNormals.push_back(face.ny);
            geometry.renderNormals.push_back(face.nz);
            geometry.renderTexcoords.push_back(uv[faceCorners[local]][0]);
            geometry.renderTexcoords.push_back(uv[faceCorners[local]][1]);
        }
        geometry.renderIndices.push_back(renderBase + 0);
        geometry.renderIndices.push_back(renderBase + 1);
        geometry.renderIndices.push_back(renderBase + 2);
        geometry.renderIndices.push_back(renderBase + 0);
        geometry.renderIndices.push_back(renderBase + 2);
        geometry.renderIndices.push_back(renderBase + 3);
        renderBase += 4;
    }
    return geometry;
}

} // namespace

static NodeTypeDefinition buildBoxNode() {
    return {
        nodegraphtypes::Box,
        "Box",
        NodeGraphNodeCategory::Geometry,
        {
            makeOutputSocket("Mesh", NodeGraphValueType::Mesh, payloadtypes::Geometry, true),
        },
        {
            {nodegraphparams::box::SizeX, "Size X", NodeGraphParamType::Float, 1.0, 0, false, "", false},
            {nodegraphparams::box::SizeY, "Size Y", NodeGraphParamType::Float, 1.0, 0, false, "", false},
            {nodegraphparams::box::SizeZ, "Size Z", NodeGraphParamType::Float, 1.0, 0, false, "", false},
        },
    };
}

NodeTypeDefinition buildBoxDefinition() {
    return buildBoxNode();
}

std::unique_ptr<NodeKernel> createBoxKernel() {
    return std::make_unique<NodeBox>();
}

const char* NodeBox::typeId() const {
    return nodegraphtypes::Box;
}

void NodeBox::execute(NodeKernelEval& eval) const {
    NodePayloadRegistry* const payloadRegistry = eval.runtime.payloadRegistry;
    const BoxNodeParams params = readBoxNodeParams(eval.node);
    if (!std::isfinite(params.sizeX) || !std::isfinite(params.sizeY) ||
        !std::isfinite(params.sizeZ) ||
        !(params.sizeX > 0.0f) || !(params.sizeY > 0.0f) || !(params.sizeZ > 0.0f)) {
        eval.error = "Box dimensions must be finite and strictly positive.";
        return;
    }

    for (std::size_t outputIndex = 0;
         outputIndex < eval.outputs.size() && outputIndex < eval.node.outputs.size();
         ++outputIndex) {
        NodeDataBlock& outputValue = eval.outputs[outputIndex];
        const NodeGraphSocket& outputSocket = eval.node.outputs[outputIndex];
        outputValue = {};
        outputValue.dataType = outputSocket.contract.producedPayloadType;

        if (!payloadRegistry || outputValue.dataType != payloadtypes::Geometry) {
            continue;
        }
        GeometryData geometry = makeBoxGeometry(params.sizeX, params.sizeY, params.sizeZ);
        const uint64_t payloadKey = NodeSocketKey(eval.node.id, outputSocket.id);
        outputValue.payloadHandle = payloadRegistry->store(
            payloadKey, std::move(geometry), eval.outputHashes);
        if (outputValue.payloadHandle.key == 0) {
            eval.error = "Payload publication failed.";
            return;
        }
    }
}

HashValues NodeBox::computeOutputHashes(const NodeKernelHash& hash) const {
    const BoxNodeParams params = readBoxNodeParams(hash.node);
    uint64_t geometryHash = HashBuilder::start();
    HashBuilder::combineString(geometryHash, nodegraphtypes::Box);
    HashBuilder::combineFloat(geometryHash, params.sizeX);
    HashBuilder::combineFloat(geometryHash, params.sizeY);
    HashBuilder::combineFloat(geometryHash, params.sizeZ);

    HashValues values{};
    values.full = geometryHash;
    values.geometry = geometryHash;
    values.simulation = geometryHash;
    return values;
}
