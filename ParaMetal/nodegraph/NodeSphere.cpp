#include "NodeSphere.hpp"
#include "NodeSphereParams.hpp"

#include "NodeGraphDefinitionUtils.hpp"
#include "NodeGraphPayloadTypes.hpp"
#include "NodeGraphRegistry.hpp"
#include "NodeGraphUtils.hpp"
#include "NodePayloadRegistry.hpp"
#include "domain/GeometryData.hpp"
#include "hash/HashBuilder.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#include <glm/vec3.hpp>

namespace {

constexpr float Pi = 3.14159265358979323846f;

GeometryData makeSphereGeometry(float radius, int segments) {
    GeometryData geometry{};
    const int rings = std::max(2, segments / 2);

    std::vector<glm::vec3> positions;
    positions.reserve(static_cast<size_t>((rings - 1) * segments + 2));
    positions.emplace_back(0.0f, radius, 0.0f);
    for (int ring = 1; ring < rings; ++ring) {
        const float theta = Pi * static_cast<float>(ring) / static_cast<float>(rings);
        const float sinTheta = std::sin(theta);
        const float cosTheta = std::cos(theta);
        for (int segment = 0; segment < segments; ++segment) {
            const float phi = 2.0f * Pi * static_cast<float>(segment) /
                static_cast<float>(segments);
            positions.emplace_back(
                radius * sinTheta * std::cos(phi),
                radius * cosTheta,
                radius * sinTheta * std::sin(phi));
        }
    }
    positions.emplace_back(0.0f, -radius, 0.0f);

    const uint32_t topIndex = 0u;
    const uint32_t bottomIndex = static_cast<uint32_t>(positions.size() - 1u);
    const auto rowIndex = [segments](int ring, int segment) -> uint32_t {
        return 1u + static_cast<uint32_t>((ring - 1) * segments + segment);
    };

    geometry.vertexPositions.reserve(positions.size() * 3u);
    for (const glm::vec3& position : positions) {
        geometry.vertexPositions.push_back(position.x);
        geometry.vertexPositions.push_back(position.y);
        geometry.vertexPositions.push_back(position.z);
    }

    const uint32_t triangleCount = static_cast<uint32_t>(segments * (2 * rings - 2));
    geometry.triangleIndices.reserve(static_cast<size_t>(triangleCount) * 3u);

    auto pushTriangle = [&](uint32_t a, uint32_t b, uint32_t c) {
        geometry.triangleIndices.push_back(a);
        geometry.triangleIndices.push_back(b);
        geometry.triangleIndices.push_back(c);
    };

    for (int segment = 0; segment < segments; ++segment) {
        const int next = (segment + 1) % segments;
        pushTriangle(topIndex, rowIndex(1, next), rowIndex(1, segment));
    }

    for (int ring = 1; ring < rings - 1; ++ring) {
        for (int segment = 0; segment < segments; ++segment) {
            const int next = (segment + 1) % segments;
            const uint32_t a = rowIndex(ring, segment);
            const uint32_t b = rowIndex(ring, next);
            const uint32_t c = rowIndex(ring + 1, next);
            const uint32_t d = rowIndex(ring + 1, segment);
            pushTriangle(a, b, c);
            pushTriangle(a, c, d);
        }
    }

    for (int segment = 0; segment < segments; ++segment) {
        const int next = (segment + 1) % segments;
        pushTriangle(bottomIndex, rowIndex(rings - 1, segment),
                     rowIndex(rings - 1, next));
    }

    geometry.renderPositions.reserve(static_cast<size_t>(triangleCount) * 3u * 3u);
    geometry.renderNormals.reserve(static_cast<size_t>(triangleCount) * 3u * 3u);
    geometry.renderTexcoords.reserve(static_cast<size_t>(triangleCount) * 3u * 2u);
    geometry.renderIndices.reserve(static_cast<size_t>(triangleCount) * 3u);

    const float invRadius = 1.0f / radius;
    auto appendRenderVertex = [&](const glm::vec3& position, float uValue) {
        const glm::vec3 normal = position * invRadius;
        const float v = std::acos(std::clamp(normal.y, -1.0f, 1.0f)) / Pi;
        geometry.renderPositions.push_back(position.x);
        geometry.renderPositions.push_back(position.y);
        geometry.renderPositions.push_back(position.z);
        geometry.renderNormals.push_back(normal.x);
        geometry.renderNormals.push_back(normal.y);
        geometry.renderNormals.push_back(normal.z);
        geometry.renderTexcoords.push_back(uValue);
        geometry.renderTexcoords.push_back(v);
        const uint32_t index = static_cast<uint32_t>(geometry.renderIndices.size());
        geometry.renderIndices.push_back(index);
    };

    for (size_t triangle = 0u; triangle < geometry.triangleIndices.size(); triangle += 3u) {
        const uint32_t indices[3] = {
            geometry.triangleIndices[triangle + 0u],
            geometry.triangleIndices[triangle + 1u],
            geometry.triangleIndices[triangle + 2u],
        };
        glm::vec3 triPositions[3];
        float uValues[3];
        for (int corner = 0; corner < 3; ++corner) {
            const glm::vec3& position = positions[indices[corner]];
            triPositions[corner] = position;
            float phi = std::atan2(position.z, position.x);
            if (phi < 0.0f) {
                phi += 2.0f * Pi;
            }
            uValues[corner] = phi / (2.0f * Pi);
        }
        if (indices[0] == topIndex || indices[0] == bottomIndex ||
            indices[1] == topIndex || indices[1] == bottomIndex ||
            indices[2] == topIndex || indices[2] == bottomIndex) {
            for (float& uValue : uValues) {
                uValue = 0.5f;
            }
        } else if (std::max({uValues[0], uValues[1], uValues[2]}) -
                   std::min({uValues[0], uValues[1], uValues[2]}) > 0.5f) {
            for (float& uValue : uValues) {
                if (uValue < 0.5f) {
                    uValue += 1.0f;
                }
            }
        }
        for (int corner = 0; corner < 3; ++corner) {
            appendRenderVertex(triPositions[corner], uValues[corner]);
        }
    }

    return geometry;
}

} // namespace

static NodeTypeDefinition buildSphereNode() {
    return {
        nodegraphtypes::Sphere,
        "Sphere",
        NodeGraphNodeCategory::Geometry,
        {
            makeOutputSocket("Mesh", NodeGraphValueType::Mesh, payloadtypes::Geometry, true),
        },
        {
            {nodegraphparams::sphere::Radius, "Radius", NodeGraphParamType::Float, 0.5, 0, false, "", false},
            {nodegraphparams::sphere::Segments, "Segments", NodeGraphParamType::Int, 0.0, 32, false, "", false},
        },
    };
}

NodeTypeDefinition buildSphereDefinition() {
    return buildSphereNode();
}

std::unique_ptr<NodeKernel> createSphereKernel() {
    return std::make_unique<NodeSphere>();
}

const char* NodeSphere::typeId() const {
    return nodegraphtypes::Sphere;
}

void NodeSphere::execute(NodeKernelEval& eval) const {
    NodePayloadRegistry* const payloadRegistry = eval.runtime.payloadRegistry;
    const SphereNodeParams params = readSphereNodeParams(eval.node);
    if (!std::isfinite(params.radius) || !(params.radius > 0.0f)) {
        eval.error = "Sphere radius must be finite and strictly positive.";
        return;
    }
    if (params.segments < 3) {
        eval.error = "Sphere segments must be at least 3.";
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
        GeometryData geometry = makeSphereGeometry(
            params.radius, params.segments);
        const uint64_t payloadKey = NodeSocketKey(eval.node.id, outputSocket.id);
        outputValue.payloadHandle = payloadRegistry->store(
            payloadKey, std::move(geometry), eval.outputHashes);
        if (outputValue.payloadHandle.key == 0) {
            eval.error = "Payload publication failed.";
            return;
        }
    }
}

HashValues NodeSphere::computeOutputHashes(const NodeKernelHash& hash) const {
    const SphereNodeParams params = readSphereNodeParams(hash.node);
    uint64_t geometryHash = HashBuilder::start();
    HashBuilder::combineString(geometryHash, nodegraphtypes::Sphere);
    HashBuilder::combineFloat(geometryHash, params.radius);
    HashBuilder::combine(geometryHash, static_cast<uint64_t>(params.segments));

    HashValues values{};
    values.full = geometryHash;
    values.geometry = geometryHash;
    values.simulation = geometryHash;
    return values;
}
