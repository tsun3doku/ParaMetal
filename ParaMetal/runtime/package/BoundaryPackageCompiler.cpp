#include "BoundaryPackageCompiler.hpp"

#include "PackageCompileContext.hpp"
#include "domain/GeometryData.hpp"
#include "domain/GroupData.hpp"
#include "domain/RemeshData.hpp"
#include "domain/VoronoiData.hpp"
#include "hash/HashBuilder.hpp"
#include "nodegraph/NodePayloadRegistry.hpp"
#include "runtime/package/RuntimePackageManager.hpp"
#include "runtime/package/RuntimePackages.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>

namespace runtimepackage {

namespace {

enum class BoundarySourceKind : uint8_t {
    None,
    Mesh,
    Remesh,
};

struct BoundarySource {
    BoundarySourceKind kind = BoundarySourceKind::None;
    NodeDataHandle canonicalHandle{};
    uint64_t surfaceHash = 0;
    std::array<float, 16> localToWorld{
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f
    };
    uint32_t triangleCount = 0;
    const std::vector<uint32_t>* intrinsicFaceIds = nullptr;
};

bool sameTransform(const std::array<float, 16>& a, const std::array<float, 16>& b) {
    for (size_t i = 0; i < 16; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i]) || a[i] != b[i]) {
            return false;
        }
    }
    return true;
}

bool resolveBoundarySource(
    const PackageCompileContext& context,
    const NodeDataHandle& handle,
    BoundarySource& out,
    std::string& error) {
    out = {};
    if (handle.key == 0) {
        error = "Boundary assignment has no source handle.";
        return false;
    }

    NodeDataHandle geometryHandle{};
    if (const GeometryData* geometry =
            context.payloads.resolveGeometry(handle, &geometryHandle)) {
        if (geometryHandle.key == 0 ||
            geometry->triangleIndices.empty() ||
            geometry->triangleIndices.size() % 3 != 0 ||
            geometry->vertexPositions.size() % 3 != 0) {
            error = "Boundary assignment Mesh source has no complete triangle surface.";
            return false;
        }
        if (!context.payloads.resolveLocalToWorld(handle, out.localToWorld)) {
            error = "Boundary assignment Mesh source placement is unavailable.";
            return false;
        }
        const uint64_t geometryHash =
            context.payloads.resolveHash(geometryHandle, HashDomain::Geometry);
        if (geometryHash == 0) {
            error = "Boundary assignment Mesh source geometry hash is unavailable.";
            return false;
        }
        out.kind = BoundarySourceKind::Mesh;
        out.canonicalHandle = geometryHandle;
        out.surfaceHash = geometryHash;
        out.triangleCount = static_cast<uint32_t>(geometry->triangleIndices.size() / 3);
        return true;
    }

    NodeDataHandle remeshHandle{};
    if (const RemeshData* remesh = context.payloads.resolveRemesh(handle, &remeshHandle)) {
        if (remeshHandle.key == 0 || !remesh->active ||
            remesh->surfacePositions.empty() ||
            remesh->surfaceTriangleIndices.empty() ||
            remesh->surfaceTriangleIndices.size() % 3 != 0 ||
            remesh->surfaceFaceIds.size() != remesh->surfaceTriangleIndices.size() / 3) {
            error = "Boundary assignment Remesh source is not a completed surface.";
            return false;
        }
        const RemeshPackage* package =
            context.packages.findAny<RemeshPackage>(remeshHandle.key);
        if (!package) {
            error = "Boundary assignment Remesh package is unavailable.";
            return false;
        }
        out.kind = BoundarySourceKind::Remesh;
        out.canonicalHandle = remeshHandle;
        out.surfaceHash = remesh->surfaceGeometryHash;
        out.localToWorld = package->localToWorld;
        out.triangleCount = static_cast<uint32_t>(remesh->surfaceTriangleIndices.size() / 3);
        out.intrinsicFaceIds = &remesh->surfaceFaceIds;
        if (out.surfaceHash == 0) {
            out.surfaceHash = context.payloads.resolveHash(remeshHandle, HashDomain::Geometry);
        }
        if (out.surfaceHash == 0) {
            error = "Boundary assignment Remesh source hash is unavailable.";
            return false;
        }
        return true;
    }

    error = "Boundary assignment source is not a Mesh or completed Remesh.";
    return false;
}

bool sourceMatches(const BoundarySource& a, const BoundarySource& b) {
    return a.kind == b.kind &&
        a.kind != BoundarySourceKind::None &&
        a.canonicalHandle.key == b.canonicalHandle.key &&
        a.surfaceHash == b.surfaceHash &&
        a.triangleCount == b.triangleCount &&
        sameTransform(a.localToWorld, b.localToWorld);
}

void appendConditionTypeHash(uint64_t& hash, const BoundaryData::Face& face) {
    HashBuilder::combine(hash, static_cast<uint64_t>(face.flowType));
    HashBuilder::combine(hash, static_cast<uint64_t>(face.thermalType));
}

void appendConditionValueHash(uint64_t& hash, const BoundaryData::Face& face) {
    HashBuilder::combineFloat(hash, face.velocity.x);
    HashBuilder::combineFloat(hash, face.velocity.y);
    HashBuilder::combineFloat(hash, face.velocity.z);
    HashBuilder::combineFloat(hash, face.temperatureC);
    HashBuilder::combineFloat(hash, face.heatFlux);
    HashBuilder::combineFloat(hash, face.htc);
    HashBuilder::combineFloat(hash, face.inflowTemperatureC);
}

} // namespace

bool resolveBoundaryConditions(
    const PackageCompileContext& context,
    const VoronoiData& voronoi,
    const VoronoiPackage& domainPackage,
    const BoundaryData* boundary,
    ResolvedBoundaryConditions& out,
    std::vector<std::string>& errors) {
    out = {};
    const uint32_t elementCount =
        static_cast<uint32_t>(domainPackage.domainTriangleIndices.size() / 3);
    if (domainPackage.domainTriangleIndices.size() % 3 != 0) {
        errors.push_back("Voronoi domain triangle index data is malformed.");
        return false;
    }
    BoundarySource domainSource;
    std::string sourceError;
    if (!resolveBoundarySource(
            context, voronoi.domainSourceHandle, domainSource, sourceError)) {
        errors.push_back("Voronoi domain source cannot be resolved for boundary assignments: " +
                         sourceError);
        return false;
    }

    if (domainSource.triangleCount != elementCount) {
        errors.push_back(
            "Voronoi domain source triangle count does not match the compiled domain surface.");
        return false;
    }

    std::unordered_map<uint32_t, uint32_t> remeshOrdinal;
    if (domainSource.kind == BoundarySourceKind::Remesh) {
        const std::vector<uint32_t>& rawIds = *domainSource.intrinsicFaceIds;
        remeshOrdinal.reserve(rawIds.size() * 2);
        for (uint32_t compact = 0; compact < rawIds.size(); ++compact) {
            if (!remeshOrdinal.emplace(rawIds[compact], compact).second) {
                errors.push_back("Remesh intrinsic face mapping contains duplicate IDs.");
                return false;
            }
        }
    }

    BoundaryData::Face defaultCondition{};
    out.conditions.push_back(defaultCondition);
    out.conditionByElement.assign(elementCount, 0u);

    if (boundary) {
        for (const BoundaryData::Assignment& assignment : boundary->assignments) {
            const GroupData* group = context.payloads.get<GroupData>(assignment.groupHandle);
            if (!group) {
                errors.push_back("Boundary assignment Group payload is unavailable.");
                return false;
            }
            if (group->group.elementType != MeshElementType::Face ||
                group->group.elements.empty()) {
                errors.push_back("Boundary assignment Group must contain a nonempty face selection.");
                return false;
            }

            BoundarySource groupSource;
            std::string groupError;
            if (!resolveBoundarySource(
                    context, group->sourceHandle, groupSource, groupError)) {
                errors.push_back("Boundary assignment Group source cannot be resolved: " +
                                 groupError);
                return false;
            }
            if (!sourceMatches(domainSource, groupSource)) {
                errors.push_back(
                    "Boundary assignment Group refers to geometry that does not match the Voronoi Domain source.");
                return false;
            }

            const uint32_t conditionIndex =
                static_cast<uint32_t>(out.conditions.size());
            out.conditions.push_back(assignment.condition);

            for (uint64_t element : group->group.elements) {
                if (element > std::numeric_limits<uint32_t>::max()) {
                    errors.push_back("Boundary assignment element index exceeds 32-bit range.");
                    return false;
                }
                uint32_t compact = 0;
                if (domainSource.kind == BoundarySourceKind::Mesh) {
                    const uint32_t triangle = static_cast<uint32_t>(element);
                    if (triangle >= elementCount) {
                        errors.push_back("Boundary assignment Mesh face index is out of range.");
                        return false;
                    }
                    compact = triangle;
                } else {
                    const auto it = remeshOrdinal.find(static_cast<uint32_t>(element));
                    if (it == remeshOrdinal.end()) {
                        errors.push_back("Boundary assignment Remesh intrinsic face is out of range.");
                        return false;
                    }
                    compact = it->second;
                }
                if (compact >= out.conditionByElement.size()) {
                    errors.push_back("Boundary assignment mapped face index is out of range.");
                    return false;
                }
                out.conditionByElement[compact] = conditionIndex;
            }
        }
    }

    uint64_t mappingHash = HashBuilder::start();
    HashBuilder::combine(mappingHash, static_cast<uint64_t>(elementCount));
    HashBuilder::combine(mappingHash, static_cast<uint64_t>(out.conditions.size()));
    for (uint32_t index : out.conditionByElement) {
        HashBuilder::combine(mappingHash, static_cast<uint64_t>(index));
    }
    uint64_t typeHash = HashBuilder::start();
    HashBuilder::combine(typeHash, static_cast<uint64_t>(out.conditions.size()));
    for (const BoundaryData::Face& condition : out.conditions) {
        appendConditionTypeHash(typeHash, condition);
    }
    uint64_t valueHash = HashBuilder::start();
    HashBuilder::combine(valueHash, static_cast<uint64_t>(out.conditions.size()));
    for (const BoundaryData::Face& condition : out.conditions) {
        appendConditionValueHash(valueHash, condition);
    }
    out.mappingHash = mappingHash;
    out.typeHash = typeHash;
    out.valueHash = valueHash;
    return true;
}

}
