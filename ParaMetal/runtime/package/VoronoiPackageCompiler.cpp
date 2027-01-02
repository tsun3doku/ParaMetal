#include "VoronoiPackageCompiler.hpp"

#include "PackageCompileContext.hpp"
#include "domain/GeometryData.hpp"
#include "domain/RemeshData.hpp"
#include "domain/VoronoiData.hpp"
#include "hash/HashBuilder.hpp"
#include "hash/HashProductHandle.hpp"
#include "nodegraph/NodePayloadRegistry.hpp"
#include "nodegraph/NodeVoronoiParams.hpp"
#include "runtime/package/RuntimePackageManager.hpp"
#include "runtime/package/RuntimePackages.hpp"
#include "runtime/package/passes/CoordinatePass.hpp"
#include "util/GeometryUtils.hpp"
#include "util/Units.hpp"

#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace runtimepackage {

static bool isFiniteVec3(const glm::vec3& value) {
    return GeometryUtils::isFinite(value);
}

static void sealVoronoiPackage(VoronoiPackage& package, const HashValues& authoredHashes) {
    uint64_t geometryHash = HashBuilder::start();
    HashBuilder::combine(geometryHash, authoredHashes.full);
    HashBuilder::combine(geometryHash, static_cast<uint64_t>(package.voxelResolution));
    HashBuilder::combineFloat(geometryHash, package.volumePadding);
    HashBuilder::combineFloat(geometryHash, package.contactRange);
    HashBuilder::combine(geometryHash, static_cast<uint64_t>(package.lloydIterations));
    HashBuilder::combineFloat(geometryHash, package.lloydVolumeThreshold);
    HashBuilder::combineFloat(geometryHash, package.lloydDamping);
    combineProductHandleHash(geometryHash, package.pointsProduct, HashDomain::Geometry);
    HashBuilder::combinePodVector(geometryHash, package.domainPositions);
    HashBuilder::combinePodVector(geometryHash, package.domainTriangleIndices);
    HashBuilder::combine(geometryHash, static_cast<uint64_t>(package.embeddedRemeshProducts.size()));
    for (const ProductHandle& handle : package.embeddedRemeshProducts) {
        combineProductHandleHash(geometryHash, handle, HashDomain::Geometry);
    }
    for (const ProductHandle& handle : package.embeddedModelProducts) {
        combineProductHandleHash(geometryHash, handle, HashDomain::Geometry);
    }
    for (const std::array<float, 16>& transform : package.embeddedLocalToWorld) {
        HashBuilder::combinePod(geometryHash, transform);
    }
    combineProductHandleHash(geometryHash, package.domainModelProduct, HashDomain::Geometry);
    HashBuilder::combinePodVector(geometryHash, package.pointPositions);
    HashBuilder::combineFloat(geometryHash, package.canonicalToWorldScale);

    uint64_t displayHash = HashBuilder::start();
    HashBuilder::combine(displayHash, static_cast<uint64_t>(package.display.showDomainVoronoi ? 1u : 0u));
    HashBuilder::combine(displayHash, static_cast<uint64_t>(package.display.showEmbeddedVoronoi ? 1u : 0u));
    HashBuilder::combine(displayHash, static_cast<uint64_t>(package.display.showPoints ? 1u : 0u));

    uint64_t fullHash = HashBuilder::start();
    HashBuilder::combine(fullHash, geometryHash);
    HashBuilder::combine(fullHash, displayHash);

    package.hashes.geometry = geometryHash;
    package.hashes.simulation = geometryHash;
    package.hashes.full = fullHash;
    package.hashes.display = displayHash;
    package.hashes.properties = 0;
}

static bool resolveDomainSurface(
    const PackageCompileContext& context,
    const VoronoiData& voronoi,
    std::vector<glm::vec3>& outPositions,
    std::vector<uint32_t>& outTriangleIndices,
    ProductHandle& outDomainModelProduct,
    std::string& error) {
    outPositions.clear();
    outTriangleIndices.clear();
    outDomainModelProduct = {};

    if (voronoi.domainSourceHandle.key == 0) {
        error = "Voronoi requires a connected Domain input.";
        return false;
    }

    const float factor = units::canonicalToWorldScale(context.worldUnit);
    if (!(factor > 0.0f) || !std::isfinite(factor)) {
        error = "World unit scale is invalid.";
        return false;
    }

    NodeDataHandle geometryHandle{};
    if (const GeometryData* geometry =
            context.payloads.resolveGeometry(voronoi.domainSourceHandle, &geometryHandle)) {
        if (geometryHandle.key == 0 ||
            geometry->vertexPositions.size() % 3 != 0 ||
            geometry->triangleIndices.empty() ||
            geometry->triangleIndices.size() % 3 != 0) {
            error = "Voronoi Domain Mesh has no complete triangle surface.";
            return false;
        }
        const ModelPackage* modelPackage =
            context.packages.findAny<ModelPackage>(geometryHandle.key);
        if (!modelPackage || !modelPackage->productHandle.isValid()) {
            error = "Voronoi Domain Mesh has no source model product.";
            return false;
        }
        outDomainModelProduct = modelPackage->productHandle;
        std::array<float, 16> localToWorld{};
        if (!context.payloads.resolveLocalToWorld(voronoi.domainSourceHandle, localToWorld)) {
            error = "Voronoi Domain Mesh placement is unavailable.";
            return false;
        }
        CoordinatePass::scaleTranslation(localToWorld, factor);
        const glm::mat4 transform = toMat4(localToWorld);
        const size_t vertexCount = geometry->vertexPositions.size() / 3;
        outPositions.reserve(vertexCount);
        for (size_t i = 0; i < vertexCount; ++i) {
            const glm::vec3 local(
                geometry->vertexPositions[3 * i + 0] * factor,
                geometry->vertexPositions[3 * i + 1] * factor,
                geometry->vertexPositions[3 * i + 2] * factor);
            const glm::vec3 world = glm::vec3(transform * glm::vec4(local, 1.0f));
            if (!isFiniteVec3(world)) {
                error = "Voronoi Domain Mesh contains a non-finite world position.";
                return false;
            }
            outPositions.push_back(world);
        }
        outTriangleIndices = geometry->triangleIndices;
    } else {
        NodeDataHandle remeshHandle{};
        const RemeshData* remesh =
            context.payloads.resolveRemesh(voronoi.domainSourceHandle, &remeshHandle);
        if (!remesh || remeshHandle.key == 0 || !remesh->active ||
            remesh->surfacePositions.empty() ||
            remesh->surfaceTriangleIndices.empty() ||
            remesh->surfaceTriangleIndices.size() % 3 != 0) {
            error = "Voronoi Domain is not a completed Mesh or Remesh surface.";
            return false;
        }
        const RemeshPackage* remeshPackage =
            context.packages.findAny<RemeshPackage>(remeshHandle.key);
        if (!remeshPackage) {
            error = "Voronoi Domain Remesh package is unavailable.";
            return false;
        }
        const ModelPackage* modelPackage = remeshPackage->sourceModelProduct.isValid()
            ? context.packages.findAny<ModelPackage>(
                  remeshPackage->sourceModelProduct.outputSocketKey)
            : nullptr;
        if (!modelPackage || !modelPackage->productHandle.isValid()) {
            error = "Voronoi Domain Remesh has no source model product.";
            return false;
        }
        outDomainModelProduct = modelPackage->productHandle;
        const glm::mat4 transform = toMat4(remeshPackage->localToWorld);
        outPositions.reserve(remesh->surfacePositions.size());
        for (const glm::vec3& position : remesh->surfacePositions) {
            const glm::vec3 world = glm::vec3(transform * glm::vec4(position, 1.0f));
            if (!isFiniteVec3(world)) {
                error = "Voronoi Domain Remesh contains a non-finite world position.";
                return false;
            }
            outPositions.push_back(world);
        }
        outTriangleIndices = remesh->surfaceTriangleIndices;
    }

    if (outPositions.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
        error = "Voronoi Domain vertex count exceeds 32-bit capacity.";
        return false;
    }
    for (uint32_t index : outTriangleIndices) {
        if (index >= outPositions.size()) {
            error = "Voronoi Domain triangle index is out of range.";
            return false;
        }
    }
    if (outTriangleIndices.empty()) {
        error = "Voronoi Domain surface has no triangles.";
        return false;
    }
    return true;
}

bool compileVoronoiPackage(const PackageCompileContext& context) {
    const VoronoiData* voronoi = context.payloads.get<VoronoiData>(context.output.payloadHandle);
    if (!voronoi) {
        context.errors.push_back("Voronoi package is missing its authored payload.");
        return false;
    }
    if (!voronoi->active) {
        return true;
    }

    const PointPackage* points = context.packages.findAny<PointPackage>(
        voronoi->pointsPayloadHandle.key);
    if (!points || points->positions.empty()) {
        context.errors.push_back("Voronoi package is missing its upstream point package.");
        return false;
    }
    if (!points->productHandle.isValid()) {
        context.errors.push_back("Voronoi package is missing its upstream point product.");
        return false;
    }

    VoronoiPackage package{};
    const VoronoiPackage* previous = context.packages.findStored<VoronoiPackage>(context.outputSocketKey);
    package.productHandle = previous ? previous->productHandle : ProductHandle{};
    package.active = voronoi->active;
    package.voxelResolution = voronoi->voxelResolution;
    package.volumePadding = voronoi->volumePadding;
    package.lloydIterations = voronoi->lloydIterations;
    package.lloydVolumeThreshold = voronoi->lloydVolumeThreshold;
    package.lloydDamping = voronoi->lloydDamping;
    package.contactRange = voronoi->contactRange;
    package.pointsProduct = points->productHandle;
    const VoronoiNodeParams params = readVoronoiNodeParams(context.node);
    package.display.showDomainVoronoi = params.preview.showDomainVoronoi;
    package.display.showEmbeddedVoronoi = params.preview.showEmbeddedVoronoi;
    package.display.showPoints = params.preview.showPoints;

    std::string domainError;
    if (!resolveDomainSurface(
            context, *voronoi, package.domainPositions,
            package.domainTriangleIndices, package.domainModelProduct,
            domainError)) {
        context.errors.push_back(std::move(domainError));
        return false;
    }

    glm::vec3 domainMin(std::numeric_limits<float>::max());
    glm::vec3 domainMax(-std::numeric_limits<float>::max());
    for (const glm::vec3& position : package.domainPositions) {
        domainMin = glm::min(domainMin, position);
        domainMax = glm::max(domainMax, position);
    }
    const glm::vec3 domainExtent = domainMax - domainMin;
    if (!(domainExtent.x > 0.0f) || !(domainExtent.y > 0.0f) ||
        !(domainExtent.z > 0.0f) || !isFiniteVec3(domainExtent)) {
        context.errors.push_back("Voronoi domain geometry bounds are degenerate.");
        return false;
    }

    std::unordered_set<uint64_t> seenRemeshKeys;
    std::vector<NodeDataHandle> remeshHandles;
    remeshHandles.reserve(voronoi->embeddedRemeshHandles.size());
    for (const NodeDataHandle& remeshHandle : voronoi->embeddedRemeshHandles) {
        NodeDataHandle resolvedRemeshHandle{};
        const RemeshData* remeshData = context.payloads.resolveRemesh(
            remeshHandle, &resolvedRemeshHandle);
        const uint64_t remeshKey = resolvedRemeshHandle.key;
        if (!remeshData || remeshKey == 0 ||
            !seenRemeshKeys.insert(remeshKey).second) {
            context.errors.push_back("Voronoi domain contains an empty or duplicate remesh payload.");
            return false;
        }
        const RemeshPackage* remesh = context.packages.findAny<RemeshPackage>(remeshKey);
        const ModelPackage* model = remesh
            ? context.packages.findAny<ModelPackage>(remesh->sourceModelProduct.outputSocketKey)
            : nullptr;
        if (!remesh || !model ||
            !remesh->productHandle.isValid() || !model->productHandle.isValid()) {
            context.errors.push_back("Voronoi domain is missing an upstream remesh product.");
            return false;
        }
        remeshHandles.push_back(resolvedRemeshHandle);
        package.embeddedRemeshProducts.push_back(remesh->productHandle);
        package.embeddedModelProducts.push_back(model->productHandle);
        package.displayDependencyKeys.push_back(remesh->productHandle.outputSocketKey);
    }

    CoordinatePass{}.run(package, context.worldUnit);
    const glm::mat4 pointTransform = toMat4(points->localToWorld);
    package.pointPositions = points->positions;
    for (glm::vec4& position : package.pointPositions) {
        position = pointTransform * position;
    }

    if (package.voxelResolution < 2) {
        context.errors.push_back("Voronoi domain requires voxelResolution >= 2.");
        return false;
    }
    if (package.pointPositions.empty()) {
        context.errors.push_back("Voronoi domain has no point set.");
        return false;
    }

    constexpr float epsilon = 1e-4f;
    for (const glm::vec4& seed : package.pointPositions) {
        if (!GeometryUtils::isFinite(glm::vec3(seed)) ||
            !std::isfinite(seed.w)) {
            context.errors.push_back("Voronoi seed position is not finite.");
            return false;
        }
    }

    for (const NodeDataHandle& remeshHandle : remeshHandles) {
        const RemeshPackage* remesh =
            context.packages.findAny<RemeshPackage>(remeshHandle.key);
        const RemeshData* completed =
            context.payloads.get<RemeshData>(remeshHandle);
        if (!remesh || !completed || completed->surfacePositions.empty()) {
            context.errors.push_back("Voronoi domain cannot resolve completed Remesh surface.");
            return false;
        }
        package.embeddedLocalToWorld.push_back(remesh->localToWorld);

        const glm::mat4 remeshTransform = toMat4(remesh->localToWorld);
        for (const glm::vec3& position : completed->surfacePositions) {
            const glm::vec3 worldPosition =
                glm::vec3(remeshTransform * glm::vec4(position, 1.0f));
            if (!isFiniteVec3(worldPosition) ||
                glm::any(glm::lessThan(worldPosition, domainMin - glm::vec3(epsilon))) ||
                glm::any(glm::greaterThan(worldPosition, domainMax + glm::vec3(epsilon)))) {
                context.errors.push_back(
                    "Voronoi embedded remesh " + std::to_string(remeshHandle.key) +
                    " lies outside the simulation domain bounds.");
                return false;
            }
        }
    }

    sealVoronoiPackage(package, context.output.hashes);
    context.packages.apply<VoronoiPackage>(context.outputSocketKey, std::move(package));
    return true;
}

}
