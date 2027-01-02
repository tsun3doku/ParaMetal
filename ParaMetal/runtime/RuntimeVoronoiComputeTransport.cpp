#include "RuntimeVoronoiComputeTransport.hpp"
#include "runtime/RuntimeProductManager.hpp"
#include "util/GeometryUtils.hpp"

ComputeApplyResult RuntimeVoronoiComputeTransport::apply(
    uint64_t socketKey,
    const VoronoiPackage& package,
    VoronoiProduct& outProduct) {
    if (!controller || !products || socketKey == 0) {
        return ComputeApplyResult::Failed;
    }

    const uint64_t computeHash = package.hashes.simulation;

    if (package.pointPositions.empty() ||
        package.domainPositions.empty() ||
        package.domainTriangleIndices.empty() ||
        package.domainTriangleIndices.size() % 3u != 0u ||
        !products->isCurrent<PointProduct>(package.pointsProduct) ||
        package.embeddedRemeshProducts.size() != package.embeddedLocalToWorld.size() ||
        package.embeddedRemeshProducts.size() != package.embeddedModelProducts.size()) {
        return ComputeApplyResult::Failed;
    }

    if (controller->getCurrentComputeHash(socketKey) == computeHash) {
        return ComputeApplyResult::Unchanged;
    }

    VoronoiSystemComputeController::Config config{};
    config.voxelResolution = package.voxelResolution;
    config.lloydIterations = package.lloydIterations;
    config.lloydVolumeThreshold = package.lloydVolumeThreshold;
    config.lloydDamping = package.lloydDamping;
    config.contactRange = package.contactRange;
    config.domainPositions = package.domainPositions;
    config.domainTriangleIndices = package.domainTriangleIndices;
    for (const glm::vec3& position : config.domainPositions) {
        if (!GeometryUtils::isFinite(position)) {
            return ComputeApplyResult::Failed;
        }
    }
    for (uint32_t index : config.domainTriangleIndices) {
        if (index >= config.domainPositions.size()) {
            return ComputeApplyResult::Failed;
        }
    }

    config.volumePadding = package.volumePadding;
    config.pointPositions = package.pointPositions;
    config.embeddedRuntimeModelIds.reserve(package.embeddedRemeshProducts.size());
    config.embeddedPositions.reserve(package.embeddedRemeshProducts.size());
    config.embeddedTriangleIndices.reserve(package.embeddedRemeshProducts.size());
    config.embeddedIntrinsicPositions.reserve(package.embeddedRemeshProducts.size());
    config.embeddedIntrinsicVertexLocationTypes.reserve(package.embeddedRemeshProducts.size());
    config.embeddedIntrinsicVertexElementIds.reserve(package.embeddedRemeshProducts.size());
    config.embeddedIntrinsicVertexBaryCoords.reserve(package.embeddedRemeshProducts.size());
    for (size_t i = 0; i < package.embeddedRemeshProducts.size(); ++i) {
        if (!products->isCurrent<RemeshProduct>(package.embeddedRemeshProducts[i])) {
            return ComputeApplyResult::Failed;
        }
        const RemeshProduct* remeshProduct = products->resolve<RemeshProduct>(package.embeddedRemeshProducts[i]);
        if (!remeshProduct || remeshProduct->runtimeModelId == 0 ||
            remeshProduct->surfaceVertexLocationTypes.size() != remeshProduct->surfacePositions.size() ||
            remeshProduct->surfaceVertexElementIds.size() != remeshProduct->surfacePositions.size() ||
            remeshProduct->surfaceVertexBaryCoords.size() != remeshProduct->surfacePositions.size()) {
            return ComputeApplyResult::Failed;
        }
        const glm::mat4 transform = toMat4(package.embeddedLocalToWorld[i]);
        std::vector<glm::vec3> positions;
        positions.reserve(remeshProduct->geometryPositions.size());
        for (const glm::vec3& position : remeshProduct->geometryPositions) {
            positions.push_back(glm::vec3(transform * glm::vec4(position, 1.0f)));
        }
        std::vector<glm::vec3> surfacePositions;
        surfacePositions.reserve(remeshProduct->surfacePositions.size());
        for (const glm::vec3& position : remeshProduct->surfacePositions) {
            surfacePositions.push_back(glm::vec3(transform * glm::vec4(position, 1.0f)));
        }
        config.embeddedRuntimeModelIds.push_back(remeshProduct->runtimeModelId);
        config.embeddedPositions.push_back(std::move(positions));
        config.embeddedTriangleIndices.push_back(remeshProduct->geometryTriangleIndices);
        config.embeddedIntrinsicPositions.push_back(std::move(surfacePositions));
        config.embeddedIntrinsicVertexLocationTypes.push_back(remeshProduct->surfaceVertexLocationTypes);
        config.embeddedIntrinsicVertexElementIds.push_back(remeshProduct->surfaceVertexElementIds);
        config.embeddedIntrinsicVertexBaryCoords.push_back(remeshProduct->surfaceVertexBaryCoords);
    }

    config.computeHash = computeHash;

    if (!controller->apply(socketKey, config)) {
        return ComputeApplyResult::Failed;
    }

    outProduct = {};
    if (!controller->buildProduct(socketKey, outProduct)) {
        controller->cancelCandidate(socketKey);
        return ComputeApplyResult::Failed;
    }
    return ComputeApplyResult::Prepared;
}

bool RuntimeVoronoiComputeTransport::commitPending(uint64_t socketKey) {
    return controller && socketKey != 0 && controller->commitPending(socketKey);
}

void RuntimeVoronoiComputeTransport::cancelPending(uint64_t socketKey) {
    if (!controller || socketKey == 0) {
        return;
    }
    controller->cancelCandidate(socketKey);
}

bool RuntimeVoronoiComputeTransport::remove(uint64_t socketKey) {
    if (!controller) {
        return false;
    }
    if (socketKey == 0) {
        return true;
    }
    return controller->remove(socketKey);
}

bool RuntimeVoronoiComputeTransport::hasAnyRetiring() const {
    return controller && controller->hasAnyRetiring();
}

void RuntimeVoronoiComputeTransport::quiescedClear() {
    if (controller) {
        controller->quiescedClear();
    }
}
