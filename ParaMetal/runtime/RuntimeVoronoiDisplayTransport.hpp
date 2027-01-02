#pragma once

#include "runtime/ProductHandle.hpp"
#include "runtime/package/RuntimePackageManager.hpp"
#include "runtime/RuntimeProductManager.hpp"
#include "runtime/VoronoiDisplayController.hpp"
#include "util/StencilValues.hpp"

#include <iostream>
#include <unordered_set>
#include <utility>
#include <vector>

class RuntimeVoronoiDisplayTransport {
public:
    void setController(VoronoiDisplayController* updatedController) {
        controller = updatedController;
    }

    void setProducts(RuntimeProductManager* updatedProducts) {
        products = updatedProducts;
    }

    void sync(const RuntimePackageManager& registry, const std::unordered_set<uint64_t>& visibleKeys) {
        if (!controller) {
            return;
        }

        std::unordered_set<uint64_t> nextSocketKeys;
        for (const auto& [socketKey, package] : registry.voronois()) {
            if (!registry.isPackageCurrent(socketKey)) continue;
            if (visibleKeys.find(socketKey) == visibleKeys.end()) {
                continue;
            }

            VoronoiDisplayController::Config config{};
            if (!tryBuildConfig(socketKey, package, config)) {
                controller->remove(socketKey);
                continue;
            }

            controller->apply(socketKey, config);
            nextSocketKeys.insert(socketKey);
        }

        for (uint64_t socketKey : activeSocketKeys) {
            if (nextSocketKeys.find(socketKey) == nextSocketKeys.end()) {
                controller->remove(socketKey);
            }
        }
        activeSocketKeys = nextSocketKeys;
    }

    void finalizeSync() {
        if (!controller) {
            return;
        }

        controller->finalizeSync();
    }

    void detach(uint64_t socketKey) {
        if (!controller || socketKey == 0) {
            return;
        }
        controller->remove(socketKey);
        activeSocketKeys.erase(socketKey);
    }

    void detachAll() {
        for (uint64_t socketKey : activeSocketKeys) {
            if (controller) {
                controller->remove(socketKey);
            }
        }
        activeSocketKeys.clear();
    }

private:
    bool tryBuildConfig(
        uint64_t socketKey,
        const VoronoiPackage& package,
        VoronoiDisplayController::Config& outConfig) const {
        if (!controller || !products || socketKey == 0) {
            return false;
        }
        if (!package.display.showDomainVoronoi &&
            !package.display.showEmbeddedVoronoi &&
            !package.display.showPoints) {
            return false;
        }

        if (!products->isCurrent<VoronoiProduct>(package.productHandle)) {
            return false;
        }
        const VoronoiProduct* computeProduct = products->resolve<VoronoiProduct>(package.productHandle);
        if (!computeProduct || !computeProduct->isValid()) {
            return false;
        }
        const bool surfaceGeometryAvailable = computeProduct->surfaceVertexCount != 0u &&
            package.embeddedModelProducts.size() == computeProduct->embeddedSurfaceVertexCounts.size();
        uint32_t domainRuntimeModelId = 0u;
        std::vector<uint32_t> embeddedRuntimeModelIds;
        bool surfaceSourcesValid = surfaceGeometryAvailable &&
            (package.display.showDomainVoronoi ||
             package.display.showEmbeddedVoronoi);
        if (surfaceSourcesValid) {
            const auto resolveModelId = [&](const ProductHandle& handle) -> uint32_t {
                if (!products->isCurrent<ModelProduct>(handle)) {
                    return 0u;
                }
                const ModelProduct* sourceProduct =
                    products->resolve<ModelProduct>(handle);
                if (!sourceProduct ||
                    sourceProduct->runtimeModelId == 0u ||
                    sourceProduct->runtimeModelId > stencil::MaxModelId) {
                    return 0u;
                }
                return sourceProduct->runtimeModelId;
            };

            domainRuntimeModelId = resolveModelId(package.domainModelProduct);
            if (domainRuntimeModelId == 0u) {
                std::cerr << "[VoronoiDisplayTransport] invalid domain source model socketKey="
                          << socketKey << std::endl;
                surfaceSourcesValid = false;
            }
            embeddedRuntimeModelIds.reserve(package.embeddedModelProducts.size());
            for (size_t i = 0u; i < package.embeddedModelProducts.size(); ++i) {
                const uint32_t runtimeModelId =
                    resolveModelId(package.embeddedModelProducts[i]);
                if (runtimeModelId == 0u) {
                    std::cerr << "[VoronoiDisplayTransport] invalid embedded source model socketKey="
                              << socketKey << " sourceIndex=" << i << std::endl;
                    surfaceSourcesValid = false;
                    break;
                }
                embeddedRuntimeModelIds.push_back(runtimeModelId);
            }
        }

        outConfig = {};
        outConfig.seedCount = computeProduct->deviceSeedCount;
        outConfig.seedPositionBuffer = computeProduct->seedPositionBuffer;
        outConfig.seedPositionBufferOffset = computeProduct->seedPositionBufferOffset;
        outConfig.pointVertexBuffer = computeProduct->pointVertexBuffer;
        outConfig.pointVertexBufferOffset = computeProduct->pointVertexBufferOffset;
        if (surfaceSourcesValid) {
            outConfig.surfaceVertexCount = computeProduct->surfaceVertexCount;
            outConfig.domainRuntimeModelId = domainRuntimeModelId;
            outConfig.domainSurfaceVertexCount = computeProduct->domainSurfaceVertexCount;
            outConfig.embeddedSurfaceVertexCounts = computeProduct->embeddedSurfaceVertexCounts;
            outConfig.embeddedRuntimeModelIds = std::move(embeddedRuntimeModelIds);
            outConfig.surfaceVertexBuffer = computeProduct->surfaceVertexBuffer;
            outConfig.surfaceVertexBufferOffset = computeProduct->surfaceVertexBufferOffset;
            outConfig.cellNeighborOffsetsBuffer = computeProduct->cellNeighborOffsetsBuffer;
            outConfig.cellNeighborOffsetsBufferOffset = computeProduct->cellNeighborOffsetsBufferOffset;
            outConfig.cellNeighborsBuffer = computeProduct->cellNeighborsBuffer;
            outConfig.cellNeighborsBufferOffset = computeProduct->cellNeighborsBufferOffset;
        }
        outConfig.canonicalToWorldScale = package.canonicalToWorldScale;
        const bool surfaceBuffersValid =
            surfaceSourcesValid &&
            outConfig.surfaceVertexBuffer != VK_NULL_HANDLE &&
            outConfig.seedPositionBuffer != VK_NULL_HANDLE &&
            outConfig.cellNeighborOffsetsBuffer != VK_NULL_HANDLE &&
            outConfig.cellNeighborsBuffer != VK_NULL_HANDLE;
        uint64_t embeddedVertexCount = 0u;
        for (uint32_t count : outConfig.embeddedSurfaceVertexCounts) {
            embeddedVertexCount += uint64_t(count);
        }
        outConfig.showDomainVoronoi = package.display.showDomainVoronoi &&
            surfaceBuffersValid &&
            outConfig.domainSurfaceVertexCount != 0u;
        outConfig.showEmbeddedVoronoi = package.display.showEmbeddedVoronoi &&
            surfaceBuffersValid &&
            embeddedVertexCount != 0u;
        outConfig.showPoints = package.display.showPoints &&
            outConfig.seedCount != 0u &&
            outConfig.pointVertexBuffer != VK_NULL_HANDLE;
        if (!outConfig.anyVisible()) {
            return false;
        }

        outConfig.displayHash = buildDisplayHash(outConfig, computeProduct->hashes.display);
        HashBuilder::combine(outConfig.displayHash, package.productHandle.publicationId);
        return true;
    }

    VoronoiDisplayController* controller = nullptr;
    RuntimeProductManager* products = nullptr;
    std::unordered_set<uint64_t> activeSocketKeys;
};
