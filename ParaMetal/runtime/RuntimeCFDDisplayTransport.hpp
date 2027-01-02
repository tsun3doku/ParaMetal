#pragma once

#include "hash/HashBuilder.hpp"
#include "runtime/CFDDisplayController.hpp"
#include "runtime/package/RuntimePackageManager.hpp"
#include "runtime/RuntimeProductManager.hpp"

#include <cuda_runtime.h>

#include <unordered_set>
#include <memory>
#include <unordered_map>
#include <vector>

class RuntimeCFDDisplayTransport {
public:
    void setController(CFDDisplayController* updatedController) {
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
        for (const auto& [socketKey, package] : registry.cfdSystems()) {
            if (!registry.isPackageCurrent(socketKey)) continue;
            if (visibleKeys.find(socketKey) == visibleKeys.end()) {
                continue;
            }

            CFDDisplayController::Config config{};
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
        const CFDPackage& package,
        CFDDisplayController::Config& outConfig) const {
        if (!controller || !products || socketKey == 0) {
            return false;
        }

        if (!package.display.anyVisible()) {
            return false;
        }

        if (!products->isCurrent<CFDProduct>(package.productHandle)) {
            return false;
        }
        const CFDProduct* product = products->resolve<CFDProduct>(package.productHandle);
        if (!product || !product->isValid()) {
            return false;
        }

        outConfig = {};
        outConfig.showStreamlines = package.display.showStreamlines;
        outConfig.showVelocityPalette = package.display.showVelocityPalette;
        outConfig.showSlice = package.display.showSlice;
        outConfig.showEmbeddedWalls = package.display.showEmbeddedWalls;
        outConfig.sliceAxis = package.display.sliceAxis;
        outConfig.slicePosition = package.display.slicePosition;
        outConfig.showSliceWireframe = package.display.showSliceWireframe;
        outConfig.authoredActive = package.active;
        outConfig.active = package.active;
        outConfig.canonicalToWorldScale = package.canonicalToWorldScale;
        outConfig.streamlineVertexBuffer = product->streamlineVertexBuffer;
        outConfig.streamlineVertexBufferOffset = product->streamlineVertexBufferOffset;
        outConfig.streamlineVertexCount = product->streamlineVertexCount;
        outConfig.fluidNodeCount = product->fluidNodeCount;
        outConfig.velocityBuffer = product->velocityBuffer;
        outConfig.velocityBufferOffset = product->velocityBufferOffset;
        outConfig.gradientBuffer = product->gradientBuffer;
        outConfig.gradientBufferOffset = product->gradientBufferOffset;
        outConfig.centroidBuffer = product->centroidBuffer;
        outConfig.centroidBufferOffset = product->centroidBufferOffset;
        outConfig.fluidCentroidsCuda = product->fluidCentroidsCuda;
        outConfig.faceCellsCuda = product->faceCellsCuda;
        outConfig.cellIncidenceOffsetsCuda = product->cellIncidenceOffsetsCuda;
        outConfig.cellIncidenceFacesCuda = product->cellIncidenceFacesCuda;
        outConfig.flowFaceCount = product->flowFaceCount;
        outConfig.boundaryFacesCuda = product->boundaryFacesCuda;
        outConfig.boundarySourceFaceCuda = product->boundarySourceFaceCuda;
        outConfig.flowBoundaryFaceCount = product->flowBoundaryFaceCount;
        outConfig.embeddedWallBoundary =
            static_cast<uint32_t>(package.domainBoundaryTypes.size());

        uint64_t productDisplayHash = product->hashes.display;

        if (package.domainVoronoiProduct.isValid()) {
            if (!products->isCurrent<VoronoiProduct>(package.domainVoronoiProduct)) {
                return false;
            }
            const VoronoiProduct* voronoi = products->resolve<VoronoiProduct>(package.domainVoronoiProduct);
            if (voronoi && voronoi->isValid()) {
                if (product->hashes.geometry != voronoi->hashes.geometry) {
                    return false;
                }
                outConfig.domainMin = voronoi->domainBoundsMin;
                outConfig.domainMax = voronoi->domainBoundsMax;
                outConfig.hasGlobalDomain = true;
                HashBuilder::combine(productDisplayHash, voronoi->hashes.geometry);
                HashBuilder::combine(productDisplayHash, voronoi->hashes.display);
                if (outConfig.showSlice || outConfig.showEmbeddedWalls) {
                    outConfig.inFaceLoopOffsetsCuda = voronoi->faceLoopOffsetsCuda;
                    outConfig.inLoopVertexOffsetsCuda = voronoi->loopVertexOffsetsCuda;
                    outConfig.inLoopVerticesCuda = voronoi->loopVerticesCuda;
                    outConfig.inFaceCount = voronoi->deviceFaceCount;
                    outConfig.inLoopCount = voronoi->deviceLoopCount;
                    outConfig.inLoopVertexCount = voronoi->deviceLoopVertexCount;
                    if (!outConfig.inFaceLoopOffsetsCuda ||
                        !outConfig.inLoopVertexOffsetsCuda ||
                        !outConfig.inLoopVerticesCuda ||
                        outConfig.inFaceCount == 0u ||
                        outConfig.inLoopCount == 0u ||
                        outConfig.inLoopVertexCount == 0u) {
                        return false;
                    }
                }
                if (outConfig.showSlice) {
                    outConfig.sliceFaceFragmentACuda = voronoi->faceFragmentACuda;
                    outConfig.sliceFaceFragmentBCuda = voronoi->faceFragmentBCuda;
                    outConfig.sliceFaceAreaVectorCuda = voronoi->faceAreaVectorsCuda;
                    outConfig.sliceFragmentToSpaceIndexCuda = voronoi->fragmentToSpaceIndexCuda;
                    outConfig.sliceFragmentCount = voronoi->deviceFragmentCount;
                    outConfig.sliceGeometryHash = voronoi->hashes.geometry;
                    if (!outConfig.sliceFaceFragmentACuda ||
                        !outConfig.sliceFaceFragmentBCuda ||
                        !outConfig.sliceFaceAreaVectorCuda ||
                        !outConfig.sliceFragmentToSpaceIndexCuda ||
                        outConfig.sliceFragmentCount == 0u) {
                        return false;
                    }
                }
                if (outConfig.showEmbeddedWalls) {
                    outConfig.surfaceGeometryHash = voronoi->hashes.geometry;
                    HashBuilder::combine(outConfig.surfaceGeometryHash, package.productHandle.publicationId);
                    if (outConfig.flowBoundaryFaceCount != 0u &&
                        (!outConfig.boundaryFacesCuda || !outConfig.boundarySourceFaceCuda)) {
                        return false;
                    }
                }
            }
        }

        if (outConfig.showEmbeddedWalls && !outConfig.hasGlobalDomain) {
            return false;
        }

        outConfig.displayHash = buildCFDDisplayHash(outConfig, productDisplayHash);
        HashBuilder::combine(outConfig.displayHash, package.productHandle.publicationId);
        return true;
    }

    CFDDisplayController* controller = nullptr;
    RuntimeProductManager* products = nullptr;
    std::unordered_set<uint64_t> activeSocketKeys;
};
