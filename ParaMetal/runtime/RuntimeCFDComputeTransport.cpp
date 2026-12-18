#include "RuntimeCFDComputeTransport.hpp"
#include "runtime/RuntimeProductManager.hpp"

#include <iostream>

ComputeApplyResult RuntimeCFDComputeTransport::apply(
    uint64_t socketKey,
    const CFDPackage& package,
    CFDProduct& outProduct) {
    if (!controller || !products || socketKey == 0) {
        return ComputeApplyResult::Failed;
    }

    if (!products->isCurrent<VoronoiProduct>(package.domainVoronoiProduct)) {
        return ComputeApplyResult::Failed;
    }

    const uint64_t computeHash = package.hashes.simulation;
    const VoronoiProduct* voronoiProduct = products->resolve<VoronoiProduct>(
        package.domainVoronoiProduct);
    if (voronoiProduct &&
        controller->getCurrentComputeHash(socketKey) == computeHash &&
        controller->getCurrentGeometryHash(socketKey) == voronoiProduct->hashes.geometry) {
        return ComputeApplyResult::Unchanged;
    }

    cfd::CFDSystemComputeController::Config config{};
    if (!tryBuildConfig(socketKey, package, config)) {
        return ComputeApplyResult::Failed;
    }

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

bool RuntimeCFDComputeTransport::commitPending(uint64_t socketKey) {
    return controller && socketKey != 0 && controller->commitPending(socketKey);
}

void RuntimeCFDComputeTransport::cancelPending(uint64_t socketKey) {
    if (!controller || socketKey == 0) {
        return;
    }
    controller->cancelCandidate(socketKey);
}

bool RuntimeCFDComputeTransport::remove(uint64_t socketKey) {
    if (!controller) {
        return false;
    }
    if (socketKey == 0) {
        return true;
    }
    return controller->remove(socketKey);
}

bool RuntimeCFDComputeTransport::hasAnyRetiring() const {
    return controller && controller->hasAnyRetiring();
}

void RuntimeCFDComputeTransport::quiescedClear() {
    if (controller) {
        controller->quiescedClear();
    }
}

bool RuntimeCFDComputeTransport::tryBuildConfig(
    uint64_t socketKey,
    const CFDPackage& package,
    cfd::CFDSystemComputeController::Config& outConfig) const {
    if (!products->isCurrent<VoronoiProduct>(package.domainVoronoiProduct)) {
        return false;
    }
    const VoronoiProduct* voronoiProduct = products->resolve<VoronoiProduct>(
        package.domainVoronoiProduct);
    if (!voronoiProduct || !voronoiProduct->isValid()) {
        return false;
    }
    if (!voronoiProduct->hasUniqueSeedToSpaceMapping ||
        voronoiProduct->seedToSpaceIndexCuda == nullptr ||
        voronoiProduct->spaceToFragmentIndexCuda == nullptr ||
        voronoiProduct->deviceSeedCount == 0 ||
        voronoiProduct->deviceSpaceFragmentCount == 0) {
        std::cerr << "[RuntimeCFDComputeTransport] CFD requires a unique seed-to-Space mapping for socket "
                  << socketKey << std::endl;
        return false;
    }

    outConfig = {};
    outConfig.inFragmentOwnerModelIds = voronoiProduct->fragmentOwnerModelIdsCuda;
    outConfig.inFragmentCentroids = voronoiProduct->fragmentCentroidsCuda;
    outConfig.inFragmentVolumes = voronoiProduct->fragmentVolumesCuda;
    outConfig.inFaceFragmentA = voronoiProduct->faceFragmentACuda;
    outConfig.inFaceFragmentB = voronoiProduct->faceFragmentBCuda;
    outConfig.inFaceAreasA = voronoiProduct->faceAreasACuda;
    outConfig.inFaceAreasB = voronoiProduct->faceAreasBCuda;
    outConfig.inFaceAreaVectorsA = voronoiProduct->faceAreaVectorsACuda;
    outConfig.inFaceAreaVectorsB = voronoiProduct->faceAreaVectorsBCuda;
    outConfig.inFaceMomentsA = voronoiProduct->faceMomentsACuda;
    outConfig.inFaceMomentsB = voronoiProduct->faceMomentsBCuda;
    outConfig.inFaceTypes = voronoiProduct->faceTypesCuda;
    outConfig.inFaceDomainFaces = voronoiProduct->faceDomainFacesCuda;
    outConfig.inBoundaryFaceIndices = voronoiProduct->boundaryFaceIndicesCuda;
    outConfig.inFaceLoopOffsets = voronoiProduct->faceLoopOffsetsCuda;
    outConfig.inLoopVertexOffsets = voronoiProduct->loopVertexOffsetsCuda;
    outConfig.inLoopVertices = voronoiProduct->loopVerticesCuda;
    outConfig.inSeedToSpaceIndex = voronoiProduct->seedToSpaceIndexCuda;
    outConfig.inSpaceToFragmentIndex = voronoiProduct->spaceToFragmentIndexCuda;
    outConfig.inFragmentCount = voronoiProduct->deviceFragmentCount;
    outConfig.inFaceCount = voronoiProduct->deviceFaceCount;
    outConfig.inLoopCount = voronoiProduct->deviceLoopCount;
    outConfig.inLoopVertexCount = voronoiProduct->deviceLoopVertexCount;
    outConfig.inBoundaryFaceCount = voronoiProduct->deviceBoundaryFaceCount;
    outConfig.inSeedCount = voronoiProduct->deviceSeedCount;
    outConfig.inSpaceFragmentCount = voronoiProduct->deviceSpaceFragmentCount;
    outConfig.domainMin = voronoiProduct->domainMin;
    outConfig.domainMax = voronoiProduct->domainMax;
    outConfig.volumeGridMin = voronoiProduct->volumeGridMin;
    outConfig.volumeGridDim = voronoiProduct->volumeGridDim;
    outConfig.volumeGridCellSize = voronoiProduct->volumeGridCellSize;

    outConfig.seedIdGridBuffer = voronoiProduct->globalSeedIdGridBuffer;
    outConfig.seedIdGridBufferOffset = voronoiProduct->globalSeedIdGridBufferOffset;
    outConfig.hasUniqueSeedToSpaceMapping = true;
    outConfig.geometryHash = voronoiProduct->hashes.geometry;
    outConfig.kinematicViscosity = package.fluid.kinematicViscosity;
    outConfig.initialVelocity = package.initialVelocity;
    outConfig.fixedTimeStep = package.fixedTimeStep;
    outConfig.targetCourant = package.targetCourant;
    outConfig.pressureIterations = package.pressureIterations;
    outConfig.pressureTolerance = package.pressureTolerance;
    outConfig.simulationDuration = package.simulationDuration;
    outConfig.timeScheme = package.timeScheme;
    outConfig.momentumFlux = package.momentumFlux;
    outConfig.viscosityModel = package.viscosityModel;
    outConfig.reconstructionScheme = package.reconstructionScheme;
    outConfig.computeHash = package.hashes.simulation;

    for (uint32_t i = 0; i < 6; ++i) {
        outConfig.domainBoundaryTypes[i] = package.domainBoundaryTypes[i];
        outConfig.domainBoundaryVelocities[i] = package.domainBoundaryVelocities[i];
    }
    return true;
}

