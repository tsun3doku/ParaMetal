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
    const bool unchanged = voronoiProduct &&
        controller->getCurrentComputeHash(socketKey) == computeHash &&
        controller->getCurrentGeometryHash(socketKey) == voronoiProduct->hashes.geometry;

    cfd::CFDSystemComputeController::Config config{};
    if (!tryBuildConfig(socketKey, package, config)) {
        return ComputeApplyResult::Failed;
    }

    if (!controller->apply(socketKey, config)) {
        return ComputeApplyResult::Failed;
    }
    if (unchanged) {
        return ComputeApplyResult::Unchanged;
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
    outConfig = {};
    outConfig.inFragmentOwnerModelIds = voronoiProduct->fragmentOwnerModelIdsCuda;
    outConfig.inFragmentCentroids = voronoiProduct->fragmentCentroidsCuda;
    outConfig.inFragmentVolumes = voronoiProduct->fragmentVolumesCuda;
    outConfig.inFaceFragmentA = voronoiProduct->faceFragmentACuda;
    outConfig.inFaceFragmentB = voronoiProduct->faceFragmentBCuda;
    outConfig.inFaceAreas = voronoiProduct->faceAreasCuda;
    outConfig.inFaceAreaVectors = voronoiProduct->faceAreaVectorsCuda;
    outConfig.inFaceMoments = voronoiProduct->faceMomentsCuda;
    outConfig.inFaceTypes = voronoiProduct->faceTypesCuda;
    outConfig.inFaceBoundaryElements = voronoiProduct->faceBoundaryElementsCuda;
    outConfig.inBoundaryFaceIndices = voronoiProduct->boundaryFaceIndicesCuda;
    outConfig.inFaceLoopOffsets = voronoiProduct->faceLoopOffsetsCuda;
    outConfig.inLoopVertexOffsets = voronoiProduct->loopVertexOffsetsCuda;
    outConfig.inLoopVertices = voronoiProduct->loopVerticesCuda;
    outConfig.inFragmentToFluid = voronoiProduct->fragmentToSpaceIndexCuda;
    outConfig.inFluidToFragment = voronoiProduct->spaceToFragmentIndexCuda;
    outConfig.inFragmentFaceOffsets = voronoiProduct->fragmentFaceOffsetsCuda;
    outConfig.inFragmentFaceSides = voronoiProduct->fragmentFaceSidesCuda;
    outConfig.inFragmentCount = voronoiProduct->deviceFragmentCount;
    outConfig.inFaceCount = voronoiProduct->deviceFaceCount;
    outConfig.inLoopCount = voronoiProduct->deviceLoopCount;
    outConfig.inLoopVertexCount = voronoiProduct->deviceLoopVertexCount;
    outConfig.inBoundaryFaceCount = voronoiProduct->deviceBoundaryFaceCount;
    outConfig.inSpaceFragmentCount = voronoiProduct->deviceSpaceFragmentCount;
    outConfig.geometryHash = voronoiProduct->hashes.geometry;
    outConfig.kinematicViscosity = package.kinematicViscosity;
    outConfig.initialVelocity = package.initialVelocity;
    outConfig.fixedTimeStep = package.fixedTimeStep;
    outConfig.targetCourant = package.targetCourant;
    outConfig.pressureIterations = package.pressureIterations;
    outConfig.pressureTolerance = package.pressureTolerance;
    outConfig.simulationDuration = package.simulationDuration;
    outConfig.generateStreamlines = package.display.showStreamlines;
    outConfig.timeScheme = package.timeScheme;
    outConfig.momentumFlux = package.momentumFlux;
    outConfig.viscosityModel = package.viscosityModel;
    outConfig.reconstructionScheme = package.reconstructionScheme;
    outConfig.computeHash = package.hashes.simulation;
    outConfig.domainBoundaryTypes = package.domainBoundaryTypes;
    outConfig.domainBoundaryVelocities = package.domainBoundaryVelocities;
    outConfig.boundaryConditionByElement = package.boundaryConditionByElement;
    outConfig.boundaryMappingHash = package.boundaryMappingHash;
    outConfig.boundaryTypeHash = package.boundaryTypeHash;
    outConfig.boundaryValueHash = package.boundaryValueHash;
    return true;
}


