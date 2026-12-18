#include "../CFDRuntime.hpp"
#include "../CFDBoundaryConditions.hpp"
#include "../CFDGpuStructs.hpp"

#include "../../cuda/CudaCheck.cuh"
#include "../../cuda/CudaBuffer.cuh"

#include <cub/cub.cuh>

#include <cmath>
#include <iostream>

namespace cfd {

namespace {

constexpr uint32_t InvalidIndex = 0xffffffffu;
constexpr uint8_t DomainBoundaryFaceType = 1u;
constexpr uint32_t BlockSize = 256u;

uint32_t blockCount(uint32_t count) {
    return (count + BlockSize - 1u) / BlockSize;
}

bool exclusiveSum(const uint32_t* input, uint32_t* output, int count, cudaUtils::CudaBuffer<uint8_t>& scratch, cudaStream_t stream) {
    if (count <= 0) {
        return cudaUtils::cudaCheck(cudaMemsetAsync(output, 0, sizeof(uint32_t), stream), "initialize empty scan");
    }
    size_t bytes = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, input, output, count, stream) != cudaSuccess) {
        return false;
    }
    if (!scratch.allocate(bytes)) return false;
    return cub::DeviceScan::ExclusiveSum(scratch.get(), bytes, input, output, count, stream) == cudaSuccess;
}

bool inclusiveSum(const uint32_t* input, uint32_t* output, int count, cudaUtils::CudaBuffer<uint8_t>& scratch, cudaStream_t stream) {
    if (count <= 0) return true;
    size_t bytes = 0;
    if (cub::DeviceScan::InclusiveSum(nullptr, bytes, input, output, count, stream) != cudaSuccess) {
        return false;
    }
    if (!scratch.allocate(bytes)) return false;
    return cub::DeviceScan::InclusiveSum(scratch.get(), bytes, input, output, count, stream) == cudaSuccess;
}

__global__ void buildFluidMapsKernel(
    uint32_t spaceCount,
    const uint32_t* spaceToFragment,
    uint32_t fragmentCount,
    uint32_t* fragmentToFluid,
    uint32_t* fluidToFragment,
    uint32_t* invalid) {
    const uint32_t space = blockIdx.x * blockDim.x + threadIdx.x;
    if (space >= spaceCount) return;
    const uint32_t fragment = spaceToFragment[space];
    if (fragment >= fragmentCount) {
        atomicAdd(invalid, 1u);
        return;
    }
    const uint32_t previous = atomicCAS(&fragmentToFluid[fragment], InvalidIndex, space);
    if (previous != InvalidIndex) {
        atomicAdd(invalid, 1u);
        return;
    }
    fluidToFragment[space] = fragment;
}

__global__ void buildCellFieldsKernel(
    uint32_t spaceCount,
    const uint32_t* fluidToFragment,
    const uint32_t* fragmentOwnerModelIds,
    const glm::dvec3* fragmentCentroids,
    const double* fragmentVolumes,
    float* outVolumes,
    glm::vec4* outCentroids,
    uint32_t* invalid) {
    const uint32_t space = blockIdx.x * blockDim.x + threadIdx.x;
    if (space >= spaceCount) return;
    const uint32_t fragment = fluidToFragment[space];
    if (fragment == InvalidIndex || fragmentOwnerModelIds[fragment] != InvalidIndex) {
        atomicAdd(invalid, 1u);
        return;
    }
    const double volume = fragmentVolumes[fragment];
    const glm::dvec3 centroid = fragmentCentroids[fragment];
    if (!(volume > 0.0) || !isfinite(volume) ||
        !isfinite(centroid.x) || !isfinite(centroid.y) ||
        !isfinite(centroid.z)) {
        atomicAdd(invalid, 1u);
        return;
    }
    outVolumes[space] = static_cast<float>(volume);
    outCentroids[space] = glm::vec4(glm::vec3(centroid), 1.0f);
}

__global__ void classifyFacesKernel(
    uint32_t faceCount,
    const uint8_t* faceTypes,
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const uint32_t* fragmentToFluid,
    uint32_t fragmentCount,
    uint32_t* internalFlags,
    uint32_t* wallFlags,
    uint32_t* invalid) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    if (faceTypes[face] == DomainBoundaryFaceType) return;
    const uint32_t fragmentA = faceFragmentA[face];
    const uint32_t fragmentB = faceFragmentB[face];
    if ((fragmentA != InvalidIndex && fragmentA >= fragmentCount) ||
        (fragmentB != InvalidIndex && fragmentB >= fragmentCount)) {
        atomicAdd(invalid, 1u);
        return;
    }
    const uint32_t nodeA = fragmentA != InvalidIndex
        ? fragmentToFluid[fragmentA] : InvalidIndex;
    const uint32_t nodeB = fragmentB != InvalidIndex
        ? fragmentToFluid[fragmentB] : InvalidIndex;
    if (nodeA != InvalidIndex && nodeB != InvalidIndex && nodeA != nodeB) {
        internalFlags[face] = 1u;
    } else if ((nodeA != InvalidIndex) != (nodeB != InvalidIndex)) {
        wallFlags[face] = 1u;
    }
}

__global__ void emitInternalFacesKernel(
    uint32_t faceCount,
    const uint32_t* flags,
    const uint32_t* offsets,
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const double* faceAreasA,
    const double* faceAreasB,
    const glm::dvec3* faceAreaVectorsA,
    const glm::dvec3* faceMomentsA,
    const uint32_t* fragmentToFluid,
    const glm::dvec3* fragmentCentroids,
    uint2* outCells,
    float4* outAreaVectors,
    uint32_t* outGlobalIndex,
    uint32_t* invalid) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount || flags[face] == 0u) return;

    const uint32_t fragmentA = faceFragmentA[face];
    const uint32_t fragmentB = faceFragmentB[face];
    const double areaA = faceAreasA[face];
    const double areaB = faceAreasB[face];
    if (!(areaA > 0.0) || !isfinite(areaA) ||
        !(areaB > 0.0) || !isfinite(areaB)) {
        atomicAdd(invalid, 1u);
        return;
    }

    const glm::dvec3 momentA = faceMomentsA[face];
    const glm::dvec3 areaVectorA = faceAreaVectorsA[face];
    const glm::dvec3 faceCentroid = momentA / areaA;
    const glm::vec3 normal = glm::vec3(areaVectorA / areaA);
    const glm::dvec3 centroidA = fragmentCentroids[fragmentA];
    const glm::dvec3 centroidB = fragmentCentroids[fragmentB];
    const float dA = static_cast<float>(glm::length(faceCentroid - centroidA));
    const float dB = static_cast<float>(glm::length(centroidB - faceCentroid));
    const float distance = dA + dB;
    if (!(dA > 0.0f) || !(dB > 0.0f) || !(distance > 0.0f) ||
        !isfinite(dA) || !isfinite(dB) || !isfinite(distance)) {
        atomicAdd(invalid, 1u);
        return;
    }

    const uint32_t slot = offsets[face];
    outCells[slot] = make_uint2(fragmentToFluid[fragmentA], fragmentToFluid[fragmentB]);
    const glm::vec3 outAreaVector = normal * static_cast<float>(areaA);
    outAreaVectors[slot] = make_float4(outAreaVector.x, outAreaVector.y, outAreaVector.z, static_cast<float>(areaA));
    outGlobalIndex[slot] = face;
}

__global__ void emitWallFacesKernel(
    uint32_t faceCount,
    const uint32_t* flags,
    const uint32_t* offsets,
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const double* faceAreasA,
    const double* faceAreasB,
    const glm::dvec3* faceAreaVectorsA,
    const glm::dvec3* faceAreaVectorsB,
    const glm::dvec3* faceMomentsA,
    const glm::dvec3* faceMomentsB,
    const uint32_t* fragmentToFluid,
    const glm::dvec3* fragmentCentroids,
    CFDBoundaryFaceGpu* outFaces,
    uint32_t* outGlobalIndex,
    uint32_t* outSourceFace,
    uint32_t* invalid) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount || flags[face] == 0u) return;

    const uint32_t fragmentA = faceFragmentA[face];
    const uint32_t fragmentB = faceFragmentB[face];
    const uint32_t nodeA = fragmentA != InvalidIndex ? fragmentToFluid[fragmentA] : InvalidIndex;
    const bool sideA = nodeA != InvalidIndex;
    const uint32_t node = sideA ? nodeA : fragmentToFluid[fragmentB];
    const uint32_t fragment = sideA ? fragmentA : fragmentB;
    const double area = sideA ? faceAreasA[face] : faceAreasB[face];
    const glm::dvec3 areaVector = sideA ? faceAreaVectorsA[face] : faceAreaVectorsB[face];
    const glm::dvec3 moment = sideA ? faceMomentsA[face] : faceMomentsB[face];
    if (!(area > 0.0) || !isfinite(area)) {
        atomicAdd(invalid, 1u);
        return;
    }
    const glm::dvec3 centroid = moment / area;
    const glm::vec3 normal = glm::vec3(areaVector / area);
    const float distance = static_cast<float>(glm::length(centroid - fragmentCentroids[fragment]));
    if (!(distance > 0.0f) || !isfinite(distance)) {
        atomicAdd(invalid, 1u);
        return;
    }

    const uint32_t slot = offsets[face];
    CFDBoundaryFaceGpu out{};
    out.cell = node;
    out.boundaryCondition = EmbeddedWallBoundary;
    out.areaVector = normal * static_cast<float>(area);

    out.centroid = glm::vec3(centroid);
    out.area = static_cast<float>(area);
    out.centerDistance = distance;
    outFaces[slot] = out;
    outGlobalIndex[slot] = InvalidIndex;
    outSourceFace[slot] = face;
}

__global__ void markDomainBoundaryKernel(
    uint32_t boundaryFaceCount,
    const uint32_t* boundaryFaceIndices,
    uint32_t faceCount,
    const uint32_t* fragmentToFluid,
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    uint32_t fragmentCount,
    uint32_t* flags,
    uint32_t* invalid) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= boundaryFaceCount) return;
    const uint32_t face = boundaryFaceIndices[index];
    if (face >= faceCount) {
        atomicAdd(invalid, 1u);
        return;
    }
    const uint32_t fragmentA = faceFragmentA[face];
    const uint32_t fragmentB = faceFragmentB[face];
    if ((fragmentA != InvalidIndex && fragmentA >= fragmentCount) ||
        (fragmentB != InvalidIndex && fragmentB >= fragmentCount)) {
        atomicAdd(invalid, 1u);
        return;
    }
    const bool hasA = fragmentA != InvalidIndex && fragmentToFluid[fragmentA] != InvalidIndex;
    const bool hasB = fragmentB != InvalidIndex && fragmentToFluid[fragmentB] != InvalidIndex;
    flags[index] = (hasA || hasB) ? 1u : 0u;
}

__global__ void emitDomainBoundaryFacesKernel(
    uint32_t boundaryFaceCount,
    const uint32_t* boundaryFaceIndices,
    const uint32_t* flags,
    const uint32_t* offsets,
    uint32_t faceCount,
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const double* faceAreasA,
    const double* faceAreasB,
    const glm::dvec3* faceAreaVectorsA,
    const glm::dvec3* faceAreaVectorsB,
    const glm::dvec3* faceMomentsA,
    const glm::dvec3* faceMomentsB,
    const uint32_t* faceDomainFaces,
    const uint32_t* fragmentToFluid,
    const glm::dvec3* fragmentCentroids,
    uint32_t wallCount,
    CFDBoundaryFaceGpu* outFaces,
    uint32_t* outGlobalIndex,
    uint32_t* outSourceFace,
    uint32_t* invalid) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= boundaryFaceCount || flags[index] == 0u) return;
    const uint32_t face = boundaryFaceIndices[index];
    if (face >= faceCount) {
        atomicAdd(invalid, 1u);
        return;
    }

    const uint32_t fragmentA = faceFragmentA[face];
    const uint32_t fragmentB = faceFragmentB[face];
    const uint32_t nodeA = fragmentA != InvalidIndex ? fragmentToFluid[fragmentA] : InvalidIndex;
    const uint32_t nodeB = fragmentB != InvalidIndex ? fragmentToFluid[fragmentB] : InvalidIndex;
    const bool sideA = nodeA != InvalidIndex;
    const uint32_t node = sideA ? nodeA : nodeB;
    const uint32_t fragment = sideA ? fragmentA : fragmentB;
    const double area = sideA ? faceAreasA[face] : faceAreasB[face];
    const glm::dvec3 areaVector = sideA ? faceAreaVectorsA[face] : faceAreaVectorsB[face];
    const glm::dvec3 moment = sideA ? faceMomentsA[face] : faceMomentsB[face];
    if (!(area > 0.0) || !isfinite(area)) {
        atomicAdd(invalid, 1u);
        return;
    }
    const glm::dvec3 centroid = moment / area;
    const glm::vec3 normal = glm::vec3(areaVector / area);
    const float distance = static_cast<float>(glm::length(centroid - fragmentCentroids[fragment]));
    if (!(distance > 0.0f) || !isfinite(distance)) {
        atomicAdd(invalid, 1u);
        return;
    }

    const uint32_t slot = wallCount + offsets[index];
    CFDBoundaryFaceGpu out{};
    out.cell = node;
    out.boundaryCondition = faceDomainFaces[face];
    out.areaVector = normal * static_cast<float>(area);

    out.centroid = glm::vec3(centroid);
    out.area = static_cast<float>(area);
    out.centerDistance = distance;
    outFaces[slot] = out;
    outGlobalIndex[slot] = index;
    outSourceFace[slot] = face;
}

__global__ void countCompactIncidenceKernel(
    uint32_t flowFaceCount,
    uint32_t flowBoundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    uint32_t* __restrict__ counts) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = flowFaceCount + flowBoundaryFaceCount;
    if (index >= total) return;
    uint32_t a = InvalidIndex;
    uint32_t b = InvalidIndex;
    if (index < flowFaceCount) {
        const uint2 cells = faceCells[index];
        a = cells.x;
        b = cells.y;
    } else {
        a = boundaryFaces[index - flowFaceCount].cell;
    }
    if (a != InvalidIndex) atomicAdd(&counts[a], 1u);
    if (b != InvalidIndex && b != a) atomicAdd(&counts[b], 1u);
}

__global__ void fillCompactIncidenceKernel(
    uint32_t flowFaceCount,
    uint32_t flowBoundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ incidenceFaces) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = flowFaceCount + flowBoundaryFaceCount;
    if (index >= total) return;
    uint32_t a = InvalidIndex;
    uint32_t b = InvalidIndex;
    if (index < flowFaceCount) {
        const uint2 cells = faceCells[index];
        a = cells.x;
        b = cells.y;
    } else {
        a = boundaryFaces[index - flowFaceCount].cell;
    }
    if (a != InvalidIndex) {
        const uint32_t slot = atomicAdd(&cursor[a], 1u);
        incidenceFaces[slot] = index;
    }
    if (b != InvalidIndex && b != a) {
        const uint32_t slot = atomicAdd(&cursor[b], 1u);
        incidenceFaces[slot] = index | IncidenceNegativeBit;
    }
}

__global__ void sortCompactIncidenceKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ faces) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const uint32_t begin = offsets[cell];
    const uint32_t end = offsets[cell + 1u];
    for (uint32_t i = begin + 1u; i < end; ++i) {
        const uint32_t entry = faces[i];
        const uint32_t face = incidenceFaceIndex(entry);
        uint32_t j = i;
        while (j > begin && incidenceFaceIndex(faces[j - 1u]) > face) {
            faces[j] = faces[j - 1u];
            --j;
        }
        faces[j] = entry;
    }
}

__global__ void initLabelsKernel(uint32_t count, uint32_t* labels) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    labels[index] = index;
}

__global__ void propagateLabelsKernel(
    uint32_t faceCount,
    const uint2* __restrict__ faceCells,
    uint32_t* labels,
    uint32_t* changed) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const uint2 cells = faceCells[face];
    const uint32_t a = cells.x;
    const uint32_t b = cells.y;
    uint32_t la = labels[a];
    uint32_t lb = labels[b];
    if (la < lb) {
        const uint32_t previous = atomicMin(&labels[b], la);
        if (previous > la) atomicExch(changed, 1u);
    } else if (lb < la) {
        const uint32_t previous = atomicMin(&labels[a], lb);
        if (previous > lb) atomicExch(changed, 1u);
    }
}

__global__ void compressLabelsKernel(uint32_t count, uint32_t* labels) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    uint32_t root = labels[index];
    uint32_t guard = 0u;
    while (labels[root] != root && guard < count) {
        root = labels[root];
        ++guard;
    }
    labels[index] = root;
}

__global__ void markRootsKernel(
    uint32_t count,
    const uint32_t* labels,
    uint32_t* rootFlags) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    rootFlags[index] = labels[index] == index ? 1u : 0u;
}

__global__ void scatterRootComponentsKernel(
    uint32_t count,
    const uint32_t* labels,
    const uint32_t* rootFlags,
    const uint32_t* rootOffsets,
    uint32_t* rootToComponent) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    if (rootFlags[index] != 0u) {
        rootToComponent[index] = rootOffsets[index];
    }
}

__global__ void emitComponentsKernel(
    uint32_t count,
    const uint32_t* labels,
    const uint32_t* rootToComponent,
    uint32_t* components) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    components[index] = rootToComponent[labels[index]];
}

__global__ void buildSeedToFluidKernel(
    uint32_t seedCount,
    const uint32_t* __restrict__ seedToSpaceIndex,
    const uint32_t* __restrict__ spaceToFragmentIndex,
    uint32_t spaceFragmentCount,
    const uint32_t* __restrict__ fragmentToFluid,
    uint32_t fragmentCount,
    uint32_t* __restrict__ seedToFluid) {
    const uint32_t seed = blockIdx.x * blockDim.x + threadIdx.x;
    if (seed >= seedCount) return;
    seedToFluid[seed] = InvalidIndex;
    const uint32_t space = seedToSpaceIndex[seed];
    if (space >= spaceFragmentCount) return;
    const uint32_t fragment = spaceToFragmentIndex[space];
    if (fragment >= fragmentCount) return;
    seedToFluid[seed] = fragmentToFluid[fragment];
}

__global__ void sumCellVolumesKernel(
    uint32_t cellCount,
    const float* __restrict__ volumes,
    double* __restrict__ sum) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const double volume = double(volumes[cell]);
    if (volume > 0.0 && isfinite(volume)) atomicAdd(sum, volume);
}

__global__ void buildStreamlineSeedsKernel(
    uint32_t boundaryFaceCount,
    const uint32_t* __restrict__ boundaryFaceIndices,
    const uint32_t* __restrict__ faceFragmentA,
    const uint32_t* __restrict__ faceDomainFaces,
    const double* __restrict__ faceAreasA,
    const glm::dvec3* __restrict__ faceAreaVectorsA,
    const glm::dvec3* __restrict__ faceMomentsA,
    const uint32_t* __restrict__ fragmentToFluid,
    uint32_t fragmentCount,
    const float* __restrict__ cellVolumes,
    const uint32_t* __restrict__ boundaryTypes,
    uint32_t boundaryTypeCount,
    glm::vec4* __restrict__ seeds,
    uint32_t* __restrict__ seedCount,
    uint32_t* __restrict__ invalid) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= boundaryFaceCount) return;
    const uint32_t face = boundaryFaceIndices[index];
    const uint32_t boundary = faceDomainFaces[face];
    if (boundary >= boundaryTypeCount ||
        boundaryTypes[boundary] != uint32_t(BoundaryType::VelocityInlet)) {
        return;
    }
    const uint32_t fragment = faceFragmentA[face];
    if (fragment >= fragmentCount) {
        atomicAdd(invalid, 1u);
        return;
    }
    const uint32_t node = fragmentToFluid[fragment];
    if (node == InvalidIndex) return;
    const double area = faceAreasA[face];
    const double volume = double(cellVolumes[node]);
    if (!(area > 0.0) || !isfinite(area) || !(volume > 0.0) || !isfinite(volume)) {
        atomicAdd(invalid, 1u);
        return;
    }
    const glm::dvec3 centroid = faceMomentsA[face] / area;
    const glm::dvec3 outward = faceAreaVectorsA[face] / area;
    if (!isfinite(centroid.x) || !isfinite(centroid.y) || !isfinite(centroid.z)) {
        atomicAdd(invalid, 1u);
        return;
    }
    const double inset = 0.5 * cbrt(volume);
    const glm::vec3 position = glm::vec3(centroid - outward * inset);
    const uint32_t slot = atomicAdd(seedCount, 1u);
    seeds[slot] = glm::vec4(position, 1.0f);
}

static __global__ void buildViscousFaceGeometryKernel(
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const glm::vec4* __restrict__ cellCentroids,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    float4* __restrict__ geometry) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= faceCount + boundaryFaceCount) return;
    double dx = 0.0;
    double dy = 0.0;
    double dz = 0.0;
    if (index < faceCount) {
        const uint2 cells = faceCells[index];
        const glm::vec4 centroidA = cellCentroids[cells.x];
        const glm::vec4 centroidB = cellCentroids[cells.y];
        dx = double(centroidB.x) - double(centroidA.x);
        dy = double(centroidB.y) - double(centroidA.y);
        dz = double(centroidB.z) - double(centroidA.z);
    } else {
        const CFDBoundaryFaceGpu& boundary = boundaryFaces[index - faceCount];
        const glm::vec4 centroid = cellCentroids[boundary.cell];
        dx = double(boundary.centroid.x) - double(centroid.x);
        dy = double(boundary.centroid.y) - double(centroid.y);
        dz = double(boundary.centroid.z) - double(centroid.z);
    }
    const double lengthSquared = dx * dx + dy * dy + dz * dz;
    const double inverseLengthSquared =
        (lengthSquared > 0.0 && isfinite(lengthSquared))
            ? 1.0 / lengthSquared
            : 0.0;
    geometry[index] = make_float4(
        float(dx),
        float(dy),
        float(dz),
        float(inverseLengthSquared));
}

} // namespace

void CFDRuntime::clearTopology() {
    outPressureComponentCount = 0;
    outFaceCount = 0;
    outBoundaryFaceCount = 0;
    d_faceCells.reset();
    d_faceAreaVectors.reset();
    d_faceGlobalIndex.reset();
    d_boundaryFaces.reset();
    d_boundaryGlobalIndex.reset();
    d_boundarySourceFace.reset();
    d_cellVolumes.reset();
    d_cellCentroids.reset();
    d_viscousFaceGeometry.reset();
    d_pressureComponents.reset();
    d_fragmentToFluid.reset();
    d_fluidToFragment.reset();
    d_incidenceCounts.reset();
    d_incidenceOffsets.reset();
    d_incidenceCursor.reset();
    d_incidenceFaces.reset();
}

bool CFDRuntime::buildTopology(
    const uint32_t* inFragmentOwnerModelIds,
    const glm::dvec3* inFragmentCentroids,
    const double* inFragmentVolumes,
    const uint32_t* inFaceFragmentA,
    const uint32_t* inFaceFragmentB,
    const double* inFaceAreasA,
    const double* inFaceAreasB,
    const glm::dvec3* inFaceAreaVectorsA,
    const glm::dvec3* inFaceAreaVectorsB,
    const glm::dvec3* inFaceMomentsA,
    const glm::dvec3* inFaceMomentsB,
    const uint8_t* inFaceTypes,
    const uint32_t* inFaceDomainFaces,
    const uint32_t* inBoundaryFaceIndices,
    const uint32_t* inSpaceToFragmentIndex,
    uint32_t fragmentCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    uint32_t spaceFragmentCount,
    cudaStream_t stream) {
    clearTopology();

    const uint32_t fluidNodeCount = inFluidNodeCount;
    if (fragmentCount == 0u || faceCount == 0u || fluidNodeCount == 0u ||
        spaceFragmentCount != fluidNodeCount) {
        return false;
    }
    inFragmentCount = fragmentCount;
    if (!inFragmentOwnerModelIds || !inFragmentVolumes || !inFaceFragmentA ||
        !inFaceFragmentB || !inFaceAreasA || !inFaceAreasB ||
        !inFaceAreaVectorsA || !inFaceAreaVectorsB || !inFaceMomentsA ||
        !inFaceMomentsB || !inFaceTypes || !inFaceDomainFaces ||
        !inSpaceToFragmentIndex ||
        (boundaryFaceCount > 0u && !inBoundaryFaceIndices)) {
        return false;
    }

    auto& fragmentToFluid = d_fragmentToFluid;
    auto& fluidToFragment = d_fluidToFragment;
    auto& cellVolumes = d_cellVolumes;
    auto& cellCentroids = d_cellCentroids;
    cudaUtils::CudaBuffer<uint32_t> invalidCount;
    cudaUtils::CudaBuffer<uint32_t> internalFlags;
    cudaUtils::CudaBuffer<uint32_t> wallFlags;
    cudaUtils::CudaBuffer<uint32_t> internalOffsets;
    cudaUtils::CudaBuffer<uint32_t> wallOffsets;
    cudaUtils::CudaBuffer<uint32_t> domainFlags;
    cudaUtils::CudaBuffer<uint32_t> domainOffsets;
    auto& internalCells = d_faceCells;
    auto& internalAreaVectors = d_faceAreaVectors;
    auto& internalGlobalIndex = d_faceGlobalIndex;
    auto& boundaryFaces = d_boundaryFaces;
    auto& boundaryGlobalIndex = d_boundaryGlobalIndex;
    auto& boundarySourceFace = d_boundarySourceFace;
    auto& labels = d_pressureComponents;
    cudaUtils::CudaBuffer<uint32_t> rootFlags;
    cudaUtils::CudaBuffer<uint32_t> rootOffsets;
    cudaUtils::CudaBuffer<uint32_t> rootToComponent;
    cudaUtils::CudaBuffer<uint32_t> changedFlag;
    cudaUtils::CudaBuffer<uint8_t> scanScratch;

    if (!fragmentToFluid.allocate(fragmentCount) ||
        !fluidToFragment.allocate(fluidNodeCount) ||
        !invalidCount.allocate(1) ||
        !cellVolumes.allocate(fluidNodeCount) ||
        !cellCentroids.allocate(fluidNodeCount) ||
        !internalFlags.allocate(size_t(faceCount) + 1u) ||
        !wallFlags.allocate(size_t(faceCount) + 1u) ||
        !internalOffsets.allocate(size_t(faceCount) + 1u) ||
        !wallOffsets.allocate(size_t(faceCount) + 1u) ||
        !domainFlags.allocate(size_t(boundaryFaceCount) + 1u) ||
        !domainOffsets.allocate(size_t(boundaryFaceCount) + 1u) ||
        !internalCells.allocate(faceCount) ||
        !internalAreaVectors.allocate(faceCount) ||
        !internalGlobalIndex.allocate(faceCount) ||
        !boundaryFaces.allocate(size_t(faceCount) + boundaryFaceCount) ||
        !boundaryGlobalIndex.allocate(size_t(faceCount) + boundaryFaceCount) ||
        !boundarySourceFace.allocate(size_t(faceCount) + boundaryFaceCount) ||
        !labels.allocate(fluidNodeCount) ||
        !rootFlags.allocate(size_t(fluidNodeCount) + 1u) ||
        !rootOffsets.allocate(size_t(fluidNodeCount) + 1u) ||
        !rootToComponent.allocate(fluidNodeCount) ||
        !changedFlag.allocate(1) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(fragmentToFluid.get(), 0xFF,
                            size_t(fragmentCount) * sizeof(uint32_t), stream),
            "clear fragment fluid map") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(internalFlags.get(), 0,
                            (size_t(faceCount) + 1u) * sizeof(uint32_t), stream),
            "clear internal flags") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(wallFlags.get(), 0,
                            (size_t(faceCount) + 1u) * sizeof(uint32_t), stream),
            "clear wall flags") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(domainFlags.get(), 0,
                            (size_t(boundaryFaceCount) + 1u) * sizeof(uint32_t), stream),
            "clear domain flags") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(invalidCount.get(), 0, sizeof(uint32_t), stream),
            "clear topology error count")) {
        return false;
    }

    buildFluidMapsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
        fluidNodeCount, inSpaceToFragmentIndex, fragmentCount,
        fragmentToFluid.get(), fluidToFragment.get(), invalidCount.get());
    buildCellFieldsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
        fluidNodeCount, fluidToFragment.get(), inFragmentOwnerModelIds,
        inFragmentCentroids,
        inFragmentVolumes, cellVolumes.get(), cellCentroids.get(),
        invalidCount.get());
    classifyFacesKernel<<<blockCount(faceCount), BlockSize, 0, stream>>>(
        faceCount, inFaceTypes, inFaceFragmentA, inFaceFragmentB,
        fragmentToFluid.get(), fragmentCount, internalFlags.get(),
        wallFlags.get(), invalidCount.get());
    if (boundaryFaceCount > 0u) {
        markDomainBoundaryKernel<<<blockCount(boundaryFaceCount), BlockSize, 0, stream>>>(
            boundaryFaceCount, inBoundaryFaceIndices, faceCount,
            fragmentToFluid.get(), inFaceFragmentA, inFaceFragmentB,
            fragmentCount, domainFlags.get(), invalidCount.get());
    }

    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch topology classification")) {
        return false;
    }

    uint32_t invalid = 0;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&invalid, invalidCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read topology error count") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync topology classification")) {
        return false;
    }
    if (invalid != 0u) {
        std::cerr << "[CFDRuntime] topology classification rejected " << invalid << " entries" << std::endl;
        return false;
    }

    if (!exclusiveSum(internalFlags.get(), internalOffsets.get(), int(faceCount + 1u), scanScratch, stream) ||
        !exclusiveSum(wallFlags.get(), wallOffsets.get(), int(faceCount + 1u), scanScratch, stream) ||
        !exclusiveSum(domainFlags.get(), domainOffsets.get(), int(boundaryFaceCount + 1u), scanScratch, stream)) {
        return false;
    }

    uint32_t internalTotals = 0;
    uint32_t wallTotals = 0;
    uint32_t domainTotals = 0;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&internalTotals, internalOffsets.get() + faceCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read internal face count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&wallTotals, wallOffsets.get() + faceCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read wall face count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&domainTotals, domainOffsets.get() + boundaryFaceCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read domain face count") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync topology scans")) {
        return false;
    }

    emitInternalFacesKernel<<<blockCount(faceCount), BlockSize, 0, stream>>>(
        faceCount, internalFlags.get(), internalOffsets.get(),
        inFaceFragmentA, inFaceFragmentB, inFaceAreasA, inFaceAreasB,
        inFaceAreaVectorsA, inFaceMomentsA, fragmentToFluid.get(),
        inFragmentCentroids,
        internalCells.get(), internalAreaVectors.get(),
        internalGlobalIndex.get(), invalidCount.get());
    emitWallFacesKernel<<<blockCount(faceCount), BlockSize, 0, stream>>>(
        faceCount, wallFlags.get(), wallOffsets.get(),
        inFaceFragmentA, inFaceFragmentB, inFaceAreasA, inFaceAreasB,
        inFaceAreaVectorsA, inFaceAreaVectorsB, inFaceMomentsA, inFaceMomentsB,
        fragmentToFluid.get(),
        inFragmentCentroids,
        boundaryFaces.get(), boundaryGlobalIndex.get(),
        boundarySourceFace.get(), invalidCount.get());
    if (boundaryFaceCount > 0u) {
        emitDomainBoundaryFacesKernel<<<blockCount(boundaryFaceCount), BlockSize, 0, stream>>>(
            boundaryFaceCount, inBoundaryFaceIndices, domainFlags.get(),
            domainOffsets.get(), faceCount, inFaceFragmentA, inFaceFragmentB,
            inFaceAreasA, inFaceAreasB, inFaceAreaVectorsA, inFaceAreaVectorsB,
            inFaceMomentsA, inFaceMomentsB, inFaceDomainFaces, fragmentToFluid.get(),
            inFragmentCentroids, wallTotals,
            boundaryFaces.get(), boundaryGlobalIndex.get(),
            boundarySourceFace.get(), invalidCount.get());
    }
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch topology emission")) {
        return false;
    }

    invalid = 0;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&invalid, invalidCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read topology emission error count") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync topology emission")) {
        return false;
    }
    if (invalid != 0u) {
        std::cerr << "[CFDRuntime] topology emission rejected "  << invalid << " entries" << std::endl;
        return false;
    }

    const uint32_t compactBoundaryCount = wallTotals + domainTotals;
    const uint32_t compactFaceCount = internalTotals + compactBoundaryCount;
    const uint32_t incidenceEntryCount = 2u * internalTotals + compactBoundaryCount;

    if (!d_incidenceCounts.allocate(fluidNodeCount) ||
        !d_incidenceOffsets.allocate(size_t(fluidNodeCount) + 1u) ||
        !d_incidenceCursor.allocate(fluidNodeCount) ||
        !d_incidenceFaces.allocate(incidenceEntryCount) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(d_incidenceCounts.get(), 0,
                            size_t(fluidNodeCount) * sizeof(uint32_t), stream),
            "clear incidence counts") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(d_incidenceOffsets.get(), 0, sizeof(uint32_t), stream),
            "clear incidence offset head")) {
        return false;
    }
    if (compactFaceCount > 0u) {
        countCompactIncidenceKernel<<<blockCount(compactFaceCount), BlockSize, 0, stream>>>(
            internalTotals, compactBoundaryCount, d_faceCells.get(),
            boundaryFaces.get(), d_incidenceCounts.get());
        if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch count incidence") ||
            !inclusiveSum(
                d_incidenceCounts.get(), d_incidenceOffsets.get() + 1u,
                int(fluidNodeCount), scanScratch, stream)) {
            return false;
        }
        uint32_t totalIncidence = 0;
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(
                    &totalIncidence,
                    d_incidenceOffsets.get() + fluidNodeCount,
                    sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
                "read incidence total") ||
            !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync incidence total")) {
            return false;
        }
        if (totalIncidence != incidenceEntryCount) {
            std::cerr << "[CFDRuntime] incidence total mismatch: expected " << incidenceEntryCount << " got " << totalIncidence << std::endl;
            return false;
        }
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(
                    d_incidenceCursor.get(), d_incidenceOffsets.get(),
                    size_t(fluidNodeCount) * sizeof(uint32_t),
                    cudaMemcpyDeviceToDevice, stream),
                "initialize incidence cursor")) {
            return false;
        }
        fillCompactIncidenceKernel<<<blockCount(compactFaceCount), BlockSize, 0, stream>>>(
            internalTotals, compactBoundaryCount, d_faceCells.get(),
            boundaryFaces.get(), d_incidenceCursor.get(),
            d_incidenceFaces.get());
        if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch fill incidence")) {
            return false;
        }
        sortCompactIncidenceKernel<<<
            blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
            fluidNodeCount, d_incidenceOffsets.get(),
            d_incidenceFaces.get());
        if (!cudaUtils::cudaCheck(
                cudaGetLastError(), "launch incidence sort")) {
            return false;
        }
    }

    initLabelsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
        fluidNodeCount, labels.get());
    while (true) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(changedFlag.get(), 0, sizeof(uint32_t), stream),
                "clear label change flag")) {
            return false;
        }
        if (internalTotals > 0u) {
            propagateLabelsKernel<<<blockCount(internalTotals), BlockSize, 0, stream>>>(
                internalTotals, d_faceCells.get(), labels.get(), changedFlag.get());
        }
        compressLabelsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
            fluidNodeCount, labels.get());
        if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch label propagation")) {
            return false;
        }
        uint32_t changed = 0;
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(&changed, changedFlag.get(), sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream),
                "read label change") ||
            !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync label propagation")) {
            return false;
        }
        if (changed == 0u) break;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(rootFlags.get(), 0,
                            (size_t(fluidNodeCount) + 1u) * sizeof(uint32_t), stream),
            "clear root flags")) {
        return false;
    }
    markRootsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
        fluidNodeCount, labels.get(), rootFlags.get());
    if (!exclusiveSum(rootFlags.get(), rootOffsets.get(), int(fluidNodeCount + 1u), scanScratch, stream)) {
        return false;
    }
    uint32_t componentCount = 0;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&componentCount, rootOffsets.get() + fluidNodeCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read component count") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync component count")) {
        return false;
    }

    if (!cudaUtils::cudaCheck(cudaMemsetAsync(rootToComponent.get(), 0xFF,
                            size_t(fluidNodeCount) * sizeof(uint32_t), stream),
            "clear root component map")) {
        return false;
    }
    scatterRootComponentsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
        fluidNodeCount, labels.get(), rootFlags.get(), rootOffsets.get(),
        rootToComponent.get());
    emitComponentsKernel<<<blockCount(fluidNodeCount), BlockSize, 0, stream>>>(
        fluidNodeCount, labels.get(), rootToComponent.get(),
        labels.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch component emission")) {
        return false;
    }

    if (!d_viscousFaceGeometry.allocate(compactFaceCount)) {
        return false;
    }
    buildViscousFaceGeometryKernel<<<
        blockCount(compactFaceCount), BlockSize, 0, stream>>>(
        internalTotals, compactBoundaryCount, d_faceCells.get(),
        d_cellCentroids.get(), d_boundaryFaces.get(),
        d_viscousFaceGeometry.get());
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "launch viscous face geometry")) {
        return false;
    }

    outPressureComponentCount = componentCount;
    outFaceCount = internalTotals;
    outBoundaryFaceCount = compactBoundaryCount;
    return true;
}

bool CFDRuntime::buildStreamlineSeeds(
    const uint32_t* boundaryFaceIndices,
    const uint32_t* faceFragmentA,
    const uint32_t* faceDomainFaces,
    const double* faceAreasA,
    const glm::dvec3* faceAreaVectorsA,
    const glm::dvec3* faceMomentsA,
    const uint32_t* boundaryTypesHost,
    uint32_t boundaryFaceCount,
    uint32_t boundaryTypeCount,
    glm::vec4* outSeeds,
    uint32_t seedCapacity,
    uint32_t& outSeedCount,
    float& outStepLength,
    cudaStream_t stream) {
    outSeedCount = 0u;
    outStepLength = 0.0f;
    if (inFluidNodeCount == 0u || inFragmentCount == 0u) return true;
    if ((boundaryFaceCount > 0u &&
         (!boundaryFaceIndices || !faceFragmentA || !faceDomainFaces ||
          !faceAreasA || !faceAreaVectorsA || !faceMomentsA ||
          !outSeeds || seedCapacity < boundaryFaceCount)) ||
        (boundaryTypeCount > 0u && !boundaryTypesHost)) {
        return false;
    }

    cudaUtils::CudaBuffer<uint32_t> deviceSeedCount;
    cudaUtils::CudaBuffer<uint32_t> deviceInvalid;
    cudaUtils::CudaBuffer<uint32_t> deviceBoundaryTypes;
    cudaUtils::CudaBuffer<double> deviceVolumeSum;
    if (!deviceSeedCount.allocate(1) ||
        !deviceInvalid.allocate(1) ||
        !deviceBoundaryTypes.allocate(boundaryTypeCount > 0u ? boundaryTypeCount : 1u) ||
        !deviceVolumeSum.allocate(1) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(deviceSeedCount.get(), 0, sizeof(uint32_t), stream),
            "clear seed count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(deviceInvalid.get(), 0, sizeof(uint32_t), stream),
            "clear seed invalid count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(deviceVolumeSum.get(), 0, sizeof(double), stream),
            "clear fluid volume sum") ||
        (boundaryTypeCount > 0u &&
         !deviceBoundaryTypes.uploadAsync(boundaryTypesHost, boundaryTypeCount, stream))) {
        return false;
    }

    sumCellVolumesKernel<<<blockCount(inFluidNodeCount), BlockSize, 0, stream>>>(
        inFluidNodeCount, d_cellVolumes.get(), deviceVolumeSum.get());
    if (boundaryFaceCount > 0u) {
        buildStreamlineSeedsKernel<<<blockCount(boundaryFaceCount), BlockSize, 0, stream>>>(
            boundaryFaceCount, boundaryFaceIndices, faceFragmentA, faceDomainFaces,
            faceAreasA, faceAreaVectorsA, faceMomentsA, d_fragmentToFluid.get(),
            inFragmentCount, d_cellVolumes.get(), deviceBoundaryTypes.get(),
            boundaryTypeCount, outSeeds, deviceSeedCount.get(),
            deviceInvalid.get());
    }
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch streamline seeds")) {
        return false;
    }

    uint32_t seedCount = 0;
    uint32_t invalid = 0;
    double volumeSum = 0.0;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&seedCount, deviceSeedCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read seed count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&invalid, deviceInvalid.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read seed invalid count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&volumeSum, deviceVolumeSum.get(), sizeof(double),
                            cudaMemcpyDeviceToHost, stream),
            "read fluid volume sum") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync streamline seeds")) {
        return false;
    }
    if (invalid != 0u) {
        std::cerr << "[CFDRuntime] streamline seed generation rejected " << invalid << " boundary faces" << std::endl;
        return false;
    }
    if (seedCount > seedCapacity) {
        std::cerr << "[CFDRuntime] streamline seed capacity exceeded" << std::endl;
        return false;
    }
    outSeedCount = seedCount;
    if (volumeSum > 0.0) {
        outStepLength = 0.5f * static_cast<float>(cbrt(volumeSum / double(inFluidNodeCount)));
    }
    return true;
}

bool CFDRuntime::buildSeedToFluidMapping(
    const uint32_t* seedToSpaceIndex,
    const uint32_t* spaceToFragmentIndex,
    uint32_t seedCount,
    uint32_t spaceFragmentCount,
    uint32_t* outSeedToFluid,
    cudaStream_t stream) {
    if (seedCount == 0u) return true;
    if (!seedToSpaceIndex || !spaceToFragmentIndex || !outSeedToFluid ||
        inFragmentCount == 0u || d_fragmentToFluid.get() == nullptr) {
        return false;
    }
    buildSeedToFluidKernel<<<blockCount(seedCount), BlockSize, 0, stream>>>(
        seedCount, seedToSpaceIndex, spaceToFragmentIndex, spaceFragmentCount,
        d_fragmentToFluid.get(), inFragmentCount, outSeedToFluid);
    return cudaUtils::cudaCheck(cudaGetLastError(), "launch seed to fluid mapping");
}

bool CFDRuntime::writeFluidCentroids(glm::vec4* outCentroids, cudaStream_t stream) {
    if (inFluidNodeCount == 0u) return true;
    if (!outCentroids || d_cellCentroids.get() == nullptr) return false;
    return cudaUtils::cudaCheck(
        cudaMemcpyAsync(outCentroids, d_cellCentroids.get(),
                        size_t(inFluidNodeCount) * sizeof(glm::vec4),
                        cudaMemcpyDeviceToDevice, stream),
        "write fluid centroids");
}

} // namespace cfd
