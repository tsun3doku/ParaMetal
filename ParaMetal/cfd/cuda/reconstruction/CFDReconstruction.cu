#include "../../CFDReconstruction.hpp"
#include "CFDReconstructionKernels.cuh"

#include "../../../cuda/CudaCheck.cuh"
#include "../../../cuda/CudaMath.cuh"
#include "../../../cuda/GeometryMoments.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

static_assert(sizeof(glm::dvec3) == sizeof(double3), "glm::dvec3 must pack as double3");

namespace cfd {

namespace {

constexpr uint32_t BlockSize = 128u;
constexpr uint32_t InvalidIndex = 0xffffffffu;
constexpr uint32_t CentralPoolLimit = 80u;
constexpr uint32_t CentralUnsortedCount = 12u;
constexpr uint32_t DirectionalPoolLimit = 256u;
constexpr uint32_t MaxSelectedFaceDirections = 12u;
constexpr uint32_t MaxFaceVertices = 96u;
constexpr uint32_t MaxHullVertices = MaxFaceVertices * 2u;
constexpr uint32_t CentralHashSize = 128u;
constexpr uint32_t DirectionalHashSize = 512u;

constexpr double DirectionalConditionLimit = 1.0e3;

enum DiagnosticSlot : uint32_t {
    CentralInvalid = 0u,
    FaceInvalid,
    LoopOverflow,
    CellInvalid,
    CentralInvalidRecordLow = 4u,
    CentralInvalidRecordHigh = 5u,
    CellGeometryMismatch = 6u,
    DiagnosticCount = 7u,
};

static_assert(sizeof(glm::vec4) == sizeof(float4),
              "glm::vec4 must match float4 storage");

__device__ inline bool validNode(uint32_t node) {
    return node != InvalidIndex;
}

__device__ inline bool insertUnique(uint32_t* hash, uint32_t mask, uint32_t value) {
    uint32_t slot = value & mask;
    while (hash[slot] != InvalidIndex) {
        if (hash[slot] == value) return false;
        slot = (slot + 1u) & mask;
    }
    hash[slot] = value;
    return true;
}

__device__ inline void reportCentralInvalid(
    uint32_t* diagnostics,
    uint32_t fragment,
    uint32_t stencilSize) {
    atomicAdd(&diagnostics[CentralInvalid], 1u);
    const uint32_t encodedFragment =
        fragment == InvalidIndex ? InvalidIndex : fragment + 1u;
    const unsigned long long record =
        (static_cast<unsigned long long>(encodedFragment) << 32u) |
        static_cast<unsigned long long>(stencilSize);
    atomicMin(
        reinterpret_cast<unsigned long long*>(diagnostics + CentralInvalidRecordLow),
        record);
}

__device__ inline double cross2(const double2& a, const double2& b, const double2& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

__global__ void buildCellFieldsFromFragmentsKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ fluidToFragment,
    const double3* __restrict__ fragmentCentroids,
    const double* __restrict__ fragmentVolumes,
    double3* __restrict__ outCentroids,
    double* __restrict__ outVolumes,
    uint32_t* __restrict__ diagnostics) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const uint32_t fragment = fluidToFragment[cell];
    const double volume = fragmentVolumes[fragment];
    const double3 centroid = fragmentCentroids[fragment];
    if (!(volume > 0.0) || !isfinite(volume) || !cudaMath::finite3(centroid)) {
        atomicAdd(&diagnostics[CellInvalid], 1u);
        outVolumes[cell] = 0.0;
        outCentroids[cell] = cudaMath::zero3();
        return;
    }
    outVolumes[cell] = volume;
    outCentroids[cell] = centroid;
}

__global__ void buildInternalFaceInputsKernel(
    uint32_t faceCount,
    const uint2* __restrict__ faceCells,
    const uint32_t* __restrict__ sources,
    const double* __restrict__ faceAreas,
    const double3* __restrict__ faceAreaVectors,
    const double3* __restrict__ faceMoments,
    uint32_t* __restrict__ nodeA,
    uint32_t* __restrict__ nodeB,
    double3* __restrict__ normals,
    double* __restrict__ areas,
    double3* __restrict__ centroids,
    uint32_t* __restrict__ outSources) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const uint2 cells = faceCells[face];
    const uint32_t source = sources[face];
    const double area = faceAreas[source];
    nodeA[face] = cells.x;
    nodeB[face] = cells.y;
    areas[face] = area;
    centroids[face] = (area > 0.0)
        ? cudaMath::mul3(faceMoments[source], 1.0 / area)
        : cudaMath::zero3();
    outSources[face] = source;
    normals[face] = (area > 0.0)
        ? cudaMath::mul3(faceAreaVectors[source], 1.0 / area)
        : cudaMath::zero3();
}

__global__ void buildBoundaryFaceInputsKernel(
    uint32_t faceCount,
    const CFDBoundaryFaceGpu* __restrict__ faces,
    const uint32_t* __restrict__ sources,
    const uint32_t* __restrict__ fluidToFragment,
    const uint32_t* __restrict__ faceFragmentA,
    const double* __restrict__ faceAreas,
    const double3* __restrict__ faceAreaVectors,
    const double3* __restrict__ faceMoments,
    uint32_t* __restrict__ nodeA,
    uint32_t* __restrict__ nodeB,
    double3* __restrict__ normals,
    double* __restrict__ areas,
    double3* __restrict__ centroids,
    uint32_t* __restrict__ outSources) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const CFDBoundaryFaceGpu& boundary = faces[face];
    const uint32_t source = sources[face];
    const uint32_t cell = boundary.cell;
    const bool sideA = (faceFragmentA[source] == fluidToFragment[cell]);
    const double area = faceAreas[source];
    const double3 moment = faceMoments[source];
    const double3 areaVector = sideA
        ? faceAreaVectors[source] : cudaMath::mul3(faceAreaVectors[source], -1.0);
    nodeA[face] = cell;
    nodeB[face] = 0xffffffffu;
    areas[face] = area;
    centroids[face] = (area > 0.0)
        ? cudaMath::mul3(moment, 1.0 / area)
        : cudaMath::zero3();
    outSources[face] = source;
    normals[face] = (area > 0.0)
        ? cudaMath::mul3(areaVector, 1.0 / area)
        : cudaMath::zero3();
}


__device__ inline void buildFaceTangentFrame(
    const double3& normal,
    double3& tangentU,
    double3& tangentV) {
    const double3 axis = fabs(normal.x) < 0.9
        ? make_double3(1.0, 0.0, 0.0)
        : make_double3(0.0, 1.0, 0.0);
    tangentU = cudaMath::normalize3(cudaMath::cross3(axis, normal));
    tangentV = cudaMath::cross3(normal, tangentU);
}

__device__ inline double2 projectFaceVertex(
    uint32_t index,
    const double3& reference,
    const double3& tangentU,
    const double3& tangentV,
    const double3* __restrict__ vertices) {
    const double3 delta = cudaMath::sub3(vertices[index], reference);
    return make_double2(
        cudaMath::dot3(delta, tangentU),
        cudaMath::dot3(delta, tangentV));
}

__device__ inline bool pointInLoop(
    uint32_t loopBegin,
    uint32_t loopEnd,
    uint32_t point,
    const double3& reference,
    const double3& tangentU,
    const double3& tangentV,
    const double3* __restrict__ vertices) {
    const double2 test = projectFaceVertex(
        point, reference, tangentU, tangentV, vertices);
    bool inside = false;
    for (uint32_t v = loopBegin; v < loopEnd; ++v) {
        const uint32_t next = (v + 1u < loopEnd) ? v + 1u : loopBegin;
        const double2 a = projectFaceVertex(
            v, reference, tangentU, tangentV, vertices);
        const double2 b = projectFaceVertex(
            next, reference, tangentU, tangentV, vertices);
        const bool crosses = (a.y > test.y) != (b.y > test.y);
        if (!crosses) continue;
        const double x = a.x + (test.y - a.y) * (b.x - a.x) / (b.y - a.y);
        if (test.x < x) inside = !inside;
    }
    return inside;
}

__device__ inline double loopSignedArea(
    uint32_t loop,
    const uint32_t* __restrict__ loopVertexOffsets,
    const double3& reference,
    const double3& tangentU,
    const double3& tangentV,
    const double3* __restrict__ vertices) {
    const uint32_t begin = loopVertexOffsets[loop];
    const uint32_t end = loopVertexOffsets[loop + 1u];
    if (end - begin < 3u) return 0.0;
    double twice = 0.0;
    for (uint32_t v = begin; v < end; ++v) {
        const uint32_t next = (v + 1u < end) ? v + 1u : begin;
        const double2 a = projectFaceVertex(
            v, reference, tangentU, tangentV, vertices);
        const double2 b = projectFaceVertex(
            next, reference, tangentU, tangentV, vertices);
        twice += a.x * b.y - a.y * b.x;
    }
    return 0.5 * twice;
}


__global__ void countRingKernel(
    uint32_t faceCount,
    const uint32_t* __restrict__ nodeA,
    const uint32_t* __restrict__ nodeB,
    const double3* __restrict__ normals,
    uint32_t* __restrict__ counts) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount || cudaMath::lengthSquared3(normals[face]) <= 0.0) return;
    const uint32_t a = nodeA[face];
    const uint32_t b = nodeB[face];
    if (validNode(a) && validNode(b) && a != b) {
        atomicAdd(&counts[a], 1u);
        atomicAdd(&counts[b], 1u);
    }
}

__global__ void fillRingKernel(
    uint32_t faceCount,
    const uint32_t* __restrict__ nodeA,
    const uint32_t* __restrict__ nodeB,
    const double3* __restrict__ normals,
    uint32_t* __restrict__ cursor,
    uint32_t* __restrict__ ring) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount || cudaMath::lengthSquared3(normals[face]) <= 0.0) return;
    const uint32_t a = nodeA[face];
    const uint32_t b = nodeB[face];
    if (validNode(a) && validNode(b) && a != b) {
        ring[atomicAdd(&cursor[a], 1u)] = b;
        ring[atomicAdd(&cursor[b], 1u)] = a;
    }
}

__device__ inline double faceSignedArea(
    const double3* points,
    uint32_t count,
    const double3& normal) {
    if (count < 3u) return 0.0;
    const double3 base = points[0];
    double area = 0.0;
    for (uint32_t triangle = 1u; triangle + 1u < count; ++triangle) {
        const double3 edgeB = cudaMath::sub3(points[triangle], base);
        const double3 edgeC = cudaMath::sub3(points[triangle + 1u], base);
        area += 0.5 * cudaMath::dot3(cudaMath::cross3(edgeB, edgeC), normal);
    }
    return area;
}

__global__ void cellMomentsKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const uint32_t* __restrict__ faceSources,
    const double3* __restrict__ cellCentroids,
    const uint32_t* __restrict__ faceLoopOffsets,
    const uint32_t* __restrict__ loopVertexOffsets,
    const double3* __restrict__ loopVertices,
    const double3* __restrict__ faceNormals,
    double* __restrict__ moments) {
    const uint32_t cell = blockIdx.x;
    const uint32_t slot = threadIdx.x;
    if (cell >= cellCount || slot >= 10u) return;

    const cudaMoments::Monomial monomial = cudaMoments::monomialAt(slot);
    const double3 origin = cellCentroids[cell];
    double total = 0.0;

    for (uint32_t k = incidenceOffsets[cell]; k < incidenceOffsets[cell + 1u]; ++k) {
        const uint32_t entry = incidenceFaces[k];
        const uint32_t face = incidenceFaceIndex(entry);
        const uint32_t sourceFace = faceSources[face];
        const double3 normal = faceNormals[face];
        if (cudaMath::lengthSquared3(normal) <= 0.0) continue;
        const uint32_t loopBegin = faceLoopOffsets[sourceFace];
        const uint32_t loopEnd = faceLoopOffsets[sourceFace + 1u];
        if (loopBegin >= loopEnd) continue;
        const uint32_t anchorIndex = loopVertexOffsets[loopBegin];
        if (anchorIndex >= loopVertexOffsets[loopBegin + 1u]) continue;
        const double3 anchor = loopVertices[anchorIndex];
        const double side = incidenceIsNegative(entry) ? -1.0 : 1.0;
        const double offset = side * cudaMath::dot3(cudaMath::sub3(anchor, origin), normal);
        double signedArea = 0.0;
        for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
            const uint32_t vertexBegin = loopVertexOffsets[loop];
            const uint32_t vertexEnd = loopVertexOffsets[loop + 1u];
            if (vertexEnd - vertexBegin < 3u) continue;
            signedArea += faceSignedArea(loopVertices + vertexBegin, vertexEnd - vertexBegin, normal);
        }
        const double faceSign = signedArea < 0.0 ? -1.0 : 1.0;
        for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
            const uint32_t vertexBegin = loopVertexOffsets[loop];
            const uint32_t vertexEnd = loopVertexOffsets[loop + 1u];
            if (vertexEnd - vertexBegin < 3u) continue;
            total += faceSign * offset * cudaMoments::faceMonomial(
                loopVertices + vertexBegin, vertexEnd - vertexBegin,
                origin, normal, monomial);
        }
    }

    moments[size_t(cell) * 10u + slot] =
        total / double(cudaMoments::monomialDivisor(monomial));
}

__global__ void finalizeCellGeometryKernel(
    uint32_t cellCount,
    const double3* __restrict__ cellCentroids,
    const double* __restrict__ expectedVolumes,
    const double* __restrict__ moments,
    ReconCellGeometry* __restrict__ geometry,
    uint32_t* __restrict__ diagnostics) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;

    ReconCellGeometry result{};
    const size_t momentBase = size_t(cell) * 10u;
    result.centroid = cellCentroids[cell];
    result.volume = moments[momentBase];
    if (!isfinite(result.volume) || result.volume <= 0.0) {
        atomicAdd(&diagnostics[CellInvalid], 1u);
        geometry[cell] = result;
        return;
    }

    const double expectedVolume = expectedVolumes[cell];
    const double toleranceVolume = 1e-6 * fmax(expectedVolume, 1e-12);
    const double3 computedCentroid = make_double3(
        result.centroid.x + moments[momentBase + 1u] / result.volume,
        result.centroid.y + moments[momentBase + 2u] / result.volume,
        result.centroid.z + moments[momentBase + 3u] / result.volume);
    const double toleranceCentroid = 1e-6 * cbrt(fmax(expectedVolume, 1e-12));
    const double3 centroidError = cudaMath::sub3(computedCentroid, result.centroid);
    if (!(expectedVolume > 0.0) ||
        fabs(result.volume - expectedVolume) > toleranceVolume ||
        cudaMath::lengthSquared3(centroidError) > toleranceCentroid * toleranceCentroid) {
        atomicAdd(&diagnostics[CellGeometryMismatch], 1u);
    }

    result.h = cbrt(result.volume);
    if (!(result.h > 0.0) || !isfinite(result.h)) {
        atomicAdd(&diagnostics[CellInvalid], 1u);
        geometry[cell] = ReconCellGeometry{};
        return;
    }

    const double inverseVolume = 1.0 / result.volume;
    for (uint32_t i = 0u; i < 6u; ++i) {
        result.m2[i] = moments[momentBase + 4u + i] * inverseVolume;
    }
    geometry[cell] = result;
}

__global__ void buildRuntimeReconstructionDataKernel(
    uint32_t cellCount,
    const ReconCellGeometry* __restrict__ geometry,
    float* __restrict__ moments) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const ReconCellGeometry& source = geometry[cell];
    const bool valid = source.volume > 0.0 && source.h > 0.0 && isfinite(source.volume) && isfinite(source.h);
    const double invH2 = valid ? 1.0 / (source.h * source.h) : 0.0;
#pragma unroll
    for (uint32_t i = 0u; i < 6u; ++i) {
        moments[size_t(i) * cellCount + cell] =
            valid ? float(source.m2[i] * invH2) : 0.0f;
    }
}

__device__ inline double axisComponent(const double3& value, uint32_t axis) {
    return axis == 0u ? value.x : (axis == 1u ? value.y : value.z);
}

__device__ inline double globalSecondMoment(
    double mxx,
    double mxy,
    double myy,
    const double3& tangentU,
    const double3& tangentV,
    uint32_t row,
    uint32_t column) {
    const double ui = axisComponent(tangentU, row);
    const double uj = axisComponent(tangentU, column);
    const double vi = axisComponent(tangentV, row);
    const double vj = axisComponent(tangentV, column);
    return ui * uj * mxx +
           (ui * vj + vi * uj) * mxy +
           vi * vj * myy;
}

__device__ inline bool faceBasisMoments(
    const ReconCellGeometry& geometry,
    const double3& reference,
    const double3& tangentU,
    const double3& tangentV,
    double integralArea,
    double denominatorArea,
    double m1x,
    double m1y,
    double mxx,
    double mxy,
    double myy,
    float out[ReconQuadraticUnknownCount]) {
    const double h = geometry.h;
    if (!(h > 0.0) || !isfinite(h) || !(geometry.volume > 0.0) ||
        !isfinite(geometry.volume)) {
        return false;
    }

    const double3 firstMoment = cudaMath::add3(
        cudaMath::mul3(tangentU, m1x),
        cudaMath::mul3(tangentV, m1y));
    const double3 delta = cudaMath::sub3(reference, geometry.centroid);
    const double3 centroidMoment = cudaMath::add3(
        firstMoment, cudaMath::mul3(delta, integralArea));
    const double deltaComponents[3] = {delta.x, delta.y, delta.z};
    const double firstComponents[3] = {
        firstMoment.x, firstMoment.y, firstMoment.z};

    double centroidSecond[3][3];
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t column = 0u; column < 3u; ++column) {
            centroidSecond[row][column] =
                globalSecondMoment(
                    mxx, mxy, myy, tangentU, tangentV, row, column) +
                deltaComponents[row] * firstComponents[column] +
                firstComponents[row] * deltaComponents[column] +
                integralArea * deltaComponents[row] * deltaComponents[column];
        }
    }

    const double invArea = 1.0 / denominatorArea;
    const double integralRatio = integralArea * invArea;
    const double invH = 1.0 / h;
    const double invH2 = invH * invH;
    out[0] = float(centroidMoment.x * invArea * invH);
    out[1] = float(centroidMoment.y * invArea * invH);
    out[2] = float(centroidMoment.z * invArea * invH);
    out[3] = float(
        (centroidSecond[0][0] * invArea -
         geometry.m2[0] * integralRatio) * invH2);
    out[4] = float(
        (centroidSecond[0][1] * invArea -
         geometry.m2[1] * integralRatio) * invH2);
    out[5] = float(
        (centroidSecond[0][2] * invArea -
         geometry.m2[2] * integralRatio) * invH2);
    out[6] = float(
        (centroidSecond[1][1] * invArea -
         geometry.m2[3] * integralRatio) * invH2);
    out[7] = float(
        (centroidSecond[1][2] * invArea -
         geometry.m2[4] * integralRatio) * invH2);
    out[8] = float(
        (centroidSecond[2][2] * invArea -
         geometry.m2[5] * integralRatio) * invH2);
    for (uint32_t i = 0u; i < ReconQuadraticUnknownCount; ++i) {
        if (!isfinite(out[i])) return false;
    }
    return true;
}

__global__ void computeFaceConvectiveMomentsKernel(
    uint32_t cellCount,
    uint32_t totalFaceCount,
    uint32_t internalFaceCount,
    const uint32_t* __restrict__ faceSources,
    const uint32_t* __restrict__ faceLoopOffsets,
    const uint32_t* __restrict__ loopVertexOffsets,
    const double3* __restrict__ loopVertices,
    const double3* __restrict__ faceNormals,
    const double3* __restrict__ faceCentroids,
    const double* __restrict__ expectedAreas,
    double* __restrict__ loopAreas,
    const ReconCellGeometry* __restrict__ geometry,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreaVectors,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    float* __restrict__ moments,
    uint32_t* __restrict__ diagnostics) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= totalFaceCount) return;
    uint32_t cellA = 0u;
    uint32_t cellB = 0u;
    bool hasB = false;
    double denominatorArea = 0.0;
    if (face < internalFaceCount) {
        const uint2 cells = faceCells[face];
        cellA = cells.x;
        cellB = cells.y;
        denominatorArea = double(faceAreaVectors[face].w);
        hasB = true;
    } else {
        const uint32_t boundaryIndex = face - internalFaceCount;
        cellA = boundaryFaces[boundaryIndex].cell;
        denominatorArea = double(boundaryFaces[boundaryIndex].area);
    }
    if (cellA >= cellCount || (hasB && cellB >= cellCount) ||
        !(denominatorArea > 0.0) || !isfinite(denominatorArea)) {
        atomicAdd(&diagnostics[FaceInvalid], 1u);
        return;
    }

    const double expected = expectedAreas[face];
    const double3 normal = faceNormals[face];
    if (!(expected > 0.0) || !isfinite(expected) ||
        !cudaMath::finite3(normal) ||
        !(cudaMath::lengthSquared3(normal) > 0.0)) {
        atomicAdd(&diagnostics[FaceInvalid], 1u);
        return;
    }

    double3 tangentU;
    double3 tangentV;
    buildFaceTangentFrame(normal, tangentU, tangentV);
    const double3 reference = faceCentroids[face];
    const uint32_t source = faceSources[face];
    const uint32_t loopBegin = faceLoopOffsets[source];
    const uint32_t loopEnd = faceLoopOffsets[source + 1u];

    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const double loopArea = loopSignedArea(
            loop, loopVertexOffsets, reference, tangentU, tangentV,
            loopVertices);
        if (!isfinite(loopArea)) {
            atomicAdd(&diagnostics[FaceInvalid], 1u);
            return;
        }
        loopAreas[loop] = loopArea;
    }

    double area = 0.0;
    double m1x = 0.0;
    double m1y = 0.0;
    double mxx = 0.0;
    double mxy = 0.0;
    double myy = 0.0;
    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = loopVertexOffsets[loop];
        const uint32_t end = loopVertexOffsets[loop + 1u];
        if (end - begin < 3u) continue;
        bool hole = false;
        for (uint32_t other = loopBegin; other < loopEnd; ++other) {
            if (other == loop) continue;
            const uint32_t otherBegin = loopVertexOffsets[other];
            const uint32_t otherEnd = loopVertexOffsets[other + 1u];
            if (otherEnd <= otherBegin) continue;
            if (!(fabs(loopAreas[other]) > fabs(loopAreas[loop]))) continue;
            if (pointInLoop(
                    otherBegin, otherEnd, begin, reference,
                    tangentU, tangentV, loopVertices)) {
                hole = !hole;
            }
        }
        const double orientationSign =
            (loopAreas[loop] < 0.0 ? -1.0 : 1.0) *
            (hole ? -1.0 : 1.0);
        for (uint32_t v = begin; v < end; ++v) {
            const uint32_t next = (v + 1u < end) ? v + 1u : begin;
            const double2 a = projectFaceVertex(
                v, reference, tangentU, tangentV, loopVertices);
            const double2 b = projectFaceVertex(
                next, reference, tangentU, tangentV, loopVertices);
            const double cross =
                orientationSign * (a.x * b.y - a.y * b.x);
            area += 0.5 * cross;
            m1x += (a.x + b.x) * cross / 6.0;
            m1y += (a.y + b.y) * cross / 6.0;
            mxx +=
                (a.x * a.x + a.x * b.x + b.x * b.x) * cross / 12.0;
            myy +=
                (a.y * a.y + a.y * b.y + b.y * b.y) * cross / 12.0;
            mxy +=
                (2.0 * a.x * a.y + a.x * b.y +
                 b.x * a.y + 2.0 * b.x * b.y) * cross / 24.0;
        }
    }

    if (!(area > 0.0) || !isfinite(area) ||
        fabs(area - expected) > 1e-6 * fmax(expected, 1e-12)) {
        atomicAdd(&diagnostics[FaceInvalid], 1u);
        return;
    }
    const double3 firstMoment = cudaMath::add3(
        cudaMath::mul3(tangentU, m1x),
        cudaMath::mul3(tangentV, m1y));
    const double3 centroidError = cudaMath::mul3(firstMoment, 1.0 / area);
    const double centroidTolerance = 1e-5 * fmax(sqrt(expected), 1e-12);
    if (!cudaMath::finite3(centroidError) ||
        cudaMath::lengthSquared3(centroidError) >
            centroidTolerance * centroidTolerance) {
        atomicAdd(&diagnostics[FaceInvalid], 1u);
        return;
    }

    float momentA[ReconQuadraticUnknownCount] = {};
    float momentB[ReconQuadraticUnknownCount] = {};
    if (!faceBasisMoments(
            geometry[cellA], reference, tangentU, tangentV,
            area, denominatorArea, m1x, m1y, mxx, mxy, myy, momentA)) {
        atomicAdd(&diagnostics[FaceInvalid], 1u);
        return;
    }
    if (hasB && !faceBasisMoments(
            geometry[cellB], reference, tangentU, tangentV,
            area, denominatorArea, m1x, m1y, mxx, mxy, myy, momentB)) {
        atomicAdd(&diagnostics[FaceInvalid], 1u);
        return;
    }

    const size_t faceStride = totalFaceCount;
    float* targetA = moments + size_t(face);
    float* targetB = moments +
        size_t(ReconQuadraticUnknownCount) * faceStride + face;
    for (uint32_t i = 0u; i < ReconQuadraticUnknownCount; ++i) {
        targetA[size_t(i) * faceStride] = momentA[i];
        targetB[size_t(i) * faceStride] = momentB[i];
    }
}
template <uint32_t N>
__device__ inline bool choleskyFactor(
    const double input[N][N],
    double lower[N][N],
    double& minDiag,
    double& maxDiag) {
    minDiag = std::numeric_limits<double>::max();
    maxDiag = 0.0;
    for (uint32_t i = 0u; i < N; ++i) {
        for (uint32_t j = 0u; j <= i; ++j) {
            double sum = input[i][j];
            for (uint32_t k = 0u; k < j; ++k) sum -= lower[i][k] * lower[j][k];
            if (i == j) {
                if (!isfinite(sum) || sum <= 0.0) return false;
                lower[i][i] = sqrt(sum);
                minDiag = fmin(minDiag, lower[i][i]);
                maxDiag = fmax(maxDiag, lower[i][i]);
            } else {
                if (!isfinite(sum) || lower[j][j] == 0.0) return false;
                lower[i][j] = sum / lower[j][j];
            }
        }
    }
    return isfinite(minDiag) && isfinite(maxDiag) && maxDiag > 0.0;
}

template <uint32_t N>
__device__ inline void choleskySolve(
    const double lower[N][N],
    const double rhs[N],
    double out[N]) {
    double y[N];
    for (uint32_t i = 0u; i < N; ++i) {
        double sum = rhs[i];
        for (uint32_t k = 0u; k < i; ++k) sum -= lower[i][k] * y[k];
        y[i] = sum / lower[i][i];
    }
    for (uint32_t i = N; i-- > 0u;) {
        double sum = y[i];
        for (uint32_t k = i + 1u; k < N; ++k) sum -= lower[k][i] * out[k];
        out[i] = sum / lower[i][i];
    }
}

__device__ inline bool symmetricEigenExtremes3(
    const double input[3][3],
    double& minimum,
    double& maximum) {
    const double p1 = input[0][1] * input[0][1] + input[0][2] * input[0][2] +
                      input[1][2] * input[1][2];
    const double q = (input[0][0] + input[1][1] + input[2][2]) / 3.0;
    if (p1 == 0.0) {
        minimum = fmin(input[0][0], fmin(input[1][1], input[2][2]));
        maximum = fmax(input[0][0], fmax(input[1][1], input[2][2]));
        return isfinite(minimum) && isfinite(maximum) && maximum > 0.0;
    }
    const double p2 = (input[0][0] - q) * (input[0][0] - q) +
                      (input[1][1] - q) * (input[1][1] - q) +
                      (input[2][2] - q) * (input[2][2] - q) + 2.0 * p1;
    const double p = sqrt(p2 / 6.0);
    if (!(p > 0.0) || !isfinite(p)) return false;

    double normalized[3][3];
    for (uint32_t i = 0u; i < 3u; ++i) {
        for (uint32_t j = 0u; j < 3u; ++j) {
            normalized[i][j] = (input[i][j] - (i == j ? q : 0.0)) / p;
        }
    }
    const double determinant =
        normalized[0][0] * (normalized[1][1] * normalized[2][2] -
                            normalized[1][2] * normalized[2][1]) -
        normalized[0][1] * (normalized[1][0] * normalized[2][2] -
                            normalized[1][2] * normalized[2][0]) +
        normalized[0][2] * (normalized[1][0] * normalized[2][1] -
                            normalized[1][1] * normalized[2][0]);
    const double r = fmin(1.0, fmax(-1.0, 0.5 * determinant));
    const double phi = acos(r) / 3.0;
    maximum = q + 2.0 * p * cos(phi);
    minimum = q + 2.0 * p * cos(phi + 2.0943951023931953);
    return isfinite(minimum) && isfinite(maximum) && maximum > 0.0;
}

template <uint32_t PoolLimit, uint32_t HashSize, bool TwoRingsOnly>
__device__ inline uint32_t gatherNeighborPool(
    uint32_t cell,
    uint32_t cellCount,
    const uint32_t* __restrict__ ringOffsets,
    const uint32_t* __restrict__ ring,
    uint32_t* pool,
    bool* overflow) {
    uint32_t hash[HashSize];
    for (uint32_t i = 0u; i < HashSize; ++i) hash[i] = InvalidIndex;
    uint32_t poolCount = 0u;

    for (uint32_t k = ringOffsets[cell]; k < ringOffsets[cell + 1u]; ++k) {
        const uint32_t neighbor = ring[k];
        if (neighbor == cell || neighbor >= cellCount) continue;
        if (poolCount == PoolLimit) {
            if (overflow) *overflow = true;
            return poolCount;
        }
        if (insertUnique(hash, HashSize - 1u, neighbor)) {
            pool[poolCount++] = neighbor;
        }
    }

    const uint32_t levelOneEnd = poolCount;
    for (uint32_t head = 0u;
         head < (TwoRingsOnly ? levelOneEnd : poolCount) && poolCount < PoolLimit;
         ++head) {
        const uint32_t current = pool[head];
        for (uint32_t k = ringOffsets[current]; k < ringOffsets[current + 1u]; ++k) {
            const uint32_t neighbor = ring[k];
            if (neighbor == cell || neighbor >= cellCount) continue;
            if (poolCount == PoolLimit) {
                if (overflow) *overflow = true;
                return poolCount;
            }
            if (insertUnique(hash, HashSize - 1u, neighbor)) {
                pool[poolCount++] = neighbor;
            }
        }
    }
    return poolCount;
}

__global__ void buildCentralStencilKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ ringOffsets,
    const uint32_t* __restrict__ ring,
    const ReconCellGeometry* __restrict__ geometry,
    const uint32_t* __restrict__ fluidToFragment,
    uint32_t* __restrict__ counts,
    uint32_t* __restrict__ neighbors,
    float* __restrict__ ops,
    uint32_t* __restrict__ diagnostics) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const uint32_t fragment = fluidToFragment[cell];

    const ReconCellGeometry target = geometry[cell];
    if (!(target.volume > 0.0) || !(target.h > 0.0)) {
        counts[cell] = 0u;
        reportCentralInvalid(diagnostics, fragment, 0u);
        return;
    }

    uint32_t pool[CentralPoolLimit];
    const uint32_t poolCount = gatherNeighborPool<CentralPoolLimit, CentralHashSize, false>(
        cell, cellCount, ringOffsets, ring, pool, nullptr);

    const uint32_t count = min(ReconCentralNeighborLimit, poolCount);
    if (count < ReconQuadraticUnknownCount) {
        counts[cell] = 0u;
        reportCentralInvalid(diagnostics, fragment, poolCount);
        return;
    }

    uint32_t selected[ReconCentralNeighborLimit];
    bool used[CentralPoolLimit] = {};
    const uint32_t unsorted = min(CentralUnsortedCount, count);
    for (uint32_t i = 0u; i < unsorted; ++i) {
        selected[i] = pool[i];
        used[i] = true;
    }
    for (uint32_t slot = unsorted; slot < count; ++slot) {
        uint32_t best = InvalidIndex;
        double bestDistance = std::numeric_limits<double>::max();
        for (uint32_t i = unsorted; i < poolCount; ++i) {
            if (used[i]) continue;
            const double3 delta = cudaMath::sub3(geometry[pool[i]].centroid, target.centroid);
            const double distance = cudaMath::lengthSquared3(delta);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = i;
            }
        }
        if (best == InvalidIndex) break;
        selected[slot] = pool[best];
        used[best] = true;
    }

    double rows[ReconCentralNeighborLimit][ReconQuadraticUnknownCount];
    const double inverseH = 1.0 / target.h;
    const double inverseHSquared = inverseH * inverseH;
    for (uint32_t slot = 0u; slot < count; ++slot) {
        const ReconCellGeometry neighbor = geometry[selected[slot]];
        const double3 delta = cudaMath::sub3(neighbor.centroid, target.centroid);
        rows[slot][0] = delta.x * inverseH;
        rows[slot][1] = delta.y * inverseH;
        rows[slot][2] = delta.z * inverseH;
        rows[slot][3] = ((neighbor.m2[0] + delta.x * delta.x) - target.m2[0]) * inverseHSquared;
        rows[slot][4] = ((neighbor.m2[1] + delta.x * delta.y) - target.m2[1]) * inverseHSquared;
        rows[slot][5] = ((neighbor.m2[2] + delta.x * delta.z) - target.m2[2]) * inverseHSquared;
        rows[slot][6] = ((neighbor.m2[3] + delta.y * delta.y) - target.m2[3]) * inverseHSquared;
        rows[slot][7] = ((neighbor.m2[4] + delta.y * delta.z) - target.m2[4]) * inverseHSquared;
        rows[slot][8] = ((neighbor.m2[5] + delta.z * delta.z) - target.m2[5]) * inverseHSquared;
    }

    double normal[ReconQuadraticUnknownCount][ReconQuadraticUnknownCount] = {};
    for (uint32_t slot = 0u; slot < count; ++slot) {
        for (uint32_t i = 0u; i < ReconQuadraticUnknownCount; ++i) {
            for (uint32_t j = 0u; j < ReconQuadraticUnknownCount; ++j) {
                normal[i][j] += rows[slot][i] * rows[slot][j];
            }
        }
    }

    double lower[ReconQuadraticUnknownCount][ReconQuadraticUnknownCount] = {};
    double minDiag = 0.0;
    double maxDiag = 0.0;
    if (!choleskyFactor<ReconQuadraticUnknownCount>(normal, lower, minDiag, maxDiag) ||
        minDiag <= maxDiag * 1e-14) {
        counts[cell] = 0u;
        reportCentralInvalid(diagnostics, fragment, count);
        return;
    }

    for (uint32_t slot = 0u; slot < count; ++slot) {
        neighbors[slot * cellCount + cell] = selected[slot];
        double solution[ReconQuadraticUnknownCount];
        choleskySolve<ReconQuadraticUnknownCount>(lower, rows[slot], solution);
        for (uint32_t i = 0u; i < ReconQuadraticUnknownCount; ++i) {
            const float stored = float(solution[i]);
            if (!isfinite(solution[i]) || !isfinite(stored)) {
                counts[cell] = 0u;
                reportCentralInvalid(diagnostics, fragment, count);
                return;
            }
            ops[(i * ReconCentralNeighborLimit + slot) * cellCount + cell] = stored;
        }
    }
    counts[cell] = count;
}

__device__ inline uint32_t selectDiverseFaces(
    uint32_t cell,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const uint32_t* __restrict__ faceNodeA,
    const uint32_t* __restrict__ faceNodeB,
    const double3* __restrict__ faceNormals,
    uint32_t selectedFaces[MaxSelectedFaceDirections],
    double3 selectedDirections[MaxSelectedFaceDirections]) {
    uint32_t eligibleCount = 0u;
    for (uint32_t k = incidenceOffsets[cell]; k < incidenceOffsets[cell + 1u]; ++k) {
        const uint32_t entry = incidenceFaces[k];
        const uint32_t face = incidenceFaceIndex(entry);
        const double side = incidenceIsNegative(entry) ? -1.0 : 1.0;
        const uint32_t a = faceNodeA[face];
        const uint32_t b = faceNodeB[face];
        if (!validNode(a) || !validNode(b) || a == b) continue;
        const double3 normal = faceNormals[face];
        if (cudaMath::lengthSquared3(normal) <= 0.0) continue;
        if (eligibleCount < MaxSelectedFaceDirections) {
            selectedFaces[eligibleCount] = face;
            selectedDirections[eligibleCount] = cudaMath::mul3(normal, side);
        }
        ++eligibleCount;
    }
    if (eligibleCount <= MaxSelectedFaceDirections) return eligibleCount;

    uint32_t selectedCount = 1u;
    while (selectedCount < MaxSelectedFaceDirections) {
        uint32_t bestFace = InvalidIndex;
        double3 bestDirection = cudaMath::zero3();
        double bestScore = std::numeric_limits<double>::max();
        for (uint32_t k = incidenceOffsets[cell]; k < incidenceOffsets[cell + 1u]; ++k) {
            const uint32_t entry = incidenceFaces[k];
            const uint32_t face = incidenceFaceIndex(entry);
            const uint32_t a = faceNodeA[face];
            const uint32_t b = faceNodeB[face];
            if (!validNode(a) || !validNode(b) || a == b) continue;
            const double3 normal = faceNormals[face];
            if (cudaMath::lengthSquared3(normal) <= 0.0) continue;
            const double side = incidenceIsNegative(entry) ? -1.0 : 1.0;
            bool used = false;
            for (uint32_t s = 0u; s < selectedCount; ++s) {
                if (selectedFaces[s] == face) {
                    used = true;
                    break;
                }
            }
            if (used) continue;

            const double3 outward = cudaMath::mul3(normal, side);
            double worstDot = -1.0;
            for (uint32_t s = 0u; s < selectedCount; ++s) {
                worstDot = fmax(worstDot, cudaMath::dot3(outward, selectedDirections[s]));
            }
            if (worstDot < bestScore) {
                bestScore = worstDot;
                bestFace = face;
                bestDirection = outward;
            }
        }
        if (bestFace == InvalidIndex) break;
        selectedFaces[selectedCount] = bestFace;
        selectedDirections[selectedCount] = bestDirection;
        ++selectedCount;
    }
    return selectedCount;
}

__device__ inline uint32_t buildFaceConvexHull2D(
    uint32_t loopBegin,
    uint32_t loopEnd,
    const double3& normal,
    const uint32_t* __restrict__ loopVertexOffsets,
    const double3* __restrict__ loopVertices,
    double3& outReference,
    double3& outTangentU,
    double3& outTangentV,
    double2 hull[MaxHullVertices],
    bool& overflow) {
    bool hasReference = false;
    uint32_t totalVertices = 0u;
    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = loopVertexOffsets[loop];
        const uint32_t end = loopVertexOffsets[loop + 1u];
        if (end - begin < 3u) continue;
        if (!hasReference) {
            outReference = loopVertices[begin];
            hasReference = true;
        }
        const uint32_t loopCount = end - begin;
        if (totalVertices > MaxFaceVertices - loopCount) {
            overflow = true;
            return 0u;
        }
        totalVertices += loopCount;
    }
    if (!hasReference || totalVertices < 3u) return 0u;

    const double3 axis = (fabs(normal.x) < 0.9)
        ? make_double3(1.0, 0.0, 0.0)
        : make_double3(0.0, 1.0, 0.0);
    outTangentU = cudaMath::normalize3(cudaMath::cross3(axis, normal));
    outTangentV = cudaMath::cross3(normal, outTangentU);

    double2 points[MaxFaceVertices];
    uint32_t pointCount = 0u;
    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = loopVertexOffsets[loop];
        const uint32_t end = loopVertexOffsets[loop + 1u];
        if (end - begin < 3u) continue;
        for (uint32_t v = begin; v < end; ++v) {
            const double3 delta = cudaMath::sub3(loopVertices[v], outReference);
            points[pointCount++] = make_double2(
                cudaMath::dot3(delta, outTangentU),
                cudaMath::dot3(delta, outTangentV));
        }
    }

    for (uint32_t i = 1u; i < pointCount; ++i) {
        const double2 value = points[i];
        uint32_t j = i;
        while (j > 0u && (points[j - 1u].x > value.x ||
               (points[j - 1u].x == value.x && points[j - 1u].y > value.y))) {
            points[j] = points[j - 1u];
            --j;
        }
        points[j] = value;
    }

    uint32_t hullCount = 0u;
    for (uint32_t i = 0u; i < pointCount; ++i) {
        while (hullCount >= 2u &&
               cross2(hull[hullCount - 2u], hull[hullCount - 1u], points[i]) <= 0.0) {
            --hullCount;
        }
        hull[hullCount++] = points[i];
    }
    const uint32_t lowerSize = hullCount + 1u;
    for (uint32_t i = pointCount - 1u; i-- > 0u;) {
        while (hullCount >= lowerSize &&
               cross2(hull[hullCount - 2u], hull[hullCount - 1u], points[i]) <= 0.0) {
            --hullCount;
        }
        hull[hullCount++] = points[i];
    }
    if (hullCount > 0u) --hullCount;
    return hullCount >= 3u ? hullCount : 0u;
}

__device__ inline uint32_t collectConeHits(
    const double3& targetCentroid,
    const double3& normal,
    const double3& reference,
    const double3& tangentU,
    const double3& tangentV,
    const double2 hull[MaxHullVertices],
    uint32_t hullCount,
    const uint32_t pool[DirectionalPoolLimit],
    uint32_t poolCount,
    const ReconCellGeometry* __restrict__ geometry,
    uint32_t hits[DirectionalPoolLimit]) {
    const double planeDistance =
        cudaMath::dot3(cudaMath::sub3(reference, targetCentroid), normal);
    uint32_t hitCount = 0u;
    for (uint32_t p = 0u; p < poolCount; ++p) {
        const uint32_t neighbor = pool[p];
        const double3 direction =
            cudaMath::sub3(geometry[neighbor].centroid, targetCentroid);
        const double normalComponent = cudaMath::dot3(direction, normal);
        if (normalComponent <= 0.0) continue;
        const double t = planeDistance / normalComponent;
        if (!(t > 0.0) || !isfinite(t)) continue;
        const double3 intersection =
            cudaMath::add3(targetCentroid, cudaMath::mul3(direction, t));
        const double3 projectedDelta = cudaMath::sub3(intersection, reference);
        const double2 projected = make_double2(
            cudaMath::dot3(projectedDelta, tangentU),
            cudaMath::dot3(projectedDelta, tangentV));

        bool inside = true;
        const double lengthScale = fmax(1.0, cudaMath::length3(projectedDelta));
        for (uint32_t edge = 0u; edge < hullCount; ++edge) {
            const double2 next = hull[edge + 1u < hullCount ? edge + 1u : 0u];
            const double edgeLength = hypot(next.x - hull[edge].x, next.y - hull[edge].y);
            const double tolerance = 1e-10 * lengthScale * fmax(1.0, edgeLength);
            if (cross2(hull[edge], next, projected) < -tolerance) {
                inside = false;
                break;
            }
        }
        if (inside) hits[hitCount++] = neighbor;
    }
    return hitCount;
}

__device__ inline bool buildDirectionalLinearOperator(
    const ReconCellGeometry& target,
    const uint32_t hits[DirectionalPoolLimit],
    uint32_t hitCount,
    const ReconCellGeometry* __restrict__ geometry,
    uint32_t selected[ReconLinearUnknownCount],
    float candidateOps[ReconLinearUnknownCount][ReconLinearUnknownCount]) {
    const double inverseH = 1.0 / target.h;
    bool used[DirectionalPoolLimit] = {};
    double orthonormal[ReconLinearUnknownCount][3] = {};

    for (uint32_t slot = 0u; slot < ReconLinearUnknownCount; ++slot) {
        uint32_t best = InvalidIndex;
        double bestNorm = -1.0;
        double bestVector[3] = {0.0, 0.0, 0.0};
        for (uint32_t i = 0u; i < hitCount; ++i) {
            if (used[i]) continue;
            const double3 delta = cudaMath::sub3(geometry[hits[i]].centroid, target.centroid);
            double vec[3] = {delta.x * inverseH, delta.y * inverseH, delta.z * inverseH};
            for (uint32_t prev = 0u; prev < slot; ++prev) {
                const double proj = vec[0] * orthonormal[prev][0] +
                                    vec[1] * orthonormal[prev][1] +
                                    vec[2] * orthonormal[prev][2];
                for (uint32_t axis = 0u; axis < 3u; ++axis) {
                    vec[axis] -= proj * orthonormal[prev][axis];
                }
            }
            const double norm = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
            if (norm > bestNorm) {
                bestNorm = norm;
                best = i;
                bestVector[0] = vec[0];
                bestVector[1] = vec[1];
                bestVector[2] = vec[2];
            }
        }
        if (best == InvalidIndex || !(bestNorm > 1.0e-12)) return false;
        const double invNorm = 1.0 / sqrt(bestNorm);
        for (uint32_t axis = 0u; axis < 3u; ++axis) {
            orthonormal[slot][axis] = bestVector[axis] * invNorm;
        }
        selected[slot] = hits[best];
        used[best] = true;
    }

    double rows[ReconLinearUnknownCount][ReconLinearUnknownCount];
    double normalMatrix[ReconLinearUnknownCount][ReconLinearUnknownCount] = {};
    for (uint32_t slot = 0u; slot < ReconLinearUnknownCount; ++slot) {
        const double3 delta = cudaMath::sub3(geometry[selected[slot]].centroid, target.centroid);
        rows[slot][0] = delta.x * inverseH;
        rows[slot][1] = delta.y * inverseH;
        rows[slot][2] = delta.z * inverseH;
        for (uint32_t i = 0u; i < ReconLinearUnknownCount; ++i) {
            for (uint32_t j = 0u; j < ReconLinearUnknownCount; ++j) {
                normalMatrix[i][j] += rows[slot][i] * rows[slot][j];
            }
        }
    }

    double lower[ReconLinearUnknownCount][ReconLinearUnknownCount] = {};
    double minDiag = 0.0;
    double maxDiag = 0.0;
    double eigMin = 0.0;
    double eigMax = 0.0;
    if (!choleskyFactor<ReconLinearUnknownCount>(normalMatrix, lower, minDiag, maxDiag) ||
        !symmetricEigenExtremes3(normalMatrix, eigMin, eigMax) ||
        eigMin * DirectionalConditionLimit * DirectionalConditionLimit < eigMax) {
        return false;
    }

    for (uint32_t slot = 0u; slot < ReconLinearUnknownCount; ++slot) {
        double solution[ReconLinearUnknownCount];
        choleskySolve<ReconLinearUnknownCount>(lower, rows[slot], solution);
        for (uint32_t i = 0u; i < ReconLinearUnknownCount; ++i) {
            const float stored = float(solution[i]);
            if (!isfinite(solution[i]) || !isfinite(stored)) return false;
            candidateOps[slot][i] = stored;
        }
    }
    return true;
}

__global__ void buildDirectionalStencilKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ ringOffsets,
    const uint32_t* __restrict__ ring,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const uint32_t* __restrict__ faceNodeA,
    const uint32_t* __restrict__ faceNodeB,
    const uint32_t* __restrict__ faceSources,
    const uint32_t* __restrict__ faceLoopOffsets,
    const uint32_t* __restrict__ loopVertexOffsets,
    const double3* __restrict__ loopVertices,
    const double3* __restrict__ faceNormals,
    const ReconCellGeometry* __restrict__ geometry,
    uint32_t* __restrict__ cellCounts,
    uint32_t* __restrict__ neighbors,
    float* __restrict__ ops,
    uint32_t* __restrict__ diagnostics) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;

    const ReconCellGeometry target = geometry[cell];
    if (!(target.volume > 0.0) || !(target.h > 0.0)) {
        cellCounts[cell] = 0u;
        return;
    }

    uint32_t pool[DirectionalPoolLimit];
    bool poolOverflow = false;
    const uint32_t poolCount = gatherNeighborPool<DirectionalPoolLimit, DirectionalHashSize, true>(
        cell, cellCount, ringOffsets, ring, pool, &poolOverflow);
    if (poolOverflow) atomicAdd(&diagnostics[LoopOverflow], 1u);

    uint32_t selectedFaces[MaxSelectedFaceDirections];
    double3 selectedDirections[MaxSelectedFaceDirections];
    const uint32_t selectedFaceCount = selectDiverseFaces(
        cell, incidenceOffsets, incidenceFaces,
        faceNodeA, faceNodeB, faceNormals, selectedFaces, selectedDirections);

    uint32_t outputCount = 0u;
    for (uint32_t faceSlot = 0u;
         faceSlot < selectedFaceCount && outputCount < ReconDirectionalCandidateLimit;
         ++faceSlot) {
        const uint32_t face = selectedFaces[faceSlot];
        const double3 normal = selectedDirections[faceSlot];
        const uint32_t sourceFace = faceSources[face];
        const uint32_t loopBegin = faceLoopOffsets[sourceFace];
        const uint32_t loopEnd = faceLoopOffsets[sourceFace + 1u];
        if (loopBegin >= loopEnd) continue;

        double3 reference = cudaMath::zero3();
        double3 tangentU = cudaMath::zero3();
        double3 tangentV = cudaMath::zero3();
        double2 hull[MaxHullVertices];
        bool vertexOverflow = false;
        const uint32_t hullCount = buildFaceConvexHull2D(
            loopBegin, loopEnd, normal, loopVertexOffsets, loopVertices,
            reference, tangentU, tangentV, hull, vertexOverflow);
        if (vertexOverflow) {
            atomicAdd(&diagnostics[LoopOverflow], 1u);
            continue;
        }
        if (hullCount == 0u) continue;

        uint32_t hits[DirectionalPoolLimit];
        const uint32_t hitCount = collectConeHits(
            target.centroid, normal, reference, tangentU, tangentV,
            hull, hullCount, pool, poolCount, geometry, hits);
        if (hitCount < ReconLinearUnknownCount) continue;

        uint32_t selected[ReconLinearUnknownCount];
        float candidateOps[ReconLinearUnknownCount][ReconLinearUnknownCount];
        if (!buildDirectionalLinearOperator(target, hits, hitCount, geometry, selected, candidateOps)) {
            continue;
        }

        const uint32_t candidateIndex = outputCount++;
        for (uint32_t slot = 0u; slot < ReconLinearUnknownCount; ++slot) {
            neighbors[(candidateIndex * ReconLinearUnknownCount + slot) * cellCount + cell] = selected[slot];
            for (uint32_t unknown = 0u; unknown < ReconLinearUnknownCount; ++unknown) {
                ops[((candidateIndex * ReconLinearUnknownCount + unknown) *
                    ReconLinearUnknownCount + slot) * cellCount + cell] = candidateOps[slot][unknown];
            }
        }
    }

    cellCounts[cell] = outputCount;
}

void* selectReconstructionKernel(ReconstructionScheme scheme) {
    switch (scheme) {
        case ReconstructionScheme::Cwenoz3:
            return reconstructionKernels::cwenoZ3();
        case ReconstructionScheme::Ctenoz3:
            return reconstructionKernels::ctenoZ3();
        default:
            return nullptr;
    }
}
bool inclusiveSumU32(
    cudaUtils::CudaBuffer<uint32_t>& values,
    cudaUtils::CudaBuffer<uint32_t>& offsets,
    uint32_t count,
    cudaStream_t stream) {
    if (count == 0u) {
        return cudaUtils::cudaCheck(
            cudaMemsetAsync(offsets.get(), 0, sizeof(uint32_t), stream),
            "initialize empty scan offset");
    }
    size_t tempBytes = 0u;
    if (cub::DeviceScan::InclusiveSum(
            nullptr, tempBytes, values.get(), offsets.get() + 1u, int(count), stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> temp;
    if (!temp.allocate(tempBytes)) return false;
    if (cub::DeviceScan::InclusiveSum(
            temp.get(), tempBytes, values.get(), offsets.get() + 1u, int(count), stream) != cudaSuccess) {
        return false;
    }
    return cudaUtils::cudaCheck(
        cudaMemsetAsync(offsets.get(), 0, sizeof(uint32_t), stream),
        "initialize scan offset");
}

__device__ inline void reportCsrError(
    uint64_t* __restrict__ error,
    uint32_t at,
    uint32_t code) {
    const uint64_t packed = (uint64_t(at) << 32) | uint64_t(code);
    atomicCAS(error, ~uint64_t(0), packed);
}

__global__ void verifyCsrKernel(
    uint32_t count,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ cursor,
    uint64_t* __restrict__ error) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == 0u) {
        if (offsets[0] != 0u) reportCsrError(error, 0u, 1u);
    }
    if (index < count) {
        if (cursor[index] != offsets[index + 1u]) {
            reportCsrError(error, index, 2u);
        }
        if (offsets[index] > offsets[index + 1u]) {
            reportCsrError(error, index, 3u);
        }
    }
}

bool verifyCsr(
    cudaUtils::CudaBuffer<uint32_t>& offsets,
    cudaUtils::CudaBuffer<uint32_t>& cursor,
    uint32_t count,
    const char* label,
    cudaStream_t stream) {
    cudaUtils::CudaBuffer<uint64_t> error;
    if (!error.allocate(1) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(error.get(), 0xFF, sizeof(uint64_t), stream),
            "clear CSR validation error")) {
        return false;
    }
    const uint32_t blocks = (count + BlockSize - 1u) / BlockSize;
    verifyCsrKernel<<<(blocks > 0u ? blocks : 1u), BlockSize, 0, stream>>>(
        count, offsets.get(), cursor.get(), error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch CSR validation")) {
        return false;
    }
    uint64_t packed = ~uint64_t(0);
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&packed, error.get(), sizeof(uint64_t),
                            cudaMemcpyDeviceToHost, stream),
            "read CSR validation error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), label)) {
        return false;
    }
    if (packed != ~uint64_t(0)) {
        std::cerr << "[CFDRecon] " << label << " failed at entry "
                  << uint32_t(packed >> 32) << " code " << uint32_t(packed)
                  << std::endl;
        return false;
    }
    return true;
}

} // namespace

bool CFDReconstruction::build(
    const CFDRuntime& runtime,
    const glm::dvec3* fragmentCentroids,
    const double* fragmentVolumes,
    const uint32_t* faceFragmentA,
    const double* faceAreas,
    const glm::dvec3* faceAreaVectors,
    const glm::dvec3* faceMoments,
    const uint32_t* faceLoopOffsets,
    const uint32_t* loopVertexOffsets,
    const glm::dvec3* loopVertices,
    uint32_t domainFaceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    cudaStream_t stream) {
    reset();

    const uint32_t cellCount = runtime.getFluidNodeCount();
    const uint32_t internalFaceCount = runtime.flowFaceCount();
    const uint32_t boundaryFaceCount = runtime.flowBoundaryFaceCount();
    const uint32_t faceCount = internalFaceCount + boundaryFaceCount;
    if (cellCount == 0u) return true;
    if (domainFaceCount == 0u || faceCount == 0u ||
        loopCount == 0u || loopVertexCount == 0u ||
        fragmentCentroids == nullptr || fragmentVolumes == nullptr ||
        faceFragmentA == nullptr || faceAreas == nullptr ||
        faceAreaVectors == nullptr || faceMoments == nullptr ||
        faceLoopOffsets == nullptr || loopVertexOffsets == nullptr ||
        loopVertices == nullptr ||
        runtime.faceCellsCuda() == nullptr ||
        runtime.faceAreaVectorsCuda() == nullptr ||
        runtime.faceGlobalIndexCuda() == nullptr ||
        runtime.boundaryFacesCuda() == nullptr ||
        runtime.boundarySourceFaceCuda() == nullptr ||
        runtime.fluidToFragmentCuda() == nullptr ||
        runtime.incidenceOffsetsCuda() == nullptr ||
        runtime.incidenceFacesCuda() == nullptr) {
        std::cerr << "[CFDRecon] invalid topology inputs\n";
        return false;
    }

    const uint32_t faceBlocks = (faceCount + BlockSize - 1u) / BlockSize;
    const uint32_t cellBlocks = (cellCount + BlockSize - 1u) / BlockSize;

    cudaUtils::CudaBuffer<uint32_t> d_faceNodeA, d_faceNodeB;
    cudaUtils::CudaBuffer<double3> d_faceNormals, d_faceCentroids, d_cellCentroids;
    cudaUtils::CudaBuffer<double> d_faceAreas, d_cellVolumes;
    cudaUtils::CudaBuffer<uint32_t> d_faceSources;
    cudaUtils::CudaBuffer<double> d_cellMoments;
    cudaUtils::CudaBuffer<uint32_t> d_ringCounts, d_ringOffsets, d_ringCursor, d_ring;
    cudaUtils::CudaBuffer<uint32_t> d_diagnostics;

    if (!d_faceNodeA.allocate(faceCount) ||
        !d_faceNodeB.allocate(faceCount) ||
        !d_faceNormals.allocate(faceCount) ||
        !d_faceCentroids.allocate(faceCount) ||
        !d_faceAreas.allocate(faceCount) ||
        !d_faceSources.allocate(faceCount) ||
        !d_cellCentroids.allocate(cellCount) ||
        !d_cellVolumes.allocate(cellCount) ||
        !d_cellGeometry.allocate(cellCount) ||
        !d_centralCount.allocate(cellCount) ||
        !d_centralNeighbor.allocate(size_t(cellCount) * ReconCentralNeighborLimit) ||
        !d_centralOp.allocate(size_t(cellCount) * ReconCentralNeighborLimit * ReconQuadraticUnknownCount) ||
        !d_directionalCount.allocate(cellCount) ||
        !d_directionalNeighbor.allocate(size_t(cellCount) * ReconDirectionalCandidateLimit * ReconLinearUnknownCount) ||
        !d_directionalOp.allocate(size_t(cellCount) * ReconDirectionalCandidateLimit * ReconLinearUnknownCount * ReconLinearUnknownCount) ||
        !d_runtimeMoments.allocate(size_t(cellCount) * 6u) ||
        !d_faceConvectiveMoments.allocate(size_t(faceCount) * 2u * ReconQuadraticUnknownCount) ||
        !d_diagnostics.allocate(DiagnosticCount) ||
        !d_ringCounts.allocate(cellCount) ||
        !d_ringOffsets.allocate(size_t(cellCount) + 1u) ||
        !d_ringCursor.allocate(cellCount) ||
        !d_ring.allocate(size_t(faceCount) * 2u) ||
        !d_cellMoments.allocate(size_t(cellCount) * 10u)) {
        std::cerr << "[CFDRecon] device allocation failed\n";
        reset();
        return false;
    }

    if (!cudaUtils::cudaCheck(cudaMemsetAsync(d_diagnostics.get(), 0, sizeof(uint32_t) * DiagnosticCount, stream), "clear diagnostics") ||
        !cudaUtils::cudaCheck(cudaMemsetAsync(d_diagnostics.get() + CentralInvalidRecordLow, 0xFF, sizeof(uint32_t) * 2u, stream),
                               "initialize central invalid record") ||
        !cudaUtils::cudaCheck(cudaMemsetAsync(d_ringCounts.get(), 0, sizeof(uint32_t) * cellCount, stream), "clear ring counts")) {
        reset();
        return false;
    }

    buildCellFieldsFromFragmentsKernel<<<cellBlocks, BlockSize, 0, stream>>>(
        cellCount, runtime.fluidToFragmentCuda(),
        reinterpret_cast<const double3*>(fragmentCentroids),
        fragmentVolumes, d_cellCentroids.get(), d_cellVolumes.get(),
        d_diagnostics.get());
    if (internalFaceCount > 0u) {
        const uint32_t internalBlocks = (internalFaceCount + BlockSize - 1u) / BlockSize;
        buildInternalFaceInputsKernel<<<internalBlocks, BlockSize, 0, stream>>>(
            internalFaceCount, runtime.faceCellsCuda(),
            runtime.faceGlobalIndexCuda(), faceAreas,
            reinterpret_cast<const double3*>(faceAreaVectors),
            reinterpret_cast<const double3*>(faceMoments),
            d_faceNodeA.get(), d_faceNodeB.get(), d_faceNormals.get(),
            d_faceAreas.get(), d_faceCentroids.get(), d_faceSources.get());
    }
    if (boundaryFaceCount > 0u) {
        const uint32_t boundaryBlocks = (boundaryFaceCount + BlockSize - 1u) / BlockSize;
        buildBoundaryFaceInputsKernel<<<boundaryBlocks, BlockSize, 0, stream>>>(
            boundaryFaceCount, runtime.boundaryFacesCuda(),
            runtime.boundarySourceFaceCuda(), runtime.fluidToFragmentCuda(),
            faceFragmentA, faceAreas,
            reinterpret_cast<const double3*>(faceAreaVectors),
            reinterpret_cast<const double3*>(faceMoments),
            d_faceNodeA.get() + internalFaceCount,
            d_faceNodeB.get() + internalFaceCount,
            d_faceNormals.get() + internalFaceCount,
            d_faceAreas.get() + internalFaceCount,
            d_faceCentroids.get() + internalFaceCount,
            d_faceSources.get() + internalFaceCount);
    }
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch reconstruction inputs")) {
        reset();
        return false;
    }

    countRingKernel<<<faceBlocks, BlockSize, 0, stream>>>(
        faceCount, d_faceNodeA.get(), d_faceNodeB.get(),
        d_faceNormals.get(), d_ringCounts.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch count ring") ||
        !inclusiveSumU32(d_ringCounts, d_ringOffsets, cellCount, stream) ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(d_ringCursor.get(), d_ringOffsets.get(),
                            sizeof(uint32_t) * cellCount, cudaMemcpyDeviceToDevice, stream),
            "initialize ring cursor")) {
        reset();
        return false;
    }
    fillRingKernel<<<faceBlocks, BlockSize, 0, stream>>>(
        faceCount, d_faceNodeA.get(), d_faceNodeB.get(),
        d_faceNormals.get(), d_ringCursor.get(), d_ring.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch fill ring") ||
        !verifyCsr(d_ringOffsets, d_ringCursor, cellCount,
                   "ring CSR", stream)) {
        reset();
        return false;
    }

    cudaUtils::CudaBuffer<double> d_loopAreas;
    if (!d_loopAreas.allocate(loopCount)) {
        reset();
        return false;
    }

    cellMomentsKernel<<<cellCount, 10u, 0, stream>>>(
        cellCount, runtime.incidenceOffsetsCuda(), runtime.incidenceFacesCuda(),
        d_faceSources.get(), d_cellCentroids.get(),
        faceLoopOffsets, loopVertexOffsets,
        reinterpret_cast<const double3*>(loopVertices), d_faceNormals.get(),
        d_cellMoments.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch cell moments")) {
        reset();
        return false;
    }

    finalizeCellGeometryKernel<<<cellBlocks, BlockSize, 0, stream>>>(
        cellCount, d_cellCentroids.get(), d_cellVolumes.get(), d_cellMoments.get(),
        d_cellGeometry.get(), d_diagnostics.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch finalize cell geometry")) {
        reset();
        return false;
    }
    buildRuntimeReconstructionDataKernel<<<cellBlocks, BlockSize, 0, stream>>>(
        cellCount, d_cellGeometry.get(), d_runtimeMoments.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch runtime reconstruction data")) {
        reset();
        return false;
    }
    computeFaceConvectiveMomentsKernel<<<faceBlocks, BlockSize, 0, stream>>>(
        cellCount, faceCount, internalFaceCount, d_faceSources.get(),
        faceLoopOffsets, loopVertexOffsets,
        reinterpret_cast<const double3*>(loopVertices), d_faceNormals.get(),
        d_faceCentroids.get(), d_faceAreas.get(), d_loopAreas.get(),
        d_cellGeometry.get(), runtime.faceCellsCuda(),
        runtime.faceAreaVectorsCuda(), runtime.boundaryFacesCuda(),
        d_faceConvectiveMoments.get(), d_diagnostics.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch face convective moments")) {
        reset();
        return false;
    }

    buildCentralStencilKernel<<<cellBlocks, BlockSize, 0, stream>>>(
        cellCount, d_ringOffsets.get(), d_ring.get(), d_cellGeometry.get(),
        runtime.fluidToFragmentCuda(),
        d_centralCount.get(), d_centralNeighbor.get(), d_centralOp.get(),
        d_diagnostics.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch central stencils")) {
        reset();
        return false;
    }

    buildDirectionalStencilKernel<<<cellBlocks, BlockSize, 0, stream>>>(
        cellCount, d_ringOffsets.get(), d_ring.get(), runtime.incidenceOffsetsCuda(),
        runtime.incidenceFacesCuda(), d_faceNodeA.get(),
        d_faceNodeB.get(), d_faceSources.get(), faceLoopOffsets,
        loopVertexOffsets, reinterpret_cast<const double3*>(loopVertices),
        d_faceNormals.get(), d_cellGeometry.get(),
        d_directionalCount.get(),
        d_directionalNeighbor.get(), d_directionalOp.get(), d_diagnostics.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch directional stencils") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize reconstruction build")) {
        reset();
        return false;
    }

    uint32_t diagnostics[DiagnosticCount] = {};
    if (!d_diagnostics.download(diagnostics, DiagnosticCount)) {
        reset();
        return false;
    }

    const bool centralComplete = diagnostics[CentralInvalid] == 0u;
    const bool geometryValid =
        diagnostics[CellInvalid] == 0u &&
        diagnostics[CellGeometryMismatch] == 0u &&
        diagnostics[FaceInvalid] == 0u;
    const bool withinLimits = diagnostics[LoopOverflow] == 0u;
    if (!centralComplete || !geometryValid || !withinLimits) {
        uint32_t centralInvalidFragment = InvalidIndex;
        uint32_t centralInvalidStencil = 0u;
        if (!centralComplete) {
            uint64_t record = 0;
            std::memcpy(&record, &diagnostics[CentralInvalidRecordLow], sizeof(record));
            const uint32_t encodedFragment = uint32_t(record >> 32u);
            centralInvalidStencil = uint32_t(record);
            if (encodedFragment != 0u && encodedFragment != InvalidIndex) {
                centralInvalidFragment = encodedFragment - 1u;
            }
        }
        std::cerr << "[CFDRecon] reconstruction build rejected:"
                  << " centralInvalid=" << diagnostics[CentralInvalid];
        if (!centralComplete) {
            std::cerr << " firstInvalidFragment=" << centralInvalidFragment
                      << " firstInvalidStencil=" << centralInvalidStencil;
        }
        std::cerr << " faceInvalid=" << diagnostics[FaceInvalid]
                  << " overflow=" << diagnostics[LoopOverflow]
                  << " cellInvalid=" << diagnostics[CellInvalid]
                  << " geometryMismatch=" << diagnostics[CellGeometryMismatch]
                  << '\n';
        reset();
        return false;
    }

    builtCellCount = cellCount;

    return true;
}

bool CFDReconstruction::reconstruct(
    const glm::vec4* velocity,
    float* outCoefficients,
    uint32_t* error,
    cudaStream_t stream) {
    if (builtCellCount == 0u || velocity == nullptr || outCoefficients == nullptr ||
        error == nullptr ||
        d_centralCount.get() == nullptr || d_directionalCount.get() == nullptr ||
        d_runtimeMoments.get() == nullptr) {
        return false;
    }

    const uint32_t* centralCountPtr = d_centralCount.get();
    const uint32_t* centralNeighborPtr = d_centralNeighbor.get();
    const float* centralOpPtr = d_centralOp.get();
    const uint32_t* directionalCountPtr = d_directionalCount.get();
    const uint32_t* directionalNeighborPtr = d_directionalNeighbor.get();
    const float* directionalOpPtr = d_directionalOp.get();
    const float* runtimeMomentsPtr = d_runtimeMoments.get();
    const float4* cellAverages = reinterpret_cast<const float4*>(velocity);

    void* kernel = selectReconstructionKernel(reconstructionScheme);
    if (kernel == nullptr) return false;
    const uint32_t blocks = (builtCellCount + BlockSize - 1u) / BlockSize;
    void* args[] = {
        &builtCellCount,
        &cellAverages,
        &centralCountPtr,
        &centralNeighborPtr,
        &centralOpPtr,
        &directionalCountPtr,
        &directionalNeighborPtr,
        &directionalOpPtr,
        &runtimeMomentsPtr,
        &outCoefficients,
        &error
    };
    return cudaUtils::cudaCheck(
        cudaLaunchKernel(kernel, dim3(blocks), dim3(BlockSize), args, 0, stream),
        "launch reconstruction kernel");
}

void CFDReconstruction::reset() {
    builtCellCount = 0u;
    d_centralCount.reset();
    d_centralNeighbor.reset();
    d_centralOp.reset();
    d_directionalCount.reset();
    d_directionalNeighbor.reset();
    d_directionalOp.reset();
    d_runtimeMoments.reset();
    d_cellGeometry.reset();
    d_faceConvectiveMoments.reset();
}

} // namespace cfd

