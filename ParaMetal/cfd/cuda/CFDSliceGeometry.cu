#include "../CFDSliceGeometry.hpp"

#include "../CFDGpuStructs.hpp"

#include "../../cuda/CudaBuffer.cuh"
#include "../../cuda/CudaCheck.cuh"
#include "../../cuda/CudaMath.cuh"
#include "../../cuda/GMLS.cuh"
#include "../../cuda/PlanarTriangulation.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <limits>

static_assert(sizeof(glm::dvec3) == sizeof(double3), "glm::dvec3 must pack as double3");
static_assert(sizeof(glm::vec4) == sizeof(float4), "glm::vec4 must pack as float4");

namespace cfd {

constexpr uint32_t InvalidIndex = 0xffffffffu;
constexpr uint64_t InvalidPairKey = 0xffffffffffffffffull;
constexpr uint32_t BlockSize = 128u;

struct SliceSegment {
    uint32_t edgeId;
    uint32_t reversed;
    double3 a;
    double3 b;
};

__device__ inline bool projectLess(const double3& a, const double3& b, uint32_t axis) {
    const double2 pa = planarTriangulation::projectPoint(a, axis);
    const double2 pb = planarTriangulation::projectPoint(b, axis);
    if (pa.x != pb.x) return pa.x < pb.x;
    return pa.y < pb.y;
}

__device__ inline double distanceSquaredPoint(const double3& a, const double3& b) {
    return cudaMath::lengthSquared3(cudaMath::sub3(a, b));
}

__device__ inline double cross2(const double2& a, const double2& b, const double2& c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

__global__ void emitSliceSegmentsKernel(
    uint32_t faceCount,
    uint32_t loopCount,
    const uint32_t* __restrict__ faceFragmentA,
    const uint32_t* __restrict__ faceFragmentB,
    const double3* __restrict__ faceAreaVector,
    const uint32_t* __restrict__ faceLoopOffsets,
    const uint32_t* __restrict__ loopVertexOffsets,
    const double3* __restrict__ loopVertices,
    const uint32_t* __restrict__ fragmentToSpaceIndex,
    uint32_t fragmentCount,
    uint32_t fluidNodeCount,
    uint32_t axis,
    double coordinate,
    double tolerance,
    double3* __restrict__ hitScratch,
    uint32_t* __restrict__ segmentKeys,
    SliceSegment* __restrict__ segments,
    uint32_t* __restrict__ segmentCount,
    uint32_t* __restrict__ edgePairCount,
    uint32_t segmentCapacity,
    uint32_t* __restrict__ error) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const uint32_t firstLoop = faceLoopOffsets[face];
    const uint32_t endLoop = faceLoopOffsets[face + 1u];
    if (firstLoop > endLoop || endLoop > loopCount) {
        atomicOr(error, 1u);
        return;
    }
    if (endLoop == firstLoop) return;

    const uint32_t scratchBegin = loopVertexOffsets[firstLoop];
    double3* hits = hitScratch + scratchBegin;
    uint32_t hitCount = 0u;

    for (uint32_t loopIndex = firstLoop; loopIndex < endLoop; ++loopIndex) {
        const uint32_t begin = loopVertexOffsets[loopIndex];
        const uint32_t end = loopVertexOffsets[loopIndex + 1u];
        if (end - begin < 3u) continue;
        for (uint32_t edge = begin; edge < end; ++edge) {
            const double3& p0 = loopVertices[edge];
            const double3 p1 = loopVertices[edge + 1u == end ? begin : edge + 1u];
            const double h0 = (axis == 0u ? p0.x : (axis == 1u ? p0.y : p0.z)) - coordinate;
            const double h1 = (axis == 0u ? p1.x : (axis == 1u ? p1.y : p1.z)) - coordinate;
            const bool on0 = fabs(h0) <= tolerance;
            const bool on1 = fabs(h1) <= tolerance;
            if (on0 && on1) continue;
            if (on0) {
                hits[hitCount++] = p0;
            } else if (on1) {
                hits[hitCount++] = p1;
            } else if ((h0 < 0.0) != (h1 < 0.0)) {
                const double t = h0 / (h0 - h1);
                hits[hitCount++] = cudaMath::add3(p0, cudaMath::mul3(cudaMath::sub3(p1, p0), t));
            }
        }
    }

    for (uint32_t i = 1u; i < hitCount; ++i) {
        const double3 key = hits[i];
        uint32_t j = i;
        while (j > 0u && projectLess(key, hits[j - 1u], axis)) {
            hits[j] = hits[j - 1u];
            --j;
        }
        hits[j] = key;
    }
    uint32_t uniqueCount = 0u;
    const double toleranceSquared = tolerance * tolerance;
    for (uint32_t i = 0u; i < hitCount; ++i) {
        if (uniqueCount == 0u || distanceSquaredPoint(hits[i], hits[uniqueCount - 1u]) > toleranceSquared) {
            hits[uniqueCount++] = hits[i];
        }
    }
    if (uniqueCount < 2u) return;

    const double3 normal = make_double3(
        axis == 0u ? 1.0 : 0.0,
        axis == 1u ? 1.0 : 0.0,
        axis == 2u ? 1.0 : 0.0);
    const uint32_t fragments[2] = {faceFragmentA[face], faceFragmentB[face]};
    const double3 normals[2] = {faceAreaVector[face], cudaMath::mul3(faceAreaVector[face], -1.0)};
    const uint32_t nodes[2] = {
        fragments[0] != InvalidIndex && fragments[0] < fragmentCount
            ? fragmentToSpaceIndex[fragments[0]] : InvalidIndex,
        fragments[1] != InvalidIndex && fragments[1] < fragmentCount
            ? fragmentToSpaceIndex[fragments[1]] : InvalidIndex
    };

    for (uint32_t hit = 0u; hit + 1u < uniqueCount; hit += 2u) {
        const double3 canonicalA = hits[hit];
        const double3 canonicalB = hits[hit + 1u];
        const double3 edgeDirection = cudaMath::sub3(canonicalB, canonicalA);
        if (!(cudaMath::length3(cudaMath::cross3(edgeDirection, normal)) > tolerance)) {
            continue;
        }
        const uint32_t edgeId = atomicAdd(edgePairCount, 1u);
        for (uint32_t side = 0u; side < 2u; ++side) {
            const uint32_t node = nodes[side];
            if (node >= fluidNodeCount) continue;
            const double normalLengthSquared = cudaMath::lengthSquared3(normals[side]);
            if (!isfinite(normalLengthSquared) || !(normalLengthSquared > 0.0)) {
                atomicOr(error, 1u);
                return;
            }
            const double3 desired = cudaMath::cross3(normal, normals[side]);
            double3 a = canonicalA;
            double3 b = canonicalB;
            uint32_t reversed = 0u;
            if (cudaMath::dot3(cudaMath::sub3(b, a), desired) < 0.0) {
                a = canonicalB;
                b = canonicalA;
                reversed = 1u;
            }
            const uint32_t slot = atomicAdd(segmentCount, 1u);
            if (slot >= segmentCapacity) {
                atomicOr(error, 1u);
                return;
            }
            segmentKeys[slot] = node;
            segments[slot].edgeId = edgeId;
            segments[slot].reversed = reversed;
            segments[slot].a = a;
            segments[slot].b = b;
        }
    }
}

__global__ void sliceRangeKernel(
    uint32_t count,
    const uint32_t* __restrict__ keys,
    uint32_t* __restrict__ rangeStart,
    uint32_t* __restrict__ rangeEnd) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const uint32_t node = keys[i];
    if (i == 0u || keys[i - 1u] != node) {
        rangeStart[node] = i;
    }
    if (i + 1u == count || keys[i + 1u] != node) {
        rangeEnd[node] = i + 1u;
    }
}

__device__ inline uint32_t sliceFindNextSegment(
    uint32_t current,
    uint32_t begin,
    uint32_t end,
    const SliceSegment* __restrict__ segments,
    const uint8_t* __restrict__ used,
    double toleranceSquared,
    uint32_t axis) {
    const double3 endPoint = segments[current].b;
    const double3 incoming = cudaMath::sub3(segments[current].b, segments[current].a);
    const double2 reverse = planarTriangulation::projectPoint(make_double3(-incoming.x, -incoming.y, -incoming.z), axis);
    uint32_t best = InvalidIndex;
    double bestAngle = DBL_MAX;
    for (uint32_t candidate = begin; candidate < end; ++candidate) {
        if (used[candidate]) continue;
        if (distanceSquaredPoint(segments[candidate].a, endPoint) >
            toleranceSquared) {
            continue;
        }
        const double3 direction = cudaMath::sub3(segments[candidate].b, segments[candidate].a);
        if (cudaMath::lengthSquared3(direction) <= 0.0) continue;
        const double2 out = planarTriangulation::projectPoint(direction, axis);
        const double cross = reverse.x * out.y - reverse.y * out.x;
        const double dot = reverse.x * out.x + reverse.y * out.y;
        double angle = atan2(-cross, dot);
        if (angle < 0.0) angle += 2.0 * 3.14159265358979323846;
        if (angle < bestAngle) {
            best = candidate;
            bestAngle = angle;
        }
    }
    return best;
}

__global__ void sliceStoreLoopsKernel(
    uint32_t nodeCount,
    uint32_t maxLoopCount,
    const SliceSegment* __restrict__ segments,
    const uint32_t* __restrict__ rangeStart,
    const uint32_t* __restrict__ rangeEnd,
    uint8_t* __restrict__ used,
    uint32_t* __restrict__ loopCounts,
    uint32_t* __restrict__ loopPointOffsets,
    uint32_t* __restrict__ loopPointCounts,
    double3* __restrict__ loopPoints,
    uint32_t* __restrict__ segmentPointA,
    uint32_t* __restrict__ segmentPointB,
    double toleranceSquared,
    uint32_t axis,
    uint32_t* __restrict__ error) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t begin = rangeStart[node];
    const uint32_t end = rangeEnd[node];
    if (begin > end) {
        atomicOr(error, 1u);
        return;
    }
    const uint32_t loopBase = begin / 3u;
    const uint32_t loopCapacity = (end - begin) / 3u;
    uint32_t loops = 0u;
    uint32_t pointCursor = begin;
    for (uint32_t seed = begin; seed < end; ++seed) {
        if (used[seed]) continue;
        const uint32_t loopIndex = loopBase + loops;
        if (loops >= loopCapacity || loopIndex >= maxLoopCount) {
            atomicOr(error, 1u);
            return;
        }
        ++loops;
        const uint32_t loopPointBegin = pointCursor;
        loopPointOffsets[loopIndex] = pointCursor;
        uint32_t current = seed;
        uint32_t length = 0u;
        bool closed = false;
        uint32_t previousSegment = InvalidIndex;
        uint32_t lastSegment = InvalidIndex;
        for (uint32_t guard = 0u; guard <= end - begin; ++guard) {
            if (used[current]) break;
            used[current] = 1u;
            const double3 point = segments[current].a;
            uint32_t pointIndex = pointCursor - 1u;
            if (length == 0u || distanceSquaredPoint(point, loopPoints[pointCursor - 1u]) > toleranceSquared) {
                pointIndex = pointCursor;
                loopPoints[pointCursor++] = point;
                ++length;
            }
            if (previousSegment != InvalidIndex) {
                segmentPointB[previousSegment] = pointIndex;
            }
            segmentPointA[current] = pointIndex;
            const double3 endPoint = segments[current].b;
            if (distanceSquaredPoint(endPoint, segments[seed].a) <= toleranceSquared) {
                closed = true;
                lastSegment = current;
                break;
            }
            const uint32_t next = sliceFindNextSegment(current, begin, end, segments, used, toleranceSquared, axis);
            if (next == InvalidIndex) break;
            previousSegment = current;
            current = next;
        }
        if (closed && lastSegment != InvalidIndex) {
            segmentPointB[lastSegment] = loopPointBegin;
        }
        if (closed && length > 1u &&
            distanceSquaredPoint(loopPoints[pointCursor - 1u], loopPoints[loopPointBegin]) <= toleranceSquared) {
            const uint32_t trimmedIndex = pointCursor - 1u;
            --length;
            for (uint32_t segment = begin; segment < end; ++segment) {
                if (!used[segment]) continue;
                if (segmentPointA[segment] == trimmedIndex) {
                    segmentPointA[segment] = loopPointBegin;
                }
                if (segmentPointB[segment] == trimmedIndex) {
                    segmentPointB[segment] = loopPointBegin;
                }
            }
        }
        if (!closed || length < 3u) {
            atomicOr(error, 1u);
            return;
        }
        loopPointCounts[loopIndex] = length;
    }
    loopCounts[node] = loops;
}
__device__ inline uint32_t sliceFindRoot(uint32_t* parent, uint32_t value) {
    while (true) {
        const uint32_t p = atomicAdd(&parent[value], 0u);
        if (p == value) return value;
        value = p;
    }
}

__device__ inline void sliceUnite(uint32_t* parent, uint32_t a, uint32_t b) {
    while (true) {
        const uint32_t rootA = sliceFindRoot(parent, a);
        const uint32_t rootB = sliceFindRoot(parent, b);
        if (rootA == rootB) return;
        const uint32_t lo = min(rootA, rootB);
        const uint32_t hi = max(rootA, rootB);
        if (atomicCAS(&parent[hi], hi, lo) == hi) return;
    }
}

__global__ void sliceInitParentsKernel(
    uint32_t pointCapacity,
    uint32_t* __restrict__ parent) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pointCapacity) return;
    parent[i] = i;
}

__global__ void sliceUniteSharedEdgesKernel(
    uint32_t segmentCount,
    uint32_t edgePairCount,
    uint32_t pointCount,
    const SliceSegment* __restrict__ segments,
    const uint32_t* __restrict__ segmentPointA,
    const uint32_t* __restrict__ segmentPointB,
    uint32_t* __restrict__ edgeFirst,
    uint32_t* __restrict__ parent,
    uint32_t* __restrict__ error) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= segmentCount) return;
    const uint32_t edgeId = segments[i].edgeId;
    if (edgeId >= edgePairCount) {
        atomicOr(error, 1u);
        return;
    }
    const uint32_t first = atomicCAS(&edgeFirst[edgeId], InvalidIndex, i);
    if (first == InvalidIndex || first == i) return;
    const uint32_t firstCanonical0 = segments[first].reversed ? segmentPointB[first] : segmentPointA[first];
    const uint32_t firstCanonical1 = segments[first].reversed ? segmentPointA[first] : segmentPointB[first];
    if (firstCanonical0 >= pointCount || firstCanonical1 >= pointCount) {
        atomicOr(error, 1u);
        return;
    }
    const uint32_t currentCanonical0 =  segments[i].reversed ? segmentPointB[i] : segmentPointA[i];
    const uint32_t currentCanonical1 = segments[i].reversed ? segmentPointA[i] : segmentPointB[i];
    if (currentCanonical0 >= pointCount || currentCanonical1 >= pointCount) {
        atomicOr(error, 1u);
        return;
    }
    sliceUnite(parent, firstCanonical0, currentCanonical0);
    sliceUnite(parent, firstCanonical1, currentCanonical1);
}

__global__ void sliceMarkRootsKernel(
    uint32_t nodeCount,
    const uint32_t* __restrict__ rangeStart,
    const uint32_t* __restrict__ loopCounts,
    const uint32_t* __restrict__ loopPointOffsets,
    const uint32_t* __restrict__ loopPointCounts,
    uint32_t* __restrict__ parent,
    uint32_t* __restrict__ isRoot) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t loopBegin = rangeStart[node] / 3u;
    const uint32_t loopEnd = loopBegin + loopCounts[node];
    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = loopPointOffsets[loop];
        const uint32_t end = begin + loopPointCounts[loop];
        for (uint32_t point = begin; point < end; ++point) {
            const uint32_t root = sliceFindRoot(parent, point);
            atomicExch(&parent[point], root);
            if (root == point) {
                isRoot[point] = 1u;
            }
        }
    }
}

__global__ void sliceFinalizeVerticesKernel(
    uint32_t nodeCount,
    const uint32_t* __restrict__ rangeStart,
    const uint32_t* __restrict__ loopCounts,
    const uint32_t* __restrict__ loopPointOffsets,
    const uint32_t* __restrict__ loopPointCounts,
    const uint32_t* __restrict__ rootVertexId,
    uint32_t* __restrict__ pointVertexId,
    double3* __restrict__ loopPoints,
    double3* __restrict__ sharedVertexPositions,
    uint64_t* __restrict__ pairKeys,
    double toleranceSquared,
    uint32_t* __restrict__ error) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t loopBegin = rangeStart[node] / 3u;
    const uint32_t loopEnd = loopBegin + loopCounts[node];
    const uint64_t nodeKey = uint64_t(node);
    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = loopPointOffsets[loop];
        const uint32_t end = begin + loopPointCounts[loop];
        for (uint32_t point = begin; point < end; ++point) {
            const uint32_t root = pointVertexId[point];
            const double3 position = loopPoints[root];
            if (!(distanceSquaredPoint(loopPoints[point], position) <= toleranceSquared)) {
                atomicOr(error, 1u);
                return;
            }
            if (point != root) {
                loopPoints[point] = position;
            }
            const uint32_t id = rootVertexId[root];
            pointVertexId[point] = id;
            pairKeys[point] = (uint64_t(id) << 32) | nodeKey;
            if (point == root) {
                sharedVertexPositions[id] = position;
            }
        }
    }
}

__global__ void sliceBuildIncidentCsrKernel(
    const uint64_t* __restrict__ uniqueKeys,
    const uint32_t* __restrict__ uniqueKeyCount,
    uint32_t* __restrict__ vertexNodeOffsets,
    uint32_t* __restrict__ vertexNodeIds,
    uint32_t vertexNodeIdCapacity,
    uint32_t vertexNodeOffsetCapacity,
    uint32_t sharedVertexCount,
    uint32_t* __restrict__ error) {
    uint32_t count = *uniqueKeyCount;
    if (count > 0u && uniqueKeys[count - 1u] == InvalidPairKey) {
        --count;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0u) {
        if (sharedVertexCount >= vertexNodeOffsetCapacity) {
            atomicOr(error, 1u);
        } else {
            vertexNodeOffsets[sharedVertexCount] = count;
        }
    }
    if (i >= count) return;
    if (i >= vertexNodeIdCapacity) {
        atomicOr(error, 1u);
        return;
    }
    const uint64_t key = uniqueKeys[i];
    const uint32_t vertex = uint32_t(key >> 32);
    const uint32_t node = uint32_t(key & 0xffffffffull);
    vertexNodeIds[i] = node;
    if (i == 0u || uint32_t(uniqueKeys[i - 1u] >> 32) != vertex) {
        if (vertex >= sharedVertexCount) {
            atomicOr(error, 1u);
            return;
        }
        vertexNodeOffsets[vertex] = i;
    }
}

constexpr uint32_t SupportFrontierCapacity = 96u;

__device__ inline bool sliceContainsNode(
    const uint32_t* __restrict__ nodes,
    uint32_t count,
    uint32_t node) {
    for (uint32_t i = 0u; i < count; ++i) {
        if (nodes[i] == node) return true;
    }
    return false;
}

__device__ inline void sliceInsertFrontierNode(
    uint32_t node,
    const double3& target,
    const float4* __restrict__ centroids,
    uint32_t fluidNodeCount,
    const uint32_t* __restrict__ selected,
    uint32_t selectedCount,
    uint32_t* __restrict__ frontier,
    double* __restrict__ frontierDistSq,
    uint32_t& frontierCount,
    uint32_t* __restrict__ error) {
    if (node >= fluidNodeCount) {
        atomicOr(error, 1u);
        return;
    }
    if (sliceContainsNode(selected, selectedCount, node) ||
        sliceContainsNode(frontier, frontierCount, node)) {
        return;
    }
    const float4 centroid = centroids[node];
    if (!isfinite(centroid.x) || !isfinite(centroid.y) || !isfinite(centroid.z)) {
        atomicOr(error, 1u);
        return;
    }
    const double dx = double(centroid.x) - target.x;
    const double dy = double(centroid.y) - target.y;
    const double dz = double(centroid.z) - target.z;
    const double distanceSq = dx * dx + dy * dy + dz * dz;
    if (!isfinite(distanceSq)) {
        atomicOr(error, 1u);
        return;
    }
    if (frontierCount < SupportFrontierCapacity) {
        frontier[frontierCount] = node;
        frontierDistSq[frontierCount] = distanceSq;
        ++frontierCount;
        return;
    }
    uint32_t worst = 0u;
    for (uint32_t i = 1u; i < frontierCount; ++i) {
        if (frontierDistSq[i] > frontierDistSq[worst] ||
            (frontierDistSq[i] == frontierDistSq[worst] && frontier[i] > frontier[worst])) {
            worst = i;
        }
    }
    if (distanceSq < frontierDistSq[worst] ||
        (distanceSq == frontierDistSq[worst] && node < frontier[worst])) {
        frontier[worst] = node;
        frontierDistSq[worst] = distanceSq;
    }
}

__device__ inline bool sliceVisitCellNeighbors(
    uint32_t node,
    const double3& targetPosition,
    const float4* __restrict__ nodeCentroids,
    uint32_t fluidNodeCount,
    uint32_t flowFaceCount,
    const uint2* __restrict__ faceCells,
    const uint32_t* __restrict__ cellIncidenceOffsets,
    const uint32_t* __restrict__ cellIncidenceFaces,
    uint32_t totalCellIncidence,
    const uint32_t* __restrict__ selected,
    uint32_t selectedCount,
    uint32_t* __restrict__ frontier,
    double* __restrict__ frontierDistSq,
    uint32_t& frontierCount,
    uint32_t* __restrict__ error) {
    const uint32_t begin = cellIncidenceOffsets[node];
    const uint32_t end = cellIncidenceOffsets[node + 1u];
    if (begin > end || end > totalCellIncidence) {
        atomicOr(error, 1u);
        return false;
    }
    for (uint32_t i = begin; i < end; ++i) {
        const uint32_t face = incidenceFaceIndex(cellIncidenceFaces[i]);
        if (face >= flowFaceCount) continue;
        const uint2 cells = faceCells[face];
        uint32_t neighbor = InvalidIndex;
        if (cells.x == node) {
            neighbor = cells.y;
        } else if (cells.y == node) {
            neighbor = cells.x;
        } else {
            atomicOr(error, 1u);
            return false;
        }
        if (neighbor >= fluidNodeCount) {
            atomicOr(error, 1u);
            return false;
        }
        sliceInsertFrontierNode(
            neighbor, targetPosition, nodeCentroids, fluidNodeCount,
            selected, selectedCount, frontier, frontierDistSq, frontierCount, error);
    }
    return true;
}

__global__ void sliceExpandVertexSupportKernel(
    uint32_t incidentCapacity,
    uint32_t fluidNodeCount,
    uint32_t flowFaceCount,
    const uint32_t* __restrict__ incidentOffsets,
    const uint32_t* __restrict__ incidentNodes,
    const uint32_t* __restrict__ cellIncidenceOffsets,
    const uint32_t* __restrict__ cellIncidenceFaces,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ nodeCentroids,
    const double3* __restrict__ sharedVertexPositions,
    uint32_t sharedVertexCount,
    uint32_t* __restrict__ supportCounts,
    uint32_t* __restrict__ supportTemp,
    uint32_t* __restrict__ error) {
    const uint32_t target = blockIdx.x * blockDim.x + threadIdx.x;
    if (target >= sharedVertexCount) return;

    const uint32_t incidentBegin = incidentOffsets[target];
    const uint32_t incidentEnd = incidentOffsets[target + 1u];
    if (incidentBegin > incidentEnd || incidentEnd > incidentCapacity) {
        atomicOr(error, 1u);
        return;
    }

    const double3 targetPosition = sharedVertexPositions[target];
    if (!isfinite(targetPosition.x) || !isfinite(targetPosition.y) || !isfinite(targetPosition.z)) {
        atomicOr(error, 1u);
        return;
    }

    const uint32_t totalCellIncidence = cellIncidenceOffsets[fluidNodeCount];
    uint32_t selected[SliceGMLSSupportTarget];
    uint32_t selectedCount = 0u;
    uint32_t frontier[SupportFrontierCapacity];
    double frontierDistSq[SupportFrontierCapacity];
    uint32_t frontierCount = 0u;

    for (uint32_t i = incidentBegin; i < incidentEnd && selectedCount < SliceGMLSSupportTarget; ++i) {
        const uint32_t node = incidentNodes[i];
        if (node >= fluidNodeCount) {
            atomicOr(error, 1u);
            return;
        }
        if (sliceContainsNode(selected, selectedCount, node)) continue;
        selected[selectedCount++] = node;
    }
    if (selectedCount == 0u) {
        atomicOr(error, 1u);
        return;
    }

    if (selectedCount < SliceGMLSSupportTarget) {
        for (uint32_t i = 0u; i < selectedCount; ++i) {
            if (!sliceVisitCellNeighbors(
                    selected[i], targetPosition, nodeCentroids, fluidNodeCount, flowFaceCount,
                    faceCells, cellIncidenceOffsets, cellIncidenceFaces, totalCellIncidence,
                    selected, selectedCount, frontier, frontierDistSq, frontierCount, error)) {
                return;
            }
        }
    }

    while (selectedCount < SliceGMLSSupportTarget && frontierCount > 0u) {
        uint32_t best = 0u;
        for (uint32_t i = 1u; i < frontierCount; ++i) {
            if (frontierDistSq[i] < frontierDistSq[best] ||
                (frontierDistSq[i] == frontierDistSq[best] && frontier[i] < frontier[best])) {
                best = i;
            }
        }
        const uint32_t node = frontier[best];
        --frontierCount;
        if (best != frontierCount) {
            frontier[best] = frontier[frontierCount];
            frontierDistSq[best] = frontierDistSq[frontierCount];
        }
        if (sliceContainsNode(selected, selectedCount, node)) continue;
        selected[selectedCount++] = node;
        if (selectedCount == SliceGMLSSupportTarget) break;

        if (!sliceVisitCellNeighbors(
                node, targetPosition, nodeCentroids, fluidNodeCount, flowFaceCount,
                faceCells, cellIncidenceOffsets, cellIncidenceFaces, totalCellIncidence,
                selected, selectedCount, frontier, frontierDistSq, frontierCount, error)) {
            return;
        }
    }

    supportCounts[target] = selectedCount;
    const uint32_t base = target * SliceGMLSSupportTarget;
    for (uint32_t i = 0u; i < selectedCount; ++i) {
        supportTemp[base + i] = selected[i];
    }
}

__global__ void sliceCompactSupportKernel(
    uint32_t supportEntryCapacity,
    uint32_t sharedVertexCount,
    const uint32_t* __restrict__ supportCounts,
    const uint32_t* __restrict__ supportOffsets,
    const uint32_t* __restrict__ supportTemp,
    uint32_t* __restrict__ supportNodes,
    uint32_t* __restrict__ error) {
    const uint32_t target = blockIdx.x * blockDim.x + threadIdx.x;
    if (target >= sharedVertexCount) return;
    const uint32_t count = supportCounts[target];
    const uint32_t begin = supportOffsets[target];
    if (count > SliceGMLSSupportTarget || begin > supportEntryCapacity ||
        count > supportEntryCapacity - begin) {
        atomicOr(error, 1u);
        return;
    }
    const uint32_t base = target * SliceGMLSSupportTarget;
    for (uint32_t i = 0u; i < count; ++i) {
        supportNodes[begin + i] = supportTemp[base + i];
    }
}

__global__ void sliceApplyRankFallbackKernel(
    uint32_t targetCount,
    const uint32_t* __restrict__ targetStatus,
    const uint32_t* __restrict__ supportOffsets,
    const uint32_t* __restrict__ supportSampleIndices,
    uint32_t supportCount,
    gmls::GMLSValueWeight* __restrict__ valueWeights,
    uint32_t* __restrict__ error) {
    const uint32_t target = blockIdx.x * blockDim.x + threadIdx.x;
    if (target >= targetCount) return;
    const auto status = static_cast<gmls::TargetStatus>(targetStatus[target]);
    if (status != gmls::TargetStatus::RankDeficient &&
        status != gmls::TargetStatus::IllConditioned) {
        return;
    }
    const uint32_t begin = supportOffsets[target];
    const uint32_t end = supportOffsets[target + 1u];
    if (begin > end || end > supportCount) {
        atomicOr(error, 1u);
        return;
    }
    const uint32_t count = end - begin;
    if (count == 0u) {
        atomicOr(error, 1u);
        return;
    }
    const float weight = 1.0f / float(count);
    for (uint32_t i = begin; i < end; ++i) {
        valueWeights[i].cellIndex = supportSampleIndices[i];
        valueWeights[i].weight = weight;
    }
}

__device__ inline void emitSliceTriangle(uint32_t a,uint32_t b,uint32_t c,const double3* __restrict__ points,const uint32_t* __restrict__ pointVertices,CFDSliceVertex* __restrict__ output,uint32_t capacity,uint32_t* __restrict__ count,uint32_t* __restrict__ error) {
    const uint32_t base=atomicAdd(count,3u);
    if(base+3u>capacity){atomicOr(error,1u);return;}
    const double3& pa=points[a];const double3& pb=points[b];const double3& pc=points[c];
    output[base+0u]={glm::vec3(float(pa.x),float(pa.y),float(pa.z)),pointVertices[a]};
    output[base+1u]={glm::vec3(float(pb.x),float(pb.y),float(pb.z)),pointVertices[b]};
    output[base+2u]={glm::vec3(float(pc.x),float(pc.y),float(pc.z)),pointVertices[c]};
}
__device__ inline void emitSliceLine(uint32_t a,uint32_t b,const double3* __restrict__ points,const uint32_t* __restrict__ pointVertices,CFDSliceVertex* __restrict__ output,uint32_t capacity,uint32_t* __restrict__ count,uint32_t* __restrict__ error) {
    const uint32_t base=atomicAdd(count,2u);
    if(base+2u>capacity){atomicOr(error,1u);return;}
    const double3& pa=points[a];const double3& pb=points[b];
    output[base+0u]={glm::vec3(float(pa.x),float(pa.y),float(pa.z)),pointVertices[a]};
    output[base+1u]={glm::vec3(float(pb.x),float(pb.y),float(pb.z)),pointVertices[b]};
}
struct SliceTriangleEmitter {
    const double3* points;const uint32_t* pointVertices;CFDSliceVertex* output;uint32_t capacity;uint32_t* count;uint32_t* error;
    __device__ void operator()(uint32_t a,uint32_t b,uint32_t c) const {emitSliceTriangle(a,b,c,points,pointVertices,output,capacity,count,error);}
};
__device__ inline bool sliceTriangulateWorkspace(uint32_t* __restrict__ workspace,uint32_t count,const double3* __restrict__ points,const uint32_t* __restrict__ pointVertices,uint32_t axis,double areaTolerance,double& emittedArea,CFDSliceVertex* __restrict__ triangles,uint32_t triangleCapacity,uint32_t* __restrict__ triangleCount,uint32_t* __restrict__ error) {
    SliceTriangleEmitter emit{points,pointVertices,triangles,triangleCapacity,triangleCount,error};
    return planarTriangulation::triangulate(workspace,count,points,axis,areaTolerance,emittedArea,emit);
}

__global__ void sliceTriangulateKernel(
    uint32_t nodeCount,
    const uint32_t* __restrict__ rangeStart,
    const uint32_t* __restrict__ loopCounts,
    const uint32_t* __restrict__ loopPointOffsets,
    const uint32_t* __restrict__ loopPointCounts,
    const double3* __restrict__ points,
    const uint32_t* __restrict__ pointVertices,
    uint32_t axis,
    double areaTolerance,
    CFDSliceVertex* __restrict__ triangles,
    uint32_t triangleCapacity,
    uint32_t* __restrict__ triangleCount,
    CFDSliceVertex* __restrict__ perimeter,
    uint32_t perimeterCapacity,
    uint32_t* __restrict__ perimeterCount,
    double* __restrict__ loopAreas,
    int32_t* __restrict__ loopParents,
    uint32_t* __restrict__ workspace,
    uint32_t* __restrict__ error) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t loopBegin = rangeStart[node] / 3u;
    const uint32_t loopEnd = loopBegin + loopCounts[node];
    if (loopBegin == loopEnd) return;

    if (!planarTriangulation::classifyLoops(
            loopBegin, loopEnd, loopPointOffsets, loopPointCounts,
            points, axis, loopAreas, loopParents, 0u)) {
        atomicOr(error, 1u);
        return;
    }

    const uint32_t workspaceBase = rangeStart[node] + 2u * loopBegin;
    uint32_t* work = workspace + workspaceBase;
    const uint32_t maxHops = loopEnd - loopBegin;
    for (uint32_t outer = loopBegin; outer < loopEnd; ++outer) {
        bool isHole = false;
        uint32_t hops = 0u;
        for (int32_t parent = loopParents[outer]; parent >= 0; parent = loopParents[uint32_t(parent)]) {
            if (uint32_t(parent) < loopBegin || uint32_t(parent) >= loopEnd || hops >= maxHops) {
                atomicOr(error, 1u);
                return;
            }
            isHole = !isHole;
            ++hops;
        }
        if (isHole) continue;
        const uint32_t outerBegin = loopPointOffsets[outer];
        const uint32_t outerCount = loopPointCounts[outer];
        if (outerCount < 3u || !(fabs(loopAreas[outer]) > areaTolerance)) continue;

        double expectedArea = fabs(loopAreas[outer]);
        const bool outerReverse = loopAreas[outer] < 0.0;
        uint32_t merged = 0u;
        for (uint32_t k = 0u; k < outerCount; ++k) {
            work[merged++] = planarTriangulation::ringPoint(outerBegin, outerBegin, outerCount, k, outerReverse);
        }
        for (uint32_t k = 0u; k < outerCount; ++k) {
            const uint32_t a = planarTriangulation::ringPoint(outerBegin, outerBegin, outerCount, k, outerReverse);
            const uint32_t b = planarTriangulation::ringPoint(outerBegin, outerBegin, outerCount, k + 1u, outerReverse);
            emitSliceLine(a, b, points, pointVertices, perimeter, perimeterCapacity, perimeterCount, error);
        }

        for (uint32_t hole = loopBegin; hole < loopEnd; ++hole) {
            if (loopParents[hole] != int32_t(outer)) {
                continue;
            }
            const uint32_t holeBegin = loopPointOffsets[hole];
            const uint32_t holeCount = loopPointCounts[hole];
            if (holeCount < 3u || !(fabs(loopAreas[hole]) > areaTolerance)) continue;
            expectedArea -= fabs(loopAreas[hole]);
            const bool holeReverse = loopAreas[hole] > 0.0;
            for (uint32_t k = 0u; k < holeCount; ++k) {
                const uint32_t a = planarTriangulation::ringPoint(holeBegin, holeBegin, holeCount, k, holeReverse);
                const uint32_t b = planarTriangulation::ringPoint(holeBegin, holeBegin, holeCount, k + 1u, holeReverse);
                emitSliceLine(a, b, points, pointVertices, perimeter, perimeterCapacity, perimeterCount, error);
            }
            if (!planarTriangulation::insertHole(
                    work, merged,
                    holeBegin, holeBegin + holeCount,
                    outerBegin, outerBegin + outerCount,
                    holeReverse,
                    loopPointOffsets, loopPointCounts,
                    loopBegin, loopEnd, outer, hole,
                    points, axis)) {
                atomicOr(error, 1u);
                return;
            }
        }

        double emittedArea = 0.0;
        if (!sliceTriangulateWorkspace(
                work, merged, points, pointVertices, axis, areaTolerance, emittedArea,
                triangles, triangleCapacity, triangleCount, error)) {
            atomicOr(error, 1u);
            return;
        }
        if (!(expectedArea > 0.0) ||
            fabs(emittedArea - expectedArea) > areaTolerance + 1.0e-6 * expectedArea) {
            atomicOr(error, 1u);
            return;
        }
    }
}

struct CFDSliceMeshWorkspace::Impl {
    bool empty = true;
    uint32_t fluidNodeCount = 0;
    uint32_t totalPoints = 0;
    uint32_t maxLoops = 0;
    uint32_t sharedVertexCount = 0;
    uint32_t supportCount = 0;
    uint32_t triangleVertexCapacity = 0;
    uint32_t lineVertexCapacity = 0;
    uint32_t weightCapacity = 0;
    uint32_t axis = 0;
    double areaTolerance = 0.0;
    const glm::vec4* nodeCentroids = nullptr;

    cudaUtils::CudaBuffer<uint32_t> rangeStart;
    cudaUtils::CudaBuffer<uint32_t> loopCounts;
    cudaUtils::CudaBuffer<uint32_t> loopPointOffsets;
    cudaUtils::CudaBuffer<uint32_t> loopPointCounts;
    cudaUtils::CudaBuffer<double3> loopPoints;
    cudaUtils::CudaBuffer<uint32_t> parent;
    cudaUtils::CudaBuffer<double3> sharedVertexPositions;
    cudaUtils::CudaBuffer<uint32_t> vertexNodeOffsets;
    cudaUtils::CudaBuffer<uint32_t> supportNodes;
};

CFDSliceMeshWorkspace::CFDSliceMeshWorkspace()
    : impl(std::make_unique<Impl>()) {}

CFDSliceMeshWorkspace::~CFDSliceMeshWorkspace() = default;

bool CFDSliceMeshWorkspace::prepare(
    const CFDSliceMeshInput& input,
    CFDSliceMeshCapacities& capacities,
    cudaStream_t stream) {
    capacities = {};
    impl = std::make_unique<Impl>();
    Impl& ws = *impl;

    if (input.axis > 2u || !std::isfinite(input.coordinate) ||
        !std::isfinite(input.domainScale) || !(input.domainScale > 0.0) ||
        input.faceCount == 0u || input.fluidNodeCount == 0u ||
        input.fragmentCount == 0u || input.loopCount == 0u ||
        input.loopVertexCount == 0u ||
        !input.faceFragmentA || !input.faceFragmentB ||
        !input.faceAreaVector ||
        !input.faceLoopOffsets || !input.loopVertexOffsets ||
        !input.loopVertices || !input.fragmentToSpaceIndex ||
        !input.nodeCentroids || !input.faceCells ||
        !input.cellIncidenceOffsets || !input.cellIncidenceFaces) {
        return false;
    }

    const double tolerance = fmax(input.domainScale * 1.0e-10, 1.0e-13);
    const double toleranceSquared = tolerance * tolerance;
    const double areaTolerance = toleranceSquared;

    if (size_t(input.loopVertexCount) + 1u > UINT32_MAX) {
        return false;
    }
    const uint32_t segmentCapacity = input.loopVertexCount + 1u;

    cudaUtils::CudaBuffer<double3> hitScratch;
    cudaUtils::CudaBuffer<uint32_t> keys;
    cudaUtils::CudaBuffer<SliceSegment> segments;
    cudaUtils::CudaBuffer<uint32_t> segmentCount;
    cudaUtils::CudaBuffer<uint32_t> edgePairCount;
    cudaUtils::CudaBuffer<uint32_t> error;
    if (!hitScratch.allocate(input.loopVertexCount) ||
        !keys.allocate(segmentCapacity) ||
        !segments.allocate(segmentCapacity) ||
        !segmentCount.allocate(1u) ||
        !edgePairCount.allocate(1u) ||
        !error.allocate(1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(segmentCount.get(), 0, sizeof(uint32_t), stream),
            "clear slice segment count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(edgePairCount.get(), 0, sizeof(uint32_t), stream),
            "clear slice edge pair count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
            "clear slice error")) {
        return false;
    }

    const uint32_t faceBlocks = (input.faceCount + BlockSize - 1u) / BlockSize;
    emitSliceSegmentsKernel<<<faceBlocks, BlockSize, 0, stream>>>(
        input.faceCount,
        input.loopCount,
        input.faceFragmentA,
        input.faceFragmentB,
        reinterpret_cast<const double3*>(input.faceAreaVector),
        input.faceLoopOffsets,
        input.loopVertexOffsets,
        reinterpret_cast<const double3*>(input.loopVertices),
        input.fragmentToSpaceIndex,
        input.fragmentCount,
        input.fluidNodeCount,
        input.axis,
        input.coordinate,
        tolerance,
        hitScratch.get(),
        keys.get(),
        segments.get(),
        segmentCount.get(),
        edgePairCount.get(),
        segmentCapacity,
        error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice segment emission")) {
        return false;
    }

    uint32_t hostSegmentCount = 0u;
    uint32_t hostEdgePairCount = 0u;
    uint32_t hostError = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostSegmentCount, segmentCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice segment count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostEdgePairCount, edgePairCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice edge pair count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice segment error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice segments")) {
        return false;
    }
    if (hostError != 0u || hostSegmentCount > segmentCapacity ||
        hostEdgePairCount > segmentCapacity) {
        return false;
    }
    hitScratch.reset();
    if (hostSegmentCount == 0u) {
        ws.empty = true;
        return true;
    }
    if (hostEdgePairCount == 0u) {
        return false;
    }

    const uint32_t totalPoints = hostSegmentCount;
    if (totalPoints > uint32_t(std::numeric_limits<int>::max() - 1)) {
        return false;
    }
    const uint64_t maxSupportEntries =
        uint64_t(totalPoints) * uint64_t(SliceGMLSSupportTarget);
    if (maxSupportEntries > UINT32_MAX) {
        return false;
    }
    const uint32_t maxLoops = totalPoints / 3u;

    cudaUtils::CudaBuffer<uint32_t> sortedKeys;
    cudaUtils::CudaBuffer<SliceSegment> sortedSegments;
    cudaUtils::CudaBuffer<uint32_t> rangeEnd;
    cudaUtils::CudaBuffer<uint8_t> used;
    if (!sortedKeys.allocate(hostSegmentCount) ||
        !sortedSegments.allocate(hostSegmentCount) ||
        !rangeEnd.allocate(input.fluidNodeCount) ||
        !used.allocate(hostSegmentCount) ||
        !ws.rangeStart.allocate(input.fluidNodeCount) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(ws.rangeStart.get(), 0,
                            sizeof(uint32_t) * size_t(input.fluidNodeCount), stream),
            "clear slice range start") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(rangeEnd.get(), 0,
                            sizeof(uint32_t) * size_t(input.fluidNodeCount), stream),
            "clear slice range end")) {
        return false;
    }

    size_t sortBytes = 0;
    if (cub::DeviceRadixSort::SortPairs(
            nullptr, sortBytes,
            keys.get(), sortedKeys.get(), segments.get(), sortedSegments.get(),
            int(hostSegmentCount), 0, 32, stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> sortScratch;
    if (!sortScratch.allocate(sortBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceRadixSort::SortPairs(
                sortScratch.get(), sortBytes,
                keys.get(), sortedKeys.get(), segments.get(), sortedSegments.get(),
                int(hostSegmentCount), 0, 32, stream),
            "sort slice segments")) {
        return false;
    }
    keys.swap(sortedKeys);
    segments.swap(sortedSegments);

    const uint32_t segmentBlocks = (hostSegmentCount + BlockSize - 1u) / BlockSize;
    sliceRangeKernel<<<segmentBlocks, BlockSize, 0, stream>>>(
        hostSegmentCount, keys.get(), ws.rangeStart.get(), rangeEnd.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice range")) {
        return false;
    }
    sortScratch.reset();
    sortedKeys.reset();
    sortedSegments.reset();
    keys.reset();

    const uint32_t nodeBlocks = (input.fluidNodeCount + BlockSize - 1u) / BlockSize;
    cudaUtils::CudaBuffer<uint32_t> loopPointOffsets;
    cudaUtils::CudaBuffer<uint32_t> loopPointCounts;
    cudaUtils::CudaBuffer<double3> loopPoints;
    cudaUtils::CudaBuffer<uint32_t> segmentPointA;
    cudaUtils::CudaBuffer<uint32_t> segmentPointB;
    if (!loopPointOffsets.allocate(maxLoops) ||
        !loopPointCounts.allocate(maxLoops) ||
        !loopPoints.allocate(totalPoints) ||
        !segmentPointA.allocate(hostSegmentCount) ||
        !segmentPointB.allocate(hostSegmentCount) ||
        !ws.loopCounts.allocate(input.fluidNodeCount) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(used.get(), 0, sizeof(uint8_t) * size_t(hostSegmentCount), stream),
            "clear slice used flags") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
            "clear slice store error")) {
        return false;
    }

    sliceStoreLoopsKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        input.fluidNodeCount, maxLoops, segments.get(),
        ws.rangeStart.get(), rangeEnd.get(), used.get(), ws.loopCounts.get(),
        loopPointOffsets.get(), loopPointCounts.get(), loopPoints.get(),
        segmentPointA.get(), segmentPointB.get(),
        toleranceSquared, input.axis, error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice loop store") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice loop store error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice loop store")) {
        return false;
    }
    if (hostError != 0u) {
        return false;
    }
    used.reset();
    rangeEnd.reset();

    cudaUtils::CudaBuffer<uint32_t> edgeFirst;
    cudaUtils::CudaBuffer<uint32_t> isRoot;
    cudaUtils::CudaBuffer<uint32_t> rootVertexId;
    cudaUtils::CudaBuffer<uint64_t> pairKeys;
    if (!edgeFirst.allocate(hostEdgePairCount) ||
        !isRoot.allocate(size_t(totalPoints) + 1u) ||
        !rootVertexId.allocate(size_t(totalPoints) + 1u) ||
        !pairKeys.allocate(totalPoints) ||
        !ws.parent.allocate(totalPoints) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(edgeFirst.get(), 0xFF, sizeof(uint32_t) * size_t(hostEdgePairCount), stream),
            "clear slice edge first") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(isRoot.get(), 0, sizeof(uint32_t) * (size_t(totalPoints) + 1u), stream),
            "clear slice root flags") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(pairKeys.get(), 0xFF, sizeof(uint64_t) * size_t(totalPoints), stream),
            "clear slice incident pairs")) {
        return false;
    }

    const uint32_t pointBlocks = (totalPoints + BlockSize - 1u) / BlockSize;
    sliceInitParentsKernel<<<pointBlocks, BlockSize, 0, stream>>>(
        totalPoints, ws.parent.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice parent init")) {
        return false;
    }
    sliceUniteSharedEdgesKernel<<<segmentBlocks, BlockSize, 0, stream>>>(
        hostSegmentCount, hostEdgePairCount, totalPoints, segments.get(),
        segmentPointA.get(), segmentPointB.get(), edgeFirst.get(),
        ws.parent.get(), error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice shared edge union")) {
        return false;
    }
    sliceMarkRootsKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        input.fluidNodeCount, ws.rangeStart.get(), ws.loopCounts.get(),
        loopPointOffsets.get(), loopPointCounts.get(), ws.parent.get(), isRoot.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice root marking")) {
        return false;
    }

    size_t rootScanBytes = 0;
    if (cub::DeviceScan::ExclusiveSum(
            nullptr, rootScanBytes, isRoot.get(), rootVertexId.get(),
            int(totalPoints) + 1, stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> rootScanScratch;
    if (!rootScanScratch.allocate(rootScanBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                rootScanScratch.get(), rootScanBytes, isRoot.get(), rootVertexId.get(),
                int(totalPoints) + 1, stream),
            "scan slice shared vertices")) {
        return false;
    }

    uint32_t hostSharedVertexCount = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostSharedVertexCount, rootVertexId.get() + totalPoints,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read slice shared vertex count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice topology error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice shared vertices")) {
        return false;
    }
    if (hostError != 0u || hostSharedVertexCount == 0u ||
        hostSharedVertexCount > totalPoints) {
        return false;
    }
    edgeFirst.reset();
    segments.reset();
    segmentPointA.reset();
    segmentPointB.reset();
    isRoot.reset();
    rootScanScratch.reset();

    if (!ws.sharedVertexPositions.allocate(totalPoints)) {
        return false;
    }
    sliceFinalizeVerticesKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        input.fluidNodeCount, ws.rangeStart.get(), ws.loopCounts.get(),
        loopPointOffsets.get(), loopPointCounts.get(), rootVertexId.get(),
        ws.parent.get(), loopPoints.get(), ws.sharedVertexPositions.get(),
        pairKeys.get(), toleranceSquared, error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice vertex finalization")) {
        return false;
    }
    rootVertexId.reset();

    cudaUtils::CudaBuffer<uint64_t> sortedPairKeys;
    cudaUtils::CudaBuffer<uint32_t> uniquePairCount;
    if (!sortedPairKeys.allocate(totalPoints) ||
        !uniquePairCount.allocate(1u)) {
        return false;
    }
    size_t pairSortBytes = 0;
    if (cub::DeviceRadixSort::SortKeys(
            nullptr, pairSortBytes, pairKeys.get(), sortedPairKeys.get(),
            int(totalPoints), 0, 64, stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> pairSortScratch;
    if (!pairSortScratch.allocate(pairSortBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceRadixSort::SortKeys(
                pairSortScratch.get(), pairSortBytes, pairKeys.get(), sortedPairKeys.get(),
                int(totalPoints), 0, 64, stream),
            "sort slice incident pairs")) {
        return false;
    }

    size_t uniqueBytes = 0;
    if (cub::DeviceSelect::Unique(
            nullptr, uniqueBytes, sortedPairKeys.get(), pairKeys.get(),
            uniquePairCount.get(), int(totalPoints), stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> uniqueScratch;
    if (!uniqueScratch.allocate(uniqueBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceSelect::Unique(
                uniqueScratch.get(), uniqueBytes, sortedPairKeys.get(), pairKeys.get(),
                uniquePairCount.get(), int(totalPoints), stream),
            "select unique slice incident pairs")) {
        return false;
    }
    sortedPairKeys.reset();
    pairSortScratch.reset();

    cudaUtils::CudaBuffer<uint32_t> incidentOffsets;
    cudaUtils::CudaBuffer<uint32_t> incidentNodes;
    if (!incidentOffsets.allocate(size_t(hostSharedVertexCount) + 1u) ||
        !incidentNodes.allocate(totalPoints)) {
        return false;
    }
    sliceBuildIncidentCsrKernel<<<pointBlocks, BlockSize, 0, stream>>>(
        pairKeys.get(), uniquePairCount.get(),
        incidentOffsets.get(), incidentNodes.get(),
        totalPoints, hostSharedVertexCount + 1u, hostSharedVertexCount,
        error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice incident CSR build")) {
        return false;
    }
    pairKeys.reset();
    uniquePairCount.reset();
    uniqueScratch.reset();

    cudaUtils::CudaBuffer<uint32_t> supportCounts;
    cudaUtils::CudaBuffer<uint32_t> supportTemp;
    if (!ws.vertexNodeOffsets.allocate(size_t(hostSharedVertexCount) + 1u) ||
        !supportCounts.allocate(size_t(hostSharedVertexCount) + 1u) ||
        !supportTemp.allocate(size_t(maxSupportEntries)) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(supportCounts.get(), 0,
                            sizeof(uint32_t) * (size_t(hostSharedVertexCount) + 1u), stream),
            "clear slice GMLS support counts")) {
        return false;
    }
    const uint32_t sharedBlocks =
        (hostSharedVertexCount + BlockSize - 1u) / BlockSize;
    sliceExpandVertexSupportKernel<<<sharedBlocks, BlockSize, 0, stream>>>(
        totalPoints,
        input.fluidNodeCount,
        input.flowFaceCount,
        incidentOffsets.get(),
        incidentNodes.get(),
        input.cellIncidenceOffsets,
        input.cellIncidenceFaces,
        input.faceCells,
        reinterpret_cast<const float4*>(input.nodeCentroids),
        ws.sharedVertexPositions.get(),
        hostSharedVertexCount,
        supportCounts.get(),
        supportTemp.get(),
        error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice GMLS support expansion")) {
        return false;
    }
    incidentOffsets.reset();
    incidentNodes.reset();

    size_t supportScanBytes = 0;
    if (cub::DeviceScan::ExclusiveSum(
            nullptr, supportScanBytes, supportCounts.get(), ws.vertexNodeOffsets.get(),
            int(hostSharedVertexCount) + 1, stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> supportScanScratch;
    if (!supportScanScratch.allocate(supportScanBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                supportScanScratch.get(), supportScanBytes, supportCounts.get(),
                ws.vertexNodeOffsets.get(), int(hostSharedVertexCount) + 1, stream),
            "scan slice GMLS support offsets")) {
        return false;
    }

    uint32_t hostSupportCount = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostSupportCount,
                            ws.vertexNodeOffsets.get() + hostSharedVertexCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read slice GMLS support count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice support error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice support offsets")) {
        return false;
    }
    supportScanScratch.reset();
    if (hostError != 0u || uint64_t(hostSupportCount) > maxSupportEntries) {
        return false;
    }

    if (!ws.supportNodes.allocate(std::max(1u, hostSupportCount)) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
            "clear slice support compaction error")) {
        return false;
    }
    sliceCompactSupportKernel<<<sharedBlocks, BlockSize, 0, stream>>>(
        hostSupportCount,
        hostSharedVertexCount,
        supportCounts.get(),
        ws.vertexNodeOffsets.get(),
        supportTemp.get(),
        ws.supportNodes.get(),
        error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice GMLS support compaction") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice support compaction error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice support compaction")) {
        return false;
    }
    if (hostError != 0u) {
        return false;
    }

    const uint64_t triangleVertices = 3ull * (uint64_t(totalPoints) + 2ull * uint64_t(maxLoops));
    const uint64_t lineVertices = 2ull * uint64_t(totalPoints);
    if (triangleVertices > UINT32_MAX || lineVertices > UINT32_MAX) {
        return false;
    }

    ws.empty = false;
    ws.fluidNodeCount = input.fluidNodeCount;
    ws.totalPoints = totalPoints;
    ws.maxLoops = maxLoops;
    ws.sharedVertexCount = hostSharedVertexCount;
    ws.supportCount = hostSupportCount;
    ws.triangleVertexCapacity = static_cast<uint32_t>(triangleVertices);
    ws.lineVertexCapacity = static_cast<uint32_t>(lineVertices);
    ws.weightCapacity = std::max(1u, hostSupportCount);
    ws.axis = input.axis;
    ws.areaTolerance = areaTolerance;
    ws.nodeCentroids = input.nodeCentroids;
    ws.loopPointOffsets = std::move(loopPointOffsets);
    ws.loopPointCounts = std::move(loopPointCounts);
    ws.loopPoints = std::move(loopPoints);

    capacities.triangleVertexCapacity = ws.triangleVertexCapacity;
    capacities.lineVertexCapacity = ws.lineVertexCapacity;
    capacities.sharedVertexCapacity = ws.sharedVertexCount;
    capacities.vertexNodeOffsetCapacity = ws.sharedVertexCount + 1u;
    capacities.vertexWeightCapacity = ws.weightCapacity;
    return true;
}

bool CFDSliceMeshWorkspace::emitMesh(
    const CFDSliceMeshOutput& output,
    cudaStream_t stream) const {
    if (!impl) {
        return false;
    }
    const Impl& ws = *impl;
    if (!output.outTriangleCount || !output.outPerimeterCount ||
        !output.outSharedVertexCount || !output.outSupportCount) {
        return false;
    }
    *output.outTriangleCount = 0u;
    *output.outPerimeterCount = 0u;
    *output.outSharedVertexCount = 0u;
    *output.outSupportCount = 0u;
    if (ws.empty) {
        return true;
    }
    if (!output.triangleVertices || !output.perimeterVertices ||
        !output.vertexNodeOffsets || !output.vertexWeights ||
        output.triangleCapacity < ws.triangleVertexCapacity ||
        output.perimeterCapacity < ws.lineVertexCapacity ||
        output.vertexNodeOffsetCapacity < ws.sharedVertexCount + 1u ||
        output.vertexWeightCapacity < ws.weightCapacity) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                output.vertexNodeOffsets,
                ws.vertexNodeOffsets.get(),
                sizeof(uint32_t) * (size_t(ws.sharedVertexCount) + 1u),
                cudaMemcpyDeviceToDevice,
                stream),
            "copy slice vertex node offsets")) {
        return false;
    }

    cudaUtils::CudaBuffer<uint32_t> gmlsTargetStatus;
    cudaUtils::CudaBuffer<uint32_t> gmlsError;
    if (!gmlsTargetStatus.allocate(ws.sharedVertexCount) || !gmlsError.allocate(1u)) {
        return false;
    }

    gmls::WeightInputs gmlsInputs{};
    gmlsInputs.targetPositions = reinterpret_cast<const glm::dvec3*>(ws.sharedVertexPositions.get());
    gmlsInputs.samplePositions = ws.nodeCentroids;
    gmlsInputs.supportOffsets = ws.vertexNodeOffsets.get();
    gmlsInputs.supportSampleIndices = ws.supportNodes.get();
    gmlsInputs.supportCount = ws.supportCount;
    gmlsInputs.targetCount = ws.sharedVertexCount;
    gmlsInputs.sampleCount = ws.fluidNodeCount;
    gmlsInputs.options.computeGradients = false;

    gmls::WeightOutputs gmlsOutputs{};
    gmlsOutputs.valueWeights = output.vertexWeights;
    gmlsOutputs.targetStatus = gmlsTargetStatus.get();
    gmlsOutputs.structuralError = gmlsError.get();
    if (!gmls::computeWeightsCuda(gmlsInputs, gmlsOutputs, stream)) {
        return false;
    }

    const uint32_t vertexBlocks = (ws.sharedVertexCount + BlockSize - 1u) / BlockSize;
    sliceApplyRankFallbackKernel<<<vertexBlocks, BlockSize, 0, stream>>>(
        ws.sharedVertexCount,
        gmlsTargetStatus.get(),
        ws.vertexNodeOffsets.get(),
        ws.supportNodes.get(),
        ws.supportCount,
        output.vertexWeights,
        gmlsError.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice GMLS rank fallback")) {
        return false;
    }

    cudaUtils::CudaBuffer<uint32_t> triangleCount;
    cudaUtils::CudaBuffer<uint32_t> perimeterCount;
    cudaUtils::CudaBuffer<double> loopAreas;
    cudaUtils::CudaBuffer<int32_t> loopParents;
    cudaUtils::CudaBuffer<uint32_t> work;
    cudaUtils::CudaBuffer<uint32_t> error;
    const size_t workCapacity = size_t(ws.totalPoints) + 2u * size_t(ws.maxLoops);
    if (!triangleCount.allocate(1u) ||
        !perimeterCount.allocate(1u) ||
        !loopAreas.allocate(ws.maxLoops) ||
        !loopParents.allocate(ws.maxLoops) ||
        !work.allocate(workCapacity) ||
        !error.allocate(1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(triangleCount.get(), 0, sizeof(uint32_t), stream),
            "clear slice triangle count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(perimeterCount.get(), 0, sizeof(uint32_t), stream),
            "clear slice perimeter count") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
            "clear slice triangulation error")) {
        return false;
    }

    const uint32_t nodeBlocks = (ws.fluidNodeCount + BlockSize - 1u) / BlockSize;
    sliceTriangulateKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        ws.fluidNodeCount,
        ws.rangeStart.get(),
        ws.loopCounts.get(),
        ws.loopPointOffsets.get(),
        ws.loopPointCounts.get(),
        ws.loopPoints.get(),
        ws.parent.get(),
        ws.axis,
        ws.areaTolerance,
        output.triangleVertices,
        output.triangleCapacity,
        triangleCount.get(),
        output.perimeterVertices,
        output.perimeterCapacity,
        perimeterCount.get(),
        loopAreas.get(),
        loopParents.get(),
        work.get(),
        error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice triangulation")) {
        return false;
    }

    uint32_t hostTriangles = 0u;
    uint32_t hostPerimeter = 0u;
    uint32_t hostGmlsError = 0u;
    uint32_t hostError = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostTriangles, triangleCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice triangle count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostPerimeter, perimeterCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice perimeter count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostGmlsError, gmlsError.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice GMLS error") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice triangulation error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice triangulation")) {
        return false;
    }
    if (hostError != 0u || hostGmlsError != 0u ||
        hostTriangles > output.triangleCapacity ||
        hostPerimeter > output.perimeterCapacity) {
        return false;
    }
    *output.outTriangleCount = hostTriangles;
    *output.outPerimeterCount = hostPerimeter;
    *output.outSharedVertexCount = ws.sharedVertexCount;
    *output.outSupportCount = ws.supportCount;
    return true;
}

} // namespace cfd
