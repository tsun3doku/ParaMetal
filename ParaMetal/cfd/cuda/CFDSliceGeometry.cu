#include "../CFDSliceGeometry.hpp"

#include "../../cuda/CudaBuffer.cuh"
#include "../../cuda/CudaCheck.cuh"
#include "../../cuda/CudaMath.cuh"

#include <cub/cub.cuh>

#include <cmath>
#include <limits>

static_assert(sizeof(glm::dvec3) == sizeof(double3), "glm::dvec3 must pack as double3");
static_assert(sizeof(cfd::CFDSliceVertex) == 16, "CFDSliceVertex must be 16 bytes");

namespace cfd {

namespace {

constexpr uint32_t InvalidIndex = 0xffffffffu;
constexpr uint32_t BlockSize = 128u;

struct SliceSegment {
    uint32_t node;
    double3 a;
    double3 b;
};

__device__ inline double2 projectSlicePoint(const double3& p, uint32_t axis) {
    if (axis == 0u) return make_double2(p.y, p.z);
    if (axis == 1u) return make_double2(p.x, p.z);
    return make_double2(p.x, p.y);
}

__device__ inline bool projectLess(const double3& a, const double3& b, uint32_t axis) {
    const double2 pa = projectSlicePoint(a, axis);
    const double2 pb = projectSlicePoint(b, axis);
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
    const double3* __restrict__ faceAreaVectorA,
    const double3* __restrict__ faceAreaVectorB,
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
    const uint32_t scratchEnd = loopVertexOffsets[endLoop];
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
                hits[hitCount++] = cudaMath::add3(
                    p0, cudaMath::mul3(cudaMath::sub3(p1, p0), t));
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
    const double3 normals[2] = {faceAreaVectorA[face], faceAreaVectorB[face]};

    for (uint32_t hit = 0u; hit + 1u < uniqueCount; hit += 2u) {
        double3 a = hits[hit];
        double3 b = hits[hit + 1u];
        const double3 edgeDirection = cudaMath::sub3(b, a);
        if (!(cudaMath::length3(cudaMath::cross3(edgeDirection, normal)) > tolerance)) {
            continue;
        }
        for (uint32_t side = 0u; side < 2u; ++side) {
            const uint32_t fragment = fragments[side];
            if (fragment == InvalidIndex || fragment >= fragmentCount) continue;
            const uint32_t node = fragmentToSpaceIndex[fragment];
            if (node >= fluidNodeCount) continue;
            const double normalLength = cudaMath::length3(normals[side]);
            if (!(normalLength > 0.0)) continue;
            const double3 outward = cudaMath::mul3(normals[side], 1.0 / normalLength);
            const double3 desired = cudaMath::cross3(normal, outward);
            if (cudaMath::dot3(cudaMath::sub3(b, a), desired) < 0.0) {
                const double3 swap = a;
                a = b;
                b = swap;
            }
            const uint32_t slot = atomicAdd(segmentCount, 1u);
            if (slot >= segmentCapacity) {
                *error = 1u;
                return;
            }
            segmentKeys[slot] = node;
            segments[slot].node = node;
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
    const double2 reverse = projectSlicePoint(make_double3(-incoming.x, -incoming.y, -incoming.z), axis);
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
        const double2 out = projectSlicePoint(direction, axis);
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

__global__ void sliceCountLoopsKernel(
    uint32_t nodeCount,
    const SliceSegment* __restrict__ segments,
    const uint32_t* __restrict__ rangeStart,
    const uint32_t* __restrict__ rangeEnd,
    uint8_t* __restrict__ used,
    uint32_t* __restrict__ loopCounts,
    uint32_t* __restrict__ pointCounts,
    double toleranceSquared,
    uint32_t axis,
    uint32_t* __restrict__ error) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t begin = rangeStart[node];
    const uint32_t end = rangeEnd[node];
    uint32_t loops = 0u;
    uint32_t points = 0u;
    for (uint32_t seed = begin; seed < end; ++seed) {
        if (used[seed]) continue;
        uint32_t current = seed;
        uint32_t length = 0u;
        bool closed = false;
        for (uint32_t guard = 0u; guard <= end - begin; ++guard) {
            if (used[current]) break;
            used[current] = 1u;
            ++length;
            const double3 endPoint = segments[current].b;
            if (distanceSquaredPoint(endPoint, segments[seed].a) <= toleranceSquared) {
                closed = true;
                break;
            }
            const uint32_t next = sliceFindNextSegment(current, begin, end, segments, used, toleranceSquared, axis);
            if (next == InvalidIndex) break;
            current = next;
        }
        if (!closed || length < 3u) {
            *error = 1u;
            return;
        }
        ++loops;
        points += length;
    }
    loopCounts[node] = loops;
    pointCounts[node] = points;
}

__global__ void sliceStoreLoopsKernel(
    uint32_t nodeCount,
    const SliceSegment* __restrict__ segments,
    const uint32_t* __restrict__ rangeStart,
    const uint32_t* __restrict__ rangeEnd,
    uint8_t* __restrict__ used,
    const uint32_t* __restrict__ loopOffsets,
    const uint32_t* __restrict__ pointOffsets,
    uint32_t* __restrict__ loopPointOffsets,
    uint32_t* __restrict__ loopPointCounts,
    double3* __restrict__ loopPoints,
    double toleranceSquared,
    uint32_t axis,
    uint32_t* __restrict__ error) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t begin = rangeStart[node];
    const uint32_t end = rangeEnd[node];
    uint32_t loopCursor = loopOffsets[node];
    uint32_t pointCursor = pointOffsets[node];
    for (uint32_t seed = begin; seed < end; ++seed) {
        if (used[seed]) continue;
        const uint32_t loopIndex = loopCursor++;
        const uint32_t loopPointBegin = pointCursor;
        loopPointOffsets[loopIndex] = pointCursor;
        uint32_t current = seed;
        uint32_t length = 0u;
        bool closed = false;
        for (uint32_t guard = 0u; guard <= end - begin; ++guard) {
            if (used[current]) break;
            used[current] = 1u;
            const double3 point = segments[current].a;
            if (length == 0u || distanceSquaredPoint(point, loopPoints[pointCursor - 1u]) > toleranceSquared) {
                loopPoints[pointCursor++] = point;
                ++length;
            }
            const double3 endPoint = segments[current].b;
            if (distanceSquaredPoint(endPoint, segments[seed].a) <= toleranceSquared) {
                closed = true;
                break;
            }
            const uint32_t next = sliceFindNextSegment(
                current, begin, end, segments, used, toleranceSquared, axis);
            if (next == InvalidIndex) break;
            current = next;
        }
        if (length > 1u &&
            distanceSquaredPoint(loopPoints[pointCursor - 1u], loopPoints[loopPointBegin]) <= toleranceSquared) {
            --length;
        }
        if (!closed || length < 3u) {
            *error = 1u;
            return;
        }
        loopPointCounts[loopIndex] = length;
    }
}

__device__ inline double2 slicePointAt(
    uint32_t index,
    const double3* __restrict__ points,
    uint32_t axis) {
    return projectSlicePoint(points[index], axis);
}

__device__ inline double sliceLoopArea(
    uint32_t begin,
    uint32_t end,
    const double3* __restrict__ points,
    uint32_t axis) {
    if (end - begin < 3u) return 0.0;
    double twice = 0.0;
    for (uint32_t v = begin; v < end; ++v) {
        const uint32_t next = (v + 1u < end) ? v + 1u : begin;
        const double2 a = slicePointAt(v, points, axis);
        const double2 b = slicePointAt(next, points, axis);
        twice += a.x * b.y - a.y * b.x;
    }
    return 0.5 * twice;
}

__device__ inline bool slicePointInLoop(
    uint32_t begin,
    uint32_t end,
    const double2& test,
    const double3* __restrict__ points,
    uint32_t axis) {
    bool inside = false;
    for (uint32_t v = begin; v < end; ++v) {
        const uint32_t next = (v + 1u < end) ? v + 1u : begin;
        const double2 a = slicePointAt(v, points, axis);
        const double2 b = slicePointAt(next, points, axis);
        const bool crosses = (a.y > test.y) != (b.y > test.y);
        if (!crosses) continue;
        const double x = a.x + (test.y - a.y) * (b.x - a.x) / (b.y - a.y);
        if (test.x < x) inside = !inside;
    }
    return inside;
}

__device__ inline bool sliceOnSegment(
    const double2& p,
    const double2& q,
    const double2& r) {
    return fmin(p.x, q.x) <= r.x && r.x <= fmax(p.x, q.x) &&
           fmin(p.y, q.y) <= r.y && r.y <= fmax(p.y, q.y);
}

__device__ inline bool sliceSegmentsIntersect(
    uint32_t a,
    uint32_t b,
    uint32_t c,
    uint32_t d,
    const double3* __restrict__ points,
    uint32_t axis) {
    const double2 pa = slicePointAt(a, points, axis);
    const double2 pb = slicePointAt(b, points, axis);
    const double2 pc = slicePointAt(c, points, axis);
    const double2 pd = slicePointAt(d, points, axis);
    const double d1 = (pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x);
    const double d2 = (pb.x - pa.x) * (pd.y - pa.y) - (pb.y - pa.y) * (pd.x - pa.x);
    const double d3 = (pd.x - pc.x) * (pa.y - pc.y) - (pd.y - pc.y) * (pa.x - pc.x);
    const double d4 = (pd.x - pc.x) * (pb.y - pc.y) - (pd.y - pc.y) * (pb.x - pc.x);
    if (((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) &&
        ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0))) {
        return true;
    }
    if (d1 == 0.0 && sliceOnSegment(pa, pb, pc)) return true;
    if (d2 == 0.0 && sliceOnSegment(pa, pb, pd)) return true;
    if (d3 == 0.0 && sliceOnSegment(pc, pd, pa)) return true;
    if (d4 == 0.0 && sliceOnSegment(pc, pd, pb)) return true;
    return false;
}

__device__ inline uint32_t sliceRingPoint(
    uint32_t begin,
    uint32_t anchor,
    uint32_t count,
    uint32_t offset,
    bool reverse) {
    const int64_t local = int64_t(anchor - begin);
    const int64_t step = reverse ? -1 : 1;
    int64_t index = (local + step * int64_t(offset)) % int64_t(count);
    if (index < 0) index += int64_t(count);
    return begin + uint32_t(index);
}

__device__ inline bool insertSliceHole(
    uint32_t* __restrict__ workspace,
    uint32_t& count,
    uint32_t holeBegin,
    uint32_t holeEnd,
    uint32_t outerBegin,
    uint32_t outerEnd,
    bool holeReverse,
    const uint32_t* __restrict__ loopPointOffsets,
    const uint32_t* __restrict__ loopPointCounts,
    uint32_t loopBegin,
    uint32_t loopEnd,
    uint32_t outerLoop,
    uint32_t holeLoop,
    const double3* __restrict__ points,
    uint32_t axis) {
    const uint32_t holeVertexCount = holeEnd - holeBegin;
    if (holeVertexCount < 3u) return true;

    uint32_t holeAnchor = holeBegin;
    double anchorX = slicePointAt(holeBegin, points, axis).x;
    for (uint32_t v = holeBegin + 1u; v < holeEnd; ++v) {
        const double x = slicePointAt(v, points, axis).x;
        if (x > anchorX) {
            anchorX = x;
            holeAnchor = v;
        }
    }
    if (!slicePointInLoop(
            outerBegin, outerEnd, slicePointAt(holeAnchor, points, axis), points, axis)) {
        return false;
    }

    uint32_t bestSlot = InvalidIndex;
    uint32_t bestCandidate = InvalidIndex;
    double bestDistance = 0.0;
    for (uint32_t slot = 0u; slot < count; ++slot) {
        const uint32_t candidate = workspace[slot];
        if (candidate == holeAnchor) continue;
        bool visible = true;
        for (uint32_t edge = 0u; edge < count && visible; ++edge) {
            const uint32_t next = (edge + 1u < count) ? edge + 1u : 0u;
            if (edge == slot || next == slot) continue;
            if (sliceSegmentsIntersect(holeAnchor, candidate, workspace[edge], workspace[next], points, axis)) {
                visible = false;
            }
        }
        for (uint32_t edge = 0u; edge < holeVertexCount && visible; ++edge) {
            const uint32_t a = sliceRingPoint(holeBegin, holeAnchor, holeVertexCount, edge, holeReverse);
            const uint32_t b = sliceRingPoint(holeBegin, holeAnchor, holeVertexCount, edge + 1u, holeReverse);
            if (a == holeAnchor || b == holeAnchor) continue;
            if (sliceSegmentsIntersect(holeAnchor, candidate, a, b, points, axis)) {
                visible = false;
            }
        }
        for (uint32_t other = loopBegin; other < loopEnd && visible; ++other) {
            if (other == outerLoop || other == holeLoop) continue;
            const uint32_t otherBegin = loopPointOffsets[other];
            const uint32_t otherEnd = otherBegin + loopPointCounts[other];
            for (uint32_t edge = otherBegin; edge < otherEnd && visible; ++edge) {
                const uint32_t next = (edge + 1u < otherEnd) ? edge + 1u : otherBegin;
                if (sliceSegmentsIntersect(holeAnchor, candidate, edge, next, points, axis)) {
                    visible = false;
                }
            }
        }
        if (!visible) continue;
        const double2 a = slicePointAt(holeAnchor, points, axis);
        const double2 b = slicePointAt(candidate, points, axis);
        const double2 midpoint = make_double2(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
        if (!slicePointInLoop(outerBegin, outerEnd, midpoint, points, axis)) {
            continue;
        }
        const double dx = a.x - b.x;
        const double dy = a.y - b.y;
        const double distance = dx * dx + dy * dy;
        if (bestSlot == InvalidIndex || distance < bestDistance) {
            bestSlot = slot;
            bestCandidate = candidate;
            bestDistance = distance;
        }
    }
    if (bestSlot == InvalidIndex) return false;

    const uint32_t inserted = holeVertexCount + 2u;
    for (uint32_t i = count; i-- > bestSlot + 1u;) {
        workspace[i + inserted] = workspace[i];
    }
    uint32_t write = bestSlot + 1u;
    workspace[write++] = holeAnchor;
    for (uint32_t k = 1u; k < holeVertexCount; ++k) {
        workspace[write++] = sliceRingPoint(holeBegin, holeAnchor, holeVertexCount, k, holeReverse);
    }
    workspace[write++] = holeAnchor;
    workspace[write++] = bestCandidate;
    count += inserted;
    return true;
}

__device__ inline void emitSliceTriangle(
    const double3& a,
    const double3& b,
    const double3& c,
    uint32_t node,
    CFDSliceVertex* __restrict__ output,
    uint32_t capacity,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ error) {
    const uint32_t base = atomicAdd(count, 3u);
    if (base + 3u > capacity) {
        *error = 1u;
        return;
    }
    output[base + 0u] = {glm::vec3(float(a.x), float(a.y), float(a.z)), node};
    output[base + 1u] = {glm::vec3(float(b.x), float(b.y), float(b.z)), node};
    output[base + 2u] = {glm::vec3(float(c.x), float(c.y), float(c.z)), node};
}

__device__ inline void emitSliceLine(
    uint32_t a,
    uint32_t b,
    uint32_t node,
    const double3* __restrict__ points,
    CFDSliceVertex* __restrict__ output,
    uint32_t capacity,
    uint32_t* __restrict__ count,
    uint32_t* __restrict__ error) {
    const uint32_t base = atomicAdd(count, 2u);
    if (base + 2u > capacity) {
        *error = 1u;
        return;
    }
    const double3& pa = points[a];
    const double3& pb = points[b];
    output[base + 0u] = {glm::vec3(float(pa.x), float(pa.y), float(pa.z)), node};
    output[base + 1u] = {glm::vec3(float(pb.x), float(pb.y), float(pb.z)), node};
}

__device__ inline bool clipSliceWorkspace(
    uint32_t* __restrict__ workspace,
    uint32_t count,
    const double3* __restrict__ points,
    uint32_t axis,
    uint32_t node,
    double areaTolerance,
    double& emittedArea,
    CFDSliceVertex* __restrict__ triangles,
    uint32_t triangleCapacity,
    uint32_t* __restrict__ triangleCount,
    uint32_t* __restrict__ error) {
    uint32_t remaining = count;
    while (remaining > 3u) {
        bool clipped = false;
        for (uint32_t i = 0u; i < remaining; ++i) {
            const uint32_t previous = (i + remaining - 1u) % remaining;
            const uint32_t next = (i + 1u) % remaining;
            const uint32_t a = workspace[previous];
            const uint32_t b = workspace[i];
            const uint32_t c = workspace[next];
            if (!(cross2(
                    slicePointAt(a, points, axis),
                    slicePointAt(b, points, axis),
                    slicePointAt(c, points, axis)) > 0.0)) {
                continue;
            }
            bool contains = false;
            for (uint32_t k = 0u; k < remaining; ++k) {
                if (k == previous || k == i || k == next) continue;
                const uint32_t p = workspace[k];
                if (p == a || p == b || p == c) continue;
                const double2 pa = slicePointAt(a, points, axis);
                const double2 pb = slicePointAt(b, points, axis);
                const double2 pc = slicePointAt(c, points, axis);
                const double2 pp = slicePointAt(p, points, axis);
                if (cross2(pa, pb, pp) >= 0.0 &&
                    cross2(pb, pc, pp) >= 0.0 &&
                    cross2(pc, pa, pp) >= 0.0) {
                    contains = true;
                    break;
                }
            }
            if (contains) continue;

            const double area2 = cross2(
                slicePointAt(a, points, axis),
                slicePointAt(b, points, axis),
                slicePointAt(c, points, axis));
            emitSliceTriangle(
                points[a], points[b], points[c], node,
                triangles, triangleCapacity, triangleCount, error);
            emittedArea += 0.5 * area2;
            for (uint32_t j = i; j + 1u < remaining; ++j) {
                workspace[j] = workspace[j + 1u];
            }
            --remaining;
            clipped = true;
            break;
        }
        if (!clipped) return false;
    }
    const double finalArea2 = cross2(
        slicePointAt(workspace[0], points, axis),
        slicePointAt(workspace[1], points, axis),
        slicePointAt(workspace[2], points, axis));
    if (0.5 * finalArea2 > areaTolerance) {
        emitSliceTriangle(
            points[workspace[0]], points[workspace[1]], points[workspace[2]], node,
            triangles, triangleCapacity, triangleCount, error);
        emittedArea += 0.5 * finalArea2;
    }
    return true;
}

__global__ void sliceTriangulateKernel(
    uint32_t nodeCount,
    const uint32_t* __restrict__ loopOffsets,
    const uint32_t* __restrict__ pointOffsets,
    const uint32_t* __restrict__ loopPointOffsets,
    const uint32_t* __restrict__ loopPointCounts,
    const double3* __restrict__ points,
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
    uint32_t* __restrict__ loopDepths,
    uint32_t* __restrict__ workspace,
    uint32_t* __restrict__ error) {
    const uint32_t node = blockIdx.x * blockDim.x + threadIdx.x;
    if (node >= nodeCount) return;
    const uint32_t loopBegin = loopOffsets[node];
    const uint32_t loopEnd = loopOffsets[node + 1u];
    if (loopBegin == loopEnd) return;

    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        loopAreas[loop] = sliceLoopArea(
            loopPointOffsets[loop],
            loopPointOffsets[loop] + loopPointCounts[loop],
            points, axis);
    }

    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = loopPointOffsets[loop];
        const double2 probe = slicePointAt(begin, points, axis);
        const double area = fabs(loopAreas[loop]);
        int32_t parent = -1;
        double parentArea = 1.0e300;
        for (uint32_t other = loopBegin; other < loopEnd; ++other) {
            if (other == loop) continue;
            const double otherArea = fabs(loopAreas[other]);
            if (!(otherArea > area)) continue;
            if (!slicePointInLoop(
                    loopPointOffsets[other],
                    loopPointOffsets[other] + loopPointCounts[other],
                    probe, points, axis)) {
                continue;
            }
            if (otherArea < parentArea) {
                parentArea = otherArea;
                parent = int32_t(other);
            }
        }
        loopParents[loop] = parent;
    }

    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        uint32_t depth = 0u;
        int32_t parent = loopParents[loop];
        uint32_t guard = 0u;
        while (parent >= 0 && guard++ <= loopEnd - loopBegin) {
            ++depth;
            parent = loopParents[uint32_t(parent)];
        }
        loopDepths[loop] = depth;
    }

    const uint32_t workspaceBase =
        2u * pointOffsets[node] + 2u * loopOffsets[node];
    uint32_t* work = workspace + workspaceBase;
    for (uint32_t outer = loopBegin; outer < loopEnd; ++outer) {
        if ((loopDepths[outer] & 1u) != 0u) continue;
        const uint32_t outerBegin = loopPointOffsets[outer];
        const uint32_t outerCount = loopPointCounts[outer];
        if (outerCount < 3u || !(fabs(loopAreas[outer]) > areaTolerance)) continue;

        double expectedArea = fabs(loopAreas[outer]);
        const bool outerReverse = loopAreas[outer] < 0.0;
        uint32_t merged = 0u;
        for (uint32_t k = 0u; k < outerCount; ++k) {
            work[merged++] = sliceRingPoint(outerBegin, outerBegin, outerCount, k, outerReverse);
        }
        for (uint32_t k = 0u; k < outerCount; ++k) {
            const uint32_t a = sliceRingPoint(outerBegin, outerBegin, outerCount, k, outerReverse);
            const uint32_t b = sliceRingPoint(outerBegin, outerBegin, outerCount, k + 1u, outerReverse);
            emitSliceLine(a, b, node, points, perimeter, perimeterCapacity, perimeterCount, error);
        }

        for (uint32_t hole = loopBegin; hole < loopEnd; ++hole) {
            if (loopParents[hole] != int32_t(outer) ||
                loopDepths[hole] != loopDepths[outer] + 1u) {
                continue;
            }
            const uint32_t holeBegin = loopPointOffsets[hole];
            const uint32_t holeCount = loopPointCounts[hole];
            if (holeCount < 3u || !(fabs(loopAreas[hole]) > areaTolerance)) continue;
            expectedArea -= fabs(loopAreas[hole]);
            const bool holeReverse = loopAreas[hole] > 0.0;
            for (uint32_t k = 0u; k < holeCount; ++k) {
                const uint32_t a = sliceRingPoint(holeBegin, holeBegin, holeCount, k, holeReverse);
                const uint32_t b = sliceRingPoint(holeBegin, holeBegin, holeCount, k + 1u, holeReverse);
                emitSliceLine(a, b, node, points, perimeter, perimeterCapacity, perimeterCount, error);
            }
            if (!insertSliceHole(
                    work, merged,
                    holeBegin, holeBegin + holeCount,
                    outerBegin, outerBegin + outerCount,
                    holeReverse,
                    loopPointOffsets, loopPointCounts,
                    loopBegin, loopEnd, outer, hole,
                    points, axis)) {
                *error = 1u;
                return;
            }
        }

        double emittedArea = 0.0;
        if (!clipSliceWorkspace(
                work, merged, points, axis, node, areaTolerance, emittedArea,
                triangles, triangleCapacity, triangleCount, error)) {
            *error = 1u;
            return;
        }
        if (!(expectedArea > 0.0) ||
            fabs(emittedArea - expectedArea) > areaTolerance + 1.0e-6 * expectedArea) {
            *error = 1u;
            return;
        }
    }
}

} // namespace

bool buildCFDSliceMeshCuda(
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const glm::dvec3* faceAreaVectorA,
    const glm::dvec3* faceAreaVectorB,
    const uint32_t* faceLoopOffsets,
    const uint32_t* loopVertexOffsets,
    const glm::dvec3* loopVertices,
    const uint32_t* fragmentToSpaceIndex,
    uint32_t fragmentCount,
    uint32_t fluidNodeCount,
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    uint32_t axis,
    double coordinate,
    double domainScale,
    CFDSliceVertex* triangleVertices,
    uint32_t triangleCapacity,
    uint32_t* outTriangleCount,
    CFDSliceVertex* perimeterVertices,
    uint32_t perimeterCapacity,
    uint32_t* outPerimeterCount,
    cudaStream_t stream,
    bool capacityOnly) {
    if (outTriangleCount) *outTriangleCount = 0u;
    if (outPerimeterCount) *outPerimeterCount = 0u;
    if (axis > 2u || !std::isfinite(coordinate) || !std::isfinite(domainScale) ||
        !(domainScale > 0.0) || faceCount == 0u || fluidNodeCount == 0u ||
        fragmentCount == 0u || loopCount == 0u || loopVertexCount == 0u ||
        !faceFragmentA || !faceFragmentB || !faceAreaVectorA || !faceAreaVectorB ||
        !faceLoopOffsets || !loopVertexOffsets || !loopVertices ||
        !fragmentToSpaceIndex ||
        (!capacityOnly && (!triangleVertices || !perimeterVertices)) ||
        !outTriangleCount || !outPerimeterCount) {
        return false;
    }

    const double tolerance = fmax(domainScale * 1.0e-10, 1.0e-13);
    const double toleranceSquared = tolerance * tolerance;
    const double areaTolerance = tolerance * tolerance;

    cudaUtils::CudaBuffer<uint32_t> triangleCount;
    cudaUtils::CudaBuffer<uint32_t> perimeterCount;
    if (!triangleCount.allocate(1u) || !perimeterCount.allocate(1u) ||
        !cudaUtils::cudaCheck(cudaMemsetAsync(triangleCount.get(), 0, sizeof(uint32_t), stream), "clear slice triangle count") ||
        !cudaUtils::cudaCheck(cudaMemsetAsync(perimeterCount.get(), 0, sizeof(uint32_t), stream), "clear slice perimeter count")) {
        return false;
    }

    const size_t segmentCapacity = size_t(loopVertexCount) + 1u;
    cudaUtils::CudaBuffer<double3> hitScratch;
    cudaUtils::CudaBuffer<uint32_t> keys;
    cudaUtils::CudaBuffer<uint32_t> sortedKeys;
    cudaUtils::CudaBuffer<SliceSegment> segments;
    cudaUtils::CudaBuffer<SliceSegment> sortedSegments;
    cudaUtils::CudaBuffer<uint32_t> segmentCount;
    cudaUtils::CudaBuffer<uint32_t> rangeStart;
    cudaUtils::CudaBuffer<uint32_t> rangeEnd;
    cudaUtils::CudaBuffer<uint8_t> used;
    cudaUtils::CudaBuffer<uint32_t> loopCounts;
    cudaUtils::CudaBuffer<uint32_t> pointCounts;
    cudaUtils::CudaBuffer<uint32_t> loopOffsets;
    cudaUtils::CudaBuffer<uint32_t> pointOffsets;
    cudaUtils::CudaBuffer<uint32_t> error;
    if (!hitScratch.allocate(loopVertexCount) ||
        !keys.allocate(segmentCapacity) ||
        !sortedKeys.allocate(segmentCapacity) ||
        !segments.allocate(segmentCapacity) ||
        !sortedSegments.allocate(segmentCapacity) ||
        !segmentCount.allocate(1u) ||
        !rangeStart.allocate(fluidNodeCount) ||
        !rangeEnd.allocate(fluidNodeCount) ||
        !used.allocate(segmentCapacity) ||
        !loopCounts.allocate(size_t(fluidNodeCount) + 1u) ||
        !pointCounts.allocate(size_t(fluidNodeCount) + 1u) ||
        !loopOffsets.allocate(size_t(fluidNodeCount) + 1u) ||
        !pointOffsets.allocate(size_t(fluidNodeCount) + 1u) ||
        !error.allocate(1u)) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(segmentCount.get(), 0, sizeof(uint32_t), stream),
            "clear slice segment count") ||
        !cudaUtils::cudaCheck(
        cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
        "clear slice error") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(rangeStart.get(), 0, sizeof(uint32_t) * fluidNodeCount, stream),
            "clear slice range start") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(rangeEnd.get(), 0, sizeof(uint32_t) * fluidNodeCount, stream),
            "clear slice range end") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(used.get(), 0, sizeof(uint8_t) * segmentCapacity, stream),
            "clear slice used flags")) {
        return false;
    }

    const uint32_t faceBlocks = (faceCount + BlockSize - 1u) / BlockSize;
    emitSliceSegmentsKernel<<<faceBlocks, BlockSize, 0, stream>>>(
        faceCount,
        loopCount,
        faceFragmentA,
        faceFragmentB,
        reinterpret_cast<const double3*>(faceAreaVectorA),
        reinterpret_cast<const double3*>(faceAreaVectorB),
        faceLoopOffsets,
        loopVertexOffsets,
        reinterpret_cast<const double3*>(loopVertices),
        fragmentToSpaceIndex,
        fragmentCount,
        fluidNodeCount,
        axis,
        coordinate,
        tolerance,
        hitScratch.get(),
        keys.get(),
        segments.get(),
        segmentCount.get(),
        uint32_t(segmentCapacity),
        error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice segment emission")) {
        return false;
    }

    uint32_t hostSegmentCount = 0u;
    uint32_t hostError = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostSegmentCount, segmentCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice segment count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice segments")) {
        return false;
    }
    if (hostError != 0u || hostSegmentCount > segmentCapacity) {
        return false;
    }
    if (hostSegmentCount == 0u) {
        return true;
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
        hostSegmentCount, keys.get(), rangeStart.get(), rangeEnd.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice range")) {
        return false;
    }

    const uint32_t nodeBlocks = (fluidNodeCount + BlockSize - 1u) / BlockSize;
    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(used.get(), 0, sizeof(uint8_t) * segmentCapacity, stream),
            "reset slice used flags")) {
        return false;
    }
    sliceCountLoopsKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        fluidNodeCount, segments.get(), rangeStart.get(), rangeEnd.get(),
        used.get(), loopCounts.get(), pointCounts.get(), toleranceSquared,
        axis, error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice loop count")) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(loopCounts.get() + fluidNodeCount, 0, sizeof(uint32_t), stream),
            "clear slice loop sentinel") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(pointCounts.get() + fluidNodeCount, 0, sizeof(uint32_t), stream),
            "clear slice point sentinel")) {
        return false;
    }

    size_t scanBytes = 0;
    if (cub::DeviceScan::ExclusiveSum(
            nullptr, scanBytes, loopCounts.get(), loopOffsets.get(),
            int(fluidNodeCount) + 1, stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> scanScratch;
    if (!scanScratch.allocate(scanBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                scanScratch.get(), scanBytes, loopCounts.get(), loopOffsets.get(),
                int(fluidNodeCount) + 1, stream),
            "scan slice loops")) {
        return false;
    }
    size_t pointScanBytes = 0;
    if (cub::DeviceScan::ExclusiveSum(
            nullptr, pointScanBytes, pointCounts.get(), pointOffsets.get(),
            int(fluidNodeCount) + 1, stream) != cudaSuccess) {
        return false;
    }
    cudaUtils::CudaBuffer<uint8_t> pointScanScratch;
    if (!pointScanScratch.allocate(pointScanBytes)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                pointScanScratch.get(), pointScanBytes, pointCounts.get(), pointOffsets.get(),
                int(fluidNodeCount) + 1, stream),
            "scan slice points")) {
        return false;
    }

    uint32_t totalLoops = 0u;
    uint32_t totalPoints = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&totalLoops, loopOffsets.get() + fluidNodeCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read slice loop total") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&totalPoints, pointOffsets.get() + fluidNodeCount,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read slice point total") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice loop error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice loops")) {
        return false;
    }
    if (hostError != 0u) {
        return false;
    }
    if (totalLoops == 0u || totalPoints == 0u) {
        return true;
    }
    if (capacityOnly) {
        const uint64_t triangleVerticesNeeded =
            3ull * (uint64_t(totalPoints) + 2ull * uint64_t(totalLoops));
        const uint64_t lineVerticesNeeded = 2ull * uint64_t(totalPoints);
        if (triangleVerticesNeeded > UINT32_MAX ||
            lineVerticesNeeded > UINT32_MAX) {
            return false;
        }
        *outTriangleCount = static_cast<uint32_t>(triangleVerticesNeeded);
        *outPerimeterCount = static_cast<uint32_t>(lineVerticesNeeded);
        return true;
    }

    cudaUtils::CudaBuffer<uint32_t> loopPointOffsets;
    cudaUtils::CudaBuffer<uint32_t> loopPointCounts;
    cudaUtils::CudaBuffer<double3> loopPoints;
    cudaUtils::CudaBuffer<double> loopAreas;
    cudaUtils::CudaBuffer<int32_t> loopParents;
    cudaUtils::CudaBuffer<uint32_t> loopDepths;
    cudaUtils::CudaBuffer<uint32_t> work;
    const size_t workCapacity = 2u * size_t(totalPoints) + 2u * size_t(totalLoops);
    if (!loopPointOffsets.allocate(totalLoops) ||
        !loopPointCounts.allocate(totalLoops) ||
        !loopPoints.allocate(totalPoints) ||
        !loopAreas.allocate(totalLoops) ||
        !loopParents.allocate(totalLoops) ||
        !loopDepths.allocate(totalLoops) ||
        !work.allocate(workCapacity)) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(used.get(), 0, sizeof(uint8_t) * segmentCapacity, stream),
            "reset slice used flags for store")) {
        return false;
    }
    sliceStoreLoopsKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        fluidNodeCount, segments.get(), rangeStart.get(), rangeEnd.get(),
        used.get(), loopOffsets.get(), pointOffsets.get(),
        loopPointOffsets.get(), loopPointCounts.get(),
        loopPoints.get(), toleranceSquared, axis, error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice loop store")) {
        return false;
    }

    sliceTriangulateKernel<<<nodeBlocks, BlockSize, 0, stream>>>(
        fluidNodeCount, loopOffsets.get(), pointOffsets.get(),
        loopPointOffsets.get(), loopPointCounts.get(), loopPoints.get(),
        axis, areaTolerance,
        triangleVertices, triangleCapacity, triangleCount.get(),
        perimeterVertices, perimeterCapacity, perimeterCount.get(),
        loopAreas.get(), loopParents.get(), loopDepths.get(),
        work.get(), error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch slice triangulation")) {
        return false;
    }

    uint32_t hostTriangles = 0u;
    uint32_t hostPerimeter = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostTriangles, triangleCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice triangle count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostPerimeter, perimeterCount.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice perimeter count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(&hostError, error.get(), sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream),
            "read slice triangulation error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize slice triangulation")) {
        return false;
    }
    if (hostError != 0u ||
        hostTriangles > triangleCapacity ||
        hostPerimeter > perimeterCapacity) {
        return false;
    }
    *outTriangleCount = hostTriangles;
    *outPerimeterCount = hostPerimeter;
    return true;
}

bool queryCFDSliceMeshCapacityCuda(
    const uint32_t* faceFragmentA,
    const uint32_t* faceFragmentB,
    const glm::dvec3* faceAreaVectorA,
    const glm::dvec3* faceAreaVectorB,
    const uint32_t* faceLoopOffsets,
    const uint32_t* loopVertexOffsets,
    const glm::dvec3* loopVertices,
    const uint32_t* fragmentToSpaceIndex,
    uint32_t fragmentCount,
    uint32_t fluidNodeCount,
    uint32_t faceCount,
    uint32_t loopCount,
    uint32_t loopVertexCount,
    uint32_t axis,
    double coordinate,
    double domainScale,
    uint32_t* triangleCapacity,
    uint32_t* lineCapacity,
    cudaStream_t stream) {
    return buildCFDSliceMeshCuda(
        faceFragmentA,
        faceFragmentB,
        faceAreaVectorA,
        faceAreaVectorB,
        faceLoopOffsets,
        loopVertexOffsets,
        loopVertices,
        fragmentToSpaceIndex,
        fragmentCount,
        fluidNodeCount,
        faceCount,
        loopCount,
        loopVertexCount,
        axis,
        coordinate,
        domainScale,
        nullptr,
        0u,
        triangleCapacity,
        nullptr,
        0u,
        lineCapacity,
        stream,
        true);
}

} // namespace cfd
