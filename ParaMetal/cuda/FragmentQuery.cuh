#pragma once
#include "CudaMath.cuh"
#include "RobustPredicates.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace fragmentQuery {

inline constexpr uint32_t InvalidFragment = 0xffffffffu;

struct DeviceFragmentGeometry {
    const uint32_t *fragmentFaceOffsets = nullptr;
    const uint32_t *fragmentFaceSides = nullptr;
    const uint32_t *faceFragmentA = nullptr;
    const uint32_t *faceFragmentB = nullptr;
    const uint32_t *faceLoopOffsets = nullptr;
    const uint32_t *loopVertexOffsets = nullptr;
    const double3 *loopVertices = nullptr;
    const double3 *faceAreaVectors = nullptr;
};

__device__ inline double2 projectFacePoint(double3 p, uint32_t dropAxis) {
    return dropAxis == 0u ? make_double2(p.y, p.z)
         : dropAxis == 1u ? make_double2(p.x, p.z)
                          : make_double2(p.x, p.y);
}

__device__ inline int orientationSign(double2 a, double2 b, double2 c) {
    return cudaRobust::orient2dFilteredDouble(a, b, c).sign;
}

__device__ inline bool pointInFace(const DeviceFragmentGeometry &g, uint32_t face, double3 point) {
    const double3 normal = g.faceAreaVectors[face];
    if (normal.x == 0.0 && normal.y == 0.0 && normal.z == 0.0) return false;
    const double ax = fabs(normal.x), ay = fabs(normal.y), az = fabs(normal.z);
    uint32_t dropAxis = 0u;
    double best = ax;
    if (ay > best) { best = ay; dropAxis = 1u; }
    if (az > best) { dropAxis = 2u; }
    const double2 p = projectFacePoint(point, dropAxis);
    bool inside = false;
    const uint32_t loopBegin = g.faceLoopOffsets[face];
    const uint32_t loopEnd = g.faceLoopOffsets[face + 1u];
    for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
        const uint32_t begin = g.loopVertexOffsets[loop];
        const uint32_t end = g.loopVertexOffsets[loop + 1u];
        if (end - begin < 3u) continue;
        for (uint32_t i = begin; i < end; ++i) {
            const uint32_t j = i + 1u < end ? i + 1u : begin;
            const double2 a = projectFacePoint(g.loopVertices[i], dropAxis);
            const double2 b = projectFacePoint(g.loopVertices[j], dropAxis);
            const bool straddles = (a.y > p.y) != (b.y > p.y);
            const bool boundaryCandidate =
                p.x >= fmin(a.x, b.x) && p.x <= fmax(a.x, b.x) &&
                p.y >= fmin(a.y, b.y) && p.y <= fmax(a.y, b.y);
            if (!straddles && !boundaryCandidate) continue;
            const int side = orientationSign(a, b, p);
            if (side == 0 && boundaryCandidate) return true;
            if (straddles &&
                ((b.y > a.y && side > 0) ||
                 (b.y < a.y && side < 0))) {
                inside = !inside;
            }
        }
    }
    return inside;
}
__device__ inline bool pointInFragment(const DeviceFragmentGeometry &g, uint32_t fragment, double3 point) {
    if (fragment == InvalidFragment) return false;
    double winding = 0.0;
    const uint32_t begin = g.fragmentFaceOffsets[fragment];
    const uint32_t end = g.fragmentFaceOffsets[fragment + 1u];
    for (uint32_t s = begin; s < end; ++s) {
        const uint32_t sideId = g.fragmentFaceSides[s];
        const uint32_t face = sideId >> 1u;
        const double sideSign = (sideId & 1u) == 0u ? 1.0 : -1.0;
        const uint32_t loopBegin = g.faceLoopOffsets[face];
        const uint32_t loopEnd = g.faceLoopOffsets[face + 1u];
        for (uint32_t loop = loopBegin; loop < loopEnd; ++loop) {
            const uint32_t vb = g.loopVertexOffsets[loop];
            const uint32_t ve = g.loopVertexOffsets[loop + 1u];
            if (ve < vb + 3u) continue;
            const double3 a = g.loopVertices[vb];
            const double3 p0 = cudaMath::sub3(a, point);
            const double la = cudaMath::length3(p0);
            for (uint32_t v = vb + 1u; v + 1u < ve; ++v) {
                const double3 p1 = cudaMath::sub3(g.loopVertices[v], point);
                const double3 p2 = cudaMath::sub3(g.loopVertices[v + 1u], point);
                const double lbv = cudaMath::length3(p1);
                const double lc = cudaMath::length3(p2);
                if (!(la > 0.0) || !(lbv > 0.0) || !(lc > 0.0)) continue;
                const double num = cudaMath::dot3(p0, cudaMath::cross3(p1, p2));
                const double den = la * lbv * lc +
                    cudaMath::dot3(p0, p1) * lc +
                    cudaMath::dot3(p1, p2) * la +
                    cudaMath::dot3(p2, p0) * lbv;
                winding += sideSign * 2.0 * atan2(num, den);
            }
        }
    }
    return fabs(winding) > 2.0 * 3.14159265358979323846;
}

__device__ inline bool segmentFaceIntersection(
    const DeviceFragmentGeometry &g,
    uint32_t face,
    const double3 &normal,
    double3 start,
    double3 direction,
    double denom,
    double minT,
    double maxT,
    double &outT) {
    const uint32_t loopBegin = g.faceLoopOffsets[face];
    const uint32_t originIndex = g.loopVertexOffsets[loopBegin];
    const double3 origin = g.loopVertices[originIndex];
    const double t = cudaMath::dot3(normal, cudaMath::sub3(origin, start)) / denom;
    if (!(t >= minT) || !(t <= maxT)) return false;
    const double3 hit = cudaMath::add3(start, cudaMath::mul3(direction, t));
    if (!pointInFace(g, face, hit)) return false;
    outT = t;
    return true;
}

enum class TraceResult : uint8_t {
    Interior,
    Crossing,
    Unresolved
};

__device__ inline TraceResult traceSegment(
    const DeviceFragmentGeometry &g,
    uint32_t fragment,
    uint32_t entryFaceSide,
    double3 start,
    double3 end,
    double minT,
    double &outT,
    uint32_t &outNeighbor,
    uint32_t &outExitFaceSide) {
    outT = 1.0;
    outNeighbor = InvalidFragment;
    outExitFaceSide = InvalidFragment;
    if (fragment == InvalidFragment) return TraceResult::Unresolved;
    const double3 direction = cudaMath::sub3(end, start);
    double bestT = 1.0;
    bool found = false;
    bool unresolved = false;
    double bestAlignment = -1.0e300;
    const uint32_t begin = g.fragmentFaceOffsets[fragment];
    const uint32_t endSide = g.fragmentFaceOffsets[fragment + 1u];
    for (uint32_t s = begin; s < endSide; ++s) {
        const uint32_t sideId = g.fragmentFaceSides[s];
        const uint32_t face = sideId >> 1u;
        const double sideSign = (sideId & 1u) == 0u ? 1.0 : -1.0;
        const double3 outward = cudaMath::mul3(g.faceAreaVectors[face], sideSign);
        const cudaRobust::Dot3Result projection =
            cudaRobust::dot3FilteredExact(outward, direction);
        if (projection.sign <= 0) continue;
        const double denom = projection.value;
        if (!(denom != 0.0) || !isfinite(denom)) {
            unresolved = true;
            continue;
        }
        double t = 0.0;
        if (sideId == entryFaceSide && minT == 0.0) {
            t = 0.0;
        } else if (!segmentFaceIntersection(
                       g, face, outward, start, direction, denom,
                       minT, bestT, t)) {
            continue;
        }
        const double alignment =
            denom / cudaMath::length3(outward);
        if (found && t == bestT) {
            if (alignment < bestAlignment) continue;
            if (alignment == bestAlignment &&
                sideId > outExitFaceSide) continue;
        }

        bestAlignment = alignment;
        bestT = t;
        found = true;
        outExitFaceSide = sideId;
        outNeighbor = (sideId & 1u) == 0u ? g.faceFragmentB[face] : g.faceFragmentA[face];
    }
    outT = bestT;
    if (found) return TraceResult::Crossing;
    return unresolved ? TraceResult::Unresolved : TraceResult::Interior;
}

} // namespace fragmentQuery
