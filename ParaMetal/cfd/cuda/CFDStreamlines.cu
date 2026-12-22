#include "CFDStreamlines.cuh"
#include "../../cuda/FragmentQuery.cuh"
#include <cmath>

namespace cfd {
namespace streamlineDetail {

__device__ inline double3 toD3(float4 v) {
    return make_double3(v.x, v.y, v.z);
}

__device__ inline float4 toF4(double3 v, float speed) {
    return make_float4(float(v.x), float(v.y), float(v.z), speed);
}

__device__ inline bool sampleVelocity(
    const CFDStreamlineLaunch &in,
    uint32_t fragment,
    double3 p,
    double3 &outDirection,
    double &outSpeed) {
    outDirection = cudaMath::zero3();
    outSpeed = 0.0;
    if (fragment == fragmentQuery::InvalidFragment || in.fragmentToFluid == nullptr) {
        return false;
    }
    const uint32_t node = in.fragmentToFluid[fragment];
    if (node >= in.fluidNodeCount) return false;
    double3 v = toD3(in.velocity[node]);
    if (in.gradients != nullptr) {
        const double3 centroid = toD3(in.centroids[node]);
        const double3 dx = cudaMath::sub3(p, centroid);
        const double3 gx = toD3(in.gradients[node * 3u]);
        const double3 gy = toD3(in.gradients[node * 3u + 1u]);
        const double3 gz = toD3(in.gradients[node * 3u + 2u]);
        const double3 du = make_double3(
            cudaMath::dot3(gx, dx), cudaMath::dot3(gy, dx), cudaMath::dot3(gz, dx));
        const double maxDu = cudaMath::length3(v);
        const double duLength = cudaMath::length3(du);
        const double3 safeDu = duLength > maxDu ? cudaMath::mul3(du, maxDu / duLength) : du;
        v = cudaMath::add3(v, safeDu);
    }
    const double speed = cudaMath::length3(v);
    if (!(speed > 1.0e-6)) return false;
    outDirection = cudaMath::mul3(v, 1.0 / speed);
    outSpeed = speed;
    return true;
}

__global__ void integrateKernel(CFDStreamlineLaunch in) {
    const uint32_t seed = blockIdx.x * blockDim.x + threadIdx.x;
    if (seed >= in.seedCount) return;
    const uint32_t maxSegments = in.maxSegmentsPerLine;
    const uint32_t base = seed * maxSegments * 2u;
    double3 p = toD3(in.seeds[seed]);
    uint32_t fragment = in.seedFragments[seed];
    uint32_t written = 0u;

    if (fragment != fragmentQuery::InvalidFragment &&
        fragmentQuery::pointInFragment(in.geometry, fragment, p) &&
        in.stepLength > 0.0f) {
        double3 direction = cudaMath::zero3();
        double speed = 0.0;
        if (sampleVelocity(in, fragment, p, direction, speed)) {
            for (uint32_t segment = 0u; segment < maxSegments; ++segment) {
                const double stepLength = double(in.stepLength);
                const double3 midpoint = cudaMath::add3(
                    p, cudaMath::mul3(direction, 0.5 * stepLength));
                uint32_t midpointFragment = fragment;
                bool midpointSampleAllowed = true;
                {
                    double3 traceStart = p;
                    uint32_t traceFragment = fragment;
                    bool resolved = false;
                    for (uint32_t hop = 0u; hop < 32u; ++hop) {
                        double midpointHitT = 1.0;
                        uint32_t midpointNeighbor = fragmentQuery::InvalidFragment;
                        uint32_t midpointFaceSide = fragmentQuery::InvalidFragment;
                        if (!fragmentQuery::traceSegment(
                                in.geometry, traceFragment, traceStart, midpoint,
                                midpointHitT, midpointNeighbor, midpointFaceSide)) {
                            midpointFragment = traceFragment;
                            resolved = true;
                            break;
                        }
                        const bool canEnterMidpoint =
                            midpointNeighbor != fragmentQuery::InvalidFragment &&
                            midpointNeighbor != traceFragment &&
                            in.fragmentToFluid[midpointNeighbor] != fragmentQuery::InvalidFragment;
                        if (!canEnterMidpoint) {
                            midpointSampleAllowed = false;
                            resolved = true;
                            break;
                        }
                        const double3 hit = cudaMath::add3(
                            traceStart,
                            cudaMath::mul3(cudaMath::sub3(midpoint, traceStart), midpointHitT));
                        traceFragment = midpointNeighbor;
                        traceStart = hit;
                        if (midpointHitT >= 1.0) {
                            midpointFragment = traceFragment;
                            resolved = true;
                            break;
                        }
                    }
                    if (!resolved) midpointSampleAllowed = false;
                }
                double3 advanceDirection = direction;
                double advanceSpeed = speed;
                double3 sampledDirection = cudaMath::zero3();
                double sampledSpeed = 0.0;
                if (midpointSampleAllowed &&
                    sampleVelocity(in, midpointFragment, midpoint, sampledDirection, sampledSpeed)) {
                    advanceDirection = sampledDirection;
                    advanceSpeed = sampledSpeed;
                }
                const double3 advance = cudaMath::mul3(advanceDirection, stepLength);
                const double3 candidate = cudaMath::add3(p, advance);

                double hitT = 1.0;
                uint32_t neighbor = fragmentQuery::InvalidFragment;
                uint32_t faceSide = fragmentQuery::InvalidFragment;
                const bool crossed = fragmentQuery::traceSegment(
                    in.geometry, fragment, p, candidate, hitT, neighbor, faceSide);
                double3 next = crossed
                    ? cudaMath::add3(p, cudaMath::mul3(cudaMath::sub3(candidate, p), hitT))
                    : candidate;

                uint32_t nextFragment = fragment;
                bool blocked = false;
                if (crossed) {
                    const bool canEnter =
                        neighbor != fragmentQuery::InvalidFragment &&
                        neighbor != fragment &&
                        in.fragmentToFluid[neighbor] != fragmentQuery::InvalidFragment;
                    if (canEnter) {
                        nextFragment = neighbor;
                    } else {
                        blocked = true;
                    }
                }

                double3 nextDirection = cudaMath::zero3();
                double nextSpeed = 0.0;
                const uint32_t sampleFragment = blocked ? fragment : nextFragment;
                if (!sampleVelocity(in, sampleFragment, next, nextDirection, nextSpeed)) {
                    break;
                }

                in.outVertices[base + 2u * written] = toF4(p, float(speed));
                in.outVertices[base + 2u * written + 1u] = toF4(next, float(advanceSpeed));
                ++written;
                p = next;
                if (blocked) break;
                fragment = nextFragment;
                direction = nextDirection;
                speed = nextSpeed;
            }
        }
    }

    for (uint32_t segment = written; segment < maxSegments; ++segment) {
        const float4 collapsed = toF4(p, 0.0f);
        in.outVertices[base + 2u * segment] = collapsed;
        in.outVertices[base + 2u * segment + 1u] = collapsed;
    }
}

} // namespace streamlineDetail

bool launchCFDStreamlines(const CFDStreamlineLaunch &in, cudaStream_t stream) {
    if (in.seedCount == 0u || in.maxSegmentsPerLine == 0u ||
        in.outVertices == nullptr || in.seeds == nullptr ||
        in.seedFragments == nullptr || in.velocity == nullptr ||
        in.centroids == nullptr || in.fragmentToFluid == nullptr ||
        in.geometry.fragmentFaceOffsets == nullptr ||
        in.geometry.fragmentFaceSides == nullptr ||
        in.geometry.faceFragmentA == nullptr ||
        in.geometry.faceFragmentB == nullptr ||
        in.geometry.faceLoopOffsets == nullptr ||
        in.geometry.loopVertexOffsets == nullptr ||
        in.geometry.loopVertices == nullptr ||
        in.geometry.faceAreaVectors == nullptr) {
        return false;
    }
    const uint32_t block = 128u;
    streamlineDetail::integrateKernel<<<
        (in.seedCount + block - 1u) / block, block, 0, stream>>>(in);
    return cudaPeekAtLastError() == cudaSuccess;
}

} // namespace cfd
