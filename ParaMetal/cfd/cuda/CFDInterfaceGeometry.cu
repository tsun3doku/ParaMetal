#include "../../cuda/PlanarTriangulation.cuh"
#include "../CFDBoundaryConditions.hpp"
#include "../CFDInterfaceGeometry.hpp"
#include <algorithm>
#include <cmath>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <iostream>
#include <limits>

namespace cfd {
namespace {
constexpr uint32_t Block = 128;

__device__ inline glm::vec3 fluidCellColor(uint32_t fluidId) {
  const float hue = float((uint64_t(fluidId) * 2654435761ull) & 0x00ffffffull) /
                    16777216.0f;
  const float h = hue * 6.0f;
  const float x = 0.92f * (1.0f - fabsf(fmodf(h, 2.0f) - 1.0f));
  if (h < 1.0f) return {0.92f, x, 0.0f};
  if (h < 2.0f) return {x, 0.92f, 0.0f};
  if (h < 3.0f) return {0.0f, 0.92f, x};
  if (h < 4.0f) return {0.0f, x, 0.92f};
  if (h < 5.0f) return {x, 0.0f, 0.92f};
  return {0.92f, 0.0f, x};
}

__global__ void countInterfaceGeometryKernel(
    const CFDBoundaryFaceGpu *boundaries, const uint32_t *sources, uint32_t n,
    const uint32_t *faceLoops, const uint32_t *pointOffsets, uint32_t faceCount,
    uint32_t loopCount, uint32_t pointCount, uint32_t embeddedWallBoundary,
    uint64_t *vertexCaps, uint64_t *workCaps, uint64_t *loopCaps,
    uint32_t *error) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  vertexCaps[i] = workCaps[i] = loopCaps[i] = 0;
  if (boundaries[i].boundaryCondition != embeddedWallBoundary)
    return;
  uint32_t f = sources[i];
  if (f >= faceCount) {
    atomicOr(error, 1u);
    return;
  }
  uint32_t lb = faceLoops[f], le = faceLoops[f + 1];
  if (lb >= le || le > loopCount) {
    atomicOr(error, 2u);
    return;
  }
  uint32_t pb = pointOffsets[lb], pe = pointOffsets[le];
  if (pb >= pe || pe > pointCount) {
    atomicOr(error, 4u);
    return;
  }
  for (uint32_t l = lb; l < le; ++l) {
    uint32_t a = pointOffsets[l], b = pointOffsets[l + 1];
    if (a >= b || b > pointCount || b - a < 3u) {
      atomicOr(error, 8u);
      return;
    }
  }
  uint64_t pc = uint64_t(pe) - pb, lc = uint64_t(le) - lb, wc = pc + 2ull * lc,
           vc = 3ull * wc;
  if (wc > UINT32_MAX || vc > UINT32_MAX) {
    atomicOr(error, 16u);
    return;
  }
  workCaps[i] = wc;
  vertexCaps[i] = vc;
  loopCaps[i] = lc;
}
struct InterfaceTriangleEmitter {
  const double3 *points;
  CFDInterfaceVertex *out;
  uint32_t cap;
  uint64_t base;
  uint32_t *used;
  uint32_t *error;
  double *area3;
  glm::vec3 color;
  __device__ void operator()(uint32_t x, uint32_t y, uint32_t z) {
    if (uint64_t(*used) + 3 > cap) {
      atomicOr(error, 32u);
      return;
    }
    double3 a = points[x], b = points[y], c = points[z];
    double3 ab = make_double3(b.x - a.x, b.y - a.y, b.z - a.z),
            ac = make_double3(c.x - a.x, c.y - a.y, c.z - a.z);
    double3 cr =
        make_double3(ab.y * ac.z - ab.z * ac.y, ab.z * ac.x - ab.x * ac.z,
                     ab.x * ac.y - ab.y * ac.x);
    *area3 += .5 * sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
    uint32_t o = *used;
    out[base + o] = {glm::vec3(float(a.x), float(a.y), float(a.z)), color};
    out[base + o + 1] = {glm::vec3(float(b.x), float(b.y), float(b.z)), color};
    out[base + o + 2] = {glm::vec3(float(c.x), float(c.y), float(c.z)), color};
    *used += 3;
  }
};

__global__ void triangulateInterfaceGeometryKernel(
    const CFDBoundaryFaceGpu *boundaries, const uint32_t *sources, uint32_t n,
    const uint32_t *faceLoops, const uint32_t *pointOffsets,
    const double3 *points, uint32_t faceCount, uint32_t loopCount,
    uint32_t pointCount, uint32_t embeddedWallBoundary,
    const uint64_t *vertexCaps, const uint64_t *vertexOffsets,
    const uint64_t *workOffsets, const uint64_t *loopScratchOffsets,
    uint32_t *workspace, double *areas, int32_t *parents,
    CFDInterfaceVertex *temporaryVertices, uint64_t *actualCounts,
    uint32_t *error) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  actualCounts[i] = 0;
  const auto &boundary = boundaries[i];
  if (boundary.boundaryCondition != embeddedWallBoundary)
    return;
  uint32_t face = sources[i];
  if (face >= faceCount) {
    atomicOr(error, 1u);
    return;
  }
  uint32_t lb = faceLoops[face], le = faceLoops[face + 1];
  if (lb >= le || le > loopCount) {
    atomicOr(error, 2u);
    return;
  }
  uint32_t pb = pointOffsets[lb], pe = pointOffsets[le];
  if (pb >= pe || pe > pointCount) {
    atomicOr(error, 4u);
    return;
  }
  uint32_t axis =
      fabsf(boundary.areaVector.x) >= fabsf(boundary.areaVector.y) &&
              fabsf(boundary.areaVector.x) >= fabsf(boundary.areaVector.z)
          ? 0u
      : fabsf(boundary.areaVector.y) >= fabsf(boundary.areaVector.z) ? 1u
                                                                     : 2u;
  uint32_t *w = workspace + workOffsets[i];
  double *a = areas + loopScratchOffsets[i];
  int32_t *p = parents + loopScratchOffsets[i];
  if (!planarTriangulation::classifyLoops(lb, le, pointOffsets, nullptr, points,
                                          axis, a, p)) {
    atomicOr(error, 8u);
    return;
  }
  uint32_t maxHops = le - lb, used = 0;
  double totalArea = 0.0;
  uint64_t base = vertexOffsets[i];
  uint32_t localCapacity = uint32_t(vertexCaps[i]);
  for (uint32_t outer = lb; outer < le; ++outer) {
    bool hole = false;
    uint32_t hops = 0;
    for (int32_t q = p[outer - lb]; q >= 0; q = p[uint32_t(q) - lb]) {
      if (uint32_t(q) < lb || uint32_t(q) >= le || hops++ >= maxHops) {
        atomicOr(error, 8u);
        return;
      }
      hole = !hole;
    }
    if (hole)
      continue;
    uint32_t ob = pointOffsets[outer], oe = pointOffsets[outer + 1];
    if (oe - ob < 3 || fabs(a[outer - lb]) < 1e-30)
      continue;
    bool reverse = a[outer - lb] < 0;
    uint32_t merged = 0;
    for (uint32_t k = 0; k < oe - ob; ++k)
      w[merged++] = planarTriangulation::ringPoint(ob, ob, oe - ob, k, reverse);
    for (uint32_t h = lb; h < le; ++h) {
      if (p[h - lb] != int32_t(outer))
        continue;
      uint32_t hb = pointOffsets[h], he = pointOffsets[h + 1];
      if (he - hb < 3 || fabs(a[h - lb]) < 1e-30)
        continue;
      bool hr = a[h - lb] > 0;
      if (!planarTriangulation::insertHole(w, merged, hb, he, ob, oe, hr,
                                           pointOffsets, nullptr, lb, le, outer,
                                           h, points, axis)) {
        atomicOr(error, 8u);
        return;
      }
    }
    double area3 = 0.0;
  InterfaceTriangleEmitter emit{points, temporaryVertices, localCapacity, base,
                                &used, error, &area3,
                                fluidCellColor(boundary.cell)};
    double projected = 0;
    if (!planarTriangulation::triangulate(w, merged, points, axis, 1e-30,
                                          projected, emit)) {
      atomicOr(error, 8u);
      return;
    }
    totalArea += area3;
  }
  if (fabs(totalArea - double(boundary.area)) >
      fmax(1e-10, 2e-5 * fabs(double(boundary.area)))) {
    atomicOr(error, 64u);
    return;
  }
  actualCounts[i] = used;
}
__global__ void
compactInterfaceVerticesKernel(const uint64_t *counts,
                               const uint64_t *sourceOffsets,
                               const uint64_t *destinationOffsets, uint32_t n,
                               const CFDInterfaceVertex *source,
                               CFDInterfaceVertex *destination) {
  uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  for (uint64_t k = 0; k < counts[i]; ++k)
    destination[destinationOffsets[i] + k] = source[sourceOffsets[i] + k];
}
} // namespace

bool buildCFDInterfaceMeshCuda(
    const CFDBoundaryFaceGpu *boundaries, const uint32_t *sources, uint32_t n,
    const uint32_t *faceLoops, const uint32_t *pointOffsets,
    const glm::dvec3 *loopVertices, uint32_t faceCount, uint32_t loopCount,
    uint32_t pointCount, uint32_t embeddedWallBoundary,
    CFDInterfaceVertex *vertices, uint32_t vertexCapacity, uint32_t *outCount,
    cudaStream_t stream) {
  if (!outCount)
    return false;
  *outCount = 0;
  if (n == 0)
    return true;
  if (!boundaries || !sources || !faceLoops || !pointOffsets || !loopVertices ||
      !faceCount || !loopCount || !pointCount)
    return false;
  uint64_t *vc = nullptr, *wc = nullptr, *lc = nullptr, *vo = nullptr,
           *wo = nullptr, *lo = nullptr, *actual = nullptr,
           *actualOffsets = nullptr;
  uint32_t *err = nullptr;
  void *temp = nullptr;
  size_t tempBytes = 0;
  uint64_t totalV = 0, totalW = 0, totalL = 0;
  uint32_t error = 0;
  auto done = [&]() {
    if (temp)
      cudaFree(temp);
    if (err)
      cudaFree(err);
    if (vc)
      cudaFree(vc);
    if (wc)
      cudaFree(wc);
    if (lc)
      cudaFree(lc);
    if (vo)
      cudaFree(vo);
    if (wo)
      cudaFree(wo);
    if (lo)
      cudaFree(lo);
    if (actual)
      cudaFree(actual);
    if (actualOffsets)
      cudaFree(actualOffsets);
  };
  auto alloc = [&](void **p, size_t b) {
    return cudaMalloc(p, b) == cudaSuccess;
  };
  if (!alloc((void **)&vc, sizeof(uint64_t) * n) ||
      !alloc((void **)&wc, sizeof(uint64_t) * n) ||
      !alloc((void **)&lc, sizeof(uint64_t) * n) ||
      !alloc((void **)&vo, sizeof(uint64_t) * n) ||
      !alloc((void **)&wo, sizeof(uint64_t) * n) ||
      !alloc((void **)&lo, sizeof(uint64_t) * n) ||
      !alloc((void **)&err, sizeof(uint32_t)) ||
      cudaMemsetAsync(err, 0, sizeof(uint32_t), stream) != cudaSuccess) {
    done();
    return false;
  }
  countInterfaceGeometryKernel<<<(n + Block - 1) / Block, Block, 0, stream>>>(
      boundaries, sources, n, faceLoops, pointOffsets, faceCount, loopCount,
      pointCount, embeddedWallBoundary, vc, wc, lc, err);
  if (cudaGetLastError() != cudaSuccess) {
    done();
    return false;
  }
  auto scanBytes = [&](uint64_t *in, uint64_t *out) {
    return cub::DeviceScan::ExclusiveSum(nullptr, tempBytes, in, out, n,
                                         stream) == cudaSuccess;
  };
  if (!scanBytes(vc, vo)) {
    done();
    return false;
  }
  size_t bytesV = tempBytes;
  tempBytes = 0;
  if (!scanBytes(wc, wo)) {
    done();
    return false;
  }
  size_t bytesW = tempBytes;
  tempBytes = 0;
  if (!scanBytes(lc, lo)) {
    done();
    return false;
  }
  size_t bytesL = tempBytes;
  tempBytes = std::max(bytesV, std::max(bytesW, bytesL));
  if (!alloc(&temp, tempBytes)) {
    done();
    return false;
  }
  if (cub::DeviceScan::ExclusiveSum(temp, tempBytes, vc, vo, n, stream) !=
          cudaSuccess ||
      cub::DeviceScan::ExclusiveSum(temp, tempBytes, wc, wo, n, stream) !=
          cudaSuccess ||
      cub::DeviceScan::ExclusiveSum(temp, tempBytes, lc, lo, n, stream) !=
          cudaSuccess) {
    done();
    return false;
  }
  uint64_t lastV = 0, lastW = 0, lastL = 0;
  cudaMemcpyAsync(&lastV, vo + n - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(&totalV, vc + n - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(&lastW, wo + n - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(&totalW, wc + n - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(&lastL, lo + n - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(&totalL, lc + n - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost,
                  stream);
  cudaMemcpyAsync(&error, err, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                  stream);
  if (cudaStreamSynchronize(stream) != cudaSuccess || error) {
    std::cerr << "[CFDInterface] invalid boundary mapping error=" << error
              << '\n';
    done();
    return false;
  }
  totalV += lastV;
  totalW += lastW;
  totalL += lastL;
  if (totalV > UINT32_MAX || totalW > UINT32_MAX || totalL > UINT32_MAX) {
    std::cerr << "[CFDInterface] capacity exceeds supported range\n";
    done();
    return false;
  }
  *outCount = static_cast<uint32_t>(totalV);
  if (!vertices || totalV == 0) {
    done();
    return true;
  }
  if (vertexCapacity < totalV) {
    done();
    return false;
  }
  uint32_t *workspace = nullptr;
  double *areas = nullptr;
  int32_t *parents = nullptr;
  CFDInterfaceVertex *temporaryVertices = nullptr;
  if (totalW &&
      !alloc((void **)&workspace, size_t(totalW) * sizeof(uint32_t))) {
    done();
    return false;
  }
  if (totalL && (!alloc((void **)&areas, size_t(totalL) * sizeof(double)) ||
                 !alloc((void **)&parents, size_t(totalL) * sizeof(int32_t)))) {
    done();
    if (workspace)
      cudaFree(workspace);
    if (areas)
      cudaFree(areas);
    if (parents)
      cudaFree(parents);
    return false;
  }
  if (!alloc((void **)&actual, sizeof(uint64_t) * n) ||
      !alloc((void **)&actualOffsets, sizeof(uint64_t) * n) ||
      !alloc((void **)&temporaryVertices,
             size_t(totalV) * sizeof(CFDInterfaceVertex))) {
    done();
    if (workspace)
      cudaFree(workspace);
    if (areas)
      cudaFree(areas);
    if (parents)
      cudaFree(parents);
    if (temporaryVertices)
      cudaFree(temporaryVertices);
    return false;
  }
  triangulateInterfaceGeometryKernel<<<(n + Block - 1) / Block, Block, 0,
                                       stream>>>(
      boundaries, sources, n, faceLoops, pointOffsets,
      reinterpret_cast<const double3 *>(loopVertices), faceCount, loopCount,
      pointCount, embeddedWallBoundary, vc, vo, wo, lo, workspace, areas,
      parents, temporaryVertices, actual, err);
  uint32_t errHost = 0;
  uint64_t lastActual = 0, lastOffset = 0;
  cudaMemcpyAsync(&errHost, err, sizeof(uint32_t), cudaMemcpyDeviceToHost,
                  stream);
  bool ok =
      cudaGetLastError() == cudaSuccess &&
      cub::DeviceScan::ExclusiveSum(temp, tempBytes, actual, actualOffsets, n,
                                    stream) == cudaSuccess;
  if (ok)
    ok = cudaMemcpyAsync(&lastActual, actual + n - 1, sizeof(uint64_t),
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaMemcpyAsync(&lastOffset, actualOffsets + n - 1, sizeof(uint64_t),
                         cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
         cudaStreamSynchronize(stream) == cudaSuccess;
  uint64_t actualTotal = lastActual + lastOffset;
  if (ok && !errHost && actualTotal <= vertexCapacity) {
    compactInterfaceVerticesKernel<<<(n + Block - 1) / Block, Block, 0,
                                     stream>>>(actual, vo, actualOffsets, n,
                                               temporaryVertices, vertices);
    ok = cudaGetLastError() == cudaSuccess &&
         cudaStreamSynchronize(stream) == cudaSuccess;
  } else
    ok = false;
  if (!ok)
    std::cerr << "[CFDInterface] triangulation failed error=" << errHost
              << '\n';
  else
    *outCount = uint32_t(actualTotal);
  done();
  if (workspace)
    cudaFree(workspace);
  if (areas)
    cudaFree(areas);
  if (parents)
    cudaFree(parents);
  if (temporaryVertices)
    cudaFree(temporaryVertices);
  return ok;
}
} // namespace cfd
