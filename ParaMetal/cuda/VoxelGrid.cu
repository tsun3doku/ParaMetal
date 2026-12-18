#include "VoxelGrid.cuh"

#include "CudaCheck.cuh"
#include "CudaMath.cuh"

#include <cub/cub.cuh>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>

namespace cudaGeometry {

namespace {

constexpr uint32_t BlockSize = 256;

__device__ inline int clampVoxel(int value, int count) {
    return value < 0 ? 0 : (value >= count ? count - 1 : value);
}

__device__ inline float3 worldToGrid(const DeviceVoxelGrid& grid, const float4& point) {
    return make_float3(
        (point.x - grid.gridMin.x) * grid.scale,
        (point.y - grid.gridMin.y) * grid.scale,
        (point.z - grid.gridMin.z) * grid.scale);
}

__device__ inline bool triangleGridRange(
    const DeviceTriangle& triangle,
    const DeviceVoxelGrid& grid,
    float3 canonical[3],
    int3& voxelMinimum,
    int3& voxelMaximum) {
    canonical[0] = worldToGrid(grid, triangle.v0);
    canonical[1] = worldToGrid(grid, triangle.v1);
    canonical[2] = worldToGrid(grid, triangle.v2);

    for (int i = 0; i < 3; ++i) {
        if (!isfinite(canonical[i].x) || !isfinite(canonical[i].y) ||
            !isfinite(canonical[i].z)) {
            return false;
        }
    }

    const float3 minimum = make_float3(
        fminf(canonical[0].x, fminf(canonical[1].x, canonical[2].x)),
        fminf(canonical[0].y, fminf(canonical[1].y, canonical[2].y)),
        fminf(canonical[0].z, fminf(canonical[1].z, canonical[2].z)));
    const float3 maximum = make_float3(
        fmaxf(canonical[0].x, fmaxf(canonical[1].x, canonical[2].x)),
        fmaxf(canonical[0].y, fmaxf(canonical[1].y, canonical[2].y)),
        fmaxf(canonical[0].z, fmaxf(canonical[1].z, canonical[2].z)));

    const float invVoxelSize = 1.0f / grid.voxelSize;
    voxelMinimum = make_int3(
        clampVoxel(int(floorf(minimum.x * invVoxelSize)), grid.gridDim.x),
        clampVoxel(int(floorf(minimum.y * invVoxelSize)), grid.gridDim.y),
        clampVoxel(int(floorf(minimum.z * invVoxelSize)), grid.gridDim.z));
    voxelMaximum = make_int3(
        clampVoxel(int(ceilf(maximum.x * invVoxelSize)), grid.gridDim.x),
        clampVoxel(int(ceilf(maximum.y * invVoxelSize)), grid.gridDim.y),
        clampVoxel(int(ceilf(maximum.z * invVoxelSize)), grid.gridDim.z));
    return true;
}

__device__ inline bool triangleBoxOverlap(
    const float boxCenter[3],
    const float boxHalfSize[3],
    const float triangleVertices[3][3]) {
    float v0[3], v1[3], v2[3];
    float e0[3], e1[3], e2[3];
    float minimum, maximum, p0, p1, p2, radius;
    float fex, fey, fez;
    float normal[3];

    for (int i = 0; i < 3; ++i) {
        v0[i] = triangleVertices[0][i] - boxCenter[i];
        v1[i] = triangleVertices[1][i] - boxCenter[i];
        v2[i] = triangleVertices[2][i] - boxCenter[i];
    }

    for (int i = 0; i < 3; ++i) {
        e0[i] = v1[i] - v0[i];
        e1[i] = v2[i] - v1[i];
        e2[i] = v0[i] - v2[i];
    }

    fex = fabsf(e0[0]);
    fey = fabsf(e0[1]);
    fez = fabsf(e0[2]);

    p0 = e0[2] * v0[1] - e0[1] * v0[2];
    p2 = e0[2] * v2[1] - e0[1] * v2[2];
    if (p0 < p2) { minimum = p0; maximum = p2; }
    else { minimum = p2; maximum = p0; }
    radius = fez * boxHalfSize[1] + fey * boxHalfSize[2];
    if (minimum > radius || maximum < -radius) return false;

    p0 = -e0[2] * v0[0] + e0[0] * v0[2];
    p2 = -e0[2] * v2[0] + e0[0] * v2[2];
    if (p0 < p2) { minimum = p0; maximum = p2; }
    else { minimum = p2; maximum = p0; }
    radius = fez * boxHalfSize[0] + fex * boxHalfSize[2];
    if (minimum > radius || maximum < -radius) return false;

    p1 = e0[1] * v1[0] - e0[0] * v1[1];
    p2 = e0[1] * v2[0] - e0[0] * v2[1];
    if (p2 < p1) { minimum = p2; maximum = p1; }
    else { minimum = p1; maximum = p2; }
    radius = fey * boxHalfSize[0] + fex * boxHalfSize[1];
    if (minimum > radius || maximum < -radius) return false;

    fex = fabsf(e1[0]);
    fey = fabsf(e1[1]);
    fez = fabsf(e1[2]);

    p0 = e1[2] * v0[1] - e1[1] * v0[2];
    p2 = e1[2] * v2[1] - e1[1] * v2[2];
    if (p0 < p2) { minimum = p0; maximum = p2; }
    else { minimum = p2; maximum = p0; }
    radius = fez * boxHalfSize[1] + fey * boxHalfSize[2];
    if (minimum > radius || maximum < -radius) return false;

    p0 = -e1[2] * v0[0] + e1[0] * v0[2];
    p2 = -e1[2] * v2[0] + e1[0] * v2[2];
    if (p0 < p2) { minimum = p0; maximum = p2; }
    else { minimum = p2; maximum = p0; }
    radius = fez * boxHalfSize[0] + fex * boxHalfSize[2];
    if (minimum > radius || maximum < -radius) return false;

    p0 = e1[1] * v0[0] - e1[0] * v0[1];
    p1 = e1[1] * v1[0] - e1[0] * v1[1];
    if (p0 < p1) { minimum = p0; maximum = p1; }
    else { minimum = p1; maximum = p0; }
    radius = fey * boxHalfSize[0] + fex * boxHalfSize[1];
    if (minimum > radius || maximum < -radius) return false;

    fex = fabsf(e2[0]);
    fey = fabsf(e2[1]);
    fez = fabsf(e2[2]);

    p0 = e2[2] * v0[1] - e2[1] * v0[2];
    p1 = e2[2] * v1[1] - e2[1] * v1[2];
    if (p0 < p1) { minimum = p0; maximum = p1; }
    else { minimum = p1; maximum = p0; }
    radius = fez * boxHalfSize[1] + fey * boxHalfSize[2];
    if (minimum > radius || maximum < -radius) return false;

    p0 = -e2[2] * v0[0] + e2[0] * v0[2];
    p1 = -e2[2] * v1[0] + e2[0] * v1[2];
    if (p0 < p1) { minimum = p0; maximum = p1; }
    else { minimum = p1; maximum = p0; }
    radius = fez * boxHalfSize[0] + fex * boxHalfSize[2];
    if (minimum > radius || maximum < -radius) return false;

    p1 = e2[1] * v1[0] - e2[0] * v1[1];
    p2 = e2[1] * v2[0] - e2[0] * v2[1];
    if (p2 < p1) { minimum = p2; maximum = p1; }
    else { minimum = p1; maximum = p2; }
    radius = fey * boxHalfSize[0] + fex * boxHalfSize[1];
    if (minimum > radius || maximum < -radius) return false;

    minimum = fminf(fminf(v0[0], v1[0]), v2[0]);
    maximum = fmaxf(fmaxf(v0[0], v1[0]), v2[0]);
    if (minimum > boxHalfSize[0] || maximum < -boxHalfSize[0]) return false;

    minimum = fminf(fminf(v0[1], v1[1]), v2[1]);
    maximum = fmaxf(fmaxf(v0[1], v1[1]), v2[1]);
    if (minimum > boxHalfSize[1] || maximum < -boxHalfSize[1]) return false;

    minimum = fminf(fminf(v0[2], v1[2]), v2[2]);
    maximum = fmaxf(fmaxf(v0[2], v1[2]), v2[2]);
    if (minimum > boxHalfSize[2] || maximum < -boxHalfSize[2]) return false;

    normal[0] = e0[1] * e1[2] - e0[2] * e1[1];
    normal[1] = e0[2] * e1[0] - e0[0] * e1[2];
    normal[2] = e0[0] * e1[1] - e0[1] * e1[0];

    float vmin[3], vmax[3];
    for (int q = 0; q < 3; ++q) {
        const float v = v0[q];
        if (normal[q] > 0.0f) {
            vmin[q] = -boxHalfSize[q] - v;
            vmax[q] = boxHalfSize[q] - v;
        } else {
            vmin[q] = boxHalfSize[q] - v;
            vmax[q] = -boxHalfSize[q] - v;
        }
    }

    const float dotMinimum =
        normal[0] * vmin[0] + normal[1] * vmin[1] + normal[2] * vmin[2];
    const float dotMaximum =
        normal[0] * vmax[0] + normal[1] * vmax[1] + normal[2] * vmax[2];
    if (dotMinimum > 0.0f) return false;
    if (dotMaximum >= 0.0f) return true;
    return false;
}

__global__ void countTriangleVoxelsKernel(
    const DeviceTriangle* triangles,
    uint32_t triangleCount,
    DeviceVoxelGrid grid,
    int32_t* counts) {
    for (uint32_t triangleIndex = blockIdx.x * blockDim.x + threadIdx.x;
         triangleIndex < triangleCount;
         triangleIndex += gridDim.x * blockDim.x) {
        float3 canonical[3];
        int3 voxelMinimum;
        int3 voxelMaximum;
        if (!triangleGridRange(
                triangles[triangleIndex], grid, canonical, voxelMinimum, voxelMaximum)) {
            continue;
        }

        const float boxHalfSize[3] = {
            0.5f * grid.voxelSize,
            0.5f * grid.voxelSize,
            0.5f * grid.voxelSize};
        const float triangleVertices[3][3] = {
            {canonical[0].x, canonical[0].y, canonical[0].z},
            {canonical[1].x, canonical[1].y, canonical[1].z},
            {canonical[2].x, canonical[2].y, canonical[2].z}};

        for (int z = voxelMinimum.z; z <= voxelMaximum.z; ++z) {
            for (int y = voxelMinimum.y; y <= voxelMaximum.y; ++y) {
                for (int x = voxelMinimum.x; x <= voxelMaximum.x; ++x) {
                    const float boxCenter[3] = {
                        (float(x) + 0.5f) * grid.voxelSize,
                        (float(y) + 0.5f) * grid.voxelSize,
                        (float(z) + 0.5f) * grid.voxelSize};
                    if (!triangleBoxOverlap(boxCenter, boxHalfSize, triangleVertices)) {
                        continue;
                    }
                    const int32_t voxel =
                        x + y * grid.gridDim.x + z * grid.gridDim.x * grid.gridDim.y;
                    atomicAdd(&counts[voxel], 1);
                }
            }
        }
    }
}

__global__ void markTriangleVoxelsKernel(
    const DeviceTriangle* triangles,
    uint32_t triangleCount,
    DeviceVoxelGrid grid,
    uint8_t* occupancy) {
    for (uint32_t triangleIndex = blockIdx.x * blockDim.x + threadIdx.x;
         triangleIndex < triangleCount;
         triangleIndex += gridDim.x * blockDim.x) {
        float3 canonical[3];
        int3 voxelMinimum;
        int3 voxelMaximum;
        if (!triangleGridRange(
                triangles[triangleIndex], grid, canonical, voxelMinimum, voxelMaximum)) {
            continue;
        }

        const float boxHalfSize[3] = {
            0.5f * grid.voxelSize,
            0.5f * grid.voxelSize,
            0.5f * grid.voxelSize};
        const float triangleVertices[3][3] = {
            {canonical[0].x, canonical[0].y, canonical[0].z},
            {canonical[1].x, canonical[1].y, canonical[1].z},
            {canonical[2].x, canonical[2].y, canonical[2].z}};

        for (int z = voxelMinimum.z; z <= voxelMaximum.z; ++z) {
            for (int y = voxelMinimum.y; y <= voxelMaximum.y; ++y) {
                for (int x = voxelMinimum.x; x <= voxelMaximum.x; ++x) {
                    const float boxCenter[3] = {
                        (float(x) + 0.5f) * grid.voxelSize,
                        (float(y) + 0.5f) * grid.voxelSize,
                        (float(z) + 0.5f) * grid.voxelSize};
                    if (!triangleBoxOverlap(boxCenter, boxHalfSize, triangleVertices)) {
                        continue;
                    }
                    const int32_t voxel =
                        x + y * grid.gridDim.x + z * grid.gridDim.x * grid.gridDim.y;
                    occupancy[voxel] = 1u;
                }
            }
        }
    }
}

__global__ void finalizeOffsetsKernel(
    int32_t* offsets,
    const int32_t* counts,
    int32_t voxelCount) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && voxelCount > 0) {
        offsets[voxelCount] = offsets[voxelCount - 1] + counts[voxelCount - 1];
    }
}

__global__ void scatterTriangleVoxelsKernel(
    const DeviceTriangle* triangles,
    uint32_t triangleCount,
    DeviceVoxelGrid grid,
    int32_t* cursor,
    int32_t* triangleIds) {
    for (uint32_t triangleIndex = blockIdx.x * blockDim.x + threadIdx.x;
         triangleIndex < triangleCount;
         triangleIndex += gridDim.x * blockDim.x) {
        float3 canonical[3];
        int3 voxelMinimum;
        int3 voxelMaximum;
        if (!triangleGridRange(
                triangles[triangleIndex], grid, canonical, voxelMinimum, voxelMaximum)) {
            continue;
        }

        const float boxHalfSize[3] = {
            0.5f * grid.voxelSize,
            0.5f * grid.voxelSize,
            0.5f * grid.voxelSize};
        const float triangleVertices[3][3] = {
            {canonical[0].x, canonical[0].y, canonical[0].z},
            {canonical[1].x, canonical[1].y, canonical[1].z},
            {canonical[2].x, canonical[2].y, canonical[2].z}};

        for (int z = voxelMinimum.z; z <= voxelMaximum.z; ++z) {
            for (int y = voxelMinimum.y; y <= voxelMaximum.y; ++y) {
                for (int x = voxelMinimum.x; x <= voxelMaximum.x; ++x) {
                    const float boxCenter[3] = {
                        (float(x) + 0.5f) * grid.voxelSize,
                        (float(y) + 0.5f) * grid.voxelSize,
                        (float(z) + 0.5f) * grid.voxelSize};
                    if (!triangleBoxOverlap(boxCenter, boxHalfSize, triangleVertices)) {
                        continue;
                    }
                    const int32_t voxel =
                        x + y * grid.gridDim.x + z * grid.gridDim.x * grid.gridDim.y;
                    const int32_t slot = atomicAdd(&cursor[voxel], 1);
                    triangleIds[slot] = int32_t(triangleIndex);
                }
            }
        }
    }
}

} // namespace

bool buildTriangleVoxelGrid(
    const DeviceTriangle* triangles,
    uint32_t triangleCount,
    const DeviceVoxelGrid& grid,
    cudaUtils::CudaBuffer<int32_t>& offsets,
    cudaUtils::CudaBuffer<int32_t>& triangleIds,
    cudaStream_t stream) {
    offsets.reset();
    triangleIds.reset();

    if (triangles == nullptr || triangleCount == 0) return false;
    if (grid.gridDim.x <= 0 || grid.gridDim.y <= 0 || grid.gridDim.z <= 0 ||
        !(grid.scale > 0.0f) || !std::isfinite(grid.scale) ||
        !(grid.voxelSize > 0.0f) || !std::isfinite(grid.voxelSize) ||
        !std::isfinite(grid.gridMin.x) || !std::isfinite(grid.gridMin.y) ||
        !std::isfinite(grid.gridMin.z)) {
        std::cerr << "[VoxelGrid] invalid grid parameters" << std::endl;
        return false;
    }

    const uint64_t voxelCount64 =
        uint64_t(grid.gridDim.x) * uint64_t(grid.gridDim.y) * uint64_t(grid.gridDim.z);
    if (voxelCount64 == 0 || voxelCount64 > uint64_t(INT32_MAX)) {
        std::cerr << "[VoxelGrid] grid dimensions overflow" << std::endl;
        return false;
    }
    const int32_t voxelCount = int32_t(voxelCount64);

    cudaUtils::CudaBuffer<int32_t> counts;
    cudaUtils::CudaBuffer<int32_t> cursor;
    if (!counts.allocate(size_t(voxelCount)) ||
        !offsets.allocate(size_t(voxelCount) + 1) ||
        !cursor.allocate(size_t(voxelCount))) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(counts.get(), 0, size_t(voxelCount) * sizeof(int32_t), stream),
            "clear voxel triangle counts")) {
        return false;
    }

    const uint32_t gridBlocks = (triangleCount + BlockSize - 1) / BlockSize;
    countTriangleVoxelsKernel<<<gridBlocks, BlockSize, 0, stream>>>(
        triangles, triangleCount, grid, counts.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch countTriangleVoxelsKernel")) {
        return false;
    }

    size_t tempStorageBytes = 0;
    if (cub::DeviceScan::ExclusiveSum(
            nullptr, tempStorageBytes,
            counts.get(), offsets.get(), voxelCount, stream) != cudaSuccess) {
        std::cerr << "[VoxelGrid] exclusive sum sizing failed" << std::endl;
        return false;
    }

    cudaUtils::CudaBuffer<uint8_t> tempStorage;
    if (!tempStorage.allocate(tempStorageBytes)) return false;
    if (cub::DeviceScan::ExclusiveSum(
            tempStorage.get(), tempStorageBytes,
            counts.get(), offsets.get(), voxelCount, stream) != cudaSuccess) {
        std::cerr << "[VoxelGrid] exclusive sum failed" << std::endl;
        return false;
    }

    finalizeOffsetsKernel<<<1, 1, 0, stream>>>(
        offsets.get(), counts.get(), voxelCount);
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch finalizeOffsetsKernel")) {
        return false;
    }

    int32_t total = 0;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &total, offsets.get() + voxelCount, sizeof(int32_t),
                cudaMemcpyDeviceToHost, stream),
            "read voxel triangle count") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream),
            "synchronize voxel triangle count")) {
        return false;
    }
    if (total < 0) {
        std::cerr << "[VoxelGrid] negative voxel triangle count" << std::endl;
        return false;
    }
    if (total == 0) return true;

    if (!triangleIds.allocate(size_t(total))) return false;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                cursor.get(), offsets.get(), size_t(voxelCount) * sizeof(int32_t),
                cudaMemcpyDeviceToDevice, stream),
            "copy voxel offsets to cursor")) {
        triangleIds.reset();
        return false;
    }

    scatterTriangleVoxelsKernel<<<gridBlocks, BlockSize, 0, stream>>>(
        triangles, triangleCount, grid, cursor.get(), triangleIds.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch scatterTriangleVoxelsKernel")) {
        triangleIds.reset();
        return false;
    }
    return true;
}

bool markTriangleVoxels(
    const DeviceTriangle* triangles,
    uint32_t triangleCount,
    const DeviceVoxelGrid& grid,
    uint8_t* occupancy,
    cudaStream_t stream) {
    if (triangles == nullptr || triangleCount == 0) return false;
    if (occupancy == nullptr) return false;
    if (grid.gridDim.x <= 0 || grid.gridDim.y <= 0 || grid.gridDim.z <= 0 ||
        !(grid.scale > 0.0f) || !std::isfinite(grid.scale) ||
        !(grid.voxelSize > 0.0f) || !std::isfinite(grid.voxelSize) ||
        !std::isfinite(grid.gridMin.x) || !std::isfinite(grid.gridMin.y) ||
        !std::isfinite(grid.gridMin.z)) {
        std::cerr << "[VoxelGrid] invalid grid parameters" << std::endl;
        return false;
    }

    const uint32_t gridBlocks = (triangleCount + BlockSize - 1) / BlockSize;
    markTriangleVoxelsKernel<<<gridBlocks, BlockSize, 0, stream>>>(
        triangles, triangleCount, grid, occupancy);
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "launch markTriangleVoxelsKernel");
}

} // namespace cudaGeometry
