#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace voronoi {

constexpr uint32_t KNNBlockSize = 32;
constexpr uint32_t InvalidNeighborId = 0xffffffffu;

struct DeviceGrid {
    float3 gridMin;
    float invCellWidth;
    int3 gridDim;
    int dimXY;
    uint32_t totalCells;
};

struct alignas(16) BucketEntry {
    float4 position;
    uint32_t id;
    uint32_t padding[3];
};

struct DeviceKnn {
    const float4* seeds;
    uint32_t seedCount;
    const uint32_t* cellStart;
    const BucketEntry* bucketEntries;
    DeviceGrid grid;
};

__host__ __device__ inline int clampCellCoordinate(int value, int dimension) {
    return value < 0 ? 0 : (value >= dimension ? dimension - 1 : value);
}

__host__ __device__ inline int3 cellIndexOf(double3 position, const DeviceGrid& grid) {
    const double inverseCellWidth = double(grid.invCellWidth);
    const int x = position.x <= double(grid.gridMin.x)
        ? 0 : int((position.x - double(grid.gridMin.x)) * inverseCellWidth);
    const int y = position.y <= double(grid.gridMin.y)
        ? 0 : int((position.y - double(grid.gridMin.y)) * inverseCellWidth);
    const int z = position.z <= double(grid.gridMin.z)
        ? 0 : int((position.z - double(grid.gridMin.z)) * inverseCellWidth);
    return make_int3(clampCellCoordinate(x, grid.gridDim.x),
                     clampCellCoordinate(y, grid.gridDim.y),
                     clampCellCoordinate(z, grid.gridDim.z));
}

__host__ __device__ inline uint32_t linearCell(int x, int y, int z,
                                                const DeviceGrid& grid) {
    return uint32_t(z) * uint32_t(grid.dimXY) +
           uint32_t(y) * uint32_t(grid.gridDim.x) + uint32_t(x);
}

template<typename T>
__host__ __device__ inline T knnMin(T a, T b) { return (a < b) ? a : b; }

template<typename T>
__host__ __device__ inline T knnMax(T a, T b) { return (a > b) ? a : b; }

template<typename TVisitor>
__host__ __device__ inline void visitKnnCell(
    const DeviceKnn& knn, int3 queryCell, int dx, int dy, int dz,
    TVisitor& visitor) {
    const int cellX = queryCell.x + dx;
    const int cellY = queryCell.y + dy;
    const int cellZ = queryCell.z + dz;
    if (cellX < 0 || cellX >= knn.grid.gridDim.x ||
        cellY < 0 || cellY >= knn.grid.gridDim.y ||
        cellZ < 0 || cellZ >= knn.grid.gridDim.z) return;
    const uint32_t cell = linearCell(cellX, cellY, cellZ, knn.grid);
    const uint32_t begin = knnMin(knn.cellStart[cell], knn.seedCount);
    const uint32_t end = knnMin(knnMax(knn.cellStart[cell + 1], begin), knn.seedCount);
    for (uint32_t index = begin; index < end; ++index) visitor.visit(knn.bucketEntries[index]);
}

template<typename TVisitor>
__host__ __device__ inline void visitKnnShell(
    const DeviceKnn& knn, int3 queryCell, int ring, TVisitor& visitor) {
    if (ring == 0) {
        visitKnnCell(knn, queryCell, 0, 0, 0, visitor);
        return;
    }
    for (int y = -ring; y <= ring; ++y) {
        for (int x = -ring; x <= ring; ++x) {
            visitKnnCell(knn, queryCell, x, y, -ring, visitor);
            visitKnnCell(knn, queryCell, x, y, ring, visitor);
        }
    }
    for (int z = -ring + 1; z < ring; ++z) {
        for (int x = -ring; x <= ring; ++x) {
            visitKnnCell(knn, queryCell, x, -ring, z, visitor);
            visitKnnCell(knn, queryCell, x, ring, z, visitor);
        }
    }
    for (int z = -ring + 1; z < ring; ++z) {
        for (int y = -ring + 1; y < ring; ++y) {
            visitKnnCell(knn, queryCell, -ring, y, z, visitor);
            visitKnnCell(knn, queryCell, ring, y, z, visitor);
        }
    }
}

template<typename TVisitor>
__host__ __device__ inline void traverseKnnCells(const DeviceKnn& knn, double3 queryPoint, TVisitor&& visitor) {
    const int3 queryCell = cellIndexOf(queryPoint, knn.grid);
    const int maximumRing = knnMax(knnMax(knn.grid.gridDim.x,
                                         knn.grid.gridDim.y),
                                  knn.grid.gridDim.z);
    for (int ring = 0; ring < maximumRing; ++ring) {
        double lowerBound = 0.0;
        if (ring > 0) {
            const double cellWidth = nextafter(1.0 / double(knn.grid.invCellWidth), 0.0);
            const double separation = knnMax(0.0, nextafter((double(ring) - 1.0) * cellWidth, 0.0));
            lowerBound = separation > 0.0 ? nextafter(separation * separation, 0.0) : 0.0;
        }
        if (!visitor.shouldContinue(lowerBound)) break;
        visitKnnShell(knn, queryCell, ring, visitor);
    }
}

__device__ inline uint32_t nearestSeed(double3 point, const DeviceKnn& knn) {
    uint32_t bestSeed = InvalidNeighborId;
    double bestDistanceSq = 1e30;
    struct NearestVisitor {
        double3 query;
        uint32_t& bestSeed;
        double& bestDistanceSq;
        __device__ bool shouldContinue(double cellLowerBoundDistSq) const {
            return bestDistanceSq >= cellLowerBoundDistSq;
        }
        __device__ void visit(const BucketEntry& entry) {
            if (entry.id >= 0xffffffffu) return;
            const double dx = query.x - double(entry.position.x);
            const double dy = query.y - double(entry.position.y);
            const double dz = query.z - double(entry.position.z);
            const double distanceSq = dx * dx + dy * dy + dz * dz;
            if (distanceSq < bestDistanceSq ||
                (distanceSq == bestDistanceSq && entry.id < bestSeed)) {
                bestDistanceSq = distanceSq;
                bestSeed = entry.id;
            }
        }
    } visitor{point, bestSeed, bestDistanceSq};
    traverseKnnCells(knn, point, visitor);
    return bestSeed;
}

__global__ void knnKernel(DeviceKnn knn, uint32_t* neighbors, double* distanceHeap,
                          uint32_t k, uint32_t* searchFailure,
                          uint32_t queryCount, uint32_t queryBase);

} // namespace voronoi
