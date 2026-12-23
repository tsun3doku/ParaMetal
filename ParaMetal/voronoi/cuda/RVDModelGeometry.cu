#include "RVDModelGeometry.cuh"

#include "../../cuda/CudaCheck.cuh"
#include "../../cuda/CudaMath.cuh"
#include "../../cuda/VoxelGrid.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>

namespace voronoi::cudaGeometry {

using cudaMath::min3;
using cudaMath::max3;

static constexpr float RVDVoxelScale = 990.222f;
static constexpr float RVDVoxelBias = 4.998f;

namespace {

constexpr uint32_t BlockSize = 256;
using BlockReduce = cub::BlockReduce<float, BlockSize>;

__device__ inline uint32_t expandBits(uint32_t v) {
  v = (v * 0x00010001u) & 0xFF0000FFu;
  v = (v * 0x00000101u) & 0x0F00F00Fu;
  v = (v * 0x00000011u) & 0xC30C30C3u;
  v = (v * 0x00000005u) & 0x49249249u;
  return v;
}

__device__ inline uint32_t morton3D(float3 p, float3 bMin, float3 bInvExt) {
  const float x = fminf(fmaxf((p.x - bMin.x) * bInvExt.x, 0.0f), 1.0f);
  const float y = fminf(fmaxf((p.y - bMin.y) * bInvExt.y, 0.0f), 1.0f);
  const float z = fminf(fmaxf((p.z - bMin.z) * bInvExt.z, 0.0f), 1.0f);

  const uint32_t ix = min(max(int(x * 1023.0f), 0), 1023);
  const uint32_t iy = min(max(int(y * 1023.0f), 0), 1023);
  const uint32_t iz = min(max(int(z * 1023.0f), 0), 1023);

  return (expandBits(ix) << 2) | (expandBits(iy) << 1) | expandBits(iz);
}

__device__ float atomicMinFloat(float* address, float value) {
  int* bits = reinterpret_cast<int*>(address);
  int old = *bits;
  while (value < __int_as_float(old)) {
    const int assumed = old;
    old = atomicCAS(bits, assumed, __float_as_int(value));
    if (old == assumed) break;
  }
  return __int_as_float(old);
}

__device__ float atomicMaxFloat(float* address, float value) {
  int* bits = reinterpret_cast<int*>(address);
  int old = *bits;
  while (value > __int_as_float(old)) {
    const int assumed = old;
    old = atomicCAS(bits, assumed, __float_as_int(value));
    if (old == assumed) break;
  }
  return __int_as_float(old);
}

__global__ void computeCentroidBoundsKernel(
    const DeviceTriangle* triangles,
    uint32_t count,
    float3* outMin,
    float3* outMax) {
  float3 bMin = make_float3(1e30f, 1e30f, 1e30f);
  float3 bMax = make_float3(-1e30f, -1e30f, -1e30f);

  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
    const DeviceTriangle tri = triangles[i];
    const float3 c = make_float3(
        (tri.v0.x + tri.v1.x + tri.v2.x) * (1.0f / 3.0f),
        (tri.v0.y + tri.v1.y + tri.v2.y) * (1.0f / 3.0f),
        (tri.v0.z + tri.v1.z + tri.v2.z) * (1.0f / 3.0f));
    bMin = min3(bMin, c);
    bMax = max3(bMax, c);
  }

  __shared__ typename BlockReduce::TempStorage temp;
  const float minX = BlockReduce(temp).Reduce(bMin.x, cub::Min()); __syncthreads();
  const float minY = BlockReduce(temp).Reduce(bMin.y, cub::Min()); __syncthreads();
  const float minZ = BlockReduce(temp).Reduce(bMin.z, cub::Min()); __syncthreads();
  const float maxX = BlockReduce(temp).Reduce(bMax.x, cub::Max()); __syncthreads();
  const float maxY = BlockReduce(temp).Reduce(bMax.y, cub::Max()); __syncthreads();
  const float maxZ = BlockReduce(temp).Reduce(bMax.z, cub::Max()); __syncthreads();

  if (threadIdx.x == 0) {
    atomicMinFloat(&outMin->x, minX);
    atomicMinFloat(&outMin->y, minY);
    atomicMinFloat(&outMin->z, minZ);

    atomicMaxFloat(&outMax->x, maxX);
    atomicMaxFloat(&outMax->y, maxY);
    atomicMaxFloat(&outMax->z, maxZ);
  }
}

__global__ void computeMortonKeysKernel(
    const DeviceTriangle* triangles,
    uint32_t count,
    float3 bMin,
    float3 bInvExt,
    uint64_t* outKeys) {
  const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;

  const DeviceTriangle tri = triangles[idx];
  const float3 c = make_float3(
      (tri.v0.x + tri.v1.x + tri.v2.x) * (1.0f / 3.0f),
      (tri.v0.y + tri.v1.y + tri.v2.y) * (1.0f / 3.0f),
      (tri.v0.z + tri.v1.z + tri.v2.z) * (1.0f / 3.0f));

  const uint32_t m = morton3D(c, bMin, bInvExt);
  outKeys[idx] = (uint64_t(m) << 32) | uint64_t(idx);
}

__device__ inline int commonPrefix(const uint64_t* keys, int count, int a, int b) {
  if (b < 0 || b >= count) return -1;
  return __clzll(keys[a] ^ keys[b]);
}

__device__ inline int findSplit(const uint64_t* keys, int first, int last) {
  const uint64_t firstKey = keys[first];
  const uint64_t lastKey = keys[last];
  const int common = __clzll(firstKey ^ lastKey);

  int split = first;
  int step = last - first;
  do {
    step = (step + 1) >> 1;
    const int candidate = split + step;
    if (candidate < last) {
      const int prefix = __clzll(firstKey ^ keys[candidate]);
      if (prefix > common) {
        split = candidate;
      }
    }
  } while (step > 1);

  return split;
}

__global__ void generateHierarchyKernel(
    const uint64_t* sortedKeys,
    uint32_t count,
    TriangleBvhNode* nodes,
    uint32_t* nodeParents) {
  const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= int(count) - 1) return;

  const int deltaNext = commonPrefix(sortedKeys, int(count), i, i + 1);
  const int deltaPrev = commonPrefix(sortedKeys, int(count), i, i - 1);
  const int direction = deltaNext >= deltaPrev ? 1 : -1;
  const int deltaMin = commonPrefix(sortedKeys, int(count), i, i - direction);

  int lMax = 2;
  while (commonPrefix(sortedKeys, int(count), i, i + lMax * direction) > deltaMin) {
    lMax <<= 1;
  }

  int length = 0;
  for (int step = lMax >> 1; step > 0; step >>= 1) {
    if (commonPrefix(sortedKeys, int(count), i, i + (length + step) * direction) > deltaMin) {
      length += step;
    }
  }

  const int j = i + length * direction;
  const int first = min(i, j);
  const int last = max(i, j);
  const int split = findSplit(sortedKeys, first, last);

  const uint32_t leafBase = count - 1;
  const uint32_t leftChild = (split == first) ? (leafBase + uint32_t(split)) : uint32_t(split);
  const uint32_t rightChild = (split + 1 == last) ? (leafBase + uint32_t(split + 1)) : uint32_t(split + 1);

  nodes[i].left = leftChild;
  nodes[i].right = rightChild;
  nodeParents[leftChild] = uint32_t(i);
  nodeParents[rightChild] = uint32_t(i);
}

__global__ void initLeavesAndPropagateAabbKernel(
    const DeviceTriangle* triangles,
    const uint64_t* sortedKeys,
    uint32_t count,
    TriangleBvhNode* nodes,
    const uint32_t* nodeParents,
    int* nodeFlags) {
  const uint32_t leafIdx = blockIdx.x * blockDim.x + threadIdx.x;
  if (leafIdx >= count) return;

  const uint32_t triId = uint32_t(sortedKeys[leafIdx]);
  const DeviceTriangle tri = triangles[triId];
  const float3 a = make_float3(tri.v0.x, tri.v0.y, tri.v0.z);
  const float3 b = make_float3(tri.v1.x, tri.v1.y, tri.v1.z);
  const float3 c = make_float3(tri.v2.x, tri.v2.y, tri.v2.z);

  const uint32_t nodeIdx = (count - 1) + leafIdx;
  nodes[nodeIdx].minimum = min3(a, min3(b, c));
  nodes[nodeIdx].maximum = max3(a, max3(b, c));
  nodes[nodeIdx].left = triId | LeafBit;
  nodes[nodeIdx].right = InvalidNodeId;

  uint32_t current = nodeParents[nodeIdx];
  while (current != InvalidNodeId) {
    __threadfence();
    const int previous = atomicAdd(&nodeFlags[current], 1);
    if (previous == 0) break;

    const uint32_t left = nodes[current].leftChild();
    const uint32_t right = nodes[current].rightChild();
    nodes[current].minimum = min3(nodes[left].minimum, nodes[right].minimum);
    nodes[current].maximum = max3(nodes[left].maximum, nodes[right].maximum);
    current = nodeParents[current];
  }
}

__global__ void initSingleLeafKernel(
    const DeviceTriangle* triangles,
    TriangleBvhNode* nodes,
    uint32_t* parents) {
  const DeviceTriangle tri = triangles[0];
  const float3 a = make_float3(tri.v0.x, tri.v0.y, tri.v0.z);
  const float3 b = make_float3(tri.v1.x, tri.v1.y, tri.v1.z);
  const float3 c = make_float3(tri.v2.x, tri.v2.y, tri.v2.z);

  nodes[0].minimum = min3(a, min3(b, c));
  nodes[0].maximum = max3(a, max3(b, c));
  nodes[0].left = 0u | LeafBit;
  nodes[0].right = InvalidNodeId;
  parents[0] = InvalidNodeId;
}

__global__ void expandTrianglesKernel(
    const float3* positions,
    uint32_t vertexCount,
    const uint32_t* indices,
    uint32_t triangleCount,
    DeviceTriangle* triangles,
    uint3* triangleVertexIds) {
  const uint32_t triangle = blockIdx.x * blockDim.x + threadIdx.x;
  if (triangle >= triangleCount) return;

  const uint32_t i0 = indices[triangle * 3 + 0];
  const uint32_t i1 = indices[triangle * 3 + 1];
  const uint32_t i2 = indices[triangle * 3 + 2];
  if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount) {
    triangles[triangle] = DeviceTriangle{};
    triangleVertexIds[triangle] = make_uint3(InvalidId, InvalidId, InvalidId);
    return;
  }

  const float3 p0 = positions[i0];
  const float3 p1 = positions[i1];
  const float3 p2 = positions[i2];
  triangles[triangle] = DeviceTriangle{
      make_float4(p0.x, p0.y, p0.z, 0.0f),
      make_float4(p1.x, p1.y, p1.z, 0.0f),
      make_float4(p2.x, p2.y, p2.z, 0.0f)};
  triangleVertexIds[triangle] = make_uint3(i0, i1, i2);
}

bool computePositionBounds(
    const std::vector<glm::vec3>& positions,
    glm::vec3& boundsMin,
    glm::vec3& boundsMax) {
  boundsMin = glm::vec3(std::numeric_limits<float>::max());
  boundsMax = glm::vec3(-std::numeric_limits<float>::max());
  for (const glm::vec3& position : positions) {
    boundsMin = glm::min(boundsMin, position);
    boundsMax = glm::max(boundsMax, position);
  }
  return boundsMin.x <= boundsMax.x &&
         boundsMin.y <= boundsMax.y &&
         boundsMin.z <= boundsMax.z;
}

} // namespace

void TriangleBvh::reset() {
  nodes.reset();
  root = InvalidNodeId;
}

bool TriangleBvh::valid() const {
  return root != InvalidNodeId && nodes.size() > 0;
}

DeviceVoxelGrid makeRVDVoxelGrid(
    const glm::vec3& meshMin,
    const glm::vec3& meshMax,
    uint32_t voxelResolution) {
  DeviceVoxelGrid grid{};
  grid.scale = 0.0f;
  grid.voxelSize = 0.0f;
  grid.gridDim = make_int3(0, 0, 0);
  const glm::vec3 extent = meshMax - meshMin;
  const float maxExtent = std::max(std::max(extent.x, extent.y), extent.z);
  if (!(maxExtent > 0.0f) || !std::isfinite(maxExtent) || voxelResolution == 0) {
    return grid;
  }

  grid.scale = RVDVoxelScale / maxExtent;
  grid.voxelSize = CanonicalDomainSize / float(voxelResolution);
  grid.gridMin = make_float3(
      meshMin.x - RVDVoxelBias / grid.scale,
      meshMin.y - RVDVoxelBias / grid.scale,
      meshMin.z - RVDVoxelBias / grid.scale);
  grid.gridDim = make_int3(
      int(voxelResolution), int(voxelResolution), int(voxelResolution));
  return grid;
}

static bool buildTriangleBvh(
    const cudaUtils::CudaBuffer<DeviceTriangle>& triangles,
    TriangleBvh& bvh,
    cudaStream_t stream) {
  bvh.reset();
  const size_t triangleCount = triangles.size();
  if (triangleCount == 0) return true;
  if (triangleCount >= LeafBit) return false;

  const uint32_t count = uint32_t(triangleCount);

  if (count == 1) {
    if (!bvh.nodes.allocate(1)) return false;
    cudaUtils::CudaBuffer<uint32_t> devNodeParents;
    if (!devNodeParents.allocate(1)) return false;
    initSingleLeafKernel<<<1, 1, 0, stream>>>(
        triangles.get(), bvh.nodes.get(), devNodeParents.get());
    bvh.root = 0;
    return cudaGetLastError() == cudaSuccess;
  }

  const uint32_t totalNodes = 2 * count - 1;
  if (!bvh.nodes.allocate(totalNodes)) return false;

  cudaUtils::CudaBuffer<float3> devBounds;
  if (!devBounds.allocate(2)) return false;
  const float3 initMin = make_float3(1e30f, 1e30f, 1e30f);
  const float3 initMax = make_float3(-1e30f, -1e30f, -1e30f);
  if (cudaMemcpyAsync(devBounds.get(), &initMin, sizeof(float3), cudaMemcpyHostToDevice, stream) != cudaSuccess ||
      cudaMemcpyAsync(devBounds.get() + 1, &initMax, sizeof(float3), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
    return false;
  }

  const uint32_t gridBounds = min((count + BlockSize - 1) / BlockSize, 64u);
  computeCentroidBoundsKernel<<<gridBounds, BlockSize, 0, stream>>>(
      triangles.get(), count, devBounds.get(), devBounds.get() + 1);

  float3 hBounds[2];
  if (cudaMemcpyAsync(hBounds, devBounds.get(), 2 * sizeof(float3), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess) {
    return false;
  }

  const float3 bMin = hBounds[0];
  const float3 extent = make_float3(
      hBounds[1].x - hBounds[0].x,
      hBounds[1].y - hBounds[0].y,
      hBounds[1].z - hBounds[0].z);

  const float3 bInvExt = make_float3(
      extent.x > 0.0f ? 1.0f / extent.x : 0.0f,
      extent.y > 0.0f ? 1.0f / extent.y : 0.0f,
      extent.z > 0.0f ? 1.0f / extent.z : 0.0f);

  cudaUtils::CudaBuffer<uint64_t> devKeysIn;
  cudaUtils::CudaBuffer<uint64_t> devKeysOut;
  if (!devKeysIn.allocate(count) || !devKeysOut.allocate(count)) return false;

  const uint32_t grid = (count + BlockSize - 1) / BlockSize;
  computeMortonKeysKernel<<<grid, BlockSize, 0, stream>>>(
      triangles.get(), count, bMin, bInvExt, devKeysIn.get());

  size_t tempStorageBytes = 0;
  if (cub::DeviceRadixSort::SortKeys(
          nullptr, tempStorageBytes,
          devKeysIn.get(), devKeysOut.get(),
          int(count), 0, 64, stream) != cudaSuccess) return false;

  cudaUtils::CudaBuffer<uint8_t> devTempStorage;
  if (!devTempStorage.allocate(tempStorageBytes)) return false;

  if (cub::DeviceRadixSort::SortKeys(
          devTempStorage.get(), tempStorageBytes,
          devKeysIn.get(), devKeysOut.get(),
          int(count), 0, 64, stream) != cudaSuccess) return false;

  cudaUtils::CudaBuffer<uint32_t> devNodeParents;
  cudaUtils::CudaBuffer<int> devNodeFlags;
  if (!devNodeParents.allocate(totalNodes) || !devNodeFlags.allocate(count - 1)) return false;
  if (cudaMemsetAsync(devNodeParents.get(), 0xFF, totalNodes * sizeof(uint32_t), stream) != cudaSuccess ||
      cudaMemsetAsync(devNodeFlags.get(), 0, (count - 1) * sizeof(int), stream) != cudaSuccess) return false;

  const uint32_t gridInternal = (count - 1 + BlockSize - 1) / BlockSize;
  generateHierarchyKernel<<<gridInternal, BlockSize, 0, stream>>>(
      devKeysOut.get(), count, bvh.nodes.get(), devNodeParents.get());

  initLeavesAndPropagateAabbKernel<<<grid, BlockSize, 0, stream>>>(
      triangles.get(), devKeysOut.get(), count, bvh.nodes.get(), devNodeParents.get(), devNodeFlags.get());

  bvh.root = 0;
  return cudaGetLastError() == cudaSuccess;
}

void DeviceModelGeometry::reset() {
  triangles.reset();
  triangleVertexIds.reset();
  voxelTriangleIds.reset();
  voxelOffsets.reset();
  bvh.reset();
  faceTriangleIds.reset();
  vertexTriangleOffsets.reset();
  vertexTriangleIds.reset();
  edgeVertexA.reset();
  edgeVertexB.reset();
  edgeTriangleOffsets.reset();
  edgeTriangleIds.reset();
  faceCount = 0;
  vertexCount = 0;
  edgeCount = 0;
  intrinsicSurfacePositions.reset();
  intrinsicLocationTypes.reset();
  intrinsicElementIds.reset();
  intrinsicBaryCoords.reset();
  intrinsicVertexCount = 0;
  voxelGrid = {};
  runtimeModelId = 0;
  boundsMin = make_float3(0.0f, 0.0f, 0.0f);
  boundsMax = make_float3(0.0f, 0.0f, 0.0f);
}

size_t DeviceModelGeometry::voxelCellCount() const {
  return size_t(voxelGrid.gridDim.x) * size_t(voxelGrid.gridDim.y) *
         size_t(voxelGrid.gridDim.z);
}

bool DeviceModelGeometry::valid() const {
  return triangles.size() != 0 &&
         triangleVertexIds.size() == triangles.size() &&
         voxelOffsets.size() == voxelCellCount() + 1 &&
         voxelGrid.gridDim.x > 0 && voxelGrid.gridDim.y > 0 &&
         voxelGrid.gridDim.z > 0 &&
         voxelGrid.scale > 0.0f &&
         bvh.valid();
}

DeviceModelGeometryView DeviceModelGeometry::view() const {
  DeviceModelGeometryView v{};
  v.triangles = triangles.get();
  v.triangleCount = uint32_t(triangles.size());
  v.triangleVertexIds = triangleVertexIds.get();
  v.nodes = bvh.nodes.get();
  v.root = bvh.root;
  v.runtimeModelId = runtimeModelId;
  v.boundsMin = boundsMin;
  v.boundsMax = boundsMax;
  return v;
}

bool uploadSourceLookup(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& indices,
    DeviceModelGeometry& geometry,
    cudaStream_t stream) {
  const uint32_t vertexCount = uint32_t(positions.size());
  const uint32_t triangleCount = uint32_t(indices.size() / 3u);

  std::vector<uint32_t> faceTriangleIds;
  faceTriangleIds.reserve(triangleCount);
  std::vector<uint32_t> vertexTriangleCounts(vertexCount, 0u);

  struct EdgeRecord {
    uint32_t a = 0;
    uint32_t b = 0;
  };
  std::unordered_map<uint64_t, uint32_t> edgeMap;
  edgeMap.reserve(size_t(triangleCount) * 2u);
  std::vector<EdgeRecord> edgeRecords;
  edgeRecords.reserve(size_t(triangleCount) * 2u);
  std::vector<uint32_t> edgeTriangleCounts;

  const auto recordEdge = [&](uint32_t a, uint32_t b, bool countOnly, uint32_t triangle) -> uint32_t {
    const uint32_t lo = std::min(a, b);
    const uint32_t hi = std::max(a, b);
    const uint64_t key = (uint64_t(lo) << 32u) | uint64_t(hi);
    if (!countOnly) {
      auto it = edgeMap.find(key);
      if (it != edgeMap.end()) return it->second;
      const uint32_t id = uint32_t(edgeRecords.size());
      edgeMap.emplace(key, id);
      edgeRecords.push_back(EdgeRecord{a, b});
      edgeTriangleCounts.push_back(0u);
      return id;
    }
    const auto it = edgeMap.find(key);
    if (it == edgeMap.end()) return InvalidId;
    (void)triangle;
    ++edgeTriangleCounts[it->second];
    return it->second;
  };

  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount ||
        i0 == i1 || i1 == i2 || i2 == i0) {
      continue;
    }
    faceTriangleIds.push_back(t);
    ++vertexTriangleCounts[i0];
    ++vertexTriangleCounts[i1];
    ++vertexTriangleCounts[i2];
    recordEdge(i0, i1, false, t);
    recordEdge(i1, i2, false, t);
    recordEdge(i2, i0, false, t);
  }

  std::vector<uint32_t> vertexTriangleOffsets(size_t(vertexCount) + 1u, 0u);
  for (uint32_t v = 0u; v < vertexCount; ++v) {
    vertexTriangleOffsets[v + 1u] = vertexTriangleOffsets[v] + vertexTriangleCounts[v];
  }
  std::vector<uint32_t> vertexTriangleIds(vertexTriangleOffsets.back());
  std::vector<uint32_t> vertexCursor = vertexTriangleOffsets;
  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount ||
        i0 == i1 || i1 == i2 || i2 == i0) {
      continue;
    }
    vertexTriangleIds[vertexCursor[i0]++] = t;
    vertexTriangleIds[vertexCursor[i1]++] = t;
    vertexTriangleIds[vertexCursor[i2]++] = t;
  }

  const uint32_t edgeCount = uint32_t(edgeRecords.size());
  std::vector<uint32_t> edgeVertexA(edgeCount);
  std::vector<uint32_t> edgeVertexB(edgeCount);
  for (uint32_t e = 0u; e < edgeCount; ++e) {
    edgeVertexA[e] = edgeRecords[e].a;
    edgeVertexB[e] = edgeRecords[e].b;
  }
  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount ||
        i0 == i1 || i1 == i2 || i2 == i0) {
      continue;
    }
    recordEdge(i0, i1, true, t);
    recordEdge(i1, i2, true, t);
    recordEdge(i2, i0, true, t);
  }
  std::vector<uint32_t> edgeTriangleOffsets(size_t(edgeCount) + 1u, 0u);
  for (uint32_t e = 0u; e < edgeCount; ++e) {
    edgeTriangleOffsets[e + 1u] = edgeTriangleOffsets[e] + edgeTriangleCounts[e];
  }
  std::vector<uint32_t> edgeTriangleIds(edgeTriangleOffsets.back());
  std::vector<uint32_t> edgeCursor = edgeTriangleOffsets;
  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    if (i0 >= vertexCount || i1 >= vertexCount || i2 >= vertexCount ||
        i0 == i1 || i1 == i2 || i2 == i0) {
      continue;
    }
    const auto appendEdgeTriangle = [&](uint32_t a, uint32_t b) {
      const uint32_t lo = std::min(a, b);
      const uint32_t hi = std::max(a, b);
      const uint64_t key = (uint64_t(lo) << 32u) | uint64_t(hi);
      const auto it = edgeMap.find(key);
      if (it == edgeMap.end()) return;
      edgeTriangleIds[edgeCursor[it->second]++] = t;
    };
    appendEdgeTriangle(i0, i1);
    appendEdgeTriangle(i1, i2);
    appendEdgeTriangle(i2, i0);
  }

  geometry.faceCount = uint32_t(faceTriangleIds.size());
  geometry.vertexCount = vertexCount;
  geometry.edgeCount = edgeCount;
  if (!geometry.faceTriangleIds.allocate(faceTriangleIds.size()) ||
      !geometry.vertexTriangleOffsets.allocate(vertexTriangleOffsets.size()) ||
      !geometry.vertexTriangleIds.allocate(vertexTriangleIds.size()) ||
      !geometry.edgeVertexA.allocate(edgeVertexA.size()) ||
      !geometry.edgeVertexB.allocate(edgeVertexB.size()) ||
      !geometry.edgeTriangleOffsets.allocate(edgeTriangleOffsets.size()) ||
      !geometry.edgeTriangleIds.allocate(edgeTriangleIds.size())) {
    return false;
  }
  return geometry.faceTriangleIds.uploadAsync(faceTriangleIds.data(), faceTriangleIds.size(), stream) &&
         geometry.vertexTriangleOffsets.uploadAsync(vertexTriangleOffsets.data(), vertexTriangleOffsets.size(), stream) &&
         geometry.vertexTriangleIds.uploadAsync(vertexTriangleIds.data(), vertexTriangleIds.size(), stream) &&
         geometry.edgeVertexA.uploadAsync(edgeVertexA.data(), edgeVertexA.size(), stream) &&
         geometry.edgeVertexB.uploadAsync(edgeVertexB.data(), edgeVertexB.size(), stream) &&
         geometry.edgeTriangleOffsets.uploadAsync(edgeTriangleOffsets.data(), edgeTriangleOffsets.size(), stream) &&
         geometry.edgeTriangleIds.uploadAsync(edgeTriangleIds.data(), edgeTriangleIds.size(), stream);
}

bool uploadIntrinsicSurfaceGeometry(
    const ModelGeometry& source,
    DeviceModelGeometry& geometry,
    cudaStream_t stream) {
  geometry.intrinsicVertexCount = 0u;
  if (source.intrinsicSurfacePositions == nullptr &&
      source.intrinsicLocationTypes == nullptr &&
      source.intrinsicElementIds == nullptr &&
      source.intrinsicBaryCoords == nullptr) {
    return true;
  }
  if (source.intrinsicSurfacePositions == nullptr ||
      source.intrinsicLocationTypes == nullptr ||
      source.intrinsicElementIds == nullptr ||
      source.intrinsicBaryCoords == nullptr) {
    return false;
  }
  const size_t count = source.intrinsicSurfacePositions->size();
  if (source.intrinsicLocationTypes->size() != count ||
      source.intrinsicElementIds->size() != count ||
      source.intrinsicBaryCoords->size() != count ||
      count > size_t(UINT32_MAX)) {
    return false;
  }
  geometry.intrinsicVertexCount = uint32_t(count);
  if (count == 0u) return true;
  return geometry.intrinsicSurfacePositions.allocate(count) &&
         geometry.intrinsicLocationTypes.allocate(count) &&
         geometry.intrinsicElementIds.allocate(count) &&
         geometry.intrinsicBaryCoords.allocate(count) &&
         geometry.intrinsicSurfacePositions.uploadAsync(source.intrinsicSurfacePositions->data(), count, stream) &&
         geometry.intrinsicLocationTypes.uploadAsync(source.intrinsicLocationTypes->data(), count, stream) &&
         geometry.intrinsicElementIds.uploadAsync(source.intrinsicElementIds->data(), count, stream) &&
         geometry.intrinsicBaryCoords.uploadAsync(source.intrinsicBaryCoords->data(), count, stream);
}

bool uploadModelGeometry(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& indices,
    uint32_t runtimeModelId,
    uint32_t voxelResolution,
    DeviceModelGeometry& geometry,
    cudaStream_t stream) {
  geometry.reset();
  geometry.runtimeModelId = runtimeModelId;

  if (positions.empty() || indices.empty() || indices.size() % 3 != 0 || voxelResolution == 0) {
    return false;
  }

  const size_t triangleCount64 = indices.size() / 3;
  if (triangleCount64 > size_t(UINT32_MAX)) return false;
  const uint32_t triangleCount = static_cast<uint32_t>(triangleCount64);
  for (uint32_t index : indices) {
    if (size_t(index) >= positions.size()) return false;
  }

  glm::vec3 boundsMin;
  glm::vec3 boundsMax;
  if (!computePositionBounds(positions, boundsMin, boundsMax)) return false;

  static_assert(sizeof(glm::vec3) == sizeof(float3));
  cudaUtils::CudaBuffer<float3> devPositions;
  cudaUtils::CudaBuffer<uint32_t> devIndices;
  if (!devPositions.allocate(positions.size()) ||
      !devIndices.allocate(indices.size()) ||
      !devPositions.uploadAsync(
          reinterpret_cast<const float3*>(positions.data()),
          positions.size(), stream) ||
      !devIndices.uploadAsync(indices.data(), indices.size(), stream)) {
    return false;
  }

  if (!geometry.triangles.allocate(triangleCount) ||
      !geometry.triangleVertexIds.allocate(triangleCount)) return false;
  const uint32_t blocks = (triangleCount + BlockSize - 1) / BlockSize;
  expandTrianglesKernel<<<blocks, BlockSize, 0, stream>>>(
      devPositions.get(),
      static_cast<uint32_t>(positions.size()),
      devIndices.get(),
      triangleCount,
      geometry.triangles.get(),
      geometry.triangleVertexIds.get());
  if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch expandTrianglesKernel")) {
    geometry.reset();
    return false;
  }

  geometry.voxelGrid = makeRVDVoxelGrid(boundsMin, boundsMax, voxelResolution);
  if (!(geometry.voxelGrid.scale > 0.0f) || !(geometry.voxelGrid.voxelSize > 0.0f)) {
    geometry.reset();
    return false;
  }

  if (!::cudaGeometry::buildTriangleVoxelGrid(
          geometry.triangles.get(),
          triangleCount,
          geometry.voxelGrid,
          geometry.voxelOffsets,
          geometry.voxelTriangleIds,
          stream)) {
    geometry.reset();
    return false;
  }

  geometry.boundsMin = make_float3(boundsMin.x, boundsMin.y, boundsMin.z);
  geometry.boundsMax = make_float3(boundsMax.x, boundsMax.y, boundsMax.z);

  if (!buildTriangleBvh(geometry.triangles, geometry.bvh, stream)) {
    geometry.reset();
    return false;
  }
  if (!uploadSourceLookup(positions, indices, geometry, stream)) {
    geometry.reset();
    return false;
  }
  return true;
}

bool uploadGeometries(
    const RVDInput& input,
    std::vector<DeviceModelGeometry>& geometries,
    cudaStream_t stream) {
  geometries.clear();
  if (input.geometries == nullptr || input.geometries->empty()) return true;

  geometries.resize(input.geometries->size());
  for (size_t i = 0; i < input.geometries->size(); ++i) {
    const ModelGeometry &source = (*input.geometries)[i];
    if (source.positions == nullptr || source.indices == nullptr ||
        !uploadModelGeometry(
            *source.positions,
            *source.indices,
            source.runtimeModelId,
            source.voxelResolution,
            geometries[i],
            stream) ||
        !uploadIntrinsicSurfaceGeometry(source, geometries[i], stream)) {
      std::cerr << "[RVD] failed to upload geometry model="
                << source.runtimeModelId << std::endl;
      return false;
    }
  }

  return true;
}

} // namespace voronoi::cudaGeometry
