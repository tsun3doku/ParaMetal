#include "RVDModelGeometry.cuh"

#include "../../cuda/CudaCheck.cuh"
#include "../../cuda/CudaMath.cuh"
#include "../../cuda/VoxelGrid.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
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

constexpr uint32_t GeometryStatusNone = 0xffffffffu;
constexpr double GeometryDoubleEpsilon = 2.220446049250313e-16;

__host__ __device__ inline double3 validationSub3(double3 a, double3 b) {
  return make_double3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__host__ __device__ inline double3 validationAdd3(double3 a, double3 b) {
  return make_double3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__host__ __device__ inline double3 validationScale3(double3 a, double s) {
  return make_double3(a.x * s, a.y * s, a.z * s);
}

__host__ __device__ inline double3 validationCross3(double3 a, double3 b) {
  return make_double3(
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x);
}

__host__ __device__ inline double validationDot3(double3 a, double3 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ inline double validationLength3(double3 a) {
  return sqrt(validationDot3(a, a));
}

__host__ __device__ inline int orient2DSign(
    double ax, double ay,
    double bx, double by,
    double cx, double cy) {
  const double p0 = ax * by;
  const double p1 = bx * cy;
  const double p2 = cx * ay;
  const double p3 = ay * bx;
  const double p4 = by * cx;
  const double p5 = cy * ax;
  const double det = (p0 + p1 + p2) - (p3 + p4 + p5);
  const double permanent =
      fabs(p0) + fabs(p1) + fabs(p2) + fabs(p3) + fabs(p4) + fabs(p5);
  const double bound = 64.0 * GeometryDoubleEpsilon * permanent;
  if (det > bound) return 1;
  if (det < -bound) return -1;
  return cudaRobust::det3x3ExactSign(
      make_double3(ax, ay, 1.0),
      make_double3(bx, by, 1.0),
      make_double3(cx, cy, 1.0));
}

__host__ __device__ inline int orient3DSign(
    double3 a,
    double3 b,
    double3 c,
    double3 d) {
  const double4 pa = make_double4(a.x, a.y, a.z, 1.0);
  const double4 pb = make_double4(b.x, b.y, b.z, 1.0);
  const double4 pc = make_double4(c.x, c.y, c.z, 1.0);
  const double4 pd = make_double4(d.x, d.y, d.z, 1.0);
  const cudaRobust::PredicateResult filtered =
      cudaRobust::determinant4x4FilteredDouble(pa, pb, pc, pd);
  if (filtered.value > filtered.errorBound) return -1;
  if (filtered.value < -filtered.errorBound) return 1;
  return -cudaRobust::det4x4ExactSign(pa, pb, pc, pd);
}

__host__ inline double3 toValidationDouble(const glm::vec3& point) {
  return make_double3(double(point.x), double(point.y), double(point.z));
}

__host__ inline double maxAbsValidationCoordinate(double3 point) {
  return std::max(
      std::max(std::fabs(point.x), std::fabs(point.y)),
      std::fabs(point.z));
}

RVDGeometryStatus validateBasicSolidGeometry(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& indices) {
  if (positions.empty() || indices.empty() || indices.size() % 3u != 0u ||
      positions.size() > size_t(UINT32_MAX)) {
    return RVDGeometryStatus::InvalidIndex;
  }
  const size_t triangleCount = indices.size() / 3u;
  if (triangleCount > size_t(UINT32_MAX)) {
    return RVDGeometryStatus::InvalidIndex;
  }
  const size_t vertexCount = positions.size();
  for (uint32_t index : indices) {
    if (size_t(index) >= vertexCount) {
      return RVDGeometryStatus::InvalidIndex;
    }
  }
  for (const glm::vec3& point : positions) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
        !std::isfinite(point.z)) {
      return RVDGeometryStatus::NonFiniteVertex;
    }
  }

  for (size_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    if (i0 == i1 || i1 == i2 || i2 == i0) {
      return RVDGeometryStatus::DegenerateTriangle;
    }
    const double3 p0 = toValidationDouble(positions[i0]);
    const double3 p1 = toValidationDouble(positions[i1]);
    const double3 p2 = toValidationDouble(positions[i2]);
    const int xy = orient2DSign(p0.x, p0.y, p1.x, p1.y, p2.x, p2.y);
    const int xz = orient2DSign(p0.x, p0.z, p1.x, p1.z, p2.x, p2.z);
    const int yz = orient2DSign(p0.y, p0.z, p1.y, p1.z, p2.y, p2.z);
    if (xy == 0 && xz == 0 && yz == 0) {
      return RVDGeometryStatus::DegenerateTriangle;
    }
  }

  std::vector<std::array<uint32_t, 3>> triangleKeys(triangleCount);
  for (size_t t = 0u; t < triangleCount; ++t) {
    uint32_t a = indices[t * 3u];
    uint32_t b = indices[t * 3u + 1u];
    uint32_t c = indices[t * 3u + 2u];
    if (a > b) std::swap(a, b);
    if (b > c) std::swap(b, c);
    if (a > b) std::swap(a, b);
    triangleKeys[t] = {a, b, c};
  }
  std::sort(triangleKeys.begin(), triangleKeys.end());
  for (size_t t = 1u; t < triangleKeys.size(); ++t) {
    if (triangleKeys[t] == triangleKeys[t - 1u]) {
      return RVDGeometryStatus::DuplicateTriangle;
    }
  }
  return RVDGeometryStatus::Success;
}

struct ValidationDisjointSet {
  std::vector<uint32_t> parent;

  explicit ValidationDisjointSet(size_t count) : parent(count) {
    for (size_t i = 0u; i < count; ++i) {
      parent[i] = uint32_t(i);
    }
  }

  uint32_t find(uint32_t value) {
    uint32_t root = value;
    while (parent[root] != root) root = parent[root];
    while (parent[value] != root) {
      const uint32_t next = parent[value];
      parent[value] = root;
      value = next;
    }
    return root;
  }

  void unite(uint32_t a, uint32_t b) {
    a = find(a);
    b = find(b);
    if (a != b) parent[b] = a;
  }
};

struct SolidShellSamples {
  std::vector<double3> points;
  std::vector<int32_t> signs;
};

void buildSolidShellSamples(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& indices,
    SolidShellSamples& samples) {
  samples.points.clear();
  samples.signs.clear();

  const uint32_t vertexCount = uint32_t(positions.size());
  const uint32_t triangleCount = uint32_t(indices.size() / 3u);
  ValidationDisjointSet sets(vertexCount);
  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    sets.unite(i0, i1);
    sets.unite(i1, i2);
  }

  std::vector<int32_t> rootToShell(vertexCount, -1);
  std::vector<uint32_t> triangleShell(triangleCount, 0u);
  std::vector<double3> anchors;
  std::vector<double> volumes;
  std::vector<double> volumeCompensations;
  std::vector<double> absoluteVolumes;
  std::vector<uint32_t> sampleTriangles;
  std::vector<double> maximumCrossLengths;
  std::vector<double> minimumEdgeLengths;

  uint32_t shellCount = 0u;
  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t i0 = indices[t * 3u];
    const uint32_t root = sets.find(i0);
    int32_t shell = rootToShell[root];
    if (shell < 0) {
      shell = int32_t(shellCount++);
      rootToShell[root] = shell;
      anchors.push_back(toValidationDouble(positions[i0]));
      volumes.push_back(0.0);
      volumeCompensations.push_back(0.0);
      absoluteVolumes.push_back(0.0);
      sampleTriangles.push_back(0u);
      maximumCrossLengths.push_back(0.0);
      minimumEdgeLengths.push_back(std::numeric_limits<double>::max());
    }
    triangleShell[t] = uint32_t(shell);
  }

  for (uint32_t t = 0u; t < triangleCount; ++t) {
    const uint32_t shell = triangleShell[t];
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    const double3 p0 = toValidationDouble(positions[i0]);
    const double3 p1 = toValidationDouble(positions[i1]);
    const double3 p2 = toValidationDouble(positions[i2]);
    const double3 a = validationSub3(p0, anchors[shell]);
    const double3 b = validationSub3(p1, anchors[shell]);
    const double3 c = validationSub3(p2, anchors[shell]);
    const double term = validationDot3(a, validationCross3(b, c)) / 6.0;
    const double y = term - volumeCompensations[shell];
    const double next = volumes[shell] + y;
    volumeCompensations[shell] = (next - volumes[shell]) - y;
    volumes[shell] = next;
    absoluteVolumes[shell] += fabs(term);

    const double3 normal = validationCross3(
        validationSub3(p1, p0), validationSub3(p2, p0));
    const double normalLength = validationLength3(normal);
    if (normalLength > maximumCrossLengths[shell]) {
      maximumCrossLengths[shell] = normalLength;
      sampleTriangles[shell] = t;
    }

    const double edgeLength01 =
        validationLength3(validationSub3(p1, p0));
    const double edgeLength12 =
        validationLength3(validationSub3(p2, p1));
    const double edgeLength20 =
        validationLength3(validationSub3(p0, p2));
    if (edgeLength01 > 0.0) {
      minimumEdgeLengths[shell] =
          std::min(minimumEdgeLengths[shell], edgeLength01);
    }
    if (edgeLength12 > 0.0) {
      minimumEdgeLengths[shell] =
          std::min(minimumEdgeLengths[shell], edgeLength12);
    }
    if (edgeLength20 > 0.0) {
      minimumEdgeLengths[shell] =
          std::min(minimumEdgeLengths[shell], edgeLength20);
    }
  }

  samples.points.resize(shellCount);
  samples.signs.resize(shellCount);
  for (uint32_t shell = 0u; shell < shellCount; ++shell) {
    const double tolerance =
        64.0 * GeometryDoubleEpsilon * absoluteVolumes[shell] + 1.0e-30;
    const int32_t sign = volumes[shell] > tolerance
                             ? 1
                             : (volumes[shell] < -tolerance ? -1 : 0);
    samples.signs[shell] = sign;

    const uint32_t triangle = sampleTriangles[shell];
    const double3 p0 = toValidationDouble(positions[indices[triangle * 3u]]);
    const double3 p1 = toValidationDouble(positions[indices[triangle * 3u + 1u]]);
    const double3 p2 = toValidationDouble(positions[indices[triangle * 3u + 2u]]);
    const double3 centroid = validationScale3(
        validationAdd3(validationAdd3(p0, p1), p2), 1.0 / 3.0);
    if (sign == 0) {
      samples.points[shell] = centroid;
      continue;
    }
    const double3 normal = validationCross3(
        validationSub3(p1, p0), validationSub3(p2, p0));
    const double normalLength = validationLength3(normal);
    if (!(normalLength > 0.0) || !std::isfinite(normalLength)) {
      samples.signs[shell] = 0;
      samples.points[shell] = centroid;
      continue;
    }
    const double3 unitNormal = validationScale3(normal, 1.0 / normalLength);
    const double3 interiorDirection =
        sign > 0 ? validationScale3(unitNormal, -1.0) : unitNormal;
    const double maxCoordinate = std::max(
        std::max(maxAbsValidationCoordinate(centroid),
                 maxAbsValidationCoordinate(p0)),
        std::max(maxAbsValidationCoordinate(p1),
                 maxAbsValidationCoordinate(p2)));
    const double triangleScale = std::sqrt(maximumCrossLengths[shell]);
    const double interiorScale = std::min(
        1.0e-7 * triangleScale,
        0.25 * minimumEdgeLengths[shell]);
    const double offset = std::max(
        interiorScale,
        128.0 * GeometryDoubleEpsilon * maxCoordinate);
    samples.points[shell] =
        validationAdd3(centroid, validationScale3(interiorDirection, offset));
  }
}

__device__ inline int directedEdgeSign(
    const uint3& triangle,
    uint32_t a,
    uint32_t b) {
  if ((triangle.x == a && triangle.y == b) ||
      (triangle.y == a && triangle.z == b) ||
      (triangle.z == a && triangle.x == b)) {
    return 1;
  }
  if ((triangle.y == a && triangle.x == b) ||
      (triangle.z == a && triangle.y == b) ||
      (triangle.x == a && triangle.z == b)) {
    return -1;
  }
  return 0;
}

__global__ void validateSolidTopologyKernel(
    uint32_t edgeCount,
    const uint32_t* edgeVertexA,
    const uint32_t* edgeVertexB,
    const uint32_t* edgeTriangleOffsets,
    const uint32_t* edgeTriangleIds,
    const uint3* triangleVertexIds,
    uint32_t* status) {
  const uint32_t edge = blockIdx.x * blockDim.x + threadIdx.x;
  if (edge >= edgeCount) return;
  const uint32_t begin = edgeTriangleOffsets[edge];
  const uint32_t end = edgeTriangleOffsets[edge + 1u];
  const uint32_t incidentCount = end - begin;
  if (incidentCount == 1u) {
    atomicMin(status, uint32_t(RVDGeometryStatus::OpenBoundary));
    return;
  }
  if (incidentCount != 2u) {
    atomicMin(status, uint32_t(RVDGeometryStatus::NonManifoldEdge));
    return;
  }
  const uint32_t triangleA = edgeTriangleIds[begin];
  const uint32_t triangleB = edgeTriangleIds[begin + 1u];
  const int signA = directedEdgeSign(
      triangleVertexIds[triangleA], edgeVertexA[edge], edgeVertexB[edge]);
  const int signB = directedEdgeSign(
      triangleVertexIds[triangleB], edgeVertexA[edge], edgeVertexB[edge]);
  if (signA != 0 && signA == signB) {
    atomicMin(status, uint32_t(RVDGeometryStatus::InconsistentOrientation));
  }
}

__device__ inline int dominantProjectionAxis(double3 a, double3 b, double3 c) {
  const double3 normal = validationCross3(
      validationSub3(b, a), validationSub3(c, a));
  const double nx = fabs(normal.x);
  const double ny = fabs(normal.y);
  const double nz = fabs(normal.z);
  if (nx >= ny && nx >= nz) return 0;
  if (ny >= nz) return 1;
  return 2;
}

__device__ inline double2 projectPoint2D(double3 point, int axis) {
  if (axis == 0) return make_double2(point.y, point.z);
  if (axis == 1) return make_double2(point.x, point.z);
  return make_double2(point.x, point.y);
}

__device__ inline int orient2DSign(double2 a, double2 b, double2 c) {
  return orient2DSign(a.x, a.y, b.x, b.y, c.x, c.y);
}

__device__ inline bool onSegment2D(double2 a, double2 b, double2 point) {
  return fmin(a.x, b.x) <= point.x && point.x <= fmax(a.x, b.x) &&
         fmin(a.y, b.y) <= point.y && point.y <= fmax(a.y, b.y);
}

__device__ inline bool segmentsIntersect2D(
    double2 a,
    double2 b,
    double2 c,
    double2 d) {
  const int o1 = orient2DSign(a, b, c);
  const int o2 = orient2DSign(a, b, d);
  const int o3 = orient2DSign(c, d, a);
  const int o4 = orient2DSign(c, d, b);
  if (o1 == 0 && onSegment2D(a, b, c)) return true;
  if (o2 == 0 && onSegment2D(a, b, d)) return true;
  if (o3 == 0 && onSegment2D(c, d, a)) return true;
  if (o4 == 0 && onSegment2D(c, d, b)) return true;
  return ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
         ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0));
}

__device__ inline bool pointInTriangle2D(
    double2 point,
    double2 a,
    double2 b,
    double2 c) {
  const int o1 = orient2DSign(a, b, point);
  const int o2 = orient2DSign(b, c, point);
  const int o3 = orient2DSign(c, a, point);
  return (o1 >= 0 && o2 >= 0 && o3 >= 0) ||
         (o1 <= 0 && o2 <= 0 && o3 <= 0);
}

__device__ inline bool coplanarSegmentIntersectsTriangle2D(
    double3 p,
    double3 q,
    double3 a,
    double3 b,
    double3 c) {
  const int axis = dominantProjectionAxis(a, b, c);
  const double2 pp = projectPoint2D(p, axis);
  const double2 qq = projectPoint2D(q, axis);
  const double2 aa = projectPoint2D(a, axis);
  const double2 bb = projectPoint2D(b, axis);
  const double2 cc = projectPoint2D(c, axis);
  if (pointInTriangle2D(pp, aa, bb, cc) ||
      pointInTriangle2D(qq, aa, bb, cc)) {
    return true;
  }
  return segmentsIntersect2D(pp, qq, aa, bb) ||
         segmentsIntersect2D(pp, qq, bb, cc) ||
         segmentsIntersect2D(pp, qq, cc, aa);
}

__device__ inline bool coplanarTrianglesIntersect2D(
    double3 a,
    double3 b,
    double3 c,
    double3 u,
    double3 v,
    double3 w) {
  const int axis = dominantProjectionAxis(a, b, c);
  const double2 aa = projectPoint2D(a, axis);
  const double2 bb = projectPoint2D(b, axis);
  const double2 cc = projectPoint2D(c, axis);
  const double2 uu = projectPoint2D(u, axis);
  const double2 vv = projectPoint2D(v, axis);
  const double2 ww = projectPoint2D(w, axis);
  if (segmentsIntersect2D(aa, bb, uu, vv) ||
      segmentsIntersect2D(aa, bb, vv, ww) ||
      segmentsIntersect2D(aa, bb, ww, uu) ||
      segmentsIntersect2D(bb, cc, uu, vv) ||
      segmentsIntersect2D(bb, cc, vv, ww) ||
      segmentsIntersect2D(bb, cc, ww, uu) ||
      segmentsIntersect2D(cc, aa, uu, vv) ||
      segmentsIntersect2D(cc, aa, vv, ww) ||
      segmentsIntersect2D(cc, aa, ww, uu)) {
    return true;
  }
  return pointInTriangle2D(aa, uu, vv, ww) ||
         pointInTriangle2D(bb, uu, vv, ww) ||
         pointInTriangle2D(cc, uu, vv, ww) ||
         pointInTriangle2D(uu, aa, bb, cc) ||
         pointInTriangle2D(vv, aa, bb, cc) ||
         pointInTriangle2D(ww, aa, bb, cc);
}

__device__ inline bool segmentIntersectsTriangle3D(
    double3 p,
    double3 q,
    double3 a,
    double3 b,
    double3 c) {
  const int sideP = orient3DSign(a, b, c, p);
  const int sideQ = orient3DSign(a, b, c, q);
  if ((sideP > 0 && sideQ > 0) || (sideP < 0 && sideQ < 0)) {
    return false;
  }
  if (sideP == 0 && sideQ == 0) {
    return coplanarSegmentIntersectsTriangle2D(p, q, a, b, c);
  }
  const int o1 = orient3DSign(p, q, a, b);
  const int o2 = orient3DSign(p, q, b, c);
  const int o3 = orient3DSign(p, q, c, a);
  return (o1 >= 0 && o2 >= 0 && o3 >= 0) ||
         (o1 <= 0 && o2 <= 0 && o3 <= 0);
}

__device__ inline bool trianglesIntersect3D(
    double3 a,
    double3 b,
    double3 c,
    double3 u,
    double3 v,
    double3 w) {
  const int su0 = orient3DSign(a, b, c, u);
  const int su1 = orient3DSign(a, b, c, v);
  const int su2 = orient3DSign(a, b, c, w);
  if ((su0 > 0 && su1 > 0 && su2 > 0) ||
      (su0 < 0 && su1 < 0 && su2 < 0)) {
    return false;
  }
  const int sw0 = orient3DSign(u, v, w, a);
  const int sw1 = orient3DSign(u, v, w, b);
  const int sw2 = orient3DSign(u, v, w, c);
  if ((sw0 > 0 && sw1 > 0 && sw2 > 0) ||
      (sw0 < 0 && sw1 < 0 && sw2 < 0)) {
    return false;
  }
  if (su0 == 0 && su1 == 0 && su2 == 0) {
    return coplanarTrianglesIntersect2D(a, b, c, u, v, w);
  }
  if (segmentIntersectsTriangle3D(a, b, u, v, w) ||
      segmentIntersectsTriangle3D(b, c, u, v, w) ||
      segmentIntersectsTriangle3D(c, a, u, v, w)) {
    return true;
  }
  return segmentIntersectsTriangle3D(u, v, a, b, c) ||
         segmentIntersectsTriangle3D(v, w, a, b, c) ||
         segmentIntersectsTriangle3D(w, u, a, b, c);
}

__device__ inline double3 triangleDoublePoint(const DeviceTriangle& triangle, int vertex) {
  if (vertex == 0) {
    return make_double3(double(triangle.v0.x), double(triangle.v0.y), double(triangle.v0.z));
  }
  if (vertex == 1) {
    return make_double3(double(triangle.v1.x), double(triangle.v1.y), double(triangle.v1.z));
  }
  return make_double3(double(triangle.v2.x), double(triangle.v2.y), double(triangle.v2.z));
}

__global__ void validateSolidIntersectionsKernel(
    uint32_t triangleCount,
    const DeviceTriangle* triangles,
    const uint3* triangleVertexIds,
    const TriangleBvhNode* nodes,
    uint32_t root,
    uint32_t* status) {
  const uint32_t triangleId = blockIdx.x * blockDim.x + threadIdx.x;
  if (triangleId >= triangleCount || root == InvalidNodeId) return;
  const DeviceTriangle triangle = triangles[triangleId];
  const float minimumX = fminf(triangle.v0.x, fminf(triangle.v1.x, triangle.v2.x));
  const float minimumY = fminf(triangle.v0.y, fminf(triangle.v1.y, triangle.v2.y));
  const float minimumZ = fminf(triangle.v0.z, fminf(triangle.v1.z, triangle.v2.z));
  const float maximumX = fmaxf(triangle.v0.x, fmaxf(triangle.v1.x, triangle.v2.x));
  const float maximumY = fmaxf(triangle.v0.y, fmaxf(triangle.v1.y, triangle.v2.y));
  const float maximumZ = fmaxf(triangle.v0.z, fmaxf(triangle.v1.z, triangle.v2.z));
  const uint3 vertices = triangleVertexIds[triangleId];
  const double3 a = triangleDoublePoint(triangle, 0);
  const double3 b = triangleDoublePoint(triangle, 1);
  const double3 c = triangleDoublePoint(triangle, 2);

  uint32_t stack[128];
  int stackTop = 0;
  stack[stackTop++] = root;
  while (stackTop > 0) {
    const TriangleBvhNode node = nodes[stack[--stackTop]];
    if (maximumX < node.minimum.x || minimumX > node.maximum.x ||
        maximumY < node.minimum.y || minimumY > node.maximum.y ||
        maximumZ < node.minimum.z || minimumZ > node.maximum.z) {
      continue;
    }
    if (node.isLeaf()) {
      const uint32_t otherId = node.triangleId();
      if (otherId <= triangleId || otherId >= triangleCount) continue;
      const uint3 otherVertices = triangleVertexIds[otherId];
      if (vertices.x == otherVertices.x || vertices.x == otherVertices.y ||
          vertices.x == otherVertices.z || vertices.y == otherVertices.x ||
          vertices.y == otherVertices.y || vertices.y == otherVertices.z ||
          vertices.z == otherVertices.x || vertices.z == otherVertices.y ||
          vertices.z == otherVertices.z) {
        continue;
      }
      const DeviceTriangle other = triangles[otherId];
      if (trianglesIntersect3D(
              a, b, c,
              triangleDoublePoint(other, 0),
              triangleDoublePoint(other, 1),
              triangleDoublePoint(other, 2))) {
        atomicMin(status, uint32_t(RVDGeometryStatus::SelfIntersection));
        return;
      }
      continue;
    }
    if (stackTop + 2 <= 128) {
      stack[stackTop++] = node.rightChild();
      stack[stackTop++] = node.leftChild();
    }
  }
}

__global__ void classifyGeometryPointsKernel(
    DeviceModelGeometryView view,
    uint32_t pointCount,
    const float4* points,
    uint32_t* classifications) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pointCount) return;
  const float4 point = points[index];
  const double3 p = make_double3(double(point.x), double(point.y), double(point.z));
  classifications[index] = classifyPoint(
      view.triangles, view.nodes, view.root, p);
}

__global__ void computeGeometryComponentWindingsKernel(
    DeviceModelGeometryView view,
    uint32_t pointCount,
    const float4* points,
    uint32_t componentCount,
    double* windings) {
  const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= pointCount || componentCount == 0u ||
      view.triangles == nullptr || view.nodes == nullptr ||
      view.root == InvalidNodeId || view.triangleComponents == nullptr) {
    return;
  }
  const float4 point = points[index];
  const double3 corner = make_double3(double(point.x), double(point.y), double(point.z));
  double local[32] = {};
  double* accum = componentCount <= 32u
      ? local
      : windings + size_t(index) * componentCount;
  if (componentCount <= 32u) {
    for (uint32_t c = 0u; c < componentCount; ++c) accum[c] = 0.0;
  }

  uint32_t stack[64];
  int stackTop = 0;
  uint32_t current = view.root;
  while (true) {
    const TriangleBvhNode node = view.nodes[current];
    if (node.isLeaf()) {
      const uint32_t triangleId = node.triangleId();
      const uint32_t component = view.triangleComponents[triangleId];
      if (component < componentCount) {
        const DeviceTriangle tri = view.triangles[triangleId];
        const double angle = triangleSolidAngle(
            cudaMath::sub3(cudaMath::toDouble3(tri.v0), corner),
            cudaMath::sub3(cudaMath::toDouble3(tri.v1), corner),
            cudaMath::sub3(cudaMath::toDouble3(tri.v2), corner));
        if (accum == local) accum[component] += angle;
        else atomicAdd(&windings[size_t(index) * componentCount + component], angle);
      }
      if (stackTop == 0) break;
      current = stack[--stackTop];
      continue;
    }
    if (stackTop == 64) {
      if (accum != local) return;
      break;
    }
    stack[stackTop++] = node.rightChild();
    current = node.leftChild();
  }
  if (accum == local) {
    for (uint32_t c = 0u; c < componentCount; ++c) {
      windings[size_t(index) * componentCount + c] = local[c];
    }
  }
}

__global__ void validateSolidWindingKernel(
    uint32_t shellCount,
    const DeviceTriangle* triangles,
    const TriangleBvhNode* nodes,
    uint32_t root,
    const double3* samplePoints,
    const int32_t* sampleSigns,
    uint32_t* status) {
  const uint32_t shell = blockIdx.x * blockDim.x + threadIdx.x;
  if (shell >= shellCount || root == InvalidNodeId) return;
  const int32_t ownSign = sampleSigns[shell];
  if (ownSign != 1 && ownSign != -1) {
    atomicMin(status, uint32_t(RVDGeometryStatus::InvalidWinding));
    return;
  }
  const double winding = computeWinding(
      triangles, nodes, root, samplePoints[shell]);
  if (!isfinite(winding) || fabs(winding) > 1.0e6) {
    atomicMin(status, uint32_t(RVDGeometryStatus::InvalidWinding));
    return;
  }
  const double roundedValue =
      winding >= 0.0 ? floor(winding + 0.5) : ceil(winding - 0.5);
  if (fabs(winding - roundedValue) > 0.05) {
    atomicMin(status, uint32_t(RVDGeometryStatus::InvalidWinding));
    return;
  }
  const long long rounded = static_cast<long long>(roundedValue);
  int depthParity = int((rounded - ownSign) % 2ll);
  if (depthParity < 0) depthParity += 2;
  const int32_t expectedSign = depthParity == 0 ? 1 : -1;
  if (ownSign != expectedSign) {
    atomicMin(status, uint32_t(RVDGeometryStatus::InvalidWinding));
  }
}

} // namespace

RVDGeometryStatus validateSolidGeometry(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& indices,
    const DeviceModelGeometry& geometry,
    cudaStream_t stream) {
  const RVDGeometryStatus inputStatus =
      validateBasicSolidGeometry(positions, indices);
  if (inputStatus != RVDGeometryStatus::Success) {
    return inputStatus;
  }
  if (!geometry.bvh.valid()) {
    return RVDGeometryStatus::Success;
  }

  const uint32_t triangleCount = uint32_t(indices.size() / 3u);
  const uint32_t edgeCount = geometry.edgeCount;
  if (edgeCount != 0u &&
      (geometry.edgeVertexA.size() != edgeCount ||
       geometry.edgeVertexB.size() != edgeCount ||
       geometry.edgeTriangleOffsets.size() != size_t(edgeCount) + 1u)) {
    return RVDGeometryStatus::Success;
  }

  cudaUtils::CudaBuffer<uint32_t> deviceStatus;
  if (!deviceStatus.allocate(1u)) {
    return RVDGeometryStatus::Success;
  }
  if (!cudaUtils::cudaCheck(
          cudaMemsetAsync(deviceStatus.get(), 0xFF, sizeof(uint32_t), stream),
          "initialize geometry validation status")) {
    return RVDGeometryStatus::Success;
  }

  if (edgeCount != 0u) {
    const uint32_t edgeBlocks = (edgeCount + BlockSize - 1u) / BlockSize;
    validateSolidTopologyKernel<<<edgeBlocks, BlockSize, 0, stream>>>(
        edgeCount,
        geometry.edgeVertexA.get(),
        geometry.edgeVertexB.get(),
        geometry.edgeTriangleOffsets.get(),
        geometry.edgeTriangleIds.get(),
        geometry.triangleVertexIds.get(),
        deviceStatus.get());
  }
  const uint32_t triangleBlocks = (triangleCount + BlockSize - 1u) / BlockSize;
  validateSolidIntersectionsKernel<<<triangleBlocks, BlockSize, 0, stream>>>(
      triangleCount,
      geometry.triangles.get(),
      geometry.triangleVertexIds.get(),
      geometry.bvh.nodes.get(),
      geometry.bvh.root,
      deviceStatus.get());

  SolidShellSamples shellSamples;
  buildSolidShellSamples(positions, indices, shellSamples);
  const uint32_t shellCount = uint32_t(shellSamples.points.size());
  if (shellCount != 0u) {
    cudaUtils::CudaBuffer<double3> deviceSamplePoints;
    cudaUtils::CudaBuffer<int32_t> deviceSampleSigns;
    if (deviceSamplePoints.allocate(shellCount) &&
        deviceSampleSigns.allocate(shellCount) &&
        deviceSamplePoints.uploadAsync(
            shellSamples.points.data(), shellCount, stream) &&
        deviceSampleSigns.uploadAsync(
            shellSamples.signs.data(), shellCount, stream)) {
      const uint32_t shellBlocks = (shellCount + BlockSize - 1u) / BlockSize;
      validateSolidWindingKernel<<<shellBlocks, BlockSize, 0, stream>>>(
          shellCount,
          geometry.triangles.get(),
          geometry.bvh.nodes.get(),
          geometry.bvh.root,
          deviceSamplePoints.get(),
          deviceSampleSigns.get(),
          deviceStatus.get());
    } else {
      return RVDGeometryStatus::Success;
    }
  }

  if (!cudaUtils::cudaCheck(
          cudaGetLastError(), "launch solid geometry validation")) {
    return RVDGeometryStatus::Success;
  }
  uint32_t hostStatus = GeometryStatusNone;
  if (!cudaUtils::cudaCheck(
          cudaMemcpyAsync(
              &hostStatus,
              deviceStatus.get(),
              sizeof(uint32_t),
              cudaMemcpyDeviceToHost,
              stream),
          "copy solid geometry validation status") ||
      !cudaUtils::cudaCheck(
          cudaStreamSynchronize(stream),
          "synchronize solid geometry validation")) {
    return RVDGeometryStatus::Success;
  }
  if (hostStatus == GeometryStatusNone) {
    return RVDGeometryStatus::Success;
  }
  return static_cast<RVDGeometryStatus>(hostStatus);
}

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
  triangleComponents.reset();
  componentCount = 0;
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
  v.triangleComponents = triangleComponents.get();
  v.componentCount = componentCount;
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
    RVDGeometryStatus& geometryStatus,
    cudaStream_t stream) {
  geometryStatus = RVDGeometryStatus::Success;
  geometry.reset();
  geometry.runtimeModelId = runtimeModelId;

  geometryStatus = validateSolidGeometry(positions, indices, geometry, stream);
  if (geometryStatus != RVDGeometryStatus::Success) {
    geometry.reset();
    return false;
  }
  if (voxelResolution == 0) return false;

  const size_t triangleCount64 = indices.size() / 3;
  const uint32_t triangleCount = static_cast<uint32_t>(triangleCount64);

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
  geometryStatus = validateSolidGeometry(positions, indices, geometry, stream);
  if (geometryStatus != RVDGeometryStatus::Success) {
    geometry.reset();
    return false;
  }
  return true;
}

bool uploadGeometries(
    const RVDInput& input,
    std::vector<DeviceModelGeometry>& geometries,
    RVDGeometryStatus& geometryStatus,
    cudaStream_t stream) {
  geometryStatus = RVDGeometryStatus::Success;
  geometries.clear();
  if (input.embeddedGeometries == nullptr || input.embeddedGeometries->empty()) return true;

  geometries.resize(input.embeddedGeometries->size());
  for (size_t i = 0; i < input.embeddedGeometries->size(); ++i) {
    const ModelGeometry &source = (*input.embeddedGeometries)[i];
    if (source.positions == nullptr || source.indices == nullptr ||
        !uploadModelGeometry(
            *source.positions,
            *source.indices,
            source.runtimeModelId,
            source.voxelResolution,
            geometries[i],
            geometryStatus,
            stream) ||
        !uploadIntrinsicSurfaceGeometry(source, geometries[i], stream)) {
      if (geometryStatus == RVDGeometryStatus::Success) {
        std::cerr << "[RVD] failed to upload geometry model="
                  << source.runtimeModelId << std::endl;
      }
      return false;
    }
  }

  return true;
}

bool uploadDomainGeometry(
    const ModelGeometry& source,
    DeviceModelGeometry& geometry,
    RVDGeometryStatus& geometryStatus,
    cudaStream_t stream) {
  geometryStatus = RVDGeometryStatus::Success;
  if (source.positions == nullptr || source.indices == nullptr) {
    std::cerr << "[RVD] domain geometry descriptor is incomplete" << std::endl;
    return false;
  }
  if (!uploadModelGeometry(
          *source.positions,
          *source.indices,
          source.runtimeModelId,
          source.voxelResolution,
          geometry,
          geometryStatus,
          stream)) {
    if (geometryStatus == RVDGeometryStatus::Success) {
      std::cerr << "[RVD] failed to upload domain geometry" << std::endl;
    }
    return false;
  }
  return true;
}

bool buildGeometryComponents(
    const std::vector<uint32_t>& indices,
    std::vector<uint32_t>& triangleComponents,
    uint32_t& componentCount) {
  triangleComponents.clear();
  componentCount = 0u;
  if (indices.empty() || indices.size() % 3u != 0u) return false;
  uint32_t maxVertex = 0u;
  for (uint32_t index : indices) {
    maxVertex = std::max(maxVertex, index);
  }
  if (maxVertex == UINT32_MAX) return false;
  std::vector<uint32_t> parent(size_t(maxVertex) + 1u);
  for (uint32_t i = 0u; i < parent.size(); ++i) parent[i] = i;
  auto find = [&](uint32_t value) {
    uint32_t root = value;
    while (parent[root] != root) root = parent[root];
    while (parent[value] != root) {
      const uint32_t next = parent[value];
      parent[value] = root;
      value = next;
    }
    return root;
  };
  auto unite = [&](uint32_t a, uint32_t b) {
    a = find(a); b = find(b);
    if (a != b) parent[b] = a;
  };
  const size_t triangleCount = indices.size() / 3u;
  for (size_t t = 0u; t < triangleCount; ++t) {
    const uint32_t a = indices[t * 3u];
    const uint32_t b = indices[t * 3u + 1u];
    const uint32_t c = indices[t * 3u + 2u];
    unite(a, b);
    unite(b, c);
  }
  std::vector<int32_t> rootComponent(parent.size(), -1);
  triangleComponents.resize(triangleCount);
  for (size_t t = 0u; t < triangleCount; ++t) {
    const uint32_t root = find(indices[t * 3u]);
    int32_t& component = rootComponent[root];
    if (component < 0) component = int32_t(componentCount++);
    triangleComponents[t] = uint32_t(component);
  }
  return true;
}

bool computeGeometryComponentVolumeSigns(
    const std::vector<glm::vec3>& positions,
    const std::vector<uint32_t>& indices,
    const std::vector<uint32_t>& triangleComponents,
    uint32_t componentCount,
    std::vector<int32_t>& signs) {
  signs.assign(componentCount, 0);
  if (indices.size() % 3u != 0u) return false;
  const size_t triangleCount = indices.size() / 3u;
  if (triangleComponents.size() != triangleCount) return false;
  std::vector<double3> anchors(componentCount);
  std::vector<uint8_t> hasAnchor(componentCount, 0u);
  std::vector<double> volumes(componentCount, 0.0);
  std::vector<double> comps(componentCount, 0.0);
  std::vector<double> absVolumes(componentCount, 0.0);
  for (size_t t = 0u; t < triangleCount; ++t) {
    const uint32_t component = triangleComponents[t];
    if (component >= componentCount) return false;
    const uint32_t i0 = indices[t * 3u];
    const uint32_t i1 = indices[t * 3u + 1u];
    const uint32_t i2 = indices[t * 3u + 2u];
    if (i0 >= positions.size() || i1 >= positions.size() || i2 >= positions.size()) {
      return false;
    }
    if (!hasAnchor[component]) {
      anchors[component] = toValidationDouble(positions[i0]);
      hasAnchor[component] = 1u;
    }
    const double3 p0 = validationSub3(toValidationDouble(positions[i0]), anchors[component]);
    const double3 p1 = validationSub3(toValidationDouble(positions[i1]), anchors[component]);
    const double3 p2 = validationSub3(toValidationDouble(positions[i2]), anchors[component]);
    const double term = validationDot3(p0, validationCross3(p1, p2)) / 6.0;
    const double y = term - comps[component];
    const double next = volumes[component] + y;
    comps[component] = (next - volumes[component]) - y;
    volumes[component] = next;
    absVolumes[component] += fabs(term);
  }
  for (uint32_t c = 0u; c < componentCount; ++c) {
    const double tolerance = 64.0 * GeometryDoubleEpsilon * absVolumes[c] + 1.0e-30;
    if (volumes[c] > tolerance) signs[c] = 1;
    else if (volumes[c] < -tolerance) signs[c] = -1;
  }
  return true;
}

bool uploadTriangleComponents(
    DeviceModelGeometry& geometry,
    const std::vector<uint32_t>& triangleComponents,
    uint32_t componentCount,
    cudaStream_t stream) {
  geometry.triangleComponents.reset();
  geometry.componentCount = 0u;
  if (triangleComponents.empty()) {
    geometry.componentCount = componentCount;
    return true;
  }
  if (triangleComponents.size() != geometry.triangles.size()) return false;
  if (!geometry.triangleComponents.allocate(triangleComponents.size()) ||
      !geometry.triangleComponents.uploadAsync(
          triangleComponents.data(), triangleComponents.size(), stream)) {
    return false;
  }
  geometry.componentCount = componentCount;
  return true;
}

bool classifyGeometryPoints(
    const DeviceModelGeometry& geometry,
    const std::vector<glm::vec4>& points,
    std::vector<uint32_t>& classifications,
    cudaStream_t stream) {
  classifications.assign(points.size(), PointUnresolved);
  if (points.empty()) return true;
  const DeviceModelGeometryView view = geometry.view();
  if (view.triangles == nullptr || view.nodes == nullptr) return false;
  cudaUtils::CudaBuffer<float4> devicePoints;
  cudaUtils::CudaBuffer<uint32_t> deviceClassifications;
  if (!devicePoints.allocate(points.size()) ||
      !deviceClassifications.allocate(points.size()) ||
      !devicePoints.uploadAsync(
          reinterpret_cast<const float4*>(points.data()), points.size(), stream)) {
    return false;
  }
  const uint32_t count = uint32_t(points.size());
  constexpr uint32_t Block = 128u;
  classifyGeometryPointsKernel<<<
      (count + Block - 1u) / Block, Block, 0, stream>>>(
      view, count, devicePoints.get(), deviceClassifications.get());
  if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch classifyGeometryPointsKernel") ||
      !deviceClassifications.downloadAsync(classifications.data(), count, stream) ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize geometry point classification")) {
    return false;
  }
  return true;
}

bool computeGeometryPointComponentWindings(
    const DeviceModelGeometry& geometry,
    const std::vector<glm::vec4>& points,
    std::vector<double>& windings,
    cudaStream_t stream) {
  const uint32_t componentCount = geometry.componentCount;
  windings.assign(points.size() * size_t(componentCount), 0.0);
  if (points.empty() || componentCount == 0u) return true;
  const DeviceModelGeometryView view = geometry.view();
  if (view.triangles == nullptr || view.nodes == nullptr ||
      view.triangleComponents == nullptr) {
    return false;
  }
  cudaUtils::CudaBuffer<float4> devicePoints;
  cudaUtils::CudaBuffer<double> deviceWindings;
  if (!devicePoints.allocate(points.size()) ||
      !deviceWindings.allocate(windings.size()) ||
      !devicePoints.uploadAsync(
          reinterpret_cast<const float4*>(points.data()), points.size(), stream) ||
      !deviceWindings.uploadAsync(windings.data(), windings.size(), stream)) {
    return false;
  }
  const uint32_t count = uint32_t(points.size());
  constexpr uint32_t Block = 64u;
  computeGeometryComponentWindingsKernel<<<
      (count + Block - 1u) / Block, Block, 0, stream>>>(
      view, count, devicePoints.get(), componentCount, deviceWindings.get());
  if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch computeGeometryComponentWindingsKernel") ||
      !deviceWindings.downloadAsync(windings.data(), windings.size(), stream) ||
      !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "synchronize component windings")) {
    return false;
  }
  constexpr double inverseFourPi = 1.0 / (4.0 * 3.14159265358979323846);
  for (double &value : windings) value *= inverseFourPi;
  return true;
}

} // namespace voronoi::cudaGeometry
