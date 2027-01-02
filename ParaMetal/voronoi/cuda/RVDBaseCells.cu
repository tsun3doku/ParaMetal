#include "RVDBaseCells.cuh"
#include "RVDModelGeometry.cuh"
#include "RVDHostUtils.cuh"

#include <algorithm>
#include <iostream>
#include <limits>
#include <math_constants.h>
#include <vector>

namespace voronoi {

namespace {

using rvdDevice::CellClipOverflowWorkspace;
using rvdDevice::CellClipWorkspace;
using rvdDevice::ConvexCell;
using rvdDevice::ConvexCellOverflowStorage;
using rvdDevice::ConvexCellStorage;
using rvdDevice::VertexPredicate;
using rvdDevice::integrateCell;

constexpr uint32_t BaseCellBlockSize = 32;

struct BaseDeviceInput {
  DeviceKnn knn;
  cudaGeometry::DeviceVoxelGrid grid;
  double4 domainPlanes[6];
};

struct BaseDeviceOutput {
  double4 *moments = nullptr;
  RVDStatus *statuses = nullptr;
  BaseCellBounds *bounds = nullptr;
};

__global__ void countBaseCellPlanesKernel(
    DeviceBaseCells baseCells,
    uint32_t count,
    uint32_t *cellPlaneCounts) {
  const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell < count) {
    cellPlaneCounts[cell] = resolveBaseCell(baseCells, cell).planeCount;
  } else if (cell == count) {
    cellPlaneCounts[cell] = 0;
  }
}

__device__ inline double4 canonicalBisectorPlane(
    uint32_t cellA,
    uint32_t cellB,
    float4 seedA,
    float4 seedB,
    const cudaGeometry::DeviceVoxelGrid &grid) {
  const float4 seedU = (cellA < cellB) ? seedA : seedB;
  const float4 seedV = (cellA < cellB) ? seedB : seedA;

  const double scale = double(grid.scale);
  // Construct the bisector directly from the double-precision seed
  // differences. Leaving it unnormalized avoids the square root and
  // division rounding that can tilt a tangent bisector into the cell.
  const double dx = double(seedU.x) - double(seedV.x);
  const double dy = double(seedU.y) - double(seedV.y);
  const double dz = double(seedU.z) - double(seedV.z);

  const double directionSquared = dx * dx + dy * dy + dz * dz;
  if (!isfinite(directionSquared) || !(directionSquared > 0.0)) {
    return make_double4(0.0, 0.0, 0.0, 0.0);
  }

  const double mx = ((double(seedU.x) + double(seedV.x)) * 0.5 - double(grid.gridMin.x)) * scale;
  const double my = ((double(seedU.y) + double(seedV.y)) * 0.5 - double(grid.gridMin.y)) * scale;
  const double mz = ((double(seedU.z) + double(seedV.z)) * 0.5 - double(grid.gridMin.z)) * scale;

  const double offset = -(mx * dx + my * dy + mz * dz);

  if (cellA < cellB) {
    return make_double4(dx, dy, dz, offset);
  }
  return make_double4(-dx, -dy, -dz, -offset);
}

__device__ bool addNeighborPlanes(const BaseDeviceInput &input, uint32_t cellId, float4 seedPosition, double3 seedCanonical, ConvexCell &cell) {
  const int3 queryCell = cellIndexOf(make_double3(seedPosition.x, seedPosition.y, seedPosition.z), input.knn.grid);
  double maxVertexDistSq = cell.maximumVertexDistanceSquared(seedCanonical);
  double maxVertexDistance = sqrt(maxVertexDistSq);
  const double canonicalScale = double(input.grid.scale);
  const double canonicalScaleSq = canonicalScale * canonicalScale;

  const int maximumRing = max(max(input.knn.grid.gridDim.x,
                                  input.knn.grid.gridDim.y),
                              input.knn.grid.gridDim.z);
  const double conservativeCellWidth = nextafter(
      1.0 / double(input.knn.grid.invCellWidth), 0.0);
  bool valid = true;
  for (int ring = 0; ring < maximumRing; ++ring) {
    double distSq = 0.0;
    if (ring > 0) {
      const double separation = max(
          0.0, nextafter((double(ring) - 1.0) * conservativeCellWidth, 0.0));
      distSq = separation > 0.0 ? nextafter(separation * separation, 0.0) : 0.0;
    }
    if (distSq > 0.0 &&
        0.25 * distSq * canonicalScaleSq >
            maxVertexDistSq * (1.0 + 1.0e-6) + 1.0e-12) {
      break;
    }

    bool bucketChanged = false;
    struct RvdShellVisitor {
      const BaseDeviceInput& input;
      uint32_t cellId;
      float4 seedPosition;
      double3 seedCanonical;
      ConvexCell& cell;
      double maxVertexDistance;
      bool& bucketChanged;
      bool& valid;

      __device__ void visit(const BucketEntry& entry) {
        if (!valid) return;
        const uint32_t neighbor = entry.id;
        if (neighbor >= input.knn.seedCount || neighbor == cellId) return;
        const double4 plane = canonicalBisectorPlane(
            cellId, neighbor, seedPosition, entry.position, input.grid);
        if (!isfinite(plane.x) || !isfinite(plane.y) ||
            !isfinite(plane.z) || !isfinite(plane.w)) {
          cell.fail(RVDStatus::NonFiniteGeometry);
          valid = false;
          return;
        }
        const double planeLength = sqrt(
            double(plane.x) * double(plane.x) +
            double(plane.y) * double(plane.y) +
            double(plane.z) * double(plane.z));
        if (!isfinite(planeLength) || !(planeLength > 0.0)) {
          cell.fail(RVDStatus::NonFiniteGeometry);
          valid = false;
          return;
        }
        const double planeDistance =
            (double(plane.x) * seedCanonical.x +
             double(plane.y) * seedCanonical.y +
             double(plane.z) * seedCanonical.z + double(plane.w)) /
            planeLength;
        const double distanceTolerance =
            1.0e-7 * max(1.0, maxVertexDistance) + 1.0e-10;
        if (planeDistance > maxVertexDistance + distanceTolerance) return;
        if (uint32_t(cell.planeCount) >= cell.planeCapacity &&
            !cell.compactPlanes()) {
          valid = false;
          return;
        }
        bool changed = false;
        if (!cell.addPlane(plane, int(neighbor), &changed) ||
            cell.status != RVDStatus::Success) {
          valid = false;
          return;
        }
        bucketChanged |= changed;
      }
    } visitor{input, cellId, seedPosition, seedCanonical, cell,
              maxVertexDistance, bucketChanged, valid};
    visitKnnShell(input.knn, queryCell, ring, visitor);
    if (!valid) return false;
    if (bucketChanged) {
      maxVertexDistSq = cell.maximumVertexDistanceSquared(seedCanonical);
      maxVertexDistance = sqrt(maxVertexDistSq);
    }
  }
  return cell.status == RVDStatus::Success;
}

__device__ bool buildUnrestrictedCell(const BaseDeviceInput &input, uint32_t cellId, double3 seedCanonical, ConvexCell &cell) {
  if (!cell.initializeDomainBox(input.domainPlanes)) return false;

  const float4 seedPosition = input.knn.seeds[cellId];
  return addNeighborPlanes(input, cellId, seedPosition, seedCanonical, cell);
}

__device__ inline BaseCellBounds invalidBaseCellBounds() {
  return BaseCellBounds{
      make_float3(CUDART_INF_F, CUDART_INF_F, CUDART_INF_F),
      make_float3(-CUDART_INF_F, -CUDART_INF_F, -CUDART_INF_F)};
}

__device__ BaseCellBounds baseCellBoundsFromPositions(const ConvexCell &cell) {
  if (cell.vertices == nullptr || cell.planes == nullptr ||
      cell.vertexPositions == nullptr || cell.vertexCount <= 0 ||
      cell.vertexCount > int(RVDOverflowVertexCount)) {
    return invalidBaseCellBounds();
  }

  double3 minimum = make_double3(CUDART_INF, CUDART_INF, CUDART_INF);
  double3 maximum = make_double3(-CUDART_INF, -CUDART_INF, -CUDART_INF);
  for (int vertex = 0; vertex < cell.vertexCount; ++vertex) {
    const uint3 triplet = cell.vertices[vertex];
    if (triplet.x == triplet.y || triplet.x == triplet.z ||
        triplet.y == triplet.z || triplet.x >= uint32_t(cell.planeCount) ||
        triplet.y >= uint32_t(cell.planeCount) ||
        triplet.z >= uint32_t(cell.planeCount)) {
      return invalidBaseCellBounds();
    }
    const double3 point = cell.vertexPositions[vertex];
    if (!isfinite(point.x) || !isfinite(point.y) || !isfinite(point.z)) {
      return invalidBaseCellBounds();
    }
    minimum.x = fmin(minimum.x, point.x);
    minimum.y = fmin(minimum.y, point.y);
    minimum.z = fmin(minimum.z, point.z);
    maximum.x = fmax(maximum.x, point.x);
    maximum.y = fmax(maximum.y, point.y);
    maximum.z = fmax(maximum.z, point.z);
  }

  const float minX = float(minimum.x);
  const float minY = float(minimum.y);
  const float minZ = float(minimum.z);
  const float maxX = float(maximum.x);
  const float maxY = float(maximum.y);
  const float maxZ = float(maximum.z);
  if (!isfinite(minX) || !isfinite(minY) || !isfinite(minZ) ||
      !isfinite(maxX) || !isfinite(maxY) || !isfinite(maxZ)) {
    return invalidBaseCellBounds();
  }
  return BaseCellBounds{
      make_float3(nextafterf(minX, -CUDART_INF_F),
                  nextafterf(minY, -CUDART_INF_F),
                  nextafterf(minZ, -CUDART_INF_F)),
      make_float3(nextafterf(maxX, CUDART_INF_F),
                  nextafterf(maxY, CUDART_INF_F),
                  nextafterf(maxZ, CUDART_INF_F))};
}

template <typename StorageT>
__device__ void processBaseCell(
    uint32_t cellId,
    const BaseDeviceInput &input,
    BaseDeviceOutput output,
    ConvexCell &cell,
    StorageT &storage) {
  const auto failWith = [&](RVDStatus fallback) {
    output.statuses[cellId] = cell.status == RVDStatus::Success ? fallback : cell.status;
  };

  output.statuses[cellId] = RVDStatus::Success;

  const float4 seed = input.knn.seeds[cellId];
  const double3 seedCanonical = cudaGeometry::canonicalFromWorldDouble(
      input.grid, make_float3(seed.x, seed.y, seed.z));

  if (!buildUnrestrictedCell(input, cellId, seedCanonical, cell)) {
    failWith(RVDStatus::NonFiniteGeometry);
    return;
  }
  if (!cell.compactPlanes()) {
    failWith(RVDStatus::NonFiniteGeometry);
    return;
  }

  const double4 rawMoment = integrateCell(cell, seedCanonical);

  if (cell.status != RVDStatus::Success ||
      !isfinite(rawMoment.w) ||
      !(rawMoment.w > 0.0)) {
    failWith(RVDStatus::NonFiniteGeometry);
    return;
  }

  if (!cell.saveStorage(storage)) {
    failWith(RVDStatus::VertexOverflow);
    return;
  }

  output.moments[cellId] = rawMoment;
  output.bounds[cellId] = baseCellBoundsFromPositions(cell);
}

__global__ void baseKernel(
    BaseDeviceInput input,
    BaseDeviceOutput output,
    ConvexCellStorage *baseStates,
    CellClipWorkspace *workspaces,
    VertexPredicate *vertexPredicates,
    uint32_t begin,
    uint32_t count) {
  const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= count) return;

  const uint32_t cellId = begin + local;
  if (cellId >= input.knn.seedCount) return;

  ConvexCellStorage &storage = baseStates[cellId];
  CellClipWorkspace &workspace = workspaces[local];
  ConvexCell cell;
  cell.attachStorage(
      storage,
      workspace,
      RVDRetryPlaneCount,
      RVDRetryVertexCount,
      vertexPredicates + size_t(local) * RVDRetryVertexCount);
  processBaseCell(cellId, input, output, cell, storage);
}

__global__ void overflowBaseKernel(
    BaseDeviceInput input,
    BaseDeviceOutput output,
    const uint32_t *cellIds,
    uint32_t begin,
    uint32_t count,
    const int32_t *overflowSlots,
    ConvexCellOverflowStorage *overflowStates,
    CellClipOverflowWorkspace *workspaces,
    VertexPredicate *vertexPredicates) {
  const uint32_t local = blockIdx.x * blockDim.x + threadIdx.x;
  if (local >= count) return;

  const uint32_t cellId = cellIds[begin + local];
  if (cellId >= input.knn.seedCount) return;

  const int32_t slot = overflowSlots[cellId];
  if (slot < 0) return;

  ConvexCellOverflowStorage &storage = overflowStates[slot];
  CellClipOverflowWorkspace &workspace = workspaces[local];
  ConvexCell cell;
  cell.attachStorage(
      storage,
      workspace,
      RVDOverflowPlaneCount,
      RVDOverflowVertexCount,
      vertexPredicates + size_t(local) * RVDOverflowVertexCount);
  processBaseCell(cellId, input, output, cell, storage);
}

__global__ void markOverflowCellsKernel(const RVDStatus *statuses, uint32_t count, uint32_t *flags, uint32_t *cellIndices) {
  const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= count) return;

  const RVDStatus status = statuses[cell];
  flags[cell] = status == RVDStatus::VertexOverflow ||
                status == RVDStatus::PlaneOverflow ||
                status == RVDStatus::InconsistentBoundary
      ? 1u
      : 0u;
  cellIndices[cell] = cell;
}

__global__ void scatterOverflowSlotsKernel(const uint32_t *overflowCells, uint32_t count, int32_t *overflowSlots) {
  const uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= count) return;

  overflowSlots[overflowCells[slot]] = int32_t(slot);
}

__global__ void detectBaseFailuresKernel(const RVDStatus *statuses, uint32_t count, uint32_t *anyFailure) {
  const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
  if (cell >= count) return;

  if (statuses[cell] != RVDStatus::Success) {
    atomicExch(anyFailure, 1u);
  }
}

template <typename Launch>
bool launchChunks(
    uint32_t count,
    uint32_t requestedChunkSize,
    cudaStream_t stream,
    const char *launchLabel,
    const char *syncLabel,
    Launch &&launch) {
  if (count == 0) return true;

  const uint32_t chunkSize = std::max(1u, requestedChunkSize);
  for (uint32_t begin = 0; begin < count;) {
    const uint32_t chunkCount = std::min(chunkSize, count - begin);
    launch(begin, chunkCount);
    if (!rvdHost::checkLaunch(launchLabel)) return false;
    begin += chunkCount;
  }
  return rvdHost::synchronize(stream, syncLabel);
}

void buildDomainPlanes(
    const glm::vec3 &domainMin,
    const glm::vec3 &domainMax,
    const cudaGeometry::DeviceVoxelGrid &grid,
    double4 canonicalPlanes[6]) {
  const float3 minCorner = cudaGeometry::canonicalFromWorld(grid, make_float3(domainMin.x, domainMin.y, domainMin.z));
  const float3 maxCorner = cudaGeometry::canonicalFromWorld(grid, make_float3(domainMax.x, domainMax.y, domainMax.z));

  canonicalPlanes[0] = make_double4(1.0, 0.0, 0.0, -double(minCorner.x));
  canonicalPlanes[1] = make_double4(-1.0, 0.0, 0.0, double(maxCorner.x));
  canonicalPlanes[2] = make_double4(0.0, 1.0, 0.0, -double(minCorner.y));
  canonicalPlanes[3] = make_double4(0.0, -1.0, 0.0, double(maxCorner.y));
  canonicalPlanes[4] = make_double4(0.0, 0.0, 1.0, -double(minCorner.z));
  canonicalPlanes[5] = make_double4(0.0, 0.0, -1.0, double(maxCorner.z));
}

BaseDeviceInput makeBaseDeviceInput(const RVDInput &input, const BaseCellDomain &baseDomain) {
  BaseDeviceInput deviceInput{};
  deviceInput.knn = input.seedSpatialIndex->deviceKnn();
  deviceInput.grid = baseDomain.baseGrid;
  for (int i = 0; i < 6; ++i) {
    deviceInput.domainPlanes[i] = baseDomain.domainPlanes[i];
  }
  return deviceInput;
}

bool runUnrestrictedPass(
    const RVDConfig &config,
    BaseCellDomain &baseDomain,
    BaseDeviceInput deviceInput,
    BaseDeviceOutput deviceOutput,
    cudaStream_t stream) {
  const uint32_t chunkCapacity = std::min(baseDomain.count, std::max(1u, config.baseChunkSize));
  cudaUtils::CudaBuffer<CellClipWorkspace> workspaces;
  cudaUtils::CudaBuffer<VertexPredicate> vertexPredicates;
  if (chunkCapacity > 0 &&
      (!workspaces.allocate(chunkCapacity) ||
       !vertexPredicates.allocate(
           size_t(chunkCapacity) * RVDRetryVertexCount))) {
    return false;
  }

  const bool launched = launchChunks(
      baseDomain.count, config.baseChunkSize, stream,
      "launch base kernel", "synchronize base pass",
      [&](uint32_t begin, uint32_t count) {
        baseKernel<<<rvdHost::blockCount(count, BaseCellBlockSize), BaseCellBlockSize, 0, stream>>>(
            deviceInput, deviceOutput, baseDomain.devBaseStates.get(),
            workspaces.get(), vertexPredicates.get(), begin, count);
      });
  if (!launched) {
    std::cerr << "[RVD] base unrestricted kernel phase failed" << std::endl;
  }
  return launched;
}

bool downloadStatuses(
    const cudaUtils::CudaBuffer<RVDStatus> &deviceStatuses,
    std::vector<RVDStatus> &hostStatuses,
    cudaStream_t stream,
    const char *label) {
  return rvdHost::copyToHost(hostStatuses.data(), deviceStatuses.get(), hostStatuses.size(), stream, label);
}

bool buildOverflowList(
    const cudaUtils::CudaBuffer<RVDStatus> &deviceStatuses,
    uint32_t cellCount,
    cudaUtils::CudaBuffer<uint32_t> &deviceOverflowCells,
    uint32_t &overflowCount,
    cudaStream_t stream) {
  overflowCount = 0;
  if (cellCount == 0) return true;

  cudaUtils::CudaBuffer<uint32_t> overflowFlags;
  cudaUtils::CudaBuffer<uint32_t> cellIndices;
  cudaUtils::CudaBuffer<int> selectedCount;
  if (!overflowFlags.allocate(cellCount) ||
      !cellIndices.allocate(cellCount) ||
      !deviceOverflowCells.allocate(cellCount) ||
      !selectedCount.allocate(1)) {
    return false;
  }

  markOverflowCellsKernel<<<
      rvdHost::blockCount(cellCount), rvdHost::BlockSize, 0, stream>>>(
      deviceStatuses.get(), cellCount, overflowFlags.get(), cellIndices.get());
  if (!rvdHost::checkLaunch("launch markOverflowCellsKernel")) return false;

  cudaUtils::CudaBuffer<uint8_t> selectScratch;
  if (!rvdHost::selectFlagged(
          cellIndices.get(),
          overflowFlags.get(),
          deviceOverflowCells.get(),
          selectedCount.get(),
          int(cellCount),
          selectScratch,
          stream)) {
    return false;
  }

  int hostCount = 0;
  if (!rvdHost::copyToHost(&hostCount, selectedCount.get(), 1, stream, "read overflow cell count")) {
    return false;
  }
  overflowCount = uint32_t(hostCount);
  return true;
}

bool retryOverflowCells(
    const RVDConfig &config,
    BaseCellDomain &baseDomain,
    BaseDeviceInput deviceInput,
    BaseDeviceOutput deviceOutput,
    const cudaUtils::CudaBuffer<uint32_t> &deviceOverflowCells,
    uint32_t overflowCount,
    cudaStream_t stream) {
  if (overflowCount == 0) return true;

  if (!baseDomain.devOverflowStates.allocate(overflowCount) ||
      !baseDomain.devOverflowSlots.allocate(baseDomain.count) ||
      !rvdHost::fill(
          baseDomain.devOverflowSlots.get(), 0xFF,
          size_t(baseDomain.count) * sizeof(int32_t), stream,
          "initialize overflow slots")) {
    return false;
  }
  baseDomain.overflowCount = overflowCount;

  scatterOverflowSlotsKernel<<<
      rvdHost::blockCount(overflowCount), rvdHost::BlockSize, 0, stream>>>(
      deviceOverflowCells.get(), overflowCount,
      baseDomain.devOverflowSlots.get());
  if (!rvdHost::checkLaunch("launch scatterOverflowSlotsKernel")) {
    return false;
  }

  const uint32_t chunkCapacity = std::min(overflowCount, std::max(1u, config.baseChunkSize));
  cudaUtils::CudaBuffer<CellClipOverflowWorkspace> workspaces;
  cudaUtils::CudaBuffer<VertexPredicate> vertexPredicates;
  if (chunkCapacity > 0 &&
      (!workspaces.allocate(chunkCapacity) ||
       !vertexPredicates.allocate(
           size_t(chunkCapacity) * RVDOverflowVertexCount))) {
    return false;
  }

  const bool launched = launchChunks(
      overflowCount, config.baseChunkSize, stream,
      "launch overflow base kernel", "synchronize overflow base pass",
      [&](uint32_t begin, uint32_t count) {
        overflowBaseKernel<<<rvdHost::blockCount(count, BaseCellBlockSize), BaseCellBlockSize, 0, stream>>>(
            deviceInput,
            deviceOutput,
            deviceOverflowCells.get(),
            begin,
            count,
            baseDomain.devOverflowSlots.get(),
            baseDomain.devOverflowStates.get(),
            workspaces.get(),
            vertexPredicates.get());
      });
  if (!launched) std::cerr << "[RVD] overflow base retry pass failed" << std::endl;

  return launched;
}

bool detectBaseFailures(const cudaUtils::CudaBuffer<RVDStatus> &deviceStatuses, uint32_t cellCount, cudaStream_t stream, bool &hasFailures) {
  hasFailures = false;
  if (cellCount == 0) return true;

  cudaUtils::CudaBuffer<uint32_t> anyFailure;
  if (!anyFailure.allocate(1) || !rvdHost::zero(anyFailure.get(), sizeof(uint32_t), stream, "clear base failure flag")) {
    return false;
  }

  detectBaseFailuresKernel<<<
      rvdHost::blockCount(cellCount), rvdHost::BlockSize, 0, stream>>>(
      deviceStatuses.get(), cellCount, anyFailure.get());
  if (!rvdHost::checkLaunch("launch detectBaseFailuresKernel")) return false;

  uint32_t hostFailure = 0;
  if (!rvdHost::copyToHost(&hostFailure, anyFailure.get(), 1, stream, "read base failure flag")) {
    return false;
  }
  hasFailures = hostFailure != 0;
  return true;
}
bool reportBaseFailures(const std::vector<RVDStatus> &statuses) {
  bool success = true;
  for (uint32_t cell = 0; cell < statuses.size(); ++cell) {
    const RVDStatus status = statuses[cell];
    if (status == RVDStatus::Success) continue;


    std::cerr << "[RVD] base pass failed cell=" << cell << " status=" << rvdStatusName(status) << std::endl;
    success = false;
  }
  return success;
}

} // namespace

bool buildCellPlaneOffsets(BaseCellDomain &baseDomain, cudaStream_t stream) {
  cudaUtils::CudaBuffer<uint32_t> cellPlaneCounts;
  if (!cellPlaneCounts.allocate(size_t(baseDomain.count) + 1) || !baseDomain.devCellPlaneOffsets.allocate(size_t(baseDomain.count) + 1)) {
    return false;
  }

  const uint32_t blocks = rvdHost::blockCount(baseDomain.count + 1);
  countBaseCellPlanesKernel<<<blocks, rvdHost::BlockSize, 0, stream>>>(baseDomain.deviceView(), baseDomain.count, cellPlaneCounts.get());
  if (!rvdHost::checkLaunch("launch countBaseCellPlanesKernel")) return false;

  cudaUtils::CudaBuffer<uint8_t> scanScratch;
  if (!rvdHost::exclusiveSum(
          cellPlaneCounts.get(),
          baseDomain.devCellPlaneOffsets.get(),
          int(baseDomain.count + 1),
          scanScratch,
          stream)) {
    return false;
  }

  return rvdHost::readAt(
      baseDomain.totalPlanes,
      baseDomain.devCellPlaneOffsets.get(),
      baseDomain.count,
      stream,
      "read total base cell planes");
}

bool prepareBaseDomain(
    const RVDInput &input,
    BaseCellDomain &baseDomain) {
  if (!input.seedSpatialIndex || input.seedSpatialIndex->seedCount() == 0 ||
      !input.seeds || input.seeds->empty() ||
      !input.domainGeometry || !input.domainGeometry->positions ||
      input.domainGeometry->positions->empty()) {
    return false;
  }

  baseDomain.count = uint32_t(input.seeds->size());
  glm::vec3 surfaceMin(std::numeric_limits<float>::max());
  glm::vec3 surfaceMax(-std::numeric_limits<float>::max());
  for (const glm::vec3 &position : *input.domainGeometry->positions) {
    if (!std::isfinite(position.x) || !std::isfinite(position.y) ||
        !std::isfinite(position.z)) {
      return false;
    }
    surfaceMin = glm::min(surfaceMin, position);
    surfaceMax = glm::max(surfaceMax, position);
  }
  const glm::vec3 surfaceExtent = surfaceMax - surfaceMin;
  const float surfaceMaxDimension =
      std::max(surfaceExtent.x, std::max(surfaceExtent.y, surfaceExtent.z));
  if (!(surfaceMaxDimension > 1e-6f) || !std::isfinite(surfaceMaxDimension)) {
    std::cerr << "[RVD] invalid domain extent" << std::endl;
    return false;
  }
  const float padding = surfaceMaxDimension * 1.0e-3f;
  if (!(padding > 0.0f) || !std::isfinite(padding)) {
    std::cerr << "[RVD] invalid construction padding" << std::endl;
    return false;
  }
  baseDomain.domainMin = surfaceMin - glm::vec3(padding);
  baseDomain.domainMax = surfaceMax + glm::vec3(padding);

  const glm::vec3 domainSize = baseDomain.domainMax - baseDomain.domainMin;
  const float maxDimension = std::max(domainSize.x, std::max(domainSize.y, domainSize.z));
  if (!(maxDimension > 1e-6f) || !std::isfinite(maxDimension)) {
    std::cerr << "[RVD] invalid domain extent" << std::endl;
    return false;
  }

  baseDomain.baseScale = cudaGeometry::CanonicalDomainSize / maxDimension;
  baseDomain.invBaseScale = 1.0 / double(baseDomain.baseScale);
  baseDomain.invBaseVolumeScale = baseDomain.invBaseScale * baseDomain.invBaseScale * baseDomain.invBaseScale;
  baseDomain.invBaseMomentScale = baseDomain.invBaseVolumeScale * baseDomain.invBaseScale;
  baseDomain.invBaseAreaScale = baseDomain.invBaseScale * baseDomain.invBaseScale;

  baseDomain.baseGrid.gridMin = make_float3(baseDomain.domainMin.x, baseDomain.domainMin.y, baseDomain.domainMin.z);
  baseDomain.baseGrid.scale = baseDomain.baseScale;

  buildDomainPlanes(baseDomain.domainMin, baseDomain.domainMax, baseDomain.baseGrid, baseDomain.domainPlanes);
  return true;
}

bool buildBaseCells(
    const RVDInput &input,
    const RVDConfig &config,
    BaseCellDomain &baseDomain,
    cudaStream_t stream) {
  cudaUtils::CudaBuffer<RVDStatus> deviceStatuses;
  cudaUtils::CudaBuffer<double4> deviceMoments;
  if (!deviceMoments.allocate(baseDomain.count) ||
      !deviceStatuses.allocate(baseDomain.count) ||
      !baseDomain.devBaseStates.allocate(baseDomain.count) ||
      !baseDomain.devBounds.allocate(baseDomain.count)) {
    return false;
  }

  const BaseDeviceInput deviceInput = makeBaseDeviceInput(input, baseDomain);
  const BaseDeviceOutput deviceOutput{
      deviceMoments.get(), deviceStatuses.get(),
      baseDomain.devBounds.get()};

  if (!runUnrestrictedPass(config, baseDomain, deviceInput, deviceOutput, stream)) {
    return false;
  }

  cudaUtils::CudaBuffer<uint32_t> deviceOverflowCells;
  uint32_t overflowCount = 0;
  if (!buildOverflowList(deviceStatuses, baseDomain.count, deviceOverflowCells, overflowCount, stream)) {
    return false;
  }

  if (!retryOverflowCells(config, baseDomain, deviceInput, deviceOutput, deviceOverflowCells, overflowCount, stream)) {
    return false;
  }

  bool hasFailures = false;
  if (!detectBaseFailures(deviceStatuses, baseDomain.count, stream, hasFailures)) {
    return false;
  }
  if (hasFailures) {
    std::vector<RVDStatus> hostStatuses(baseDomain.count);
    if (!downloadStatuses(deviceStatuses, hostStatuses, stream, "download base statuses") || !reportBaseFailures(hostStatuses)) {
      return false;
    }
  }

  baseDomain.devBaseMoments = std::move(deviceMoments);
  return true;
}

} // namespace voronoi
