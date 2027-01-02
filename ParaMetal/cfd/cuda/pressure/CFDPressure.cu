#include "../../CFDSolver.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include "../../../cuda/CudaCheck.cuh"
#include "../../../cuda/amg/CudaAmgSpmv.cuh"
#include "../momentum/CFDMomentumKernels.cuh"

#include <cub/cub.cuh>

namespace cfd::pressureKernels {

constexpr uint32_t BlockSize = 256u;

__global__ void countPressureFactorKernel(
    uint32_t cellCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    uint32_t* __restrict__ counts,
    double3* __restrict__ outletAreas,
    uint32_t* __restrict__ error) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    uint32_t count = 0u;
    double3 outlet = make_double3(0.0, 0.0, 0.0);
    for (uint32_t i = incidenceOffsets[cell]; i < incidenceOffsets[cell + 1u]; ++i) {
        const uint32_t face = incidenceFaceIndex(incidenceFaces[i]);
        if (face < faceCount) {
            ++count;
            continue;
        }
        const uint32_t boundaryIndex = face - faceCount;
        if (boundaryIndex >= boundaryFaceCount) {
            atomicOr(error, ErrorInvalidBoundary);
            continue;
        }
        const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
        if (boundary.boundaryCondition >= boundaryConditionCount) {
            atomicOr(error, ErrorInvalidBoundary);
            continue;
        }
        if (boundaryConditions[boundary.boundaryCondition].type ==
            BoundaryTypePressureOutlet) {
            outlet.x += double(boundary.areaVector.x);
            outlet.y += double(boundary.areaVector.y);
            outlet.z += double(boundary.areaVector.z);
        }
    }
    counts[cell] = count;
    outletAreas[cell] = outlet;
}

__global__ void finishPressureFactorOffsetsKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ counts,
    uint32_t* __restrict__ offsets) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        offsets[cellCount] = offsets[cellCount - 1u] + counts[cellCount - 1u];
    }
}

__global__ void fillPressureFactorKernel(
    uint32_t cellCount,
    uint32_t faceCount,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreas,
    const uint32_t* __restrict__ factorOffsets,
    uint32_t* __restrict__ neighbors,
    float3* __restrict__ halfAreas,
    uint32_t* __restrict__ error) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    uint32_t output = factorOffsets[cell];
    for (uint32_t i = incidenceOffsets[cell]; i < incidenceOffsets[cell + 1u]; ++i) {
        const uint32_t incidence = incidenceFaces[i];
        const uint32_t face = incidenceFaceIndex(incidence);
        if (face >= faceCount) continue;
        const uint2 cells = faceCells[face];
        const bool negative = incidenceIsNegative(incidence);
        if (cells.x >= cellCount || cells.y >= cellCount ||
            cells.x == cells.y ||
            cell != (negative ? cells.y : cells.x) ||
            output >= factorOffsets[cell + 1u]) {
            atomicOr(error, ErrorInvalidOperator);
            continue;
        }
        const float scale = negative ? -0.5f : 0.5f;
        const float4 area = faceAreas[face];
        neighbors[output] = negative ? cells.x : cells.y;
        halfAreas[output] = make_float3(scale * area.x, scale * area.y, scale * area.z);
        ++output;
    }
    if (output != factorOffsets[cell + 1u]) {
        atomicOr(error, ErrorInvalidOperator);
    }
}

__global__ void markOutletComponentsKernel(
    uint32_t cellCount,
    uint32_t boundaryFaceCount,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const uint32_t* __restrict__ components,
    uint32_t componentCount,
    uint32_t* __restrict__ componentHasOutlet,
    uint32_t* __restrict__ error) {
    const uint32_t boundaryIndex = blockIdx.x * blockDim.x + threadIdx.x;
    if (boundaryIndex >= boundaryFaceCount) return;
    const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
    if (boundary.cell >= cellCount) {
        atomicOr(error, ErrorInvalidBoundary);
        return;
    }
    const uint32_t conditionIndex = boundary.boundaryCondition;
    if (conditionIndex >= boundaryConditionCount) {
        atomicOr(error, ErrorInvalidBoundary);
        return;
    }
    if (boundaryConditions[conditionIndex].type !=
        BoundaryTypePressureOutlet) {
        return;
    }
    const uint32_t component = components[boundary.cell];
    if (component >= componentCount) {
        atomicOr(error, ErrorInvalidOperator);
        return;
    }
    componentHasOutlet[component] = 1u;
}

__global__ void selectGaugeCellsKernel(
    uint32_t cellCount,
    const uint32_t* __restrict__ components,
    const uint32_t* __restrict__ componentHasOutlet,
    uint32_t componentCount,
    uint32_t* __restrict__ gaugeCell,
    uint32_t* __restrict__ error) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const uint32_t component = components[cell];
    if (component >= componentCount) {
        atomicOr(error, ErrorInvalidOperator);
        return;
    }
    if (componentHasOutlet[component] == 0u) {
        atomicMin(&gaugeCell[component], cell);
    }
}

__global__ void applyGaugeConstraintKernel(
    uint32_t cellCount,
    uint32_t componentCount,
    const uint32_t* __restrict__ components,
    const uint32_t* __restrict__ gaugeCell,
    const int* __restrict__ rowOffsets,
    int* __restrict__ columns,
    float* __restrict__ values,
    uint32_t* __restrict__ gaugeMask,
    uint32_t* __restrict__ error) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const uint32_t component = components[cell];
    if (component >= componentCount) {
        atomicOr(error, ErrorInvalidOperator);
        return;
    }
    const uint32_t reference = gaugeCell[component];
    if (reference == UINT32_MAX) return;
    const int rowBegin = rowOffsets[cell];
    const int rowEnd = rowOffsets[cell + 1u];
    bool hasDiagonal = false;
    if (cell == reference) {
        gaugeMask[cell] = 1u;
        for (int entry = rowBegin; entry < rowEnd; ++entry) {
            if (columns[entry] == int(reference)) {
                values[entry] = 1.0f;
                hasDiagonal = true;
            } else {
                values[entry] = 0.0f;
            }
        }
        if (!hasDiagonal) {
            atomicOr(error, ErrorInvalidOperator);
        }
    } else {
        for (int entry = rowBegin; entry < rowEnd; ++entry) {
            if (columns[entry] == int(reference)) {
                values[entry] = 0.0f;
            }
        }
    }
}
} // namespace cfd::pressureKernels

namespace cfd {

namespace {

struct CompatibleStencilEntry {
    uint32_t column = 0u;
    double value = 0.0;
};

struct CompatibleInternalFace {
    uint32_t neighbor = 0u;
    glm::dvec3 normal{0.0};
};

inline void sortAndMergeStencilRow(
    std::vector<CompatibleStencilEntry>& row) {
    std::sort(
        row.begin(), row.end(),
        [](const CompatibleStencilEntry& a, const CompatibleStencilEntry& b) {
            return a.column < b.column;
        });
}

inline void mergeStencilContributions(
    std::vector<CompatibleStencilEntry>& contributions,
    std::vector<CompatibleStencilEntry>& row) {
    std::sort(
        contributions.begin(), contributions.end(),
        [](const CompatibleStencilEntry& a, const CompatibleStencilEntry& b) {
            return a.column < b.column;
        });
    row.clear();
    for (const CompatibleStencilEntry& entry : contributions) {
        if (!row.empty() && row.back().column == entry.column) {
            row.back().value += entry.value;
        } else {
            row.push_back(entry);
        }
    }
}

inline double findStencilEntry(
    const std::vector<CompatibleStencilEntry>& row,
    uint32_t column) {
    for (const CompatibleStencilEntry& entry : row) {
        if (entry.column == column) return entry.value;
    }
    return 0.0;
}

inline void setStencilEntry(
    std::vector<CompatibleStencilEntry>& row,
    uint32_t column,
    double value) {
    for (CompatibleStencilEntry& entry : row) {
        if (entry.column == column) {
            entry.value = value;
            return;
        }
    }
    row.push_back({column, value});
}

} // namespace

bool CFDSolver::buildCompatiblePressureOperator(
    const CFDRuntime& runtime,
    cudaStream_t stream) {
    if (runtime.getFluidNodeCount() == 0u ||
        runtime.flowFaceCount() == 0u ||
        runtime.pressureComponentsCuda() == nullptr ||
        boundaryConditionGpu.size() < boundaryConditionCount() ||
        boundaryConditionCount() == 0u) {
        return false;
    }
    const uint32_t conditionCount = boundaryConditionCount();
    const uint32_t cellCount = runtime.getFluidNodeCount();
    const uint32_t faceCount = runtime.flowFaceCount();
    const uint32_t boundaryFaceCount = runtime.flowBoundaryFaceCount();
    const uint32_t componentCount = std::max(1u, runtime.getPressureComponentCount());
    cudaUtils::CudaBuffer<uint32_t> gaugeCell;

    if (pressure.compatibleGraphExec != nullptr) {
        cudaGraphExecDestroy(pressure.compatibleGraphExec);
        pressure.compatibleGraphExec = nullptr;
    }
    pressure.amg.reset();

    if (!pressure.error.allocate(2u) ||
        !pressure.componentHasOutlet.allocate(componentCount) ||
        !gaugeCell.allocate(componentCount) ||
        !pressure.gaugeMask.allocate(cellCount) ||
        !pressure.componentRhsSum.allocate(componentCount) ||
        !pressure.componentRhsAbsSum.allocate(componentCount) ||
        !pressure.x.allocate(cellCount) ||
        !pressure.b.allocate(cellCount) ||
        !pressure.bSolver.allocate(cellCount) ||
        !pressure.Ap.allocate(cellCount) ||
        !pressure.r.allocate(cellCount) ||
        !pressure.z.allocate(cellCount) ||
        !pressure.p.allocate(cellCount) ||
        !pressure.status.allocate(1u) ||
        !pressure.config.allocate(1u) ||
        !pressure.successFlag.allocate(1u)) {
        return false;
    }
    pressure.componentCount = componentCount;

    if (!cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.error.get(), 0, sizeof(uint32_t), stream),
            "clear compatible pressure error") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.error.get() + 1u, 0xff, sizeof(uint32_t), stream),
            "reset compatible pressure failure cell") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.componentHasOutlet.get(), 0,
                size_t(componentCount) * sizeof(uint32_t), stream),
            "clear pressure outlet components") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                gaugeCell.get(), 0xff,
                size_t(componentCount) * sizeof(uint32_t), stream),
            "initialize pressure gauge cells") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.gaugeMask.get(), 0,
                size_t(cellCount) * sizeof(uint32_t), stream),
            "clear pressure gauge mask")) {
        return false;
    }

    if (boundaryFaceCount > 0u) {
        const uint32_t boundaryBlocks = (boundaryFaceCount + pressureKernels::BlockSize - 1u) / pressureKernels::BlockSize;
        pressureKernels::markOutletComponentsKernel<<<
            boundaryBlocks, pressureKernels::BlockSize, 0u, stream>>>(
            cellCount, boundaryFaceCount, runtime.boundaryFacesCuda(),
            boundaryConditionGpu.get(), conditionCount,
            runtime.pressureComponentsCuda(),
            componentCount, pressure.componentHasOutlet.get(),
            pressure.error.get());
    }
    const uint32_t cellBlocks = (cellCount + pressureKernels::BlockSize - 1u) / pressureKernels::BlockSize;
    pressureKernels::selectGaugeCellsKernel<<<
        cellBlocks, pressureKernels::BlockSize, 0u, stream>>>(
        cellCount, runtime.pressureComponentsCuda(),
        pressure.componentHasOutlet.get(), componentCount,
        gaugeCell.get(), pressure.error.get());

    cudaUtils::CudaBuffer<uint32_t> factorCounts;
    cudaUtils::CudaBuffer<uint32_t> factorError;
    cudaUtils::CudaBuffer<uint8_t> factorScanTemp;
    size_t factorScanBytes = 0u;
    if (!factorCounts.allocate(cellCount) ||
        !factorError.allocate(1u) ||
        !pressure.factorOffsets.allocate(size_t(cellCount) + 1u) ||
        !pressure.factorOutletAreas.allocate(cellCount) ||
        !pressure.factorWork.allocate(cellCount) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(factorError.get(), 0, sizeof(uint32_t), stream),
            "clear pressure factor error")) {
        return false;
    }
    pressureKernels::countPressureFactorKernel<<<
        cellBlocks, pressureKernels::BlockSize, 0u, stream>>>(
        cellCount, faceCount, boundaryFaceCount,
        runtime.incidenceOffsetsCuda(), runtime.incidenceFacesCuda(),
        runtime.boundaryFacesCuda(), boundaryConditionGpu.get(),
        conditionCount,
        factorCounts.get(), pressure.factorOutletAreas.get(), factorError.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "count pressure factor entries") ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                nullptr, factorScanBytes, factorCounts.get(),
                pressure.factorOffsets.get(), int(cellCount), stream),
            "query pressure factor scan") ||
        !factorScanTemp.allocate(factorScanBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                factorScanTemp.get(), factorScanBytes, factorCounts.get(),
                pressure.factorOffsets.get(), int(cellCount), stream),
            "scan pressure factor entries")) {
        return false;
    }
    pressureKernels::finishPressureFactorOffsetsKernel<<<1u, 1u, 0u, stream>>>(
        cellCount, factorCounts.get(), pressure.factorOffsets.get());
    uint32_t factorNnz = 0u;
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "finish pressure factor offsets") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &factorNnz, pressure.factorOffsets.get() + cellCount,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read pressure factor size") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream),
                              "sync pressure factor size")) {
        return false;
    }
    if (uint64_t(factorNnz) != 2ull * uint64_t(faceCount)) {
        std::cerr << "[CFDPressure] invalid factor connectivity"
                  << " entries=" << factorNnz
                  << " expected=" << 2ull * uint64_t(faceCount) << '\n';
        return false;
    }
    if (factorNnz > 0u &&
        (!pressure.factorNeighbors.allocate(factorNnz) ||
         !pressure.factorHalfAreas.allocate(factorNnz))) {
        return false;
    }
    pressureKernels::fillPressureFactorKernel<<<
        cellBlocks, pressureKernels::BlockSize, 0u, stream>>>(
        cellCount, faceCount, runtime.incidenceOffsetsCuda(),
        runtime.incidenceFacesCuda(), runtime.faceCellsCuda(),
        runtime.faceAreaVectorsCuda(), pressure.factorOffsets.get(),
        pressure.factorNeighbors.get(), pressure.factorHalfAreas.get(),
        factorError.get());
    uint32_t factorHostError = 0u;
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "fill pressure factor entries") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &factorHostError, factorError.get(), sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream),
            "read pressure factor error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream),
                              "sync pressure factor construction") ||
        factorHostError != 0u) {
        std::cerr << "[CFDPressure] factorized operator construction failed"
                  << " error=" << factorHostError << '\n';
        return false;
    }
    factorCounts.reset();
    factorError.reset();
    factorScanTemp.reset();

    cudaPcg::PcgConfig config{};
    config.maxIterations = pressureMaxIterations;
    config.tolerance = pressureTolerance;
    config.absoluteTolerance = 0.0f;
    if (!pressure.config.uploadAsync(&config, 1u, stream) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.x.get(), 0, size_t(cellCount) * sizeof(float),
                stream),
            "clear compatible pressure solution") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                pressure.successFlag.get(), 0, sizeof(int), stream),
            "clear compatible pressure gate") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream),
            "sync before compatible pressure operator")) {
        return false;
    }

    std::vector<uint2> hostFaceCells(faceCount);
    std::vector<float4> hostFaceAreaVectors(faceCount);
    std::vector<CFDBoundaryFaceGpu> hostBoundary(boundaryFaceCount);
    std::vector<BoundaryConditionGpu> hostConditions(conditionCount);
    std::vector<float> hostVolumes(cellCount);
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                hostFaceCells.data(), runtime.faceCellsCuda(),
                size_t(faceCount) * sizeof(uint2),
                cudaMemcpyDeviceToHost, stream),
            "read internal face cells for compatible pressure") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                hostFaceAreaVectors.data(), runtime.faceAreaVectorsCuda(),
                size_t(faceCount) * sizeof(float4),
                cudaMemcpyDeviceToHost, stream),
            "read internal face areas for compatible pressure") ||
        (boundaryFaceCount > 0u &&
         !cudaUtils::cudaCheck(
             cudaMemcpyAsync(
                 hostBoundary.data(), runtime.boundaryFacesCuda(),
                 size_t(boundaryFaceCount) * sizeof(CFDBoundaryFaceGpu),
                 cudaMemcpyDeviceToHost, stream),
             "read boundary faces for compatible pressure")) ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                hostConditions.data(), boundaryConditionGpu.get(),
                size_t(conditionCount) * sizeof(BoundaryConditionGpu),
                cudaMemcpyDeviceToHost, stream),
            "read boundary conditions for compatible pressure") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                hostVolumes.data(), runtime.cellVolumesCuda(),
                size_t(cellCount) * sizeof(float), cudaMemcpyDeviceToHost,
                stream),
            "read cell volumes for compatible pressure") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream),
            "sync compatible pressure mesh")) {
        return false;
    }

    std::vector<std::vector<CompatibleInternalFace>> internalFaces(cellCount);
    std::vector<std::vector<glm::dvec3>> outletFaces(cellCount);
    std::vector<glm::dvec3> selectionSums(cellCount, glm::dvec3(0.0));
    for (uint32_t face = 0u; face < faceCount; ++face) {
        const uint2 cells = hostFaceCells[face];
        const float4 area = hostFaceAreaVectors[face];
        if (cells.x >= cellCount || cells.y >= cellCount) {
            return false;
        }
        const glm::dvec3 normal( double(area.x), double(area.y), double(area.z));
        internalFaces[cells.x].push_back({cells.y, normal});
        internalFaces[cells.y].push_back({cells.x, glm::dvec3(-normal)});
        selectionSums[cells.x] += 0.5 * normal;
        selectionSums[cells.y] -= 0.5 * normal;
    }
    for (uint32_t boundary = 0u; boundary < boundaryFaceCount; ++boundary) {
        const CFDBoundaryFaceGpu& face = hostBoundary[boundary];
        if (face.cell >= cellCount ||
            face.boundaryCondition >= conditionCount) {
            return false;
        }
        if (hostConditions[face.boundaryCondition].type !=
            BoundaryTypePressureOutlet) {
            continue;
        }
        const glm::dvec3 normal(double(face.areaVector.x), double(face.areaVector.y), double(face.areaVector.z));
        outletFaces[face.cell].push_back(normal);
        selectionSums[face.cell] += normal;
    }

    std::vector<std::vector<CompatibleStencilEntry>> rows(cellCount);
    for (uint32_t cell = 0u; cell < cellCount; ++cell) {
        const double volume = double(hostVolumes[cell]);
        if (!(volume > 0.0) || !std::isfinite(volume)) {
            return false;
        }
        std::vector<CompatibleStencilEntry>& row = rows[cell];
        std::vector<CompatibleStencilEntry> contributions;
        contributions.reserve(256u);
        double diagonal = 0.0;
        for (const CompatibleInternalFace& face : internalFaces[cell]) {
            const uint32_t neighbor = face.neighbor;
            if (neighbor >= cellCount || neighbor == cell) continue;
            const double neighborVolume = double(hostVolumes[neighbor]);
            if (!(neighborVolume > 0.0) ||
                !std::isfinite(neighborVolume)) {
                return false;
            }
            const glm::dvec3 normal = face.normal;
            diagonal += 0.5 * glm::dot(normal, selectionSums[cell]) / volume;
            contributions.push_back({neighbor, 0.5 * glm::dot(normal, selectionSums[neighbor]) / neighborVolume});
            for (const CompatibleInternalFace& other : internalFaces[cell]) {
                contributions.push_back({other.neighbor, -0.25 * glm::dot(normal, other.normal) / volume});
            }
            for (const CompatibleInternalFace& other : internalFaces[neighbor]) {
                contributions.push_back({other.neighbor, -0.25 * glm::dot(normal, other.normal) / neighborVolume});
            }
        }
        for (const glm::dvec3& outletNormal : outletFaces[cell]) {
            diagonal += glm::dot(outletNormal, selectionSums[cell]) / volume;
            for (const CompatibleInternalFace& other : internalFaces[cell]) {
                contributions.push_back(
                    {other.neighbor,
                     -0.5 * glm::dot(outletNormal, other.normal) / volume});
            }
        }
        contributions.push_back({cell, diagonal});
        mergeStencilContributions(contributions, row);
    }

    for (uint32_t cell = 0u; cell < cellCount; ++cell) {
        sortAndMergeStencilRow(rows[cell]);
        for (const CompatibleStencilEntry& entry : rows[cell]) {
            if (entry.column == cell || entry.column >= cellCount) continue;
            const double reverse =
                findStencilEntry(rows[entry.column], cell);
            if (reverse == 0.0) {
                setStencilEntry(rows[entry.column], cell, entry.value);
            }
        }
    }
    for (uint32_t cell = 0u; cell < cellCount; ++cell) {
        std::vector<CompatibleStencilEntry>& row = rows[cell];
        for (CompatibleStencilEntry& entry : row) {
            if (entry.column <= cell || entry.column >= cellCount) continue;
            const double reverse =
                findStencilEntry(rows[entry.column], cell);
            const double symmetric = 0.5 * (entry.value + reverse);
            entry.value = symmetric;
            setStencilEntry(rows[entry.column], cell, symmetric);
        }
        sortAndMergeStencilRow(row);
    }

    size_t nonzeroCount = 0u;
    for (const std::vector<CompatibleStencilEntry>& row : rows) {
        nonzeroCount += row.size();
    }
    if (nonzeroCount == 0u || nonzeroCount > size_t(INT32_MAX)) {
        return false;
    }
    std::vector<int> hostRowOffsets(size_t(cellCount) + 1u, 0);
    std::vector<int> hostColumns(nonzeroCount);
    std::vector<float> hostValues(nonzeroCount);
    size_t cursor = 0u;
    for (uint32_t cell = 0u; cell < cellCount; ++cell) {
        hostRowOffsets[cell] = int(cursor);
        for (const CompatibleStencilEntry& entry : rows[cell]) {
            hostColumns[cursor] = int(entry.column);
            hostValues[cursor] = float(entry.value);
            ++cursor;
        }
    }
    hostRowOffsets[cellCount] = int(cursor);

    cudaUtils::CudaBuffer<int> buildRowOffsets;
    cudaUtils::CudaBuffer<int> buildColumns;
    cudaUtils::CudaBuffer<float> buildValues;
    if (!buildRowOffsets.allocate(size_t(cellCount) + 1u) ||
        !buildColumns.allocate(nonzeroCount) ||
        !buildValues.allocate(nonzeroCount)) {
        return false;
    }
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                buildRowOffsets.get(), hostRowOffsets.data(),
                hostRowOffsets.size() * sizeof(int), cudaMemcpyHostToDevice,
                stream),
            "upload compatible row offsets") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                buildColumns.get(), hostColumns.data(),
                nonzeroCount * sizeof(int), cudaMemcpyHostToDevice, stream),
            "upload compatible columns") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                buildValues.get(), hostValues.data(),
                nonzeroCount * sizeof(float), cudaMemcpyHostToDevice, stream),
            "upload compatible values")) {
        return false;
    }

    pressureKernels::applyGaugeConstraintKernel<<<
        cellBlocks, pressureKernels::BlockSize, 0u, stream>>>(
        cellCount, pressure.componentCount,
        runtime.pressureComponentsCuda(), gaugeCell.get(),
        buildRowOffsets.get(), buildColumns.get(),
        buildValues.get(), pressure.gaugeMask.get(),
        pressure.error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch compatible pressure constraints")) {
        return false;
    }
    uint32_t hostError = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &hostError, pressure.error.get(), sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream),
            "read compatible pressure error") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream),
            "sync compatible pressure constraints")) {
        return false;
    }
    if (hostError != 0u) {
        std::cerr << "[CFDPressure] compatible pressure operator rejected " "error=" << hostError << std::endl;
        return false;
    }

    if (!pressure.amg.build(
            cellCount, uint32_t(buildValues.size()),
            buildRowOffsets, buildColumns, buildValues, stream)) {
        std::cerr << "[CFDPressure] AMG hierarchy build failed\n";
        return false;
    }
    return buildCompatiblePressureGraph();
}

bool CFDSolver::buildCompatiblePressureGraph() {
    if (fluidNodeCount == 0u ||
        pressure.x.get() == nullptr || pressure.bSolver.get() == nullptr ||
        pressure.Ap.get() == nullptr || pressure.r.get() == nullptr ||
        pressure.z.get() == nullptr || pressure.p.get() == nullptr ||
        pressure.status.get() == nullptr ||
        pressure.config.get() == nullptr) {
        return false;
    }
    if (!pressure.amg.valid()) {
        std::cerr << "[CFDPressure] AMG hierarchy unavailable\n";
        return false;
    }
    if (pressure.compatibleGraphExec != nullptr) {
        cudaGraphExecDestroy(pressure.compatibleGraphExec);
        pressure.compatibleGraphExec = nullptr;
    }
    pressure.compatibleGraphExec = cudaPcg::buildPcgGraphExec(
        fluidNodeCount, pressure.x.get(), pressure.bSolver.get(),
        pressure.Ap.get(), pressure.r.get(), pressure.z.get(),
        pressure.p.get(), pressure.factorizedOperator(runtime->cellVolumesCuda()),
        pressure.status.get(),
        pressure.config.get(), pressure.amg.levelsCuda(),
        pressure.amg.levelCount());
    if (pressure.compatibleGraphExec == nullptr) {
        std::cerr << "[CFDPressure] compatible PCG graph build failed\n";
        return false;
    }
    return true;
}

} // namespace cfd
