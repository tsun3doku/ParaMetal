#include "CudaAmgHierarchy.cuh"

#include "../CudaCheck.cuh"

#include <cub/cub.cuh>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/remove.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <iostream>
#include <utility>

namespace cudaAmg {

constexpr uint32_t BlockSize = 256u;
constexpr uint32_t MaxLevels = 16u;
constexpr uint32_t MatchingRounds = 32u;

constexpr uint32_t InvalidRowOffsets = 1u;
constexpr uint32_t InvalidColumn = 2u;
constexpr uint32_t InvalidValue = 4u;
constexpr uint32_t MissingDiagonal = 8u;
constexpr uint32_t NonPositiveDiagonal = 16u;
constexpr uint32_t DuplicateColumn = 32u;
constexpr uint32_t AsymmetricEntry = 64u;
constexpr uint32_t InvalidColumnOrder = 128u;
constexpr uint32_t InvalidPermutation = 1u;
constexpr uint32_t InvalidRemappedMatrix = 2u;

static __global__ void validateFineCsrKernel(
    uint32_t rowCount,
    uint32_t nnz,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    bool sortedColumns,
    uint32_t* __restrict__ error) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;

    if (row == 0u) {
        if (rowOffsets[0] != 0 || rowOffsets[rowCount] != int(nnz)) {
            atomicOr(error, InvalidRowOffsets);
        }
    }
    if (row >= rowCount) return;

    const int rowBegin = rowOffsets[row];
    const int rowEnd = rowOffsets[row + 1u];
    if (rowBegin < 0 || rowEnd < rowBegin || rowEnd > int(nnz)) {
        atomicOr(error, InvalidRowOffsets);
        return;
    }

    bool hasDiagonal = false;
    float diagonal = 0.0f;
    for (int entry = rowBegin; entry < rowEnd; ++entry) {
        const int column = columns[entry];
        const float value = values[entry];
        if (column < 0 || column >= int(rowCount)) {
            atomicOr(error, InvalidColumn);
            continue;
        }
        if (!isfinite(value)) {
            atomicOr(error, InvalidValue);
            continue;
        }
        if (column == int(row)) {
            hasDiagonal = true;
            diagonal = value;
        }
        if (sortedColumns) {
            if (entry > rowBegin && columns[entry - 1] >= column) {
                atomicOr(error, InvalidColumnOrder);
            }
        } else {
            for (int previous = rowBegin; previous < entry; ++previous) {
                if (columns[previous] == column) {
                    atomicOr(error, DuplicateColumn);
                    break;
                }
            }
        }
        if (column != int(row) && value != 0.0f) {
            const int transposeBegin = rowOffsets[column];
            const int transposeEnd = rowOffsets[column + 1u];
            if (transposeBegin < 0 || transposeEnd < transposeBegin ||
                transposeEnd > int(nnz)) {
                atomicOr(error, InvalidRowOffsets);
                continue;
            }
            int transposeEntry = -1;
            if (sortedColumns) {
                int low = transposeBegin;
                int high = transposeEnd;
                while (low < high) {
                    const int middle = low + (high - low) / 2;
                    if (columns[middle] < int(row)) low = middle + 1;
                    else high = middle;
                }
                if (low < transposeEnd && columns[low] == int(row)) {
                    transposeEntry = low;
                }
            } else {
                for (int transpose = transposeBegin;
                     transpose < transposeEnd; ++transpose) {
                    if (columns[transpose] == int(row)) {
                        transposeEntry = transpose;
                        break;
                    }
                }
            }
            if (transposeEntry < 0) {
                atomicOr(error, AsymmetricEntry);
            } else {
                const float transposeValue = values[transposeEntry];
                const float scale =
                    fmaxf(fabsf(value), fabsf(transposeValue));
                if (!isfinite(transposeValue) ||
                    fabsf(value - transposeValue) > 1.0e-5f * scale) {
                    atomicOr(error, AsymmetricEntry);
                }
            }
        }
    }
    if (!hasDiagonal) {
        atomicOr(error, MissingDiagonal);
    } else if (!(diagonal > 0.0f) || !isfinite(diagonal)) {
        atomicOr(error, NonPositiveDiagonal);
    }
}

static __global__ void computeRowDataKernel(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    float* __restrict__ diagonal,
    float* __restrict__ invAbsRowSum,
    uint32_t* __restrict__ isolated) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount) return;

    double absSum = 0.0;
    float diag = 0.0f;
    bool isIsolated = true;
    const int rowBegin = rowOffsets[row];
    const int rowEnd = rowOffsets[row + 1u];
    for (int entry = rowBegin; entry < rowEnd; ++entry) {
        const float value = values[entry];
        absSum += fabs(double(value));
        if (columns[entry] == int(row)) {
            diag = value;
        } else if (value != 0.0f) {
            isIsolated = false;
        }
    }
    if (diagonal != nullptr) diagonal[row] = diag;
    if (invAbsRowSum != nullptr) {
        invAbsRowSum[row] = absSum > 0.0 ? float(1.0 / absSum) : 1.0f;
    }
    if (isolated != nullptr) isolated[row] = isIsolated ? 1u : 0u;
}

__global__ void invertPermutationKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ solverToPhysical,
    uint32_t* __restrict__ physicalToSolver) {
    const uint32_t solverRow = blockIdx.x * blockDim.x + threadIdx.x;
    if (solverRow >= rowCount) return;
    physicalToSolver[solverToPhysical[solverRow]] = solverRow;
}

__global__ void identityPermutationKernel(
    uint32_t rowCount,
    uint32_t* __restrict__ physicalToSolver,
    uint32_t* __restrict__ solverToPhysical) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount) return;
    physicalToSolver[row] = row;
    solverToPhysical[row] = row;
}

__global__ void permutedRowLengthsKernel(
    uint32_t rowCount,
    const int* __restrict__ oldRowOffsets,
    const uint32_t* __restrict__ solverToPhysical,
    int* __restrict__ lengths,
    int* __restrict__ newRowOffsets,
    uint32_t nnz) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index == rowCount) {
        newRowOffsets[rowCount] = int(nnz);
        return;
    }
    if (index >= rowCount) return;
    const uint32_t oldRow = solverToPhysical[index];
    lengths[index] =
        oldRowOffsets[oldRow + 1u] - oldRowOffsets[oldRow];
}

__global__ void remapCsrRowsKernel(
    uint32_t rowCount,
    const int* __restrict__ oldRowOffsets,
    const int* __restrict__ oldColumns,
    const float* __restrict__ oldValues,
    const int* __restrict__ newRowOffsets,
    int* __restrict__ remappedColumns,
    float* __restrict__ remappedValues,
    const uint32_t* __restrict__ physicalToSolver,
    const uint32_t* __restrict__ solverToPhysical) {
    const uint32_t newRow = blockIdx.x * blockDim.x + threadIdx.x;
    if (newRow >= rowCount) return;
    const uint32_t oldRow = solverToPhysical[newRow];
    const int oldBegin = oldRowOffsets[oldRow];
    const int oldEnd = oldRowOffsets[oldRow + 1u];
    int position = newRowOffsets[newRow];
    for (int entry = oldBegin; entry < oldEnd; ++entry, ++position) {
        remappedColumns[position] =
            int(physicalToSolver[uint32_t(oldColumns[entry])]);
        remappedValues[position] = oldValues[entry];
    }
}

__global__ void validateReorderKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ physicalToSolver,
    const uint32_t* __restrict__ solverToPhysical,
    const int* __restrict__ oldRowOffsets,
    const int* __restrict__ oldColumns,
    const float* __restrict__ oldValues,
    const int* __restrict__ newRowOffsets,
    const int* __restrict__ remappedColumns,
    const float* __restrict__ remappedValues,
    uint32_t* __restrict__ error) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= rowCount) return;
    const uint32_t solverRow = physicalToSolver[index];
    if (solverRow >= rowCount ||
        solverToPhysical[solverRow] != index) {
        atomicOr(error, InvalidPermutation);
    }

    const uint32_t oldRow = solverToPhysical[index];
    const int oldBegin = oldRowOffsets[oldRow];
    const int oldEnd = oldRowOffsets[oldRow + 1u];
    const int newBegin = newRowOffsets[index];
    const int newEnd = newRowOffsets[index + 1u];
    if (newEnd - newBegin != oldEnd - oldBegin) {
        atomicOr(error, InvalidRemappedMatrix);
        return;
    }
    int position = newBegin;
    for (int entry = oldBegin; entry < oldEnd; ++entry, ++position) {
        if (remappedColumns[position] !=
                int(physicalToSolver[uint32_t(oldColumns[entry])]) ||
            remappedValues[position] != oldValues[entry]) {
            atomicOr(error, InvalidRemappedMatrix);
        }
    }
}

static __device__ double normalizedCouplingStrength(
    float value,
    float rowDiagonal,
    float columnDiagonal) {
    const double scale = sqrt(double(rowDiagonal)) * sqrt(double(columnDiagonal));
    if (!(scale > 0.0) || !isfinite(scale)) return -1.0;
    return fabs(double(value)) / scale;
}

static __global__ void findStrongestUnmatchedNeighborKernel(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const float* __restrict__ diagonal,
    const uint32_t* __restrict__ matched,
    uint32_t* __restrict__ neighbor) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount || matched[row] != 0u) return;

    const float rowDiagonal = fabsf(diagonal[row]);
    if (!(rowDiagonal > 0.0f)) {
        neighbor[row] = row;
        return;
    }

    uint32_t best = row;
    double bestStrength = 0.0;
    const int rowBegin = rowOffsets[row];
    const int rowEnd = rowOffsets[row + 1u];
    for (int entry = rowBegin; entry < rowEnd; ++entry) {
        const uint32_t column = uint32_t(columns[entry]);
        if (column == row || column >= rowCount || matched[column] != 0u) {
            continue;
        }
        const double strength = normalizedCouplingStrength(
            values[entry], diagonal[row], diagonal[column]);
        if (strength > 0.0 &&
            (strength > bestStrength ||
             (strength == bestStrength && column < best))) {
            bestStrength = strength;
            best = column;
        }
    }
    neighbor[row] = best;
}

static __global__ void markMutualPairsKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ neighbor,
    const uint32_t* __restrict__ matched,
    uint32_t* __restrict__ root,
    uint32_t* __restrict__ isRoot,
    uint32_t* __restrict__ nextMatched) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount) return;

    nextMatched[row] = matched[row];

    if (matched[row] != 0u) return;

    const uint32_t other = neighbor[row];

    if (other == row || other >= rowCount ||
        matched[other] != 0u ||
        neighbor[other] != row)
        return;

    root[row] = min(row, other);

    if (row < other)
        isRoot[row] = 1u;

    nextMatched[row] = 1u;
}

static __global__ void markSingletonRootsKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ matched,
    uint32_t* __restrict__ root,
    uint32_t* __restrict__ isRoot) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rowCount && matched[row] == 0u) {
        root[row] = row;
        isRoot[row] = 1u;
    }
}

static __global__ void assignAggregateIdsKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ root,
    const uint32_t* __restrict__ rootIds,
    const uint32_t* __restrict__ isolated,
    bool includeIsolated,
    uint32_t* __restrict__ aggregate) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rowCount && (includeIsolated || isolated[row] == 0u)) {
        aggregate[row] = rootIds[root[row]];
    }
}

static __global__ void countAggregateMembersKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ aggregate,
    uint32_t* __restrict__ memberCounts) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rowCount && aggregate[row] != InvalidAggregate) {
        atomicAdd(&memberCounts[aggregate[row]], 1u);
    }
}

static __global__ void fillAggregateMembersKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ aggregate,
    uint32_t* __restrict__ memberCursors,
    uint32_t* __restrict__ members) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rowCount && aggregate[row] != InvalidAggregate) {
        const uint32_t aggregateId = aggregate[row];
        const uint32_t member = atomicAdd(&memberCursors[aggregateId], 1u);
        members[member] = row;
    }
}

static bool buildAggregateLists(
    uint32_t rowCount,
    uint32_t aggregateCount,
    const uint32_t* aggregate,
    cudaUtils::CudaBuffer<uint32_t>& aggregateOffsets,
    cudaUtils::CudaBuffer<uint32_t>& aggregateMembers,
    uint32_t& memberCount,
    cudaStream_t stream) {
    cudaUtils::CudaBuffer<uint32_t> memberCounts;
    cudaUtils::CudaBuffer<uint8_t> scanTemp;
    if (rowCount == 0u || aggregateCount == 0u || aggregate == nullptr ||
        !memberCounts.allocate(aggregateCount) ||
        !aggregateOffsets.allocate(size_t(aggregateCount) + 1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                memberCounts.get(), 0,
                size_t(aggregateCount) * sizeof(uint32_t), stream),
            "clear AMG aggregate member counts") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                aggregateOffsets.get(), 0, sizeof(uint32_t), stream),
            "clear AMG aggregate offset head")) {
        return false;
    }

    const uint32_t blocks = (rowCount + BlockSize - 1u) / BlockSize;
    countAggregateMembersKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, aggregate, memberCounts.get());
    size_t scanBytes = 0u;
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "count AMG aggregate members") ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::InclusiveSum(
                nullptr, scanBytes, memberCounts.get(),
                aggregateOffsets.get() + 1u, int(aggregateCount), stream),
            "query AMG aggregate member scan") ||
        !scanTemp.allocate(scanBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::InclusiveSum(
                scanTemp.get(), scanBytes, memberCounts.get(),
                aggregateOffsets.get() + 1u, int(aggregateCount), stream),
            "scan AMG aggregate members")) {
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &memberCount, aggregateOffsets.get() + aggregateCount,
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
        "read AMG aggregate member count") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream), "sync AMG aggregate member scan") ||
        memberCount == 0u || memberCount > rowCount ||
        !aggregateMembers.allocate(memberCount) ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                memberCounts.get(), aggregateOffsets.get(),
                size_t(aggregateCount) * sizeof(uint32_t),
                cudaMemcpyDeviceToDevice, stream),
            "initialize AMG aggregate member cursors")) {
        return false;
    }

    fillAggregateMembersKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, aggregate, memberCounts.get(), aggregateMembers.get());
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "fill AMG aggregate members");
}

static __global__ void composeAggregateKernel(
    uint32_t rowCount,
    const uint32_t* __restrict__ firstAggregate,
    const uint32_t* __restrict__ secondAggregate,
    uint32_t* __restrict__ composedAggregate) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount) return;
    const uint32_t intermediate = firstAggregate[row];
    composedAggregate[row] = intermediate == InvalidAggregate
        ? InvalidAggregate
        : secondAggregate[intermediate];
}

static __global__ void packCoarseEntriesKernel(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const uint32_t* __restrict__ aggregate,
    uint64_t* __restrict__ keys,
    double* __restrict__ sums) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount) return;
    const int rowBegin = rowOffsets[row];
    const int rowEnd = rowOffsets[row + 1u];
    if (aggregate[row] == InvalidAggregate) {
        for (int entry = rowBegin; entry < rowEnd; ++entry) {
            keys[entry] = ~uint64_t(0u);
            sums[entry] = 0.0;
        }
        return;
    }
    const uint32_t coarseRow = aggregate[row];
    for (int entry = rowBegin; entry < rowEnd; ++entry) {
        const uint32_t coarseColumn = aggregate[uint32_t(columns[entry])];
        if (coarseColumn == InvalidAggregate || values[entry] == 0.0f) {
            keys[entry] = ~uint64_t(0u);
            sums[entry] = 0.0;
            continue;
        }
        keys[entry] = (uint64_t(coarseRow) << 32u) | uint64_t(coarseColumn);
        sums[entry] = double(values[entry]);
    }
}

static __global__ void countCoarseRowsKernel(
    uint32_t uniqueCount,
    const uint64_t* __restrict__ uniqueKeys,
    int* __restrict__ rowCounts) {
    const uint32_t entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < uniqueCount) {
        const uint32_t coarseRow = uint32_t(uniqueKeys[entry] >> 32u);
        atomicAdd(&rowCounts[coarseRow], 1);
    }
}

static __global__ void fillCoarseCsrKernel(
    uint32_t uniqueCount,
    const uint64_t* __restrict__ uniqueKeys,
    const double* __restrict__ uniqueValues,
    int* __restrict__ columns,
    float* __restrict__ values) {
    const uint32_t entry = blockIdx.x * blockDim.x + threadIdx.x;
    if (entry < uniqueCount) {
        columns[entry] = int(uint32_t(uniqueKeys[entry] & 0xffffffffu));
        values[entry] = float(uniqueValues[entry]);
    }
}

struct RemoveInvalidTriplet {
    template <typename Tuple>
    __host__ __device__ bool operator()(
        const Tuple& item) const {
        return thrust::get<0>(item) == ~uint64_t(0u) ||
               thrust::get<1>(item) == 0.0;
    }
};

static __global__ void buildDenseCoarseKernel(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    double* __restrict__ dense) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rowCount) return;

    double* denseRow = dense + size_t(row) * rowCount;
    for (uint32_t column = 0u; column < rowCount; ++column) {
        denseRow[column] = 0.0;
    }
    const int rowBegin = rowOffsets[row];
    const int rowEnd = rowOffsets[row + 1u];
    for (int entry = rowBegin; entry < rowEnd; ++entry) {
        denseRow[columns[entry]] = double(values[entry]);
    }
}

static __global__ void choleskyCoarseKernel(
    uint32_t rowCount,
    double* __restrict__ dense,
    uint32_t* __restrict__ error) {
    if (blockIdx.x != 0u || threadIdx.x != 0u) return;

    for (uint32_t row = 0u; row < rowCount; ++row) {
        for (uint32_t column = 0u; column <= row; ++column) {
            double sum = dense[size_t(row) * rowCount + column];
            for (uint32_t k = 0u; k < column; ++k) {
                sum -= dense[size_t(row) * rowCount + k] * dense[size_t(column) * rowCount + k];
            }
            if (row == column) {
                if (!(sum > 0.0) || !isfinite(sum)) {
                    atomicOr(error, 1u);
                    return;
                }
                dense[size_t(row) * rowCount + column] = sqrt(sum);
            } else {
                const double diagonal = dense[size_t(column) * rowCount + column];
                if (!(diagonal > 0.0) || !isfinite(diagonal)) {
                    atomicOr(error, 1u);
                    return;
                }
                dense[size_t(row) * rowCount + column] = sum / diagonal;
            }
        }
    }
}

struct CoarseInverseValidation {
    double maxResidual;
    double matrixNorm;
    double inverseNorm;
    uint32_t nonFinite;
};

static __device__ inline void atomicMaxNonNegativeDouble(
    double* address,
    double value) {
    if (!isfinite(value) || value < 0.0) return;
    unsigned long long* bits =
        reinterpret_cast<unsigned long long*>(address);
    atomicMax(bits, static_cast<unsigned long long>(
        __double_as_longlong(value)));
}

static __global__ void invertCholeskyCoarseKernel(
    uint32_t rowCount,
    const double* __restrict__ factor,
    double* __restrict__ inverse) {
    if (blockIdx.x != 0u) return;
    for (uint32_t column = threadIdx.x; column < rowCount;
         column += blockDim.x) {
        double* inverseColumn =
            inverse + size_t(column) * rowCount;
        for (uint32_t row = 0u; row < rowCount; ++row) {
            const double* factorRow =
                factor + size_t(row) * rowCount;
            double sum = row == column ? 1.0 : 0.0;
            for (uint32_t k = 0u; k < row; ++k) {
                sum -= factorRow[k] * inverseColumn[k];
            }
            inverseColumn[row] = sum / factorRow[row];
        }
        for (uint32_t reverse = rowCount; reverse > 0u; --reverse) {
            const uint32_t row = reverse - 1u;
            double sum = inverseColumn[row];
            for (uint32_t k = row + 1u; k < rowCount; ++k) {
                sum -= factor[size_t(k) * rowCount + row] *
                       inverseColumn[k];
            }
            inverseColumn[row] =
                sum / factor[size_t(row) * rowCount + row];
        }
    }
}

static __global__ void symmetrizeCoarseInverseKernel(
    uint32_t rowCount,
    double* __restrict__ inverse) {
    if (blockIdx.x != 0u) return;
    const uint32_t total = rowCount * rowCount;
    for (uint32_t entry = threadIdx.x; entry < total;
         entry += blockDim.x) {
        const uint32_t row = entry / rowCount;
        const uint32_t column = entry % rowCount;
        if (row < column) {
            const size_t upper =
                size_t(column) * rowCount + row;
            const size_t lower =
                size_t(row) * rowCount + column;
            const double average =
                0.5 * (inverse[upper] + inverse[lower]);
            inverse[upper] = average;
            inverse[lower] = average;
        }
    }
}

static __global__ void validateCoarseInverseKernel(
    uint32_t rowCount,
    const int* __restrict__ rowOffsets,
    const int* __restrict__ columns,
    const float* __restrict__ values,
    const double* __restrict__ inverse,
    CoarseInverseValidation* __restrict__ result) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < rowCount) {
        const uint32_t row = index;
        double rowNorm = 0.0;
        for (int entry = rowOffsets[row];
             entry < rowOffsets[row + 1u]; ++entry) {
            rowNorm += fabs(double(values[entry]));
        }
        if (!isfinite(rowNorm)) atomicOr(&result->nonFinite, 1u);
        atomicMaxNonNegativeDouble(&result->matrixNorm, rowNorm);

        double inverseRowNorm = 0.0;
        for (uint32_t column = 0u; column < rowCount; ++column) {
            const double value =
                inverse[size_t(column) * rowCount + row];
            if (!isfinite(value)) atomicOr(&result->nonFinite, 2u);
            inverseRowNorm += fabs(value);
        }
        if (!isfinite(inverseRowNorm)) {
            atomicOr(&result->nonFinite, 4u);
        }
        atomicMaxNonNegativeDouble(
            &result->inverseNorm, inverseRowNorm);
    }

    const uint32_t total = rowCount * rowCount;
    const uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t entry = index; entry < total; entry += stride) {
        const uint32_t row = entry / rowCount;
        const uint32_t column = entry % rowCount;
        double sum = 0.0;
        for (int e = rowOffsets[row];
             e < rowOffsets[row + 1u]; ++e) {
            const uint32_t k = uint32_t(columns[e]);
            sum += double(values[e]) *
                   inverse[size_t(column) * rowCount + k];
        }
        const double expected = row == column ? 1.0 : 0.0;
        const double error = fabs(sum - expected);
        if (!isfinite(error)) {
            atomicOr(&result->nonFinite, 8u);
        } else {
            atomicMaxNonNegativeDouble(
                &result->maxResidual, error);
        }
    }
}

static bool buildCsrFromTriplets(
    uint32_t rowCount,
    uint32_t candidateCount,
    uint64_t* keys,
    double* sums,
    cudaUtils::CudaBuffer<int>& rowOffsets,
    cudaUtils::CudaBuffer<int>& columns,
    cudaUtils::CudaBuffer<float>& values,
    uint32_t& nnz,
    cudaStream_t stream) {
    cudaUtils::CudaBuffer<uint64_t> uniqueKeys;
    cudaUtils::CudaBuffer<double> uniqueSums;
    cudaUtils::CudaBuffer<int> rowCounts;
    cudaUtils::CudaBuffer<uint8_t> scanTemp;
    if (rowCount == 0u || candidateCount == 0u ||
        !uniqueKeys.allocate(candidateCount) ||
        !uniqueSums.allocate(candidateCount) ||
        !rowCounts.allocate(rowCount)) {
        return false;
    }

    thrust::device_ptr<uint64_t> keyPtr(keys);
    thrust::device_ptr<double> sumPtr(sums);
    thrust::sort_by_key(
        thrust::cuda::par.on(stream), keyPtr, keyPtr + candidateCount,
        sumPtr, thrust::less<uint64_t>());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "sort AMG sparse triplets")) {
        return false;
    }
    thrust::device_ptr<uint64_t> uniqueKeyPtr(uniqueKeys.get());
    thrust::device_ptr<double> uniqueSumPtr(uniqueSums.get());
    const auto reduced = thrust::reduce_by_key(
        thrust::cuda::par.on(stream), keyPtr, keyPtr + candidateCount,
        sumPtr, uniqueKeyPtr, uniqueSumPtr);
    uint32_t reducedCount = uint32_t(
        thrust::raw_pointer_cast(reduced.first) -
        thrust::raw_pointer_cast(uniqueKeys.get()));
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "reduce AMG sparse triplets") ||
        reducedCount == 0u || reducedCount > uint32_t(INT_MAX)) {
        return false;
    }
    auto uniqueTriplets = thrust::make_zip_iterator(thrust::make_tuple(uniqueKeyPtr, uniqueSumPtr));
    const auto compacted = thrust::remove_if(thrust::cuda::par.on(stream), uniqueTriplets, uniqueTriplets + reducedCount, RemoveInvalidTriplet{});
    nnz = uint32_t(compacted - uniqueTriplets);
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "compact AMG zero and invalid triplets") ||
        nnz == 0u ||
        !rowOffsets.allocate(size_t(rowCount) + 1u) ||
        !columns.allocate(nnz) || !values.allocate(nnz) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                rowCounts.get(), 0, size_t(rowCount) * sizeof(int), stream),
            "clear AMG sparse row counts") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(rowOffsets.get(), 0, sizeof(int), stream),
            "clear AMG sparse offset head")) {
        return false;
    }

    const uint32_t entryBlocks = (nnz + BlockSize - 1u) / BlockSize;
    countCoarseRowsKernel<<<entryBlocks, BlockSize, 0u, stream>>>(
        nnz, uniqueKeys.get(), rowCounts.get());
    size_t scanBytes = 0u;
    if (!cudaUtils::cudaCheck(
            cub::DeviceScan::InclusiveSum(
                nullptr, scanBytes, rowCounts.get(), rowOffsets.get() + 1u,
                int(rowCount), stream),
            "query AMG sparse row scan") ||
        !scanTemp.allocate(scanBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::InclusiveSum(
                scanTemp.get(), scanBytes, rowCounts.get(),
                rowOffsets.get() + 1u, int(rowCount), stream),
            "scan AMG sparse row offsets")) {
        return false;
    }

    fillCoarseCsrKernel<<<entryBlocks, BlockSize, 0u, stream>>>(
        nnz, uniqueKeys.get(), uniqueSums.get(), columns.get(), values.get());
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "fill AMG sparse CSR");
}

static bool validateCsrMatrix(
    uint32_t rowCount,
    uint32_t nnz,
    const int* rowOffsets,
    const int* columns,
    const float* values,
    cudaStream_t stream,
    bool sortedColumns = false) {
    cudaUtils::CudaBuffer<uint32_t> error;
    uint32_t hostError = 0u;
    if (!error.allocate(1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream),
            "clear AMG validation error")) {
        return false;
    }
    const uint32_t blocks = (rowCount + BlockSize - 1u) / BlockSize;
    validateFineCsrKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, nnz, rowOffsets, columns, values,
        sortedColumns, error.get());
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "launch AMG CSR validation") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &hostError, error.get(), sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream),
            "read AMG CSR validation") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync AMG CSR validation")) {
        return false;
    }
    if (hostError != 0u) {
        std::cerr << "[AMG] CSR validation failed"
                  << " rows=" << rowCount << " nnz=" << nnz
                  << " errorMask=" << hostError << " invariants=";
        if ((hostError & InvalidRowOffsets) != 0u) std::cerr << " rowOffsets";
        if ((hostError & InvalidColumn) != 0u) std::cerr << " columnRange";
        if ((hostError & InvalidValue) != 0u) std::cerr << " finiteValues";
        if ((hostError & MissingDiagonal) != 0u) std::cerr << " diagonalPresent";
        if ((hostError & NonPositiveDiagonal) != 0u) std::cerr << " diagonalPositive";
        if ((hostError & DuplicateColumn) != 0u) std::cerr << " uniqueColumns";
        if ((hostError & InvalidColumnOrder) != 0u) std::cerr << " columnOrder";
        if ((hostError & AsymmetricEntry) != 0u) std::cerr << " symmetry";
        std::cerr << '\n';
        return false;
    }
    return true;
}

static bool buildGalerkinMatrix(
    uint32_t rowCount,
    uint32_t nnz,
    uint32_t coarseRows,
    const int* rowOffsets,
    const int* columns,
    const float* values,
    const uint32_t* aggregate,
    cudaUtils::CudaBuffer<int>& coarseRowOffsets,
    cudaUtils::CudaBuffer<int>& coarseColumns,
    cudaUtils::CudaBuffer<float>& coarseValues,
    uint32_t& coarseNnz,
    cudaStream_t stream) {
    cudaUtils::CudaBuffer<uint64_t> keys;
    cudaUtils::CudaBuffer<double> sums;
    if (rowCount == 0u || nnz == 0u || coarseRows == 0u || !keys.allocate(nnz) || !sums.allocate(nnz)) {
        return false;
    }

    packCoarseEntriesKernel<<<
        (rowCount + BlockSize - 1u) / BlockSize, BlockSize, 0u, stream>>>(
        rowCount, rowOffsets, columns, values, aggregate, keys.get(),
        sums.get());

    return cudaUtils::cudaCheck(cudaGetLastError(), "pack AMG Galerkin entries") &&
           buildCsrFromTriplets(coarseRows, nnz, keys.get(), sums.get(), coarseRowOffsets, coarseColumns, coarseValues, coarseNnz, stream) &&
           validateCsrMatrix(coarseRows, coarseNnz, coarseRowOffsets.get(), coarseColumns.get(), coarseValues.get(), stream, true);
}

bool AmgHierarchy::buildAggregation(
    uint32_t rowCount,
    const int* rowOffsets,
    const int* columns,
    const float* values,
    cudaUtils::CudaBuffer<uint32_t>& aggregate,
    uint32_t& aggregateCount,
    cudaStream_t stream,
    bool includeIsolated) {
    cudaUtils::CudaBuffer<float> diagonal;
    cudaUtils::CudaBuffer<uint32_t> neighbor;
    cudaUtils::CudaBuffer<uint32_t> root;
    cudaUtils::CudaBuffer<uint32_t> isRoot;
    cudaUtils::CudaBuffer<uint32_t> matched;
    cudaUtils::CudaBuffer<uint32_t> nextMatched;
    cudaUtils::CudaBuffer<uint32_t> rootIds;
    cudaUtils::CudaBuffer<uint32_t> isolated;
    cudaUtils::CudaBuffer<uint8_t> scanTemp;

    if (!diagonal.allocate(rowCount) ||
        !neighbor.allocate(rowCount) ||
        !root.allocate(rowCount) ||
        !isRoot.allocate(rowCount) ||
        !matched.allocate(rowCount) ||
        !nextMatched.allocate(rowCount) ||
        !rootIds.allocate(rowCount) ||
        !aggregate.allocate(rowCount) ||
        !isolated.allocate(rowCount) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                aggregate.get(), 0xff,
                size_t(rowCount) * sizeof(uint32_t), stream),
            "initialize AMG aggregate ids") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                isRoot.get(), 0,
                size_t(rowCount) * sizeof(uint32_t), stream),
            "clear AMG aggregate roots") ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                matched.get(), 0,
                size_t(rowCount) * sizeof(uint32_t), stream),
            "clear AMG aggregate matching")) {
        return false;
    }

    const uint32_t blocks = (rowCount + BlockSize - 1u) / BlockSize;
    computeRowDataKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, rowOffsets, columns, values, diagonal.get(), nullptr,
        isolated.get());
    if (!includeIsolated && !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                matched.get(), isolated.get(),
                size_t(rowCount) * sizeof(uint32_t),
                cudaMemcpyDeviceToDevice, stream),
            "copy AMG isolated rows")) {
        return false;
    }
    for (uint32_t round = 0u; round < MatchingRounds; ++round) {
        findStrongestUnmatchedNeighborKernel<<<
            blocks, BlockSize, 0u, stream>>>(
            rowCount, rowOffsets, columns, values, diagonal.get(),
            matched.get(), neighbor.get());
        markMutualPairsKernel<<<blocks, BlockSize, 0u, stream>>>(
            rowCount, neighbor.get(), matched.get(), root.get(),
            isRoot.get(), nextMatched.get());
        matched.swap(nextMatched);
    }
    markSingletonRootsKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, matched.get(), root.get(), isRoot.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch AMG aggregation preparation")) {
        return false;
    }

    size_t rootScanBytes = 0u;
    if (!cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                nullptr, rootScanBytes, isRoot.get(), rootIds.get(),
                int(rowCount), stream),
            "query AMG root scan") ||
        !scanTemp.allocate(rootScanBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                scanTemp.get(), rootScanBytes, isRoot.get(),
                rootIds.get(), int(rowCount), stream),
            "scan AMG aggregate roots")) {
        return false;
    }

    uint32_t rootTail = 0u;
    uint32_t isRootTail = 0u;
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &rootTail, rootIds.get() + (rowCount - 1u),
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read AMG root count") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &isRootTail, isRoot.get() + (rowCount - 1u),
                sizeof(uint32_t), cudaMemcpyDeviceToHost, stream),
            "read AMG final root flag") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream), "sync AMG root count")) {
        return false;
    }
    aggregateCount = rootTail + isRootTail;
    if (aggregateCount == 0u) return true;

    assignAggregateIdsKernel<<<blocks, BlockSize, 0u, stream>>>(rowCount, root.get(), rootIds.get(), isolated.get(), includeIsolated, aggregate.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "assign AMG aggregate ids")) {
        return false;
    }
    return true;
}

bool AmgHierarchy::reorderFinest(
    uint32_t rowCount,
    uint32_t nnz,
    uint32_t aggregateCount,
    uint32_t aggregateMemberCount,
    const uint32_t* oldAggregate,
    LevelStorage& finest,
    cudaStream_t stream) {
    if (rowCount == 0u || nnz == 0u || aggregateCount == 0u ||
        aggregateMemberCount == 0u || nnz > uint32_t(INT_MAX) ||
        rowCount > uint32_t(INT_MAX) ||
        finest.rowOffsets.get() == nullptr ||
        finest.columns.get() == nullptr ||
        finest.values.get() == nullptr) {
        return false;
    }
    const int* oldRowOffsets = finest.rowOffsets.get();
    const int* oldColumns = finest.columns.get();
    const float* oldValues = finest.values.get();
    const uint32_t blocks = (rowCount + BlockSize - 1u) / BlockSize;

    cudaUtils::CudaBuffer<uint32_t> reorderedAggregate;
    cudaUtils::CudaBuffer<uint32_t> sortIndices;
    cudaUtils::CudaBuffer<uint8_t> sortTemp;
    if (!reorderedAggregate.allocate(rowCount) ||
        !sortIndices.allocate(rowCount)) {
        return false;
    }
    thrust::sequence(
        thrust::cuda::par.on(stream), sortIndices.get(),
        sortIndices.get() + rowCount, uint32_t(0));
    size_t sortBytes = 0u;
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "prepare AMG aggregate sort") ||
        !cudaUtils::cudaCheck(
            cub::DeviceRadixSort::SortPairs(
                nullptr, sortBytes, oldAggregate,
                reorderedAggregate.get(), sortIndices.get(),
                solverToPhysical.get(), int(rowCount), 0, 32, stream),
            "query AMG aggregate sort") ||
        !sortTemp.allocate(sortBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceRadixSort::SortPairs(
                sortTemp.get(), sortBytes, oldAggregate,
                reorderedAggregate.get(), sortIndices.get(),
                solverToPhysical.get(), int(rowCount), 0, 32, stream),
            "sort AMG aggregate keys")) {
        return false;
    }
    invertPermutationKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, solverToPhysical.get(), physicalToSolver.get());

    cudaUtils::CudaBuffer<int> rowLengths;
    cudaUtils::CudaBuffer<int> newRowOffsets;
    cudaUtils::CudaBuffer<uint8_t> scanTemp;
    if (!rowLengths.allocate(rowCount) ||
        !newRowOffsets.allocate(size_t(rowCount) + 1u)) {
        return false;
    }
    const uint32_t lengthBlocks =
        (rowCount + 1u + BlockSize - 1u) / BlockSize;
    permutedRowLengthsKernel<<<lengthBlocks, BlockSize, 0u, stream>>>(
        rowCount, oldRowOffsets, solverToPhysical.get(),
        rowLengths.get(), newRowOffsets.get(), nnz);
    size_t scanBytes = 0u;
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "prepare AMG row length scan") ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                nullptr, scanBytes, rowLengths.get(),
                newRowOffsets.get(), int(rowCount), stream),
            "query AMG row length scan") ||
        !scanTemp.allocate(scanBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceScan::ExclusiveSum(
                scanTemp.get(), scanBytes, rowLengths.get(),
                newRowOffsets.get(), int(rowCount), stream),
            "scan AMG row lengths")) {
        return false;
    }

    cudaUtils::CudaBuffer<int> remappedColumns;
    cudaUtils::CudaBuffer<float> remappedValues;
    if (!remappedColumns.allocate(nnz) ||
        !remappedValues.allocate(nnz)) {
        return false;
    }
    remapCsrRowsKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, oldRowOffsets, oldColumns, oldValues,
        newRowOffsets.get(), remappedColumns.get(),
        remappedValues.get(), physicalToSolver.get(),
        solverToPhysical.get());

    cudaUtils::CudaBuffer<uint32_t> reorderError;
    uint32_t hostError = 0u;
    if (!reorderError.allocate(1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                reorderError.get(), 0, sizeof(uint32_t), stream),
            "clear AMG reorder error") ||
        !cudaUtils::cudaCheck(
            cudaGetLastError(), "launch AMG reorder preparation")) {
        return false;
    }
    validateReorderKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, physicalToSolver.get(), solverToPhysical.get(),
        oldRowOffsets, oldColumns, oldValues, newRowOffsets.get(),
        remappedColumns.get(), remappedValues.get(), reorderError.get());
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "launch AMG reorder validation") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &hostError, reorderError.get(), sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream),
            "read AMG reorder validation") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream), "sync AMG reorder validation")) {
        return false;
    }
    if (hostError != 0u) {
        std::cerr << "[AMG] reorder validation failed error=" << hostError
                  << '\n';
        return false;
    }

    finest.aggregate = std::move(reorderedAggregate);
    finest.rowOffsets = std::move(newRowOffsets);

    size_t segmentBytes = 0u;
    cudaUtils::CudaBuffer<uint8_t> segmentTemp;
    if (!cudaUtils::cudaCheck(
            cub::DeviceSegmentedRadixSort::SortPairs(
                nullptr, segmentBytes, remappedColumns.get(),
                finest.columns.get(), remappedValues.get(),
                finest.values.get(), int(nnz), int(rowCount),
                finest.rowOffsets.get(), finest.rowOffsets.get() + 1u,
                0, int(sizeof(int)) * 8, stream),
            "query AMG row sort") ||
        !segmentTemp.allocate(segmentBytes) ||
        !cudaUtils::cudaCheck(
            cub::DeviceSegmentedRadixSort::SortPairs(
                segmentTemp.get(), segmentBytes, remappedColumns.get(),
                finest.columns.get(), remappedValues.get(),
                finest.values.get(), int(nnz), int(rowCount),
                finest.rowOffsets.get(), finest.rowOffsets.get() + 1u,
                0, int(sizeof(int)) * 8, stream),
            "sort AMG CSR rows")) {
        return false;
    }
    if (!validateCsrMatrix(
            rowCount, nnz, finest.rowOffsets.get(), finest.columns.get(),
            finest.values.get(), stream, true)) {
        return false;
    }

    computeRowDataKernel<<<blocks, BlockSize, 0u, stream>>>(
        rowCount, finest.rowOffsets.get(), finest.columns.get(),
        finest.values.get(), nullptr, finest.invAbsRowSum.get(), nullptr);
    if (!cudaUtils::cudaCheck(
            cudaGetLastError(), "launch AMG reordered row data")) {
        return false;
    }

    if (finest.aggregateMembers.size() < aggregateMemberCount) {
        return false;
    }
    thrust::sequence(
        thrust::cuda::par.on(stream), finest.aggregateMembers.get(),
        finest.aggregateMembers.get() + aggregateMemberCount, uint32_t(0));
    return cudaUtils::cudaCheck(
        cudaGetLastError(), "write AMG aggregate member sequence");
}

bool AmgHierarchy::build(
    uint32_t rowCount,
    uint32_t nnz,
    cudaUtils::CudaBuffer<int>& rowOffsets,
    cudaUtils::CudaBuffer<int>& columns,
    cudaUtils::CudaBuffer<float>& values,
    cudaStream_t stream,
    bool enableReordering) {
    reset();
    if (rowCount == 0u || nnz == 0u || rowOffsets.get() == nullptr ||
        columns.get() == nullptr || values.get() == nullptr ||
        rowOffsets.size() < size_t(rowCount) + 1u ||
        columns.size() < nnz || values.size() < nnz) {
        return false;
    }
    cudaUtils::CudaBuffer<int> ownedRowOffsets = std::move(rowOffsets);
    cudaUtils::CudaBuffer<int> ownedColumns = std::move(columns);
    cudaUtils::CudaBuffer<float> ownedValues = std::move(values);
    const int* d_rowOffsets = ownedRowOffsets.get();
    const int* d_columns = ownedColumns.get();
    const float* d_values = ownedValues.get();

    if (!validateCsrMatrix(rowCount, nnz, d_rowOffsets, d_columns, d_values, stream)) {
        reset();
        return false;
    }

    const uint32_t blocks = (rowCount + BlockSize - 1u) / BlockSize;

    storage.emplace_back();
    LevelStorage& base = storage.back();
    if (!base.invAbsRowSum.allocate(rowCount) ||
        !base.residual.allocate(rowCount)) {
        reset();
        return false;
    }

    AmgLevel baseLevel{};
    baseLevel.rowCount = rowCount;
    baseLevel.nnz = nnz;
    baseLevel.invAbsRowSum = base.invAbsRowSum.get();
    baseLevel.residual = base.residual.get();
    levels.push_back(baseLevel);

    uint32_t currentRows = rowCount;
    uint32_t currentNnz = nnz;
    const int* currentRowOffsets = d_rowOffsets;
    const int* currentColumns = d_columns;
    const float* currentValues = d_values;
    uint32_t currentAggregateCount = 0u;
    const uint32_t* currentAggregate = nullptr;

    if (currentRows > CoarsestRows) {
        if (!buildAggregation(
                currentRows, currentRowOffsets, currentColumns,
                currentValues, base.aggregate, currentAggregateCount, stream,
                false)) {
            reset();
            return false;
        }
        if (currentAggregateCount == 0u) {
            levels.back().diagonalOnly = true;
        } else {
            currentAggregate = base.aggregate.get();
            levels.back().aggregate = base.aggregate.get();
        }
    }

    while (currentRows > CoarsestRows && currentAggregate != nullptr && levels.size() < MaxLevels) {
        cudaUtils::CudaBuffer<uint32_t> composedAggregate;
        {
            cudaUtils::CudaBuffer<int> intermediateRowOffsets;
            cudaUtils::CudaBuffer<int> intermediateColumns;
            cudaUtils::CudaBuffer<float> intermediateValues;
            uint32_t intermediateNnz = 0u;
            if (!buildGalerkinMatrix(
                    currentRows, currentNnz, currentAggregateCount,
                    currentRowOffsets, currentColumns, currentValues,
                    currentAggregate, intermediateRowOffsets,
                    intermediateColumns, intermediateValues,
                    intermediateNnz, stream)) {
                reset();
                return false;
            }

            {
                cudaUtils::CudaBuffer<uint32_t> secondAggregate;
                uint32_t secondAggregateCount = 0u;
                if (!buildAggregation(
                        currentAggregateCount,
                        intermediateRowOffsets.get(),
                        intermediateColumns.get(), intermediateValues.get(),
                        secondAggregate, secondAggregateCount, stream, true)) {
                    reset();
                    return false;
                }

                LevelStorage& currentStorage = storage.back();
                if (secondAggregateCount > 0u &&
                    secondAggregateCount < currentAggregateCount) {
                    if (!composedAggregate.allocate(currentRows)) {
                        reset();
                        return false;
                    }
                    const uint32_t composeBlocks =
                        (currentRows + BlockSize - 1u) / BlockSize;
                    composeAggregateKernel<<<
                        composeBlocks, BlockSize, 0u, stream>>>(
                        currentRows, currentAggregate, secondAggregate.get(),
                        composedAggregate.get());
                    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch composed AMG aggregate map")) {
                        reset();
                        return false;
                    }

                    currentStorage.aggregate = std::move(composedAggregate);
                    currentAggregate = currentStorage.aggregate.get();
                    currentAggregateCount = secondAggregateCount;
                }
                levels.back().aggregate = currentAggregate;
            }
        }

        const uint32_t coarseRows = currentAggregateCount;
        if (coarseRows == 0u || coarseRows >= currentRows) {
            std::cerr << "[AMG] coarsening stalled"
                      << " rows=" << currentRows
                      << " aggregates=" << coarseRows
                      << '\n';
            reset();
            return false;
        }

        LevelStorage& fine = storage.back();
        uint32_t aggregateMemberCount = 0u;
        if (!buildAggregateLists(
                currentRows, coarseRows, currentAggregate,
                fine.aggregateOffsets, fine.aggregateMembers,
                aggregateMemberCount, stream)) {
            reset();
            return false;
        }
        levels.back().aggregateMemberCount = aggregateMemberCount;
        levels.back().aggregateOffsets = fine.aggregateOffsets.get();
        levels.back().aggregateMembers = fine.aggregateMembers.get();

        storage.emplace_back();
        LevelStorage& coarse = storage.back();
        uint32_t uniqueCount = 0u;
        if (!buildGalerkinMatrix(
                currentRows, currentNnz, coarseRows,
                currentRowOffsets, currentColumns, currentValues,
                currentAggregate,
                coarse.rowOffsets, coarse.columns, coarse.values,
                uniqueCount, stream) ||
            !coarse.invAbsRowSum.allocate(coarseRows) ||
            !coarse.rhs.allocate(coarseRows) ||
            !coarse.correction.allocate(coarseRows) ||
            !coarse.residual.allocate(coarseRows)) {
            reset();
            return false;
        }

        computeRowDataKernel<<<
            (coarseRows + BlockSize - 1u) / BlockSize, BlockSize, 0u,
            stream>>>(
            coarseRows, coarse.rowOffsets.get(), coarse.columns.get(),
            coarse.values.get(), nullptr, coarse.invAbsRowSum.get(),
            nullptr);
        if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch AMG coarse row data")) {
            reset();
            return false;
        }

        AmgLevel coarseLevel{};
        coarseLevel.rowCount = coarseRows;
        coarseLevel.nnz = uniqueCount;
        coarseLevel.rowOffsets = coarse.rowOffsets.get();
        coarseLevel.columns = coarse.columns.get();
        coarseLevel.values = coarse.values.get();
        coarseLevel.invAbsRowSum = coarse.invAbsRowSum.get();
        coarseLevel.rhs = coarse.rhs.get();
        coarseLevel.correction = coarse.correction.get();
        coarseLevel.residual = coarse.residual.get();
        levels.push_back(coarseLevel);

        currentRows = coarseRows;
        currentNnz = uniqueCount;
        currentRowOffsets = coarse.rowOffsets.get();
        currentColumns = coarse.columns.get();
        currentValues = coarse.values.get();
        currentAggregateCount = 0u;
        currentAggregate = nullptr;

        if (currentRows <= CoarsestRows) break;

        if (!buildAggregation(
                currentRows, currentRowOffsets,
                currentColumns, currentValues, coarse.aggregate,
                currentAggregateCount, stream)) {
            reset();
            return false;
        }
        if (currentAggregateCount == 0u) {
            levels.back().diagonalOnly = true;
        } else {
            currentAggregate = coarse.aggregate.get();
        }
    }

    if (levels.empty()) {
        reset();
        return false;
    }

    LevelStorage& finest = storage.front();
    finest.rowOffsets = std::move(ownedRowOffsets);
    finest.columns = std::move(ownedColumns);
    finest.values = std::move(ownedValues);
    const uint32_t finestAggregateCount =
        levels.size() > 1u ? levels[1u].rowCount : 0u;
    if (!physicalToSolver.allocate(rowCount) ||
        !solverToPhysical.allocate(rowCount)) {
        reset();
        return false;
    }
    const bool reorderFinestLevel =
        enableReordering && finest.aggregate.get() != nullptr &&
        finestAggregateCount != 0u &&
        levels.front().aggregateMemberCount != 0u;
    if (reorderFinestLevel) {
        if (!reorderFinest(
                rowCount, nnz, finestAggregateCount,
                levels.front().aggregateMemberCount,
                finest.aggregate.get(), finest, stream)) {
            reset();
            return false;
        }
    } else {
        computeRowDataKernel<<<blocks, BlockSize, 0u, stream>>>(
            rowCount, finest.rowOffsets.get(), finest.columns.get(),
            finest.values.get(), nullptr, finest.invAbsRowSum.get(),
            nullptr);
        identityPermutationKernel<<<blocks, BlockSize, 0u, stream>>>(
            rowCount, physicalToSolver.get(), solverToPhysical.get());
        if (!cudaUtils::cudaCheck(
                cudaGetLastError(), "write AMG identity permutation")) {
            reset();
            return false;
        }
    }

    levels[0u].rowOffsets = finest.rowOffsets.get();
    levels[0u].columns = finest.columns.get();
    levels[0u].values = finest.values.get();
    levels[0u].aggregate = finest.aggregate.get();
    levels[0u].aggregateOffsets = finest.aggregateOffsets.get();
    levels[0u].aggregateMembers = finest.aggregateMembers.get();

    if (levels.back().rowCount > CoarsestRows &&
        !levels.back().diagonalOnly) {
        std::cerr << "[AMG] incomplete hierarchy"
                  << " levels=" << levels.size()
                  << " terminalRows=" << levels.back().rowCount
                  << " terminalNnz=" << levels.back().nnz
                  << '\n';
        reset();
        return false;
    }

    LevelStorage& coarsest = storage.back();
    const uint32_t coarsestRows = levels.back().rowCount;
    if (levels.back().diagonalOnly) {
        if (!cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync diagonal AMG hierarchy") ||
            !d_levels.allocate(levels.size()) ||
            !d_levels.upload(levels.data(), levels.size())) {
            reset();
            return false;
        }
        levelCountValue = uint32_t(levels.size());
        return true;
    }
    cudaUtils::CudaBuffer<double> coarseFactor;
    cudaUtils::CudaBuffer<uint32_t> error;
    uint32_t hostError = 0u;
    if (!coarseFactor.allocate(size_t(coarsestRows) * coarsestRows) ||
        !coarsest.coarseInverse.allocate(
            size_t(coarsestRows) * coarsestRows) ||
        !error.allocate(1u) ||
        !cudaUtils::cudaCheck(cudaMemsetAsync(error.get(), 0, sizeof(uint32_t), stream), "clear AMG coarse factor error")) {
        reset();
        return false;
    }
    buildDenseCoarseKernel<<<
        (coarsestRows + BlockSize - 1u) / BlockSize, BlockSize, 0u,
        stream>>>(
        coarsestRows, levels.back().rowOffsets, levels.back().columns,
        levels.back().values, coarseFactor.get());
    choleskyCoarseKernel<<<1u, 1u, 0u, stream>>>(
        coarsestRows, coarseFactor.get(), error.get());
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch AMG coarse factorization") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &hostError, error.get(), sizeof(uint32_t),
                cudaMemcpyDeviceToHost, stream),
            "read AMG coarse factor error") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync AMG coarse factorization")) {
        reset();
        return false;
    }
    if (hostError != 0u) {
        reset();
        return false;
    }

    invertCholeskyCoarseKernel<<<1u, BlockSize, 0u, stream>>>(
        coarsestRows, coarseFactor.get(), coarsest.coarseInverse.get());
    symmetrizeCoarseInverseKernel<<<1u, BlockSize, 0u, stream>>>(
        coarsestRows, coarsest.coarseInverse.get());

    cudaUtils::CudaBuffer<CoarseInverseValidation> validation;
    if (!validation.allocate(1u) ||
        !cudaUtils::cudaCheck(
            cudaMemsetAsync(
                validation.get(), 0,
                sizeof(CoarseInverseValidation), stream),
            "clear AMG coarse inverse validation")) {
        reset();
        return false;
    }
    const uint32_t validationEntries = coarsestRows * coarsestRows;
    const uint32_t validationBlocks =
        (validationEntries + BlockSize - 1u) / BlockSize;
    validateCoarseInverseKernel<<<
        validationBlocks, BlockSize, 0u, stream>>>(
        coarsestRows, levels.back().rowOffsets,
        levels.back().columns, levels.back().values,
        coarsest.coarseInverse.get(), validation.get());
    CoarseInverseValidation hostValidation{};
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch AMG coarse inversion") ||
        !cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                &hostValidation, validation.get(),
                sizeof(CoarseInverseValidation),
                cudaMemcpyDeviceToHost, stream),
            "read AMG coarse inverse validation") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream), "sync AMG coarse inversion")) {
        reset();
        return false;
    }
    const double condition =
        hostValidation.matrixNorm * hostValidation.inverseNorm;
    const bool valid =
        hostValidation.nonFinite == 0u &&
        std::isfinite(hostValidation.maxResidual) &&
        std::isfinite(condition) &&
        condition <= 1.0e12 &&
        hostValidation.maxResidual <= 1.0e-6;
    if (!valid) {
        std::cerr
            << "[AMG] coarse inverse validation failed"
            << " rows=" << coarsestRows
            << " residual=" << hostValidation.maxResidual
            << " condition=" << condition
            << " nonFinite=" << hostValidation.nonFinite
            << '\n';
        reset();
        return false;
    }
    levels.back().coarseInverse = coarsest.coarseInverse.get();

    if (!cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync AMG hierarchy") ||
        !d_levels.allocate(levels.size()) ||
        !d_levels.upload(levels.data(), levels.size())) {
        reset();
        return false;
    }

    levelCountValue = uint32_t(levels.size());
    return true;
}

void AmgHierarchy::reset() {
    storage.clear();
    levels.clear();
    d_levels.reset();
    physicalToSolver.reset();
    solverToPhysical.reset();
    levelCountValue = 0u;
}

} // namespace cudaAmg
