#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>

#include "../CudaBuffer.cuh"

namespace cudaAmg {

constexpr uint32_t CoarsestRows = 128u;
constexpr uint32_t InvalidAggregate = 0xffffffffu;

struct AmgLevel {
    uint32_t rowCount = 0u;
    uint32_t nnz = 0u;
    bool diagonalOnly = false;

    const int* rowOffsets = nullptr;
    const int* columns = nullptr;
    const float* values = nullptr;
    const float* invAbsRowSum = nullptr;

    const uint32_t* aggregate = nullptr;

    uint32_t aggregateMemberCount = 0u;
    const uint32_t* aggregateOffsets = nullptr;
    const uint32_t* aggregateMembers = nullptr;

    float* rhs = nullptr;
    float* correction = nullptr;
    float* residual = nullptr;

    const double* coarseInverse = nullptr;
};

class AmgHierarchy {
public:
    AmgHierarchy() = default;
    ~AmgHierarchy() = default;

    AmgHierarchy(const AmgHierarchy&) = delete;
    AmgHierarchy& operator=(const AmgHierarchy&) = delete;
    AmgHierarchy(AmgHierarchy&&) noexcept = default;
    AmgHierarchy& operator=(AmgHierarchy&&) noexcept = default;

    bool build(
        uint32_t rowCount,
        uint32_t nnz,
        cudaUtils::CudaBuffer<int>& rowOffsets,
        cudaUtils::CudaBuffer<int>& columns,
        cudaUtils::CudaBuffer<float>& values,
        cudaStream_t stream,
        bool enableReordering = true);

    void reset();

    const AmgLevel* levelsCuda() const { return d_levels.get(); }
    uint32_t levelCount() const { return levelCountValue; }
    bool valid() const { return levelCountValue > 0u; }

    const uint32_t* physicalToSolverCuda() const {
        return levelCountValue > 0u ? physicalToSolver.get() : nullptr;
    }
    const uint32_t* solverToPhysicalCuda() const {
        return levelCountValue > 0u ? solverToPhysical.get() : nullptr;
    }

    float gridComplexity() const {
        if (levels.empty() || levels.front().rowCount == 0u) return 0.0f;
        double rows = 0.0;
        for (const AmgLevel& level : levels) {
            rows += double(level.rowCount);
        }
        return float(rows / double(levels.front().rowCount));
    }

    float operatorComplexity() const {
        if (levels.empty() || levels.front().nnz == 0u) return 0.0f;
        double nnz = 0.0;
        for (const AmgLevel& level : levels) {
            nnz += double(level.nnz);
        }
        return float(nnz / double(levels.front().nnz));
    }

    float transferComplexity() const {
        if (levels.empty() || levels.front().nnz == 0u) return 0.0f;
        double nnz = 0.0;
        for (size_t level = 0u; level + 1u < levels.size(); ++level) {
            nnz += 2.0 * double(levels[level].aggregateMemberCount);
        }
        return float(nnz / double(levels.front().nnz));
    }

private:
    struct LevelStorage {
        cudaUtils::CudaBuffer<int> rowOffsets;
        cudaUtils::CudaBuffer<int> columns;
        cudaUtils::CudaBuffer<float> values;
        cudaUtils::CudaBuffer<float> invAbsRowSum;

        cudaUtils::CudaBuffer<uint32_t> aggregate;

        cudaUtils::CudaBuffer<uint32_t> aggregateOffsets;
        cudaUtils::CudaBuffer<uint32_t> aggregateMembers;

        cudaUtils::CudaBuffer<float> rhs;
        cudaUtils::CudaBuffer<float> correction;
        cudaUtils::CudaBuffer<float> residual;
        cudaUtils::CudaBuffer<double> coarseInverse;
    };

    bool buildAggregation(
        uint32_t rowCount,
        const int* rowOffsets,
        const int* columns,
        const float* values,
        cudaUtils::CudaBuffer<uint32_t>& aggregate,
        uint32_t& aggregateCount,
        cudaStream_t stream,
        bool includeIsolated = false);

    bool reorderFinest(
        uint32_t rowCount,
        uint32_t nnz,
        uint32_t aggregateCount,
        uint32_t aggregateMemberCount,
        const uint32_t* oldAggregate,
        LevelStorage& finest,
        cudaStream_t stream);

    std::vector<LevelStorage> storage;
    std::vector<AmgLevel> levels;
    cudaUtils::CudaBuffer<AmgLevel> d_levels;
    cudaUtils::CudaBuffer<uint32_t> physicalToSolver;
    cudaUtils::CudaBuffer<uint32_t> solverToPhysical;
    uint32_t levelCountValue = 0u;
};

} // namespace cudaAmg
