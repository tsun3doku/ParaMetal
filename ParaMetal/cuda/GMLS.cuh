#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <glm/glm.hpp>

namespace gmls {

inline constexpr uint32_t MaxSupport = 32u;

struct GMLSValueWeight {
    uint32_t cellIndex = 0u;
    float weight = 0.0f;
};
static_assert(sizeof(GMLSValueWeight) == 8, "GMLSValueWeight stride must be 8 bytes");

struct GMLSGradientWeight {
    uint32_t cellIndex = 0u;
    float dxWeight = 0.0f;
    float dyWeight = 0.0f;
    float dzWeight = 0.0f;
};
static_assert(sizeof(GMLSGradientWeight) == 16, "GMLSGradientWeight stride must be 16 bytes");

enum class TargetStatus : uint32_t {
    Ok = 0u,
    RankDeficient = 1u,
    IllConditioned = 2u,
    InvalidSupportRange = 3u,
    InvalidSampleIndex = 4u,
    UnsupportedSupportSize = 5u,
    NonFiniteInput = 6u,
    ReproductionFailed = 7u
};

inline constexpr uint32_t StructuralErrorInvalidSupportRange = 1u << 0;
inline constexpr uint32_t StructuralErrorInvalidSampleIndex = 1u << 1;
inline constexpr uint32_t StructuralErrorUnsupportedSupportSize = 1u << 2;
inline constexpr uint32_t StructuralErrorNonFiniteInput = 1u << 3;
inline constexpr uint32_t StructuralErrorReproductionFailed = 1u << 4;

enum class SupportStatus : uint32_t {
    Ok = 0u,
    InvalidAnchorRange = 1u,
    InvalidAnchorIndex = 2u,
    EmptyAnchorSet = 3u,
    AnchorOverflow = 4u,
    InvalidAdjacencyRange = 5u,
    InvalidAdjacencyIndex = 6u,
    NonFiniteInput = 7u,
    SupportCapacityExceeded = 8u
};

inline constexpr uint32_t SupportErrorInvalidAnchorRange = 1u << 0;
inline constexpr uint32_t SupportErrorInvalidAnchorIndex = 1u << 1;
inline constexpr uint32_t SupportErrorEmptyAnchorSet = 1u << 2;
inline constexpr uint32_t SupportErrorAnchorOverflow = 1u << 3;
inline constexpr uint32_t SupportErrorInvalidAdjacencyRange = 1u << 4;
inline constexpr uint32_t SupportErrorInvalidAdjacencyIndex = 1u << 5;
inline constexpr uint32_t SupportErrorNonFiniteInput = 1u << 6;
inline constexpr uint32_t SupportErrorSupportCapacity = 1u << 7;

struct SupportInputs {
    const glm::dvec3* targetPositions = nullptr;
    const glm::vec4* samplePositions = nullptr;

    const uint32_t* anchorOffsets = nullptr;
    const uint32_t* anchorIndices = nullptr;

    const uint32_t* adjacencyOffsets = nullptr;
    const uint32_t* adjacencyIndices = nullptr;

    uint32_t targetCount = 0u;
    uint32_t sampleCount = 0u;
    uint32_t anchorCount = 0u;
    uint32_t adjacencyCount = 0u;
    uint32_t maxSupport = 0u;
};

struct SupportOutputs {
    uint32_t* supportOffsets = nullptr;
    uint32_t* supportIndices = nullptr;
    uint32_t* targetStatus = nullptr;
    uint32_t* structuralError = nullptr;
    uint32_t supportCapacity = 0u;
};

bool buildConnectedSupportCuda(
    const SupportInputs& inputs,
    const SupportOutputs& outputs,
    cudaStream_t stream = nullptr);

struct WeightOptions {
    double kernelRadiusScale = 2.0;
    double minKernelRadius = 1.0e-6;
    double rankTolerance = 1.0e-12;
    double conditioningTolerance = 1.0e-12;
    double solverReproductionTolerance = 1.0e-9;
    double storageReproductionTolerance = 1.0e-6;
    double maxStorageReproductionError = 1.0e-4;
    double maxValueWeightL1 = 1.0e4;
    double maxGradientWeightL1 = 1.0e4;
    bool computeGradients = false;
};

struct WeightInputs {
    const glm::dvec3* targetPositions = nullptr;
    const glm::vec4* samplePositions = nullptr;
    const double* targetKernelRadii = nullptr;

    const uint32_t* supportOffsets = nullptr;
    const uint32_t* supportSampleIndices = nullptr;
    const uint32_t* outputSampleIndexMap = nullptr;
    uint32_t supportCount = 0u;

    uint32_t targetCount = 0u;
    uint32_t sampleCount = 0u;
    WeightOptions options{};
};

struct WeightOutputs {
    GMLSValueWeight* valueWeights = nullptr;
    GMLSGradientWeight* gradientWeights = nullptr;
    uint32_t* targetStatus = nullptr;
    uint32_t* structuralError = nullptr;
};

bool computeWeightsCuda(
    const WeightInputs& inputs,
    const WeightOutputs& outputs,
    cudaStream_t stream = nullptr);

} // namespace gmls
