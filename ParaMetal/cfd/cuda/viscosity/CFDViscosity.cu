#include "CFDViscosity.cuh"

#include "../../CFDSolver.hpp"
#include "../CFDSolverKernels.cuh"
#include "../../../cuda/CudaCheck.cuh"
#include "../../../cuda/CudaMath.cuh"

#include <array>
#include <cmath>
#include <iostream>
#include <vector>

namespace cfd::viscosity {

namespace {

constexpr uint32_t BlockSize = 256u;
constexpr uint32_t InvalidIndex = 0xffffffffu;
constexpr uint32_t DiagnosticRankDeficient = 0u;
constexpr uint32_t DiagnosticFirstCell = 1u;
constexpr uint32_t DiagnosticRegularized = 2u;
constexpr uint32_t DiagnosticFirstRegularizedCell = 3u;

__device__ inline void accumulateNormalEquation(
    double matrix[3][3],
    const double3& delta,
    double weight) {
    matrix[0][0] += weight * delta.x * delta.x;
    matrix[0][1] += weight * delta.x * delta.y;
    matrix[0][2] += weight * delta.x * delta.z;
    matrix[1][0] += weight * delta.y * delta.x;
    matrix[1][1] += weight * delta.y * delta.y;
    matrix[1][2] += weight * delta.y * delta.z;
    matrix[2][0] += weight * delta.z * delta.x;
    matrix[2][1] += weight * delta.z * delta.y;
    matrix[2][2] += weight * delta.z * delta.z;
}

__device__ inline void jacobiRotateSymmetric3(
    double a[3][3],
    double v[3][3],
    uint32_t p,
    uint32_t q) {
    const double apq = a[p][q];
    if (!(fabs(apq) > 0.0)) return;
    const double theta = (a[q][q] - a[p][p]) / (2.0 * apq);
    const double sign = (theta >= 0.0) ? 1.0 : -1.0;
    const double t = sign / (fabs(theta) + sqrt(theta * theta + 1.0));
    const double c = 1.0 / sqrt(t * t + 1.0);
    const double s = t * c;
    const double app = a[p][p];
    const double aqq = a[q][q];

    for (uint32_t k = 0u; k < 3u; ++k) {
        if (k == p || k == q) continue;
        const double akp = a[k][p];
        const double akq = a[k][q];
        a[k][p] = c * akp - s * akq;
        a[p][k] = a[k][p];
        a[k][q] = s * akp + c * akq;
        a[q][k] = a[k][q];
    }
    a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
    a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
    a[p][q] = 0.0;
    a[q][p] = 0.0;

    for (uint32_t k = 0u; k < 3u; ++k) {
        const double vkp = v[k][p];
        const double vkq = v[k][q];
        v[k][p] = c * vkp - s * vkq;
        v[k][q] = s * vkp + c * vkq;
    }
}

__device__ inline bool pseudoInverseSymmetric3(
    const double matrix[3][3],
    float inverse[9],
    bool& regularized) {
    regularized = false;
    double a[3][3];
    double v[3][3] = {
        {1.0, 0.0, 0.0},
        {0.0, 1.0, 0.0},
        {0.0, 0.0, 1.0}};
    double scale = 0.0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        for (uint32_t j = 0u; j < 3u; ++j) {
            a[i][j] = matrix[i][j];
            if (isfinite(a[i][j])) {
                scale = fmax(scale, fabs(a[i][j]));
            } else {
                return false;
            }
        }
    }
    if (!(scale > 0.0) || !isfinite(scale)) return false;

    for (uint32_t sweep = 0u; sweep < 12u; ++sweep) {
        const double off = a[0][1] * a[0][1] + a[0][2] * a[0][2] + a[1][2] * a[1][2];
        if (off <= 1.0e-30 * scale * scale) break;
        jacobiRotateSymmetric3(a, v, 0u, 1u);
        jacobiRotateSymmetric3(a, v, 0u, 2u);
        jacobiRotateSymmetric3(a, v, 1u, 2u);
    }

    double eigenvalues[3] = {a[0][0], a[1][1], a[2][2]};
    double maxEigenvalue = 0.0;
    for (uint32_t i = 0u; i < 3u; ++i) {
        maxEigenvalue = fmax(maxEigenvalue, eigenvalues[i]);
    }
    if (!(maxEigenvalue > 0.0) || !isfinite(maxEigenvalue)) {
        for (uint32_t i = 0u; i < 9u; ++i) inverse[i] = 0.0f;
        return false;
    }
    const double tolerance = maxEigenvalue * 1.0e-8;
    double accepted[3] = {0.0, 0.0, 0.0};
    for (uint32_t i = 0u; i < 3u; ++i) {
        if (eigenvalues[i] > tolerance && isfinite(eigenvalues[i])) {
            accepted[i] = 1.0 / eigenvalues[i];
        } else if (eigenvalues[i] > 0.0) {
            regularized = true;
        }
    }
    for (uint32_t row = 0u; row < 3u; ++row) {
        for (uint32_t column = 0u; column < 3u; ++column) {
            double value = 0.0;
            for (uint32_t k = 0u; k < 3u; ++k) {
                value += accepted[k] * v[row][k] * v[column][k];
            }
            const float stored = float(value);
            if (!isfinite(value) || !isfinite(stored)) {
                for (uint32_t i = 0u; i < 9u; ++i) inverse[i] = 0.0f;
                return false;
            }
            inverse[row * 3u + column] = stored;
        }
    }
    return true;
}

__global__ void buildViscousRateKernel(
    uint32_t cellCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreaVectors,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* __restrict__ cellCentroids,
    const float* __restrict__ cellVolumes,
    const uint32_t* __restrict__ incidenceOffsets,
    const uint32_t* __restrict__ incidenceFaces,
    float* __restrict__ cellRates,
    uint32_t* __restrict__ diagnostics) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const double volume = double(cellVolumes[cell]);
    if (!(volume > 0.0) || !isfinite(volume)) {
        cellRates[cell] = 0.0f;
        atomicOr(&diagnostics[DiagnosticRankDeficient], 1u);
        atomicMin(&diagnostics[DiagnosticFirstCell], cell);
        return;
    }

    const glm::vec4 centroid = cellCentroids[cell];
    const double3 origin = make_double3(double(centroid.x), double(centroid.y), double(centroid.z));
    double matrix[3][3] = {};
    double momentVector[3] = {};
    double areaOverDistanceSum = 0.0;
    double allFaceArea = 0.0;
    const uint32_t begin = incidenceOffsets[cell];
    const uint32_t end = incidenceOffsets[cell + 1u];
    for (uint32_t incidence = begin; incidence < end; ++incidence) {
        const uint32_t faceIndex = incidenceFaceIndex(incidenceFaces[incidence]);
        if (faceIndex < faceCount) {
            const uint2 cells = faceCells[faceIndex];
            uint32_t other = InvalidIndex;
            if (cells.x == cell) {
                other = cells.y;
            } else if (cells.y == cell) {
                other = cells.x;
            }
            if (other == InvalidIndex || other >= cellCount) continue;
            const glm::vec4 neighbor = cellCentroids[other];
            const double3 delta = make_double3(
                double(neighbor.x) - origin.x,
                double(neighbor.y) - origin.y,
                double(neighbor.z) - origin.z);
            const double distance = cudaMath::length3(delta);
            const double area = double(faceAreaVectors[faceIndex].w);
            if (!(area > 0.0) || !isfinite(area) || !(distance > 0.0) || !isfinite(distance)) {
                continue;
            }
            const double weight = area / distance;
            accumulateNormalEquation(matrix, delta, weight);
            momentVector[0] += weight * delta.x;
            momentVector[1] += weight * delta.y;
            momentVector[2] += weight * delta.z;
            areaOverDistanceSum += area / distance;
            allFaceArea += area;
        } else {
            const uint32_t boundaryIndex = faceIndex - faceCount;
            if (boundaryIndex >= boundaryFaceCount) continue;
            const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
            const uint32_t conditionIndex = boundary.boundaryCondition;
            if (conditionIndex >= boundaryConditionCount) continue;
            const double area = double(boundary.area);
            if (!(area > 0.0) || !isfinite(area)) continue;
            allFaceArea += area;
            const uint32_t type = boundaryConditions[conditionIndex].type;
            if (type != BoundaryTypeNoSlipWall &&
                type != BoundaryTypeVelocityInlet) {
                continue;
            }
            const double3 delta = make_double3(
                double(boundary.centroid.x) - origin.x,
                double(boundary.centroid.y) - origin.y,
                double(boundary.centroid.z) - origin.z);
            const double distance = cudaMath::length3(delta);
            if (!(distance > 0.0) || !isfinite(distance)) {
                continue;
            }
            const double weight = area / distance;
            accumulateNormalEquation(matrix, delta, weight);
            momentVector[0] += weight * delta.x;
            momentVector[1] += weight * delta.y;
            momentVector[2] += weight * delta.z;
            areaOverDistanceSum += area / distance;
        }
    }

    float inverse[9] = {};
    bool regularized = false;
    if (!pseudoInverseSymmetric3(matrix, inverse, regularized)) {
        atomicOr(&diagnostics[DiagnosticRankDeficient], 1u);
        atomicMin(&diagnostics[DiagnosticFirstCell], cell);
    } else if (regularized) {
        atomicAdd(&diagnostics[DiagnosticRegularized], 1u);
        atomicMin(&diagnostics[DiagnosticFirstRegularizedCell], cell);
    }
    const double qx = double(inverse[0]) * momentVector[0] +
                      double(inverse[1]) * momentVector[1] +
                      double(inverse[2]) * momentVector[2];
    const double qy = double(inverse[3]) * momentVector[0] +
                      double(inverse[4]) * momentVector[1] +
                      double(inverse[5]) * momentVector[2];
    const double qz = double(inverse[6]) * momentVector[0] +
                      double(inverse[7]) * momentVector[1] +
                      double(inverse[8]) * momentVector[2];
    const double lsMagnitude = sqrt(qx * qx + qy * qy + qz * qz);
    cellRates[cell] = float((2.0 * areaOverDistanceSum + 2.0 * allFaceArea * lsMagnitude) / volume);
}

} // namespace

void launchBuildViscousRates(
    uint32_t cellCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* faceCells,
    const float4* faceAreaVectors,
    const CFDBoundaryFaceGpu* boundaryFaces,
    const BoundaryConditionGpu* boundaryConditions,
    uint32_t boundaryConditionCount,
    const glm::vec4* cellCentroids,
    const float* cellVolumes,
    const uint32_t* incidenceOffsets,
    const uint32_t* incidenceFaces,
    float* cellRate,
    uint32_t* diagnostics,
    cudaStream_t stream) {
    if (cellCount == 0u || faceCells == nullptr ||
        faceAreaVectors == nullptr || boundaryFaces == nullptr ||
        boundaryConditions == nullptr || boundaryConditionCount == 0u ||
        cellCentroids == nullptr ||
        cellVolumes == nullptr || incidenceOffsets == nullptr ||
        incidenceFaces == nullptr || cellRate == nullptr ||
        diagnostics == nullptr) {
        return;
    }
    const uint32_t blocks = (cellCount + BlockSize - 1u) / BlockSize;
    buildViscousRateKernel<<<blocks, BlockSize, 0u, stream>>>(
        cellCount, faceCount, boundaryFaceCount, faceCells,
        faceAreaVectors, boundaryFaces, boundaryConditions,
        boundaryConditionCount, cellCentroids,
        cellVolumes, incidenceOffsets, incidenceFaces, cellRate, diagnostics);
}

} // namespace cfd::viscosity

namespace cfd {

bool CFDSolver::buildViscousRates(
    const CFDRuntime& runtime,
    cudaStream_t stream) {
    if (runtime.getFluidNodeCount() == 0u ||
        runtime.boundaryFacesCuda() == nullptr ||
        runtime.cellCentroidsCuda() == nullptr ||
        boundaryConditionGpu.get() == nullptr ||
        boundaryConditionGpu.size() < boundaryConditionCount() ||
        viscous.cellRate.get() == nullptr) {
        return false;
    }
    cudaUtils::CudaBuffer<uint32_t> diagnostics;
    if (!diagnostics.allocate(4u)) return false;
    const uint32_t initial[4] = {0u, 0xffffffffu, 0u, 0xffffffffu};
    if (!diagnostics.uploadAsync(initial, 4u, stream)) return false;
    viscosity::launchBuildViscousRates(
        runtime.getFluidNodeCount(), runtime.flowFaceCount(),
        runtime.flowBoundaryFaceCount(), runtime.faceCellsCuda(),
        runtime.faceAreaVectorsCuda(), runtime.boundaryFacesCuda(),
        boundaryConditionGpu.get(), boundaryConditionCount(),
        runtime.cellCentroidsCuda(),
        runtime.cellVolumesCuda(), runtime.incidenceOffsetsCuda(),
        runtime.incidenceFacesCuda(), viscous.cellRate.get(),
        diagnostics.get(), stream);
    if (!cudaUtils::cudaCheck(cudaGetLastError(), "launch viscous rates")) {
        return false;
    }
    uint32_t host[4] = {};
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(host, diagnostics.get(), 4u * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "read viscous rate diagnostics") ||
        !cudaUtils::cudaCheck(cudaStreamSynchronize(stream), "sync viscous rate build")) {
        return false;
    }
    if (host[0] != 0u || host[2] != 0u) {
        std::cerr << "[CFDViscosity] rank-deficient cells=" << host[0]
                  << " first=" << host[1]
                  << " regularized cells=" << host[2]
                  << " first=" << host[3]
                  << "; refusing unresolved gradient directions" << std::endl;
        return false;
    }
    return true;
}

} // namespace cfd
