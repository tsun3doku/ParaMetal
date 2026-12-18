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
            if (conditionIndex >= BoundaryConditionCount) continue;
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

__global__ void fillTestVelocityKernel(
    uint32_t cellCount,
    const glm::vec4* __restrict__ cellCentroids,
    uint32_t variant,
    double wavenumber,
    glm::vec4* __restrict__ velocity) {
    const uint32_t cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= cellCount) return;
    const glm::vec4 centroid = cellCentroids[cell];
    const double x = double(centroid.x);
    const double y = double(centroid.y);
    const double z = double(centroid.z);
    const double scale = (variant == 0u) ? 1.0 : ((variant == 1u) ? 1.73 : 0.61);
    const double phase = (variant == 0u) ? 0.0 : ((variant == 1u) ? 0.37 : 1.11);
    const double k = wavenumber * scale;
    velocity[cell] = glm::vec4(
        float(sin(k * x + phase) + 0.5 * cos(k * y - phase)),
        float(cos(k * y + phase) + 0.5 * sin(k * z - phase)),
        float(sin(k * z + phase) + 0.5 * cos(k * x - phase)),
        0.0f);
}

__global__ void accumulateViscousPowerKernel(
    uint32_t cellCount,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreaVectors,
    const float4* __restrict__ viscousFaceGeometry,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    const float4* __restrict__ faceMomentumFlux,
    const glm::vec4* __restrict__ velocity,
    double* __restrict__ internalPower,
    double* __restrict__ internalScale,
    double* __restrict__ boundaryPower,
    uint32_t* __restrict__ error) {
    const uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = faceCount + boundaryFaceCount;
    if (index >= total) return;

    const float4 flux = faceMomentumFlux[index];
    if (!isfinite(flux.x) || !isfinite(flux.y) || !isfinite(flux.z)) {
        atomicOr(error, ErrorInvalidFace);
        return;
    }

    if (index < faceCount) {
        const uint2 cells = faceCells[index];
        if (cells.x >= cellCount || cells.y >= cellCount) {
            atomicOr(error, ErrorInvalidFace);
            return;
        }
        const float4 geometry = viscousFaceGeometry[index];
        const double invLengthSquared = double(geometry.w);
        const double area = double(faceAreaVectors[index].w);
        if (!(invLengthSquared > 0.0) || !isfinite(invLengthSquared) ||
            !(area > 0.0) || !isfinite(area)) {
            atomicOr(error, ErrorInvalidFace);
            return;
        }
        const glm::vec4 valueA = velocity[cells.x];
        const glm::vec4 valueB = velocity[cells.y];
        const double jumpX = double(valueB.x) - double(valueA.x);
        const double jumpY = double(valueB.y) - double(valueA.y);
        const double jumpZ = double(valueB.z) - double(valueA.z);
        const double power =
            jumpX * double(flux.x) +
            jumpY * double(flux.y) +
            jumpZ * double(flux.z);
        const double jumpSquared =
            jumpX * jumpX + jumpY * jumpY + jumpZ * jumpZ;
        const double scale = area * sqrt(invLengthSquared) * jumpSquared;
        atomicAdd(internalPower, power);
        atomicAdd(internalScale, scale);
        return;
    }

    const uint32_t boundaryIndex = index - faceCount;
    const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryIndex];
    if (boundary.cell >= cellCount) {
        atomicOr(error, ErrorInvalidBoundary);
        return;
    }
    const uint32_t conditionIndex = boundary.boundaryCondition;
    if (conditionIndex >= BoundaryConditionCount) {
        atomicOr(error, ErrorInvalidBoundary);
        return;
    }
    const BoundaryConditionGpu& condition = boundaryConditions[conditionIndex];
    const glm::vec4 cellVelocity = velocity[boundary.cell];
    double vx = 0.0;
    double vy = 0.0;
    double vz = 0.0;
    if (condition.type == BoundaryTypeVelocityInlet) {
        vx = double(condition.velocity.x);
        vy = double(condition.velocity.y);
        vz = double(condition.velocity.z);
    } else if (condition.type == BoundaryTypePressureOutlet) {
        vx = double(cellVelocity.x);
        vy = double(cellVelocity.y);
        vz = double(cellVelocity.z);
    } else if (condition.type != BoundaryTypeNoSlipWall) {
        atomicOr(error, ErrorInvalidBoundary);
        return;
    }
    atomicAdd(
        boundaryPower,
        vx * double(flux.x) + vy * double(flux.y) + vz * double(flux.z));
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
    const glm::vec4* cellCentroids,
    const float* cellVolumes,
    const uint32_t* incidenceOffsets,
    const uint32_t* incidenceFaces,
    float* cellRate,
    uint32_t* diagnostics,
    cudaStream_t stream) {
    if (cellCount == 0u || faceCells == nullptr ||
        faceAreaVectors == nullptr || boundaryFaces == nullptr ||
        boundaryConditions == nullptr || cellCentroids == nullptr ||
        cellVolumes == nullptr || incidenceOffsets == nullptr ||
        incidenceFaces == nullptr || cellRate == nullptr ||
        diagnostics == nullptr) {
        return;
    }
    const uint32_t blocks = (cellCount + BlockSize - 1u) / BlockSize;
    buildViscousRateKernel<<<blocks, BlockSize, 0u, stream>>>(
        cellCount, faceCount, boundaryFaceCount, faceCells,
        faceAreaVectors, boundaryFaces, boundaryConditions, cellCentroids,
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
        boundaryConditionGpu.get(), runtime.cellCentroidsCuda(),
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

bool CFDSolver::auditViscousOperator(
    const CFDRuntime& runtime,
    cudaStream_t stream) {
    const uint32_t cellCount = runtime.getFluidNodeCount();
    const uint32_t internalFaceCount = runtime.flowFaceCount();
    const uint32_t boundaryFaceCount = runtime.flowBoundaryFaceCount();
    const uint32_t totalFaceCount = internalFaceCount + boundaryFaceCount;
    if (cellCount == 0u || !reconstruction.ready() ||
        momentum.coefficients.get() == nullptr ||
        momentum.faceMomentumFlux.get() == nullptr ||
        viscous.cellGradients.get() == nullptr ||
        runtime.faceCellsCuda() == nullptr ||
        runtime.faceAreaVectorsCuda() == nullptr ||
        runtime.viscousFaceGeometryCuda() == nullptr ||
        runtime.boundaryFacesCuda() == nullptr ||
        boundaryConditionGpu.get() == nullptr ||
        runtime.cellCentroidsCuda() == nullptr ||
        reconstruction.faceConvectiveMoments().get() == nullptr ||
        (totalFaceCount > 0u && flow.stageFaceFlux.get() == nullptr)) {
        return false;
    }

    cudaUtils::CudaBuffer<glm::vec4> testVelocity;
    cudaUtils::CudaBuffer<double> testPower;
    cudaUtils::CudaBuffer<uint32_t> diagnostics;
    if (!testVelocity.allocate(cellCount) || !testPower.allocate(3u) ||
        !diagnostics.allocate(4u)) {
        return false;
    }

    const uint32_t cellBlocks = (cellCount + 255u) / 256u;
    const uint32_t faceBlocks = (totalFaceCount + 255u) / 256u;
    constexpr uint32_t FieldVariantCount = 3u;

    std::vector<float> hostVolumes(cellCount);
    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                hostVolumes.data(), runtime.cellVolumesCuda(),
                size_t(cellCount) * sizeof(float), cudaMemcpyDeviceToHost,
                stream),
            "read cell volumes for viscous audit") ||
        !cudaUtils::cudaCheck(
            cudaStreamSynchronize(stream), "sync viscous audit volumes")) {
        return false;
    }
    double totalVolume = 0.0;
    for (float volume : hostVolumes) {
        if (volume > 0.0f && std::isfinite(volume)) {
            totalVolume += double(volume);
        }
    }
    if (!(totalVolume > 0.0) || !std::isfinite(totalVolume)) {
        std::cerr << "[CFDViscosity] invalid total fluid volume" << std::endl;
        return false;
    }
    const double wavenumber =
        6.28318530717958647692 / std::cbrt(totalVolume);

    if (totalFaceCount > 0u) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(
                    flow.stageFaceFlux.get(), 0,
                    size_t(totalFaceCount) * sizeof(float), stream),
                "zero viscous audit flux")) {
            return false;
        }
    }

    for (uint32_t variant = 0u; variant < FieldVariantCount; ++variant) {
        if (!cudaUtils::cudaCheck(
                cudaMemsetAsync(testPower.get(), 0, 3u * sizeof(double), stream),
                "clear viscous audit power") ||
            !cudaUtils::cudaCheck(
                cudaMemsetAsync(diagnostics.get(), 0, 4u * sizeof(uint32_t), stream),
                "clear viscous audit error")) {
            return false;
        }
        viscosity::fillTestVelocityKernel<<<
            cellBlocks, 256u, 0u, stream>>>(
            cellCount, runtime.cellCentroidsCuda(), variant, wavenumber,
            testVelocity.get());
        if (!cudaUtils::cudaCheck(
                cudaGetLastError(), "launch viscous audit velocity")) {
            return false;
        }
        if (!reconstruction.reconstruct(
                testVelocity.get(), momentum.coefficients.get(),
                diagnostics.get(), stream)) {
            return false;
        }
        fluidkernels::publishVelocityGradients(
            cellCount, reconstruction.cellGeometry().get(),
            momentum.coefficients.get(), viscous.cellGradients.get(),
            stream);
        momentumKernels::launchMomentumFluxes(
            momentumFluxMode, internalFaceCount, boundaryFaceCount,
            runtime.faceCellsCuda(), runtime.faceAreaVectorsCuda(),
            runtime.viscousFaceGeometryCuda(), runtime.boundaryFacesCuda(),
            boundaryConditionGpu.get(), viscous.cellGradients.get(),
            momentum.coefficients.get(), testVelocity.get(),
            reconstruction.faceConvectiveMoments().get(), 1.0f,
            flow.stageFaceFlux.get(), momentum.faceMomentumFlux.get(),
            diagnostics.get(), stream);
        if (faceBlocks > 0u) {
            viscosity::accumulateViscousPowerKernel<<<
                faceBlocks, 256u, 0u, stream>>>(
                cellCount, internalFaceCount, boundaryFaceCount,
                runtime.faceCellsCuda(), runtime.faceAreaVectorsCuda(),
                runtime.viscousFaceGeometryCuda(), runtime.boundaryFacesCuda(),
                boundaryConditionGpu.get(), momentum.faceMomentumFlux.get(),
                testVelocity.get(), testPower.get(), testPower.get() + 1,
                testPower.get() + 2, diagnostics.get());
        }
        if (!cudaUtils::cudaCheck(
                cudaGetLastError(), "launch viscous audit power")) {
            return false;
        }
        double hostPower[3] = {};
        uint32_t flags[4] = {};
        if (!cudaUtils::cudaCheck(
                cudaMemcpyAsync(hostPower, testPower.get(),
                                3u * sizeof(double), cudaMemcpyDeviceToHost,
                                stream),
                "read viscous audit power") ||
            !cudaUtils::cudaCheck(
                cudaMemcpyAsync(flags, diagnostics.get(), 4u * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream),
                "read viscous audit error") ||
            !cudaUtils::cudaCheck(
                cudaStreamSynchronize(stream), "sync viscous audit")) {
            return false;
        }
        if (flags[0] != 0u) {
            std::cerr << "[CFDViscosity] viscous audit error=" << flags[0]
                      << std::endl;
            return false;
        }
        const double tolerance = 1.0e-3 * hostPower[1] + 1.0e-14;
        if (!std::isfinite(hostPower[0]) || !std::isfinite(hostPower[1]) ||
            !std::isfinite(hostPower[2]) || hostPower[0] > tolerance) {
            std::cerr << "[CFDViscosity] viscous audit rejected:"
                      << " variant=" << variant
                      << " internalPower=" << hostPower[0]
                      << " internalScale=" << hostPower[1]
                      << " boundaryPower=" << hostPower[2]
                      << " tolerance=" << tolerance
                      << '\n';
            return false;
        }
    }
    return true;
}

} // namespace cfd