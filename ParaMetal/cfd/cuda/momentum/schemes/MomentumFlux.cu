#include "../CFDMomentumKernels.cuh"

namespace cfd::momentumKernels {

constexpr uint32_t BlockSize = 256u;
constexpr uint32_t ComponentCount = 3u;
constexpr uint32_t UnknownCount = ReconQuadraticUnknownCount;

static __device__ inline float3 cellGradientComponent(
    const float4* __restrict__ gradients,
    uint32_t cell,
    uint32_t component) {
    const float4 value =
        __ldg(gradients + size_t(cell) * 3u + component);
    return make_float3(value.x, value.y, value.z);
}

static __device__ inline float3 alignDirectionalDerivative(
    const float3& gradient,
    const float3& centerLine,
    float invLengthSquared,
    float valueDifference) {
    const float projection = fmaf(
        gradient.x, centerLine.x,
        fmaf(gradient.y, centerLine.y,
             gradient.z * centerLine.z));
    const float correction =
        (valueDifference - projection) * invLengthSquared;
    return make_float3(
        fmaf(centerLine.x, correction, gradient.x),
        fmaf(centerLine.y, correction, gradient.y),
        fmaf(centerLine.z, correction, gradient.z));
}

static __device__ inline float3 viscousTraction(
    const float3 gradient[3],
    const float3& area,
    float viscosity) {
    const float xx = 2.0f * gradient[0].x;
    const float yy = 2.0f * gradient[1].y;
    const float zz = 2.0f * gradient[2].z;

    const float xy = gradient[0].y + gradient[1].x;
    const float xz = gradient[0].z + gradient[2].x;
    const float yz = gradient[1].z + gradient[2].y;

    return make_float3(
        -viscosity * fmaf(xx, area.x,
                     fmaf(xy, area.y, xz * area.z)),
        -viscosity * fmaf(xy, area.x,
                     fmaf(yy, area.y, yz * area.z)),
        -viscosity * fmaf(xz, area.x,
                     fmaf(yz, area.y, zz * area.z)));
}

static __device__ inline float3 polynomialFaceAverage(
    const float* __restrict__ coefficients,
    const float* __restrict__ moments,
    uint32_t momentStride,
    const glm::vec4& average) {
    float3 integral = make_float3(average.x, average.y, average.z);
#pragma unroll
    for (uint32_t i = 0u; i < UnknownCount; ++i) {
        const float moment = moments[size_t(i) * momentStride];
        integral.x = fmaf(coefficients[i], moment, integral.x);
        integral.y = fmaf(
            coefficients[UnknownCount + i], moment, integral.y);
        integral.z = fmaf(
            coefficients[2u * UnknownCount + i], moment, integral.z);
    }
    return integral;
}

static __global__ void internalMomentumFluxKernel(
    MomentumFluxMode mode,
    uint32_t faceCount,
    uint32_t totalFaceCount,
    const uint2* __restrict__ faceCells,
    const float4* __restrict__ faceAreaVectors,
    const float4* __restrict__ viscousFaceGeometry,
    const float4* __restrict__ cellGradients,
    const float* __restrict__ coefficients,
    const glm::vec4* __restrict__ cellAverages,
    const float* __restrict__ faceConvectiveMoments,
    float viscosity,
    const float* __restrict__ faceFlux,
    float4* __restrict__ faceMomentumFlux,
    uint32_t* __restrict__ error) {
    const uint32_t face = blockIdx.x * blockDim.x + threadIdx.x;
    if (face >= faceCount) return;
    const uint2 cells = faceCells[face];
    const float4 faceGeometry = faceAreaVectors[face];
    const float area = faceGeometry.w;
    if (!(area > 0.0f) || !isfinite(area)) {
        atomicOr(error, ErrorInvalidFace);
        faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float3 areaVector =
        make_float3(faceGeometry.x, faceGeometry.y, faceGeometry.z);
    const float targetFlux = faceFlux[face];
    if (!isfinite(targetFlux)) {
        atomicOr(error, ErrorInvalidFace);
        faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float* momentsA = faceConvectiveMoments + size_t(face);
    const float* momentsB = faceConvectiveMoments +
        size_t(UnknownCount) * totalFaceCount + face;
    const float* coefficientsA =
        coefficients + size_t(cells.x) * 3u * UnknownCount;
    const float* coefficientsB =
        coefficients + size_t(cells.y) * 3u * UnknownCount;
    const glm::vec4 averageA = cellAverages[cells.x];
    const glm::vec4 averageB = cellAverages[cells.y];

    const float averages[ComponentCount] = {
        averageA.x, averageA.y, averageA.z};
    const float averageNeighbor[ComponentCount] = {
        averageB.x, averageB.y, averageB.z};
    float3 integral;
    if (mode == MomentumFluxMode::Central) {
        const float3 integralA = polynomialFaceAverage(
            coefficientsA, momentsA, totalFaceCount, averageA);

        const float3 integralB = polynomialFaceAverage(
            coefficientsB, momentsB, totalFaceCount, averageB);

        integral = make_float3(
            0.5f * (integralA.x + integralB.x),
            0.5f * (integralA.y + integralB.y),
            0.5f * (integralA.z + integralB.z));
    } else {
        const bool upwindA = targetFlux >= 0.0f;
        const float* moments = upwindA ? momentsA : momentsB;
        const float* coefficientsUpwind =
            upwindA ? coefficientsA : coefficientsB;
        const glm::vec4& averageUpwind =
            upwindA ? averageA : averageB;
        integral = polynomialFaceAverage(
            coefficientsUpwind, moments, totalFaceCount, averageUpwind);
    }

    float3 traction = make_float3(0.0f, 0.0f, 0.0f);
    if (viscosity > 0.0f) {
        const float4 viscousGeometry = viscousFaceGeometry[face];
        const float3 centerLine = make_float3(
            viscousGeometry.x, viscousGeometry.y, viscousGeometry.z);
        const float invLengthSquared = viscousGeometry.w;
        if (!(invLengthSquared > 0.0f) || !isfinite(invLengthSquared)) {
            atomicOr(error, ErrorInvalidFace);
            faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        float3 gradient[3];
        for (uint32_t component = 0u; component < 3u; ++component) {
            const float3 gradientA = cellGradientComponent(
                cellGradients, cells.x, component);
            const float3 gradientB = cellGradientComponent(
                cellGradients, cells.y, component);
            const float3 average = make_float3(
                0.5f * (gradientA.x + gradientB.x),
                0.5f * (gradientA.y + gradientB.y),
                0.5f * (gradientA.z + gradientB.z));
            const float valueDifference =
                averageNeighbor[component] - averages[component];
            gradient[component] = alignDirectionalDerivative(
                average, centerLine, invLengthSquared, valueDifference);
        }
        traction = viscousTraction(gradient, areaVector, viscosity);
    }

    faceMomentumFlux[face] = make_float4(
        fmaf(targetFlux, integral.x, traction.x),
        fmaf(targetFlux, integral.y, traction.y),
        fmaf(targetFlux, integral.z, traction.z), 0.0f);
}

static __global__ void boundaryMomentumFluxKernel(
    uint32_t boundaryFaceCount,
    uint32_t faceCount,
    const CFDBoundaryFaceGpu* __restrict__ boundaryFaces,
    const BoundaryConditionGpu* __restrict__ boundaryConditions,
    uint32_t boundaryConditionCount,
    const float4* __restrict__ viscousFaceGeometry,
    const float4* __restrict__ cellGradients,
    const float* __restrict__ coefficients,
    const glm::vec4* __restrict__ cellAverages,
    const float* __restrict__ faceConvectiveMoments,
    float viscosity,
    const float* __restrict__ faceFlux,
    float4* __restrict__ faceMomentumFlux,
    uint32_t* __restrict__ error) {
    const uint32_t boundaryFace = blockIdx.x * blockDim.x + threadIdx.x;
    if (boundaryFace >= boundaryFaceCount) return;
    const CFDBoundaryFaceGpu& boundary = boundaryFaces[boundaryFace];
    const uint32_t face = faceCount + boundaryFace;
    const float area = boundary.area;
    if (!(area > 0.0f) || !isfinite(area)) {
        atomicOr(error, ErrorInvalidFace);
        faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const uint32_t conditionIndex = boundary.boundaryCondition;
    if (conditionIndex >= boundaryConditionCount) {
        atomicOr(error, ErrorInvalidBoundary);
        faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const BoundaryConditionGpu& condition = boundaryConditions[conditionIndex];
    if (condition.type != BoundaryTypeNoSlipWall &&
        condition.type != BoundaryTypeVelocityInlet &&
        condition.type != BoundaryTypePressureOutlet) {
        atomicOr(error, ErrorInvalidBoundary);
        faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }

    const float3 areaVector = make_float3(
        boundary.areaVector.x, boundary.areaVector.y,
        boundary.areaVector.z);
    const uint32_t cell = boundary.cell;
    const float targetFlux = faceFlux[face];
    if (!isfinite(targetFlux)) {
        atomicOr(error, ErrorInvalidFace);
        faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const glm::vec4 average = cellAverages[cell];
    const float averages[ComponentCount] = {
        average.x, average.y, average.z};

    float3 integral = make_float3(0.0f, 0.0f, 0.0f);
    if (condition.type == BoundaryTypeVelocityInlet) {
        integral = make_float3(
            condition.velocity.x, condition.velocity.y,
            condition.velocity.z);
    } else if (condition.type == BoundaryTypePressureOutlet) {
        const float* coefficientsCell =
            coefficients + size_t(cell) * 3u * UnknownCount;
        const float* moments = faceConvectiveMoments + size_t(face);
        integral = polynomialFaceAverage(
            coefficientsCell, moments,
            faceCount + boundaryFaceCount, average);
    }

    float3 traction = make_float3(0.0f, 0.0f, 0.0f);
    if (viscosity > 0.0f) {
        const float4 viscousGeometry = viscousFaceGeometry[face];
        const float3 centerLine = make_float3(
            viscousGeometry.x, viscousGeometry.y, viscousGeometry.z);
        const float invLengthSquared = viscousGeometry.w;
        if (!(invLengthSquared > 0.0f) || !isfinite(invLengthSquared)) {
            atomicOr(error, ErrorInvalidFace);
            faceMomentumFlux[face] =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            return;
        }
        const bool hasTarget =
            condition.type == BoundaryTypeNoSlipWall ||
            condition.type == BoundaryTypeVelocityInlet;
        const float3 target =
            (condition.type == BoundaryTypeVelocityInlet)
            ? make_float3(
                  condition.velocity.x, condition.velocity.y,
                  condition.velocity.z)
            : make_float3(0.0f, 0.0f, 0.0f);
        float3 gradient[3];
        for (uint32_t component = 0u; component < 3u; ++component) {
            const float3 cellGradient = cellGradientComponent(
                cellGradients, cell, component);
            float valueDifference = 0.0f;
            if (hasTarget) {
                float targetValue = 0.0f;
                if (component == 0u) {
                    targetValue = target.x;
                } else if (component == 1u) {
                    targetValue = target.y;
                } else {
                    targetValue = target.z;
                }
                valueDifference = targetValue - averages[component];
            }
            gradient[component] = alignDirectionalDerivative(
                cellGradient, centerLine, invLengthSquared,
                valueDifference);
        }
        traction = viscousTraction(gradient, areaVector, viscosity);
    }

    const float momentumFlux =
        condition.type == BoundaryTypePressureOutlet
            ? fmaxf(targetFlux, 0.0f)
            : targetFlux;

    faceMomentumFlux[face] = make_float4(
        fmaf(momentumFlux, integral.x, traction.x),
        fmaf(momentumFlux, integral.y, traction.y),
        fmaf(momentumFlux, integral.z, traction.z),
        0.0f);
}

void launchMomentumFluxes(
    MomentumFluxMode mode,
    uint32_t faceCount,
    uint32_t boundaryFaceCount,
    const uint2* faceCells,
    const float4* faceAreaVectors,
    const float4* viscousFaceGeometry,
    const CFDBoundaryFaceGpu* boundaryFaces,
    const BoundaryConditionGpu* boundaryConditions,
    uint32_t boundaryConditionCount,
    const float4* cellGradients,
    const float* coefficients,
    const glm::vec4* cellAverages,
    const float* faceConvectiveMoments,
    float viscosity,
    const float* faceFlux,
    float4* faceMomentumFlux,
    uint32_t* error,
    cudaStream_t stream) {
    if (faceCount > 0u) {
        const uint32_t blocks = (faceCount + BlockSize - 1u) / BlockSize;
        internalMomentumFluxKernel<<<blocks, BlockSize, 0, stream>>>(
            mode, faceCount, faceCount + boundaryFaceCount, faceCells,
            faceAreaVectors, viscousFaceGeometry, cellGradients, coefficients,
            cellAverages,
            faceConvectiveMoments, viscosity, faceFlux, faceMomentumFlux,
            error);
    }
    if (boundaryFaceCount > 0u) {
        const uint32_t blocks =
            (boundaryFaceCount + BlockSize - 1u) / BlockSize;
        boundaryMomentumFluxKernel<<<blocks, BlockSize, 0, stream>>>(
            boundaryFaceCount, faceCount, boundaryFaces, boundaryConditions,
            boundaryConditionCount,
            viscousFaceGeometry, cellGradients, coefficients, cellAverages,
            faceConvectiveMoments, viscosity, faceFlux, faceMomentumFlux,
            error);
    }
}

} // namespace cfd::momentumKernels
