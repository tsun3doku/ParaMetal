#include "CFDSystemPlayback.hpp"

#include "vulkan/VulkanBuffer.hpp"
#include "../cuda/CudaCheck.cuh"

#include <cstring>
#include <iostream>
#include <limits>

CFDSystemPlayback::CFDSystemPlayback(
    MemoryAllocator& allocator,
    SimulationHistoryBudget& budget)
    : allocator(allocator),
      history(budget) {
}

CFDSystemPlayback::~CFDSystemPlayback() {
    cleanup();
}

bool CFDSystemPlayback::initialize(
    uint32_t nodeCount,
    uint32_t frameCapacity,
    uint32_t maxFramesInFlight) {
    cleanup();

    if (nodeCount == 0u || frameCapacity == 0u || maxFramesInFlight == 0u) {
        return false;
    }

    if (static_cast<size_t>(nodeCount) >
        std::numeric_limits<size_t>::max() / sizeof(float4)) {
        return false;
    }

    const size_t strideBytes =
        static_cast<size_t>(nodeCount) * sizeof(float4);
    if (strideBytes == 0u) {
        return false;
    }

    if (!history.initialize(frameCapacity, strideBytes)) {
        cleanup();
        return false;
    }

    this->nodeCount = nodeCount;
    frameBytes = strideBytes;
    submittedFrames = 0;
    availableFrames = 0;
    recordingStopped = false;
    uploadPending = false;

    for (RecordingSlot& slot : recordingSlots) {
        float4* data = nullptr;
        if (!cudaUtils::cudaCheck(
                cudaMallocHost(
                    reinterpret_cast<void**>(&data),
                    frameBytes),
                "allocate velocity history transfer buffer")) {
            cleanup();
            return false;
        }
        slot.data = data;

        cudaEvent_t completion = nullptr;
        if (!cudaUtils::cudaCheck(
                cudaEventCreateWithFlags(
                    &completion,
                    cudaEventDisableTiming),
                "create velocity history transfer event")) {
            cleanup();
            return false;
        }
        slot.completion = completion;
    }

    stagingSlots.resize(maxFramesInFlight);
    for (StagingSlot& slot : stagingSlots) {
        if (createStagingBuffer(
                allocator,
                frameBytes,
                slot.buffer,
                slot.offset,
                &slot.mapped) != VK_SUCCESS) {
            cleanup();
            return false;
        }
    }

    initialized = true;
    return true;
}

void CFDSystemPlayback::cleanup() {
    uploadPending = false;
    submittedFrames = 0;
    availableFrames = 0;

    for (RecordingSlot& slot : recordingSlots) {
        if (slot.completion != nullptr) {
            cudaEventDestroy(slot.completion);
            slot.completion = nullptr;
        }
        if (slot.data != nullptr) {
            cudaFreeHost(slot.data);
            slot.data = nullptr;
        }
    }

    for (StagingSlot& slot : stagingSlots) {
        freeBuffer(allocator, slot.buffer, slot.offset);
        slot.mapped = nullptr;
    }
    stagingSlots.clear();

    if (uploadCompletion != nullptr) {
        cudaEventDestroy(uploadCompletion);
        uploadCompletion = nullptr;
    }
    if (uploadData != nullptr) {
        cudaFreeHost(uploadData);
        uploadData = nullptr;
    }
    playbackVelocity.reset();

    history.cleanup();

    nodeCount = 0;
    frameBytes = 0;
    recordingStopped = false;
    initialized = false;
}

bool CFDSystemPlayback::recordFrame(
    const float4* source,
    cudaStream_t stream) {
    if (!initialized) {
        return false;
    }

    if (!pollCompletedTransfers()) {
        recordingStopped = true;
        return false;
    }

    if (recordingStopped ||
        submittedFrames >= history.getFrameCapacity()) {
        return true;
    }

    if (!history.ensureFrameAllocated(submittedFrames)) {
        recordingStopped = true;
        return true;
    }

    if (submittedFrames - availableFrames ==
        RecordingSlotCount) {
        if (!completeOldestTransfer(true)) {
            recordingStopped = true;
            return false;
        }
    }

    RecordingSlot& slot =
        recordingSlots[submittedFrames % RecordingSlotCount];

    if (!cudaUtils::cudaCheck(
            cudaMemcpyAsync(
                slot.data,
                source,
                frameBytes,
                cudaMemcpyDeviceToHost,
                stream),
            "download velocity history")) {
        recordingStopped = true;
        return false;
    }

    if (!cudaUtils::cudaCheck(
            cudaEventRecord(slot.completion, stream),
            "record history transfer completion")) {
        recordingStopped = true;
        return false;
    }

    ++submittedFrames;
    return true;
}

bool CFDSystemPlayback::completeOldestTransfer(bool wait) {
    if (availableFrames == submittedFrames) {
        return true;
    }

    RecordingSlot& slot =
        recordingSlots[availableFrames % RecordingSlotCount];

    const cudaError_t result = wait
        ? cudaEventSynchronize(slot.completion)
        : cudaEventQuery(slot.completion);

    if (!wait && result == cudaErrorNotReady) {
        return true;
    }

    if (!cudaUtils::cudaCheck(
            result, "complete history transfer")) {
        return false;
    }

    uint8_t* destination = history.frameData(availableFrames);
    if (destination == nullptr) {
        return false;
    }
    std::memcpy(
        destination,
        slot.data,
        frameBytes);

    ++availableFrames;
    return true;
}

bool CFDSystemPlayback::pollCompletedTransfers() {
    while (availableFrames < submittedFrames) {
        const uint32_t previous = availableFrames;

        if (!completeOldestTransfer(false)) {
            return false;
        }

        if (availableFrames == previous) {
            break;
        }
    }

    return true;
}

bool CFDSystemPlayback::stageFrameVulkan(
    uint32_t frame,
    uint32_t frameSlot,
    VkBuffer& outBuffer,
    VkDeviceSize& outOffset) {
    if (!initialized ||
        frame >= availableFrames ||
        frameSlot >= stagingSlots.size()) {
        return false;
    }

    const uint8_t* source = history.frameData(frame);
    StagingSlot& slot = stagingSlots[frameSlot];
    if (source == nullptr ||
        slot.buffer == VK_NULL_HANDLE ||
        slot.mapped == nullptr) {
        return false;
    }

    std::memcpy(
        slot.mapped,
        source,
        frameBytes);

    outBuffer = slot.buffer;
    outOffset = slot.offset;

    return true;
}

bool CFDSystemPlayback::initializeCudaUpload() {
    if (playbackVelocity.get() != nullptr &&
        uploadData != nullptr &&
        uploadCompletion != nullptr) {
        return true;
    }

    if (playbackVelocity.get() == nullptr) {
        if (!playbackVelocity.allocate(nodeCount)) {
            return false;
        }
    }

    if (uploadData == nullptr) {
        float4* data = nullptr;
        if (!cudaUtils::cudaCheck(
                cudaMallocHost(
                    reinterpret_cast<void**>(&data),
                    frameBytes),
                "allocate history upload buffer")) {
            playbackVelocity.reset();
            return false;
        }
        uploadData = data;
    }

    if (uploadCompletion == nullptr) {
        cudaEvent_t event = nullptr;
        if (!cudaUtils::cudaCheck(
                cudaEventCreateWithFlags(
                    &event,
                    cudaEventDisableTiming),
                "create history upload event")) {
            cudaFreeHost(uploadData);
            uploadData = nullptr;
            playbackVelocity.reset();
            return false;
        }
        uploadCompletion = event;
    }

    return true;
}

const float4* CFDSystemPlayback::uploadFrameCuda(
    uint32_t frame,
    cudaStream_t stream) {
    if (!initialized || frame >= availableFrames) {
        return nullptr;
    }

    if (!initializeCudaUpload()) {
        return nullptr;
    }

    if (uploadPending) {
        if (!cudaUtils::cudaCheck(
                cudaEventSynchronize(uploadCompletion),
                "wait for history upload")) {
            return nullptr;
        }

        uploadPending = false;
    }

    const uint8_t* source = history.frameData(frame);
    if (source == nullptr) {
        return nullptr;
    }
    std::memcpy(
        uploadData,
        source,
        frameBytes);

    if (!playbackVelocity.uploadAsync(
            uploadData, nodeCount, stream)) {
        return nullptr;
    }

    if (!cudaUtils::cudaCheck(
            cudaEventRecord(uploadCompletion, stream),
            "record history upload completion")) {
        return nullptr;
    }

    uploadPending = true;

    return playbackVelocity.get();
}

void CFDSystemPlayback::reset() {
    history.reset();

    submittedFrames = 0;
    availableFrames = 0;
    uploadPending = false;
    recordingStopped = false;
}
