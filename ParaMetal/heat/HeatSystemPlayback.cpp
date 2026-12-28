#include "HeatSystemPlayback.hpp"

#include "framegraph/FrameSync.hpp"
#include "vulkan/MemoryAllocator.hpp"
#include "vulkan/VulkanBuffer.hpp"
#include "vulkan/VulkanDevice.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>

HeatSystemPlayback::HeatSystemPlayback(
    FrameSync& frameSync,
    SimulationHistoryBudget& budget)
    : frameSync(frameSync),
      history(budget) {
}

HeatSystemPlayback::~HeatSystemPlayback() {
    cleanup();
}

bool HeatSystemPlayback::initialize(
    VulkanDevice& device,
    MemoryAllocator& alloc,
    uint32_t cellCount,
    uint32_t frameCapacity,
    uint32_t maxFramesInFlight) {
    cleanup();

    if (cellCount == 0u || frameCapacity == 0u || maxFramesInFlight == 0u) {
        return false;
    }
    if (static_cast<size_t>(cellCount) >
        std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }
    const size_t initialFrameBytes =
        static_cast<size_t>(cellCount) * sizeof(float);
    if (initialFrameBytes == 0u) {
        return false;
    }

    if (!history.initialize(frameCapacity, initialFrameBytes)) {
        cleanup();
        return false;
    }

    allocator = &alloc;
    this->cellCount = cellCount;
    frameBytes = initialFrameBytes;

    downloadSlots.resize(maxFramesInFlight);
    for (DownloadSlot& slot : downloadSlots) {
        if (createDownloadStagingBuffer(
                alloc,
                static_cast<VkDeviceSize>(frameBytes) * MaxFramesPerSubmission,
                slot.buffer,
                slot.offset,
                &slot.mapped) != VK_SUCCESS) {
            cleanup();
            return false;
        }
    }

    const VkDeviceSize alignment =
        device.getPhysicalDeviceProperties().limits.minStorageBufferOffsetAlignment;
    replaySlots.resize(maxFramesInFlight);
    for (ReplaySlot& slot : replaySlots) {
        if (createStagingBuffer(
                alloc,
                frameBytes,
                slot.uploadBuffer,
                slot.uploadOffset,
                &slot.uploadMapped) != VK_SUCCESS) {
            cleanup();
            return false;
        }
        auto [buffer, offset] = alloc.allocate(
            frameBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            alignment);
        if (buffer == VK_NULL_HANDLE) {
            cleanup();
            return false;
        }
        slot.deviceBuffer = buffer;
        slot.deviceOffset = offset;
    }

    submittedFrames = 0u;
    availableFrames = 0u;
    recordingStopped = false;
    initialized = true;
    return true;
}

void HeatSystemPlayback::clearDownloadSlot(DownloadSlot& slot) {
    slot.frameCount = 0u;
    slot.firstFrame = 0u;
    slot.submitted = false;
}

void HeatSystemPlayback::cleanup() {
    if (allocator != nullptr) {
        for (DownloadSlot& slot : downloadSlots) {
            freeBuffer(*allocator, slot.buffer, slot.offset);
            slot.mapped = nullptr;
            clearDownloadSlot(slot);
        }
        for (ReplaySlot& slot : replaySlots) {
            freeBuffer(*allocator, slot.uploadBuffer, slot.uploadOffset);
            slot.uploadMapped = nullptr;
            freeBuffer(*allocator, slot.deviceBuffer, slot.deviceOffset);
        }
    }
    downloadSlots.clear();
    replaySlots.clear();

    history.cleanup();

    allocator = nullptr;
    cellCount = 0u;
    frameBytes = 0u;
    submittedFrames = 0u;
    availableFrames = 0u;
    recordingStopped = false;
    initialized = false;
}

void HeatSystemPlayback::reset() {
    history.reset();
    for (DownloadSlot& slot : downloadSlots) {
        clearDownloadSlot(slot);
    }
    submittedFrames = 0u;
    availableFrames = 0u;
    recordingStopped = false;
}

bool HeatSystemPlayback::beginSubmission(uint32_t renderFrameSlot) {
    if (!initialized || renderFrameSlot >= downloadSlots.size()) {
        return false;
    }
    if (!pollCompleted()) {
        return false;
    }
    DownloadSlot& slot = downloadSlots[renderFrameSlot];
    if (slot.frameCount > 0u) {
        return false;
    }
    return true;
}

bool HeatSystemPlayback::recordFrame(
    VkCommandBuffer cmd,
    uint32_t renderFrameSlot,
    VkBuffer srcTempBuffer,
    VkDeviceSize srcOffset) {
    if (!initialized) {
        return false;
    }
    if (recordingStopped ||
        submittedFrames >= history.getFrameCapacity()) {
        return true;
    }
    if (renderFrameSlot >= downloadSlots.size() ||
        srcTempBuffer == VK_NULL_HANDLE) {
        return false;
    }

    DownloadSlot& slot = downloadSlots[renderFrameSlot];
    if (slot.buffer == VK_NULL_HANDLE ||
        slot.mapped == nullptr ||
        slot.frameCount >= MaxFramesPerSubmission) {
        return false;
    }

    if (!history.ensureFrameAllocated(submittedFrames)) {
        recordingStopped = true;
        return true;
    }

    const VkDeviceSize copySize = static_cast<VkDeviceSize>(frameBytes);
    const VkDeviceSize stagingOffset =
        slot.offset + static_cast<VkDeviceSize>(slot.frameCount) * copySize;

    VkBufferMemoryBarrier sourceBarrier{};
    sourceBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    sourceBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    sourceBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    sourceBarrier.buffer = srcTempBuffer;
    sourceBarrier.offset = srcOffset;
    sourceBarrier.size = copySize;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        1, &sourceBarrier,
        0, nullptr);

    VkBufferCopy region{srcOffset, stagingOffset, copySize};
    vkCmdCopyBuffer(cmd, srcTempBuffer, slot.buffer, 1, &region);

    VkBufferMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    hostBarrier.buffer = slot.buffer;
    hostBarrier.offset = stagingOffset;
    hostBarrier.size = copySize;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_HOST_BIT,
        0,
        0, nullptr,
        1, &hostBarrier,
        0, nullptr);

    if (slot.frameCount == 0u) {
        slot.firstFrame = submittedFrames;
        slot.submitted = false;
    }
    ++slot.frameCount;
    ++submittedFrames;
    return true;
}

void HeatSystemPlayback::onComputeSubmitted(uint32_t renderFrameSlot) {
    if (!initialized || renderFrameSlot >= downloadSlots.size()) {
        return;
    }
    DownloadSlot& slot = downloadSlots[renderFrameSlot];
    if (slot.frameCount > 0u) {
        slot.submitted = true;
    }
}

bool HeatSystemPlayback::pollCompleted() {
    if (!initialized) {
        return true;
    }

    while (true) {
        uint32_t oldestSlot = UINT32_MAX;
        uint32_t oldestFirstFrame = UINT32_MAX;
        for (uint32_t i = 0; i < downloadSlots.size(); ++i) {
            const DownloadSlot& slot = downloadSlots[i];
            if (slot.frameCount == 0u) {
                continue;
            }
            if (oldestSlot == UINT32_MAX ||
                slot.firstFrame < oldestFirstFrame) {
                oldestSlot = i;
                oldestFirstFrame = slot.firstFrame;
            }
        }
        if (oldestSlot == UINT32_MAX) {
            return true;
        }

        DownloadSlot& slot = downloadSlots[oldestSlot];
        if (!slot.submitted) {
            if (slot.firstFrame + slot.frameCount == submittedFrames) {
                submittedFrames = slot.firstFrame;
            }
            clearDownloadSlot(slot);
            return false;
        }

        const FrameSync::FrameSlotStatus status =
            frameSync.queryFrameSlot(oldestSlot);
        if (status == FrameSync::FrameSlotStatus::Failed) {
            return false;
        }
        if (status == FrameSync::FrameSlotStatus::Pending) {
            return true;
        }
        if (slot.firstFrame != availableFrames) {
            return true;
        }

        for (uint32_t i = 0; i < slot.frameCount; ++i) {
            uint8_t* destination = history.frameData(slot.firstFrame + i);
            if (destination == nullptr) {
                return false;
            }
            const uint8_t* source =
                static_cast<const uint8_t*>(slot.mapped) +
                static_cast<size_t>(i) * frameBytes;
            std::memcpy(destination, source, frameBytes);
            ++availableFrames;
        }
        clearDownloadSlot(slot);
    }
}

bool HeatSystemPlayback::stageReplayFrame(
    VkCommandBuffer cmd,
    uint32_t displayFrame,
    uint32_t renderFrameSlot,
    VkBuffer& outBuffer,
    VkDeviceSize& outOffset) {
    if (!initialized ||
        displayFrame >= availableFrames ||
        renderFrameSlot >= replaySlots.size()) {
        return false;
    }

    const uint8_t* source = history.frameData(displayFrame);
    ReplaySlot& slot = replaySlots[renderFrameSlot];
    if (source == nullptr ||
        slot.uploadBuffer == VK_NULL_HANDLE ||
        slot.uploadMapped == nullptr ||
        slot.deviceBuffer == VK_NULL_HANDLE) {
        return false;
    }

    std::memcpy(slot.uploadMapped, source, frameBytes);

    const VkDeviceSize copySize = static_cast<VkDeviceSize>(frameBytes);
    VkBufferMemoryBarrier hostBarrier{};
    hostBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    hostBarrier.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    hostBarrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    hostBarrier.buffer = slot.uploadBuffer;
    hostBarrier.offset = slot.uploadOffset;
    hostBarrier.size = copySize;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_HOST_BIT,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        0,
        0, nullptr,
        1, &hostBarrier,
        0, nullptr);

    VkBufferCopy region{slot.uploadOffset, slot.deviceOffset, copySize};
    vkCmdCopyBuffer(cmd, slot.uploadBuffer, slot.deviceBuffer, 1, &region);

    VkBufferMemoryBarrier readBarrier{};
    readBarrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    readBarrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    readBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    readBarrier.buffer = slot.deviceBuffer;
    readBarrier.offset = slot.deviceOffset;
    readBarrier.size = copySize;
    vkCmdPipelineBarrier(
        cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0,
        0, nullptr,
        1, &readBarrier,
        0, nullptr);

    outBuffer = slot.deviceBuffer;
    outOffset = slot.deviceOffset;
    return true;
}
