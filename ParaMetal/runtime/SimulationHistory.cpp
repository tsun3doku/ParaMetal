#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <Windows.h>

#include "SimulationHistory.hpp"

#include <algorithm>
#include <cassert>
#include <iostream>
#include <limits>
#include <new>

bool SimulationHistoryBudget::tryReserve(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);

    if (allocatedBytes > limitBytes ||
        bytes > limitBytes - allocatedBytes) {
        return false;
    }

    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);

    if (!GlobalMemoryStatusEx(&memory)) {
        return false;
    }

    constexpr uint64_t reserveBytes =
        2ull * 1024ull * 1024ull * 1024ull;

    if (memory.ullAvailPhys <= reserveBytes ||
        bytes > memory.ullAvailPhys - reserveBytes) {
        return false;
    }

    allocatedBytes += bytes;
    return true;
}

void SimulationHistoryBudget::release(uint64_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);

    assert(bytes <= allocatedBytes);
    allocatedBytes -= bytes;
}

uint64_t SimulationHistoryBudget::getAllocatedBytes() const {
    std::lock_guard<std::mutex> lock(mutex);
    return allocatedBytes;
}

uint64_t SimulationHistoryBudget::getLimitBytes() const {
    std::lock_guard<std::mutex> lock(mutex);
    return limitBytes;
}

SimulationHistory::SimulationHistory(SimulationHistoryBudget& budget)
    : budget(budget) {
}

SimulationHistory::~SimulationHistory() {
    cleanup();
}

bool SimulationHistory::initialize(
    uint32_t frameCapacity,
    size_t frameBytes,
    uint32_t maxFramesPerBlock,
    size_t targetBlockBytes) {
    cleanup();

    if (frameCapacity == 0u || frameBytes == 0u || maxFramesPerBlock == 0u) {
        return false;
    }
    if (frameBytes > std::numeric_limits<size_t>::max() / frameCapacity) {
        return false;
    }

    const uint32_t blockFrames = static_cast<uint32_t>(
        std::clamp<size_t>(
            targetBlockBytes / frameBytes,
            size_t(1u),
            size_t(maxFramesPerBlock)));
    if (blockFrames == 0u) {
        return false;
    }
    if (static_cast<size_t>(blockFrames) >
        std::numeric_limits<size_t>::max() / frameBytes) {
        return false;
    }

    this->frameCapacity = frameCapacity;
    framesPerBlock = blockFrames;
    this->frameBytes = frameBytes;
    historyBlocks.clear();
    allocatedHistoryBytes = 0;
    initialized = true;
    return true;
}

void SimulationHistory::reset() {
    historyBlocks.clear();
    budget.release(allocatedHistoryBytes);
    allocatedHistoryBytes = 0;
}

void SimulationHistory::cleanup() {
    reset();
    frameCapacity = 0;
    framesPerBlock = 0;
    frameBytes = 0;
    initialized = false;
}

bool SimulationHistory::allocateHistoryBlock() {
    if (!initialized || framesPerBlock == 0u) {
        return false;
    }

    const uint32_t blockIndex = static_cast<uint32_t>(historyBlocks.size());
    if (static_cast<uint64_t>(blockIndex) * framesPerBlock >= frameCapacity) {
        return false;
    }
    const uint32_t firstFrame = blockIndex * framesPerBlock;
    const uint32_t blockFrames =
        std::min(framesPerBlock, frameCapacity - firstFrame);
    if (blockFrames == 0u) {
        return false;
    }
    if (static_cast<size_t>(blockFrames) >
        std::numeric_limits<size_t>::max() / frameBytes) {
        return false;
    }

    const size_t blockBytes = static_cast<size_t>(blockFrames) * frameBytes;
    const uint64_t reserveBytes = static_cast<uint64_t>(blockBytes);
    if (!budget.tryReserve(reserveBytes)) {
        std::cerr << "[SimulationHistory] RAM history limit reached;"
                  << " recording stopped"
                  << " (blockFrames=" << blockFrames
                  << ", blockBytes=" << blockBytes
                  << ", frameCapacity=" << frameCapacity << ")\n";
        return false;
    }

    try {
        historyBlocks.emplace_back(blockBytes);
    } catch (const std::bad_alloc&) {
        budget.release(reserveBytes);
        std::cerr << "[SimulationHistory] Failed to allocate RAM history block;"
                  << " recording stopped (blockBytes=" << blockBytes << ")\n";
        return false;
    }

    allocatedHistoryBytes += reserveBytes;
    return true;
}

bool SimulationHistory::ensureFrameAllocated(uint32_t frameIndex) {
    if (!initialized || frameIndex >= frameCapacity) {
        return false;
    }
    const uint32_t block = frameIndex / framesPerBlock;
    while (historyBlocks.size() <= block) {
        if (!allocateHistoryBlock()) {
            return false;
        }
    }
    return true;
}

uint8_t* SimulationHistory::frameData(uint32_t frameIndex) {
    if (!initialized || frameIndex >= frameCapacity) {
        return nullptr;
    }
    const uint32_t block = frameIndex / framesPerBlock;
    const uint32_t localFrame = frameIndex % framesPerBlock;
    if (block >= historyBlocks.size()) {
        return nullptr;
    }
    return historyBlocks[block].data() +
        static_cast<size_t>(localFrame) * frameBytes;
}

const uint8_t* SimulationHistory::frameData(uint32_t frameIndex) const {
    if (!initialized || frameIndex >= frameCapacity) {
        return nullptr;
    }
    const uint32_t block = frameIndex / framesPerBlock;
    const uint32_t localFrame = frameIndex % framesPerBlock;
    if (block >= historyBlocks.size()) {
        return nullptr;
    }
    return historyBlocks[block].data() +
        static_cast<size_t>(localFrame) * frameBytes;
}
