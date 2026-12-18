#pragma once

#include <cstdint>

namespace cfd::timeIntegration {

enum class TimeIntegrationScheme : uint8_t {
    RK35 = 0,
    SSPRK33 = 1,
    SSPRK43 = 2
};

} // namespace cfd::timeIntegration
