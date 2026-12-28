#pragma once

#include <cstdint>

namespace cfd {

inline constexpr float ViscousCfl = 0.75f;

namespace timeIntegration {

enum class TimeIntegrationScheme : uint8_t {
    RK35 = 0,
    SSPRK33 = 1,
    SSPRK43 = 2
};

} // namespace timeIntegration
} // namespace cfd
