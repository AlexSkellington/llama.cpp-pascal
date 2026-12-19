#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

// The two short probes estimate the slope. Longer contexts can change
// workspace sizes abruptly. Refine only verified pools and keep a lower
// bound, so a failed allocation or a changed slope cannot lose a good fit.
template<class Probe>
static uint32_t common_kv_refine_pool(uint32_t verified, uint64_t ceiling, uint32_t align,
        const std::vector<int64_t> & margin, const std::vector<double> & slope,
        std::vector<int64_t> & free_at_best, Probe probe) {
    const uint64_t cap = std::min(ceiling, uint64_t(INT32_MAX));
    if (!align || !verified || verified >= cap || margin.empty() ||
            free_at_best.size() != margin.size() || slope.size() != margin.size()) {
        return verified;
    }
    uint64_t high = cap - cap % align;
    std::vector<int64_t> trial;
    for (int i = 0; i < 2 && high > verified; ++i) {
        double extra = double(high - verified);
        for (size_t j = 0; j < margin.size(); ++j) {
            if (!(slope[j] > 0) || free_at_best[j] <= margin[j]) {
                return verified;
            }
            extra = std::min(extra, double(free_at_best[j] - margin[j]) / slope[j]);
        }
        // Limit an extrapolation to 1/8 of the last known fit. Avoid a
        // fresh pair of contexts to recover less than half a percent.
        const auto gain = std::min(uint64_t(extra), uint64_t(verified) / 8) / align * align;
        if (!gain || gain < verified / 200) {
            break;
        }
        const uint32_t next = verified + uint32_t(gain);
        bool fits = probe(next, trial) && trial.size() == margin.size();
        for (size_t j = 0; fits && j < margin.size(); ++j) {
            fits = trial[j] >= margin[j];
        }
        if (fits) {
            free_at_best = trial;
            verified = next;
        } else {
            high = verified + (gain / align / 2) * align;
        }
    }
    return verified;
}
