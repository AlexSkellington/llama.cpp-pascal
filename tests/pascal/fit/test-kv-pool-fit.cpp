#include "../../../common/pascal/fit/kv-pool-fit.h"

int main() {
    const std::vector<int64_t> margin = {100, 200};
    const std::vector<double> slope = {1.0, 2.0};
    std::vector<int64_t> left = {5100, 2248};
    int calls = 0;
    auto probe = [&](uint32_t n, std::vector<int64_t> & trial) {
        ++calls;
        const int64_t growth = n - 8192;
        trial = {5100 - growth, 2248 - 2*growth};
        return true;
    };
    if (common_kv_refine_pool(8192, 16384, 256, margin, slope, left, probe) != 9216 ||
            left[1] != 200 || calls != 1) {
        return 1;
    }
    left = {5100, 2248};
    if (common_kv_refine_pool(8192, 8800, 256, margin, slope, left, probe) != 8704) {
        return 2;
    }
    left = {5100, 2248};
    auto jump = [&](uint32_t n, std::vector<int64_t> & trial) {
        probe(n, trial);
        if (n > 8704) {
            trial[0] = 99;
        }
        return true;
    };
    if (common_kv_refine_pool(8192, 16384, 256, margin, slope, left, jump) != 8704 || left[0] != 4588) {
        return 3;
    }
    const auto saved = left;
    auto fail = [](uint32_t, std::vector<int64_t> &) { return false; };
    if (common_kv_refine_pool(8704, 16384, 256, margin, slope, left, fail) != 8704 || left != saved) {
        return 4;
    }
    if (common_kv_refine_pool(8704, 8704, 256, margin, slope, left, probe) != 8704 ||
            common_kv_refine_pool(8704, 16384, 256, margin, {1.0, 0.0}, left, probe) != 8704 ||
            common_kv_refine_pool(8704, 16384, 256, margin, slope, left,
                [](uint32_t, std::vector<int64_t> & trial) { trial = {999}; return true; }) != 8704) {
        return 5;
    }
    return 0;
}
