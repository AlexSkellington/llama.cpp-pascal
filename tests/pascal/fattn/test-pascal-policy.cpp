// Standalone host test. The dispatch boundaries must also be tested with CUDA.
#include "../../../common/pascal/spec/speculative-window.h"
#include "../../../ggml/src/ggml-cuda/pascal/fattn/pascal-attention-policy.h"

#include <cassert>
#include <initializer_list>

int main() {
    assert(common_mtp_fit_cells(705280, 16384, 2, 4096, nullptr) == 51200);
    assert(common_mtp_fit_cells(705280, 16384, 2, 4096, "0") == 705280);
    assert(common_mtp_fit_cells(16384, 16384, 2, 4096, nullptr) == 16384);
    assert(common_mtp_fit_cells(705280, 0, 2, 4096, nullptr) == 705280);
    assert(common_mtp_fit_cells(705280, 16385, 2, 4096, nullptr) == 51456);
    assert(common_mtp_fit_cells(UINT32_MAX, INT32_MAX, UINT32_MAX, UINT32_MAX, nullptr) == UINT32_MAX);
    assert(common_mtp_window(0, "16384") == 0);
    assert(common_mtp_window(32768, "16384") == 32768);
    assert(common_mtp_window(16384, nullptr) == 16384);
    assert(common_mtp_window(-1, "1") == 256);
    assert(common_mtp_window(-1, "16384") == 16384);
    assert(common_mtp_window(-1, nullptr) == 0);
    for (auto value : {"", "-1", "0", "512x", "1073741824", "9999999999999999999999"}) {
        assert(common_mtp_window(-1, value) == 0);
    }

    using namespace pascal_attention;
    for (int q = 1; q <= 129; ++q) {
        for (int rows : {1023, 1024, 2047, 2048, 4095, 4096, 262145}) {
            for (int minimum : {-1, 0, 1600, 8192}) {
                for (int maximum : {1, 3, 127, 256}) {
                    const int gate = minimum >= 0 ? minimum : q >= 16 ? 1024 : q >= 4 ? 2048 : 4096;
                    const bool legacy = q <= maximum && q < 128 && rows >= gate && rows >= 1024;
                    assert(decode_shape(q, rows, minimum, maximum) == legacy);
                }
            }
        }
    }
    assert(!decode_shape(1, 2048, -1, 127)); // #53
    assert(staged_shape(2, 1024, 32768, 12, 2));
    assert(staged_shape(8, 1024, 262144, 16, 2));
    assert(!staged_shape(2, 1024, 32767, 12, 2));
    assert(!staged_shape(8, 1024, 262145, 16, 2));
    assert(!staged_shape(8, 1023, 262144, 16, 2));
    assert(staged_shape(8, 128, 300000, 16, 2, true));
    assert(staged_shape(2, 4096, 32768, 12, 2, true));
    assert(!staged_shape(2, 127, 32768, 12, 2, true));
    assert(!staged_shape(2, 1024, 32767, 12, 2, true));
    assert(!staged_shape(8, 1024, 65536, 12, 2, true));
    assert(!staged_shape(8, 1024, 262144, 12, 2));
}
