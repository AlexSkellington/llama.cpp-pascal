// Standalone host test, no CUDA:
//   c++ -std=c++17 -Wall -Wextra -Werror -O2 tests/pascal/fattn/test-short-tile-min-kv.cpp -o /tmp/test-short-tile-min-kv && /tmp/test-short-tile-min-kv
#include "../../../ggml/src/ggml-cuda/pascal/fattn/short-tile-min-kv.h"

#include <cstdio>
#include <string>

static int bad = 0;

static void check(bool ok, const char * what, const char * value) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s (value \"%s\")\n", what, value ? value : "unset");
        bad++;
    }
}

int main() {
    bool valid = false;

    // unset, empty and 8192: the same choice as the fixed limit, for every cache length
    for (const char * value : { (const char *) nullptr, "", "8192" }) {
        const int64_t min_rows = Alex_C_T_short_tile_min_kv_parse(value, &valid);
        check(valid && min_rows == 8192, "default", value);
        for (int64_t rows = 0; rows <= 1048576; ++rows) {
            if (Alex_C_T_short_tile_rows_ok(rows, min_rows) != (rows >= 8192 && rows % 32 == 0)) {
                check(false, "choice differs from the fixed limit", value);
                break;
            }
        }
    }

    // every allowed value is taken as it is, every other number falls back
    for (int n = 0; n <= 20000; ++n) {
        const std::string s = std::to_string(n);
        const bool        ok = n >= 32 && n <= 8192 && n % 32 == 0;
        const int64_t     min_rows = Alex_C_T_short_tile_min_kv_parse(s.c_str(), &valid);
        check(valid == ok && min_rows == (ok ? n : 8192), "number", s.c_str());
    }

    for (const char * value : { "-32", "+4096", " 4096", "4096 ", "4096x", "0x1000", "4k", "4096.0", "on", "99999999999999999999999999" }) {
        check(Alex_C_T_short_tile_min_kv_parse(value, &valid) == 8192 && !valid, "text", value);
    }

    // a lower start only adds cache lengths, all of them full blocks of 32 rows
    const int64_t low = Alex_C_T_short_tile_min_kv_parse("4096", &valid);
    check(valid && !Alex_C_T_short_tile_rows_ok(4064, low) && Alex_C_T_short_tile_rows_ok(4096, low) &&
          !Alex_C_T_short_tile_rows_ok(4100, low) && Alex_C_T_short_tile_rows_ok(8192, low), "rows", "4096");

    printf("%s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
