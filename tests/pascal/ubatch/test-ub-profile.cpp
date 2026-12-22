#include "../../../src/pascal/ubatch/llama-ub-profile.h"

#include <cstdio>

int main() {
    const std::string p = "Quadro_P5000";
    const std::string q = "Quadro_P6000";
    const std::vector<std::string> four = {q, q, q, q};
    const std::string pair = q + "+" + q;
    const std::string quad = pair + "+" + pair;
    int failures = 0;
    auto check = [&](const std::string & key, const std::vector<std::string> & devices, bool expected) {
        if (llama_ub_profile_gpus_match(key, devices) != expected) {
            fprintf(stderr, "incorrect match for '%s' on %zu devices\n", key.c_str(), devices.size());
            ++failures;
        }
    };
    check(q, {q}, true);
    check(pair, {q, q}, true);
    check(quad, four, true);
    check(q, four, false);
    check(pair, four, false);
    check(quad, {q, q}, false);
    check(pair, {q}, false);
    check(pair, {p, q}, false);
    check("P5000+P6000", {p, q}, true);
    check("P5000+P6000", {q, p}, false);
    check("P5000+P5000", {p, p}, true);
    check("P6000+P5000+P6000+P5000", {q, p, q, p}, true);
    check("P6000+P6000+P5000+P5000", {q, p, q, p}, false);
    check("*", four, true);
    check("P6000+", {q}, false);
    check("+P6000", {q, q}, false);
    check("", {q}, false);
    check(quad, {}, false);
    // the full key: <model>|<gpus>; a table calibrated for one model never caps another on the same cards
    const std::string q4  = llama_ub_profile_model("Qwen4 35B A3B", "/models/q4.gguf");
    const std::string q38 = llama_ub_profile_model("Qwen3.8 27B", "/models/q38.gguf");
    const std::vector<std::string> pp = {p, p};
    auto check_key = [&](const std::string & key, const std::string & model, const std::vector<std::string> & devices,
            bool expected) {
        if (llama_ub_profile_matches(key, model, devices) != expected) {
            fprintf(stderr, "incorrect match for '%s' with model '%s' on %zu devices\n", key.c_str(), model.c_str(),
                    devices.size());
            ++failures;
        }
    };
    const std::string q4_pair = q4 + "|P5000+P5000";
    check_key(q4_pair, q4, pp, true);
    check_key(q4_pair, q38, pp, false);                  // same GPUs, different model
    check_key(q4_pair, q4, {p}, false);                  // same model, other GPU count
    check_key(q4_pair, q4, {p, p, p, p}, false);
    check_key(q4 + "|P5000", q4, pp, false);
    check_key("*", q38, pp, true);                       // * alone still matches anything
    check_key("*", "", {}, true);
    check_key("*|P5000+P5000", q38, pp, true);           // any model on this GPU pair
    check_key("*|P5000+P5000", q38, {p}, false);
    check_key(q38 + "|*", q38, {q, q, q, q}, true);      // this model on any GPUs
    check_key(q38 + "|*", q4, pp, false);
    check_key("P5000+P5000", q4, pp, false);             // the first format (no model) never matches
    check_key("|P5000+P5000", q4, pp, false);
    check_key(q4 + "|", q4, pp, false);
    check_key("Qwen4|P5000+P5000", q4, pp, false);       // the model part is the whole name, not a fragment
    if (q4 != "Qwen4_35B_A3B" || q38 != "Qwen3.8_27B" ||
            llama_ub_profile_model("n/a", "/models/dir/my model.gguf") != "my_model.gguf" ||
            llama_ub_profile_model("", "C:\\models\\m.gguf") != "m.gguf" ||
            llama_ub_profile_model("a|b\tc", "") != "a_b_c" || llama_ub_profile_model("", "") != "") {
        fprintf(stderr, "incorrect model key\n");
        ++failures;
    }
    check_key("my_model.gguf|P5000+P5000", llama_ub_profile_model("n/a", "/m/my model.gguf"), pp, true);

    const std::vector<llama_ub_speed_row> widths = {
        {4096, 2048}, {8192, 1024}, {16384, 1024}, {32768, 960}, {65536, 256}, {131072, 4096}
    };
    const auto choices = llama_ub_candidates(320, 2048, widths);
    const std::vector<uint32_t> expected = {480, 640, 800, 960, 1024, 1120, 1280, 1440, 1600, 1760, 1920, 2048};
    if (choices != expected || llama_ub_candidates(256, 512, {}) != std::vector<uint32_t>{384, 512} ||
            llama_ub_candidates(320, 448, {}) != std::vector<uint32_t>{448} ||
            llama_ub_speed_cap(widths, 4096) != 2048 || llama_ub_speed_cap(widths, 4097) != 1024 ||
            llama_ub_speed_cap(widths, 4096, 24000) != 960 || llama_ub_speed_cap(widths, 4096, 34000) != 256 ||
            llama_ub_speed_cap(widths, 4096, UINT32_MAX) != 2048 || llama_ub_speed_cap(widths, 140000) != 0 ||
            llama_ub_speed_cap({}, 1024) != 0) {
        fprintf(stderr, "incorrect calibrated ubatch selection\n");
        ++failures;
    }
    return failures != 0;
}
