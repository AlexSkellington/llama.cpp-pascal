#include "../src/llama-ub-profile.h"

#include <cstdio>

int main() {
    const std::string p = "Quadro_P5000";
    const std::string q = "Quadro_P6000";
    const std::vector<std::string> four = {q, q, q, q};
    const std::string pair = q + "+" + q;
    const std::string quad = pair + "+" + pair;
    int failures = 0;
    auto check = [&](const std::string & key, const std::vector<std::string> & devices, bool expected) {
        if (llama_ub_profile_matches(key, devices) != expected) {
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
    return failures != 0;
}
