// Alex_C.T Pascal fork: switches, counts and report of the patch registry (ggml-pascal.h).
#include "ggml-pascal.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

static void set(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAILED line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    set("LLAMA_PASCAL_OFF", "t2,t30,t-mode-off");
    set("LLAMA_PASCAL_ON",  "t4,t2,t-mode-off");

    CHECK( PASCAL_ON("t1", true));
    CHECK(!PASCAL_ON("t2", true));   // off wins over on
    CHECK( PASCAL_ON("t3", true));   // t30 is another id
    CHECK( PASCAL_ON("t4", false));
    CHECK(!PASCAL_ON("t5", false));

    for (int i = 0; i < 3; i++) {
        PASCAL_FIRED("t1");
    }
    PASCAL_FIRED("t1"); // a second place in the code counts into the same patch
    for (int i = 0; i < 2; i++) {
        PASCAL_SKIPPED("t4", "too small");
    }

    CHECK(std::strcmp(PASCAL_MODE("t-mode", "int16"), "int16") == 0);
    CHECK(std::strcmp(PASCAL_MODE("t-mode-off", "fp32"), "off") == 0);
    PASCAL_FIRED_MODE("t-mode", "int16");
    PASCAL_FIRED_MODE("t-mode", "int16");
    PASCAL_FIRED_MODE("t-mode", "fp32");
    PASCAL_SKIPPED("t-mode", "unaligned \"tensor\"\n");

    std::string s(ggml_pascal_patch_report(nullptr, 0) + 1, '\0');
    ggml_pascal_patch_report(&s[0], s.size());
    CHECK(s.find("\"t1\": {\"on\": true, \"fired\": 4, \"skipped\": {}}") != std::string::npos);
    CHECK(s.find("\"t2\": {\"on\": false, \"fired\": 0") != std::string::npos);
    CHECK(s.find("\"t4\": {\"on\": true, \"fired\": 0, \"skipped\": {\"too small\": 2}}") != std::string::npos);

    CHECK(s.find("\"t-mode\": {\"on\": true, \"fired\": 3, \"skipped\": {\"unaligned \\\"tensor\\\"\\u000a\": 1}, "
                 "\"mode\": \"int16\", \"fired_by_mode\": {\"fp32\": 1, \"int16\": 2}}") != std::string::npos);
    CHECK(s.find("\"t-mode-off\": {\"on\": false, \"fired\": 0, \"skipped\": {}, "
                 "\"mode\": \"off\", \"fired_by_mode\": {}}") != std::string::npos);

    char small[4];
    CHECK(ggml_pascal_patch_report(small, sizeof(small)) == s.size() - 1 && small[3] == '\0');
    printf("OK\n");
    return 0;
}
