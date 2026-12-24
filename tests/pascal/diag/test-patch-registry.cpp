// Alex_C.T Pascal fork: switches, counts and report of the patch registry (ggml-pascal.h).
#include "ggml-pascal.h"

#include <cstdio>
#include <cstdlib>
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
    set("LLAMA_PASCAL_OFF", "t2,t30");
    set("LLAMA_PASCAL_ON",  "t4,t2");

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

    std::string s(ggml_pascal_patch_report(nullptr, 0) + 1, '\0');
    ggml_pascal_patch_report(&s[0], s.size());
    CHECK(s.find("\"t1\": {\"on\": true, \"fired\": 4, \"skipped\": {}}") != std::string::npos);
    CHECK(s.find("\"t2\": {\"on\": false, \"fired\": 0") != std::string::npos);
    CHECK(s.find("\"t4\": {\"on\": true, \"fired\": 0, \"skipped\": {\"too small\": 2}}") != std::string::npos);

    char small[4];
    CHECK(ggml_pascal_patch_report(small, sizeof(small)) == s.size() - 1 && small[3] == '\0');
    printf("OK\n");
    return 0;
}
