#pragma once

// Patch registry of the Pascal fork (Alex_C.T): one switch and one "did it fire" count for every patch.
//
//   if (PASCAL_ON("0210", true) && applies) { PASCAL_FIRED("0210"); ... } else { PASCAL_SKIPPED("0210", "enough tiles"); }
//
// Switches:  LLAMA_PASCAL_OFF=0210,0211   turn patches off        LLAMA_PASCAL_ON=...   turn opt-in patches on
// Report:    LLAMA_PASCAL_REPORT=1        print the counts when the process ends
//            GET /pascal/patches          the same as JSON from a running llama-server
//
// Ids are listed in docs/backend/pascal/patches.json and registry/. The counts are taken on the host: a kernel that runs inside a
// captured CUDA graph counts once per capture, not once per launch.

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_pascal_patch;

// the entry of a patch id (a string literal), created on first use; never NULL
GGML_API struct ggml_pascal_patch * ggml_pascal_patch_get(const char * id);

// false if LLAMA_PASCAL_OFF lists the id, true if LLAMA_PASCAL_ON does, def otherwise
GGML_API bool ggml_pascal_patch_enabled(struct ggml_pascal_patch * patch, bool def);

GGML_API void ggml_pascal_patch_fired  (struct ggml_pascal_patch * patch);
GGML_API void ggml_pascal_patch_skipped(struct ggml_pascal_patch * patch, const char * reason); // reason: a string literal

// Records the selected mode, or "off" if LLAMA_PASCAL_OFF overrides it.
// Returns the supplied mode or the literal "off". Call at configuration time.
GGML_API const char * ggml_pascal_patch_mode(struct ggml_pascal_patch * patch, const char * mode);

// Count an actual dispatch by mode. The caller supplies its effective execution mode.
GGML_API void ggml_pascal_patch_fired_mode(struct ggml_pascal_patch * patch, const char * mode);

// all patches seen so far as JSON; returns the length without the terminator, like snprintf
GGML_API size_t ggml_pascal_patch_report(char * buf, size_t size);

#ifdef __cplusplus
}

#define PASCAL_PATCH(id)           ([]() { static ggml_pascal_patch * const pascal_p_ = ggml_pascal_patch_get(id); return pascal_p_; }())
#define PASCAL_ON(id, def)         ([&]() { static const bool pascal_on_ = ggml_pascal_patch_enabled(ggml_pascal_patch_get(id), def); return pascal_on_; }())
#define PASCAL_MODE(id, mode)      ggml_pascal_patch_mode(PASCAL_PATCH(id), mode)
#define PASCAL_FIRED_MODE(id, mode) ggml_pascal_patch_fired_mode(PASCAL_PATCH(id), mode)
#define PASCAL_FIRED(id)           ggml_pascal_patch_fired(PASCAL_PATCH(id))
#define PASCAL_SKIPPED(id, reason) ggml_pascal_patch_skipped(PASCAL_PATCH(id), reason)
#endif
