# mtmd switches

From [mtmd.json](mtmd.json).

| switch | kind | default | patch | meaning | read at | origin | source |
|---|---|---|---|---|---|---|---|
| `LLAMA_MMPROJ_SPLIT` | env | 1 (0 off, 2 any type) | mtmd-projector | tensor-split projector with -sm tensor | `tools/mtmd/mtmd-model.cpp:50` | pascal | ledger |
| `MTMD_LP165` | env | on | allreduce | mtmd side: split projector all-reduces in exact FP32 | `tools/mtmd/mtmd-subcontext.cpp:101` | pascal | ledger |
