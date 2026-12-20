# --kv-pool-sched: vLLM-style scheduling of the shared KV pool (--kv-unified)
# runs on CPU with the tinyllama2 preset; LLAMA_TEST_KVP_MODEL=/path/model.gguf uses a local model instead
import os
import tempfile
import pytest
from utils import *

server: ServerProcess

POOL = 256          # cells in the shared pool
N_SLOTS = 4
N_PREDICT = 100     # 4 slots x (prompt + 100) does not fit in 256 cells


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    model = os.environ.get("LLAMA_TEST_KVP_MODEL")
    if model:
        server.model_file = model
        server.model_hf_repo = None
        server.model_hf_file = None
    server.n_ctx = POOL
    server.n_slots = N_SLOTS
    server.n_batch = 64
    server.n_predict = N_PREDICT
    server.temperature = 0.0
    server.kv_unified = True
    server.kv_pool_sched = True
    server.server_slots = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield
    server.stop()  # also done by conftest; kept so the file runs with --noconftest against a local model


def _log() -> str:
    with open(server.log_path) as f:
        return f.read()


def _prompt(n_tokens: int, seed: int) -> list[int]:
    # Use exactly n_tokens so a different tokenizer cannot exhaust a short per-slot context.
    words = []
    k = 0
    while True:
        words.append(f"w{(seed * 7919 + k * 31) % 997}")
        k += 1
        if k % 8 == 0:
            res = server.make_request("POST", "/tokenize", data={"content": " ".join(words)})
            assert res.status_code == 200, res.body
            if len(res.body["tokens"]) >= n_tokens:
                return res.body["tokens"][:n_tokens]


def _complete(prompt: list[int] | list[list[int]], n_predict: int = N_PREDICT):
    return server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": n_predict,
        "ignore_eos": True,
        "temperature": 0.0,
        "cache_prompt": False,
    })


def test_every_slot_gets_the_whole_pool():
    server.start()
    res = server.make_request("GET", "/slots")
    assert res.status_code == 200
    n_ctx_train = server.make_request("GET", "/props").body.get("default_generation_settings", {}).get("n_ctx", POOL)
    for slot in res.body:
        assert slot["n_ctx"] == min(POOL, n_ctx_train)


def test_swap_out_and_resume_keep_the_output():
    server.start()
    prompts = [_prompt(12, i) for i in range(N_SLOTS)]
    alone = []
    for prompt in prompts:
        res = _complete(prompt)
        assert res.status_code == 200, res.body
        assert res.body["tokens_predicted"] == N_PREDICT
        alone.append(res.body["content"])

    # Post all prompts as a single batch. Independent HTTP requests can finish
    # before the last worker starts, leaving the swap path completely untested.
    res = _complete(prompts)
    assert res.status_code == 200, res.body
    assert len(res.body) == len(prompts)
    for i, result in enumerate(res.body):
        assert result["tokens_predicted"] == N_PREDICT
        assert result["content"] == alone[i], f"request {i}: output differs after swap out / resume"
    log = _log()
    assert "kv-pool: swapped out request" in log
    assert "kv-pool: resumed request" in log
    assert "Context size has been exceeded" not in log


def test_request_waits_until_its_prompt_fits():
    server.start()
    # Three prompts together exceed the pool before decoding. Each prompt
    # plus generation still fits models with a 128-token training context.
    prompts = [_prompt(POOL // 3 + 1, 10 + i) for i in range(3)]
    res = _complete(prompts, 20)
    assert res.status_code == 200, res.body
    assert len(res.body) == len(prompts)
    for result in res.body:
        assert result["tokens_predicted"] == 20
    log = _log()
    assert "kv-pool: request" in log and "queued" in log
    assert "kv-pool: queued request" in log and "admitted" in log
    assert "Context size has been exceeded" not in log


def test_off_by_default_without_unified_kv():
    global server
    server.kv_unified = False
    server.start()
    assert "--kv-pool-sched needs --kv-unified" in _log()
    res = _complete(_prompt(12, 3), 8)
    assert res.status_code == 200


def test_props_layout():
    # GET /props "layout" reports the KV layout the server runs with (and, for Qwen4 models, where the PLE table lives)
    server.start()
    res = server.make_request("GET", "/props")
    assert res.status_code == 200
    kv = res.body["layout"]["kv"]
    assert kv["unified"] is True
    assert kv["kv_pool_sched"] is True
    assert kv["n_ctx"] == POOL
    assert kv["n_ctx_seq"] == POOL          # one shared pool: a sequence can use all of it
    assert kv["n_slots"] == N_SLOTS
    assert kv["lp0198_kv"] == 0
    assert "ple_table" not in res.body["layout"]  # this model has no PLE table
