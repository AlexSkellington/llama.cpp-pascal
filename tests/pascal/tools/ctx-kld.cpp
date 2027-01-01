// Alex_C.T: how exact is a long context? One long text goes through the model, and at several depths the probabilities of
// every word of the vocabulary are compared with a reference run. Then the model answers questions about numbers hidden in
// the text. scripts/pascal/output_check.py writes the input files, starts one run per build and K/V type and reads the rows.
//
//   ctx-kld --text FILE --facts FILE --rows FILE [options] -- LLAMA_SERVER_ARGUMENTS
//
//   --facts    per line, separated by tabs: place in the text (0 to 1), sentence, question, answer
//   --depths   8192,32768 (the end of the text is always the last one)
//   --layout   context length that the text is made for (default: the context of this run)
//   --stop     end after this depth; with --layout: the start of a longer run, for a K/V type that does not fit in full
//   --answers  file with the words that the model wrote itself; a run writes what is missing, later runs score the same words
//   --save     keep all probabilities (4 bytes per row and vocabulary entry): this is the reference run
//   --ref      compare with the file of --save
//
// One line per scored word in --rows: kind, depth, number, wanted token, most likely token, their texts as hex, logprob of
// the wanted token, KLD against the reference (- without one), hash of the whole row (two runs with equal bits have the
// same). Kinds: r text read in batches, w text read word by word, a own answer word by word, q hidden number.
#include "arg.h"
#include "build-info.h"
#include "chat.h"
#include "common.h"
#include "ggml-pascal-host-modes.h"
#include "llama.h"
#include "../../../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using tokens = std::vector<llama_token>;

static const char * const INTRO = "Read these files. Questions follow at the end.\n\n";
static const char * const ASK   = "Explain in detail what the last two files are about, then compare them with the very first file and quote one passage from it.";
static const char * const MORE  = "More files.\n\n";

static std::string slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { throw std::runtime_error("cannot read " + path); }
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static std::vector<std::string> split(const std::string & s, char sep) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    for (std::string x; std::getline(ss, x, sep);) { out.push_back(x); }
    return out;
}

// the rendered prompt is a plain string or a list of parts, depending on the age of the tree
static std::string prompt_text(const std::string & s) { return s; }
template <class P> static auto prompt_text(const P & p) -> decltype(p.parts, std::string()) {
    std::string s;
    for (const auto & x : p.parts) { s += x.text; }
    return s;
}

// what the model's own chat template puts around the texts of a conversation
struct frame {
    std::string begin;  // before the first user text
    std::string answer; // from a user text to the answer
    std::string next;   // from an answer to the next user text
};

static frame chat_frame(const llama_model * model, const common_params & params) {
    const std::string u1 = "TEXT-ONE", a1 = "TEXT-TWO", u2 = "TEXT-THREE";
    auto tmpls = common_chat_templates_init(model, params.chat_template);
    auto render = [&](const std::vector<std::string> & texts) {
        common_chat_templates_inputs in;
        for (size_t i = 0; i < texts.size(); i++) {
            common_chat_msg m;
            m.role    = i % 2 ? "assistant" : "user";
            m.content = texts[i];
            in.messages.push_back(m);
        }
        in.use_jinja            = params.use_jinja;
        in.enable_thinking      = false;
        in.chat_template_kwargs = params.default_template_kwargs;
        return prompt_text(common_chat_templates_apply(tmpls.get(), in).prompt);
    };
    const std::string one = render({ u1 }), two = render({ u1, a1, u2 });
    const size_t p1 = one.find(u1), q1 = two.find(a1), q2 = two.find(u2);
    if (p1 == std::string::npos || q1 == std::string::npos || q2 == std::string::npos || q2 < q1) {
        throw std::runtime_error("the chat template does not show the texts of a conversation in order");
    }
    return { one.substr(0, p1), one.substr(p1 + u1.size()), two.substr(q1 + a1.size(), q2 - q1 - a1.size()) };
}

struct fact {
    double at;
    tokens say, ask, ans;
};

struct options {
    std::map<std::string, std::string> v;
    std::string get(const std::string & k, const std::string & def = "") const { auto it = v.find(k); return it == v.end() ? def : it->second; }
    size_t num(const std::string & k, size_t def) const { return v.count(k) ? std::stoull(v.at(k)) : def; }
};

struct run {
    llama_context * ctx;
    const llama_vocab * vocab;
    int nv, nb;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch;

    FILE * rows = nullptr;
    FILE * save = nullptr;
    FILE * ref  = nullptr;
    std::vector<float> cur, old;
    size_t   n_rows = 0;
    llama_pos pos   = 0;
    uint64_t fed    = 1469598103934665603ull; // hash of all tokens that went in

    run(llama_context * c, const llama_vocab * vo) : ctx(c), vocab(vo), nv(llama_vocab_n_tokens(vo)), nb(llama_n_batch(c)), batch(llama_batch_ext_init(c), llama_batch_ext_free), cur(nv), old(nv) {}

    static uint64_t mix(uint64_t h, uint32_t x) { return (h ^ x) * 1099511628211ull; }

    std::string hex(llama_token t) const {
        std::string out;
        char b[3];
        for (unsigned char c : common_token_to_piece(vocab, t, true)) { snprintf(b, sizeof(b), "%02x", c); out += b; }
        return out.empty() ? "-" : out;
    }

    const float * logits(int i) const {
        const float * l = llama_get_logits_ith(ctx, i);
        if (!l) { throw std::runtime_error("no logits for a row"); }
        return l;
    }

    // one scored row; returns the most likely token
    llama_token score(int i, char kind, size_t depth, int no, llama_token want) {
        const float * l = logits(i);
        const int top = std::max_element(l, l + nv) - l;
        double z = 0;
        for (int v = 0; v < nv; v++) { z += std::exp((double) l[v] - l[top]); }
        if (!std::isfinite(z)) { throw std::runtime_error("a logit is not a number at position " + std::to_string(pos)); }
        const float lz = l[top] + (float) std::log(z);
        uint64_t h = 1469598103934665603ull;
        for (int v = 0; v < nv; v++) {
            cur[v] = l[v] - lz;
            uint32_t bits;
            memcpy(&bits, &l[v], 4);
            h = mix(h, bits);
        }
        if (want < 0) { want = top; }
        char kld[32] = "-";
        if (save && fwrite(cur.data(), 4, nv, save) != (size_t) nv) { throw std::runtime_error("cannot write the reference file (disk full?)"); }
        if (ref) {
            if (fread(old.data(), 4, nv, ref) == (size_t) nv) {
                double k = 0;
                for (int v = 0; v < nv; v++) {
                    if (std::isfinite(old[v]) && std::isfinite(cur[v])) { k += std::exp((double) old[v]) * ((double) old[v] - cur[v]); }
                }
                snprintf(kld, sizeof(kld), "%.9g", k);
            } else {
                fclose(ref); // the reference stopped at a smaller depth
                ref = nullptr;
            }
        }
        fprintf(rows, "%c\t%zu\t%d\t%d\t%d\t%s\t%s\t%.9g\t%s\t%016llx\n", kind, depth, no, want, top, hex(want).c_str(), hex(top).c_str(), cur[want], kld, (unsigned long long) h);
        n_rows++;
        return top;
    }

    // want[i] >= 0: the row that predicts it is scored. last: only the last row gets logits
    void feed(const llama_token * t, size_t n, char kind = 0, size_t depth = 0, int no = 0, const llama_token * want = nullptr, bool last = false) {
        for (size_t s = 0; s < n; s += nb) {
            const int m = std::min<size_t>(nb, n - s);
            llama_batch_ext_clear(batch.get());
            for (int i = 0; i < m; i++) {
                const llama_pos p = pos + i;
                const int idx = llama_batch_ext_add_token(batch.get(), 0, t[s + i]);
                const bool out = want ? want[s + i] >= 0 : last && s + i + 1 == n;
                if (idx < 0 || !llama_batch_ext_set_pos(batch.get(), idx, &p) || !llama_batch_ext_set_output_logits(batch.get(), idx, out)) {
                    throw std::runtime_error("cannot fill the batch");
                }
                fed = mix(fed, t[s + i]);
            }
            // the same hint as from the server, for modes that treat reading and writing differently; single words are writing
            if (m > 1 && ggml_pascal_dp2a_decode_only_requested()) { llama_batch_ext_set_prompt_only(batch.get()); }
            const int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc) { throw std::runtime_error("decode failed (" + std::to_string(rc) + ") at position " + std::to_string(pos)); }
            pos += m;
            for (int i = 0; want && i < m; i++) {
                if (want[s + i] >= 0) { score(i, kind, depth, no + s + i, want[s + i]); }
            }
        }
    }
};

static int work(const options & opt, common_params & params) {
    auto init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (!model || !ctx) { throw std::runtime_error("the model or its context did not load"); }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    run r(ctx, vocab);
    fprintf(stderr, "\nCK build %s\n", llama_build_info());

    const size_t limit  = std::min(llama_n_ctx(ctx), llama_n_ctx_seq(ctx));
    const size_t layout = opt.num("--layout", limit), stop = opt.num("--stop", 0);
    const size_t win = opt.num("--window", 512), step = opt.num("--step", 128), n_ans = opt.num("--answer-tokens", 256);

    auto text = [&](const std::string & s) { return common_tokenize(vocab, s, false, false); };
    auto tmpl = [&](const std::string & s) { return common_tokenize(vocab, s, false, true); };
    auto cat  = [](std::initializer_list<tokens> xs) { tokens out; for (const auto & x : xs) { out.insert(out.end(), x.begin(), x.end()); } return out; };

    const frame f = chat_frame(model, params);
    const tokens answer = tmpl(f.answer), next = tmpl(f.next);
    const tokens ask  = cat({ text(std::string("\n\n") + ASK), answer });
    const tokens more = cat({ next, text(MORE) });
    if (answer.empty() || next.empty()) { throw std::runtime_error("the chat template puts nothing between question and answer"); }

    std::vector<fact> facts;
    for (const auto & l : split(slurp(opt.get("--facts")), '\n')) {
        const auto c = split(l, '\t');
        if (c.size() == 4) { facts.push_back({ std::stod(c[0]), text("\n\n" + c[1] + "\n\n"), cat({ text(c[2]), answer }), text(c[3]) }); }
    }

    // the text fills what the questions leave free
    std::vector<size_t> depths;
    for (const auto & d : split(opt.get("--depths"), ',')) { depths.push_back(std::stoull(d)); }
    size_t rest = 64 + (depths.size() + 1) * (ask.size() + n_ans + more.size());
    for (const auto & x : facts) { rest += x.ask.size() + x.ans.size() + next.size(); }
    if (layout < rest + win + step + 256) { throw std::runtime_error("the context is too short for this test: " + std::to_string(layout)); }
    const size_t n_text = layout - rest;

    const tokens body = text(slurp(opt.get("--text")));
    tokens T = cat({ common_tokenize(vocab, f.begin, true, true), text(INTRO) });
    size_t nf = 0;
    for (size_t b = 0; T.size() < n_text;) {
        if (nf < facts.size() && T.size() >= facts[nf].at * n_text && T.size() + facts[nf].say.size() < n_text) {
            T.insert(T.end(), facts[nf].say.begin(), facts[nf].say.end());
            nf++;
        } else if (b < body.size()) {
            T.push_back(body[b++]);
        } else {
            throw std::runtime_error("the text is too short: " + std::to_string(T.size()) + " of " + std::to_string(n_text) + " tokens");
        }
    }
    if (nf != facts.size()) { throw std::runtime_error("only " + std::to_string(nf) + " hidden numbers fit into the text"); }

    depths.erase(std::remove_if(depths.begin(), depths.end(), [&](size_t d) { return d < win + step + 1 || d + win + step > n_text; }), depths.end());
    depths.push_back(n_text);
    std::sort(depths.begin(), depths.end());
    if (stop) {
        while (!depths.empty() && depths.back() > stop) { depths.pop_back(); }
        if (depths.empty()) { throw std::runtime_error("no depth before --stop"); }
    }
    const bool whole = depths.back() == n_text;
    const size_t need = whole ? layout : depths.back() + depths.size() * (ask.size() + n_ans + more.size());
    if (limit < need) { throw std::runtime_error("the context holds " + std::to_string(limit) + " tokens, this run needs " + std::to_string(need)); }

    tokens own; // the model's own answers, all depths in a row
    const std::string own_path = opt.get("--answers");
    {
        std::ifstream a(own_path);
        for (llama_token t; a >> t;) { own.push_back(t); }
    }

    size_t n_q = 0;
    for (const auto & x : facts) { n_q += x.ans.size(); }
    const size_t n_rows = depths.size() * (win + step + n_ans) + (whole ? n_q : 0);
    r.rows = fopen(opt.get("--rows").c_str(), "wb");
    if (!r.rows) { throw std::runtime_error("cannot write the rows file"); }
    if (!opt.get("--save").empty()) {
        const std::string p = opt.get("--save");
        const auto dir = std::filesystem::absolute(p).parent_path();
        const uintmax_t need = (uintmax_t) n_rows * r.nv * 4;
        if (std::filesystem::space(dir).available < need + (1u << 28)) { throw std::runtime_error("the reference file needs " + std::to_string(need >> 20) + " MiB of disk space"); }
        r.save = fopen(p.c_str(), "wb");
        if (!r.save) { throw std::runtime_error("cannot write the reference file"); }
    }
    if (!opt.get("--ref").empty()) {
        r.ref = fopen(opt.get("--ref").c_str(), "rb");
        if (!r.ref) { throw std::runtime_error("cannot read the reference file"); }
    }

    const int64_t t0 = ggml_time_us();
    size_t at = 0, n_own = 0; // place in the text; the context is ahead of it by the answers so far
    for (const size_t d : depths) {
        const size_t w0 = d - win - step, w1 = d - step;
        r.feed(&T[at], w0 - at);
        tokens want(T.begin() + w0 + 1, T.begin() + std::min(d + 1, T.size()));
        want.resize(win + step, ask[0]);
        r.feed(&T[w0], win, 'r', d, 0, want.data());
        for (size_t i = w1; i < d; i++) { r.feed(&T[i], 1, 'w', d, i - w1, &want[i - w0]); }
        at = d;

        r.feed(ask.data(), ask.size(), 0, 0, 0, nullptr, true);
        int idx = (ask.size() - 1) % r.nb;
        for (size_t i = 0; i < n_ans; i++) {
            const llama_token top = r.score(idx, 'a', d, i, n_own < own.size() ? own[n_own] : -1);
            if (n_own >= own.size()) { own.push_back(top); }
            const llama_token t = own[n_own++];
            r.feed(&t, 1, 0, 0, 0, nullptr, true);
            idx = 0;
        }
        const tokens & go = d == n_text ? next : more;
        r.feed(go.data(), go.size());
        fflush(r.rows);
        fprintf(stderr, "CK depth %zu done after %.0f s, tokens %016llx\n", d, (ggml_time_us() - t0) / 1e6, (unsigned long long) r.fed);
    }
    for (size_t q = 0; whole && q < facts.size(); q++) {
        const fact & x = facts[q];
        tokens in = x.ask, want(x.ask.size(), -1);
        want.back() = x.ans[0];
        r.feed(in.data(), in.size(), 'q', q, 1 - (int) in.size(), want.data());
        for (size_t i = 0; i < x.ans.size(); i++) {
            const bool more_digits = i + 1 < x.ans.size();
            r.feed(&x.ans[i], 1, 'q', q, i + 1, more_digits ? &x.ans[i + 1] : nullptr);
        }
        if (q + 1 < facts.size()) { r.feed(next.data(), next.size()); }
    }
    if (!own_path.empty()) {
        std::ofstream a(own_path);
        for (auto t : own) { a << t << "\n"; }
    }
    bool ok = fclose(r.rows) == 0;
    ok = (!r.save || fclose(r.save) == 0) && ok;
    if (!ok) { throw std::runtime_error("writing the results failed (disk full?)"); }
    fprintf(stderr, "CK done: %zu rows of %d, %d tokens in a context of %zu, %.0f s, tokens %016llx\n", r.n_rows, r.nv, r.pos, limit, (ggml_time_us() - t0) / 1e6, (unsigned long long) r.fed);
    return 0;
}

int main(int argc, char ** argv) {
    options opt;
    int i = 1;
    for (; i + 1 < argc && strcmp(argv[i], "--") != 0; i += 2) { opt.v[argv[i]] = argv[i + 1]; }
    if (i >= argc || strcmp(argv[i], "--") != 0 || opt.get("--text").empty() || opt.get("--facts").empty() || opt.get("--rows").empty()) {
        fprintf(stderr, "usage: %s --text FILE --facts FILE --rows FILE [options] -- LLAMA_SERVER_ARGUMENTS\n", argv[0]);
        return 2;
    }
    argv[i] = argv[0];
    common_params params;
    if (!common_params_parse(argc - i, argv + i, params, LLAMA_EXAMPLE_SERVER)) { return 2; }
    int rc = 1;
    try {
        llama_backend_init();
        rc = work(opt, params);
    } catch (const std::exception & e) {
        fprintf(stderr, "CK error: %s\n", e.what());
    }
    fflush(stderr);
    fflush(stdout);
    std::_Exit(rc); // the results are on disk, the driver frees the rest
}
