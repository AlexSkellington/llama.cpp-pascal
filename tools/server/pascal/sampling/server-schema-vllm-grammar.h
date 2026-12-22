// 0053: vLLM structured outputs to llama grammar.
// Alex_C.T Pascal fork, D5 category "sampling". Fragment of tools/server/server-schema.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/sampling.md.
// ---- local patch 0053 (engine parity): vLLM structured outputs -> llama grammar ----
static std::string vllm_gbnf_literal(const std::string & s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) { char b[8]; snprintf(b, sizeof(b), "\\x%02x", c); out += b; } else { out += (char) c; }
        }
    }
    return out + "\"";
}

// The schema converter wraps a pattern rule as root ::= "\"" (R) "\"" [space]; unwrap it into a raw rule.
// Unsupported patterns fall back to a generic string rule there: refused here instead of loosening silently.
// \d \w \s (and \D \W \S) -> explicit classes: llama.cpp's regex converter refuses the shorthands
static std::string vllm_expand_shorthand(const std::string & in) {
    std::string out;
    bool in_cls = false;
    for (size_t i = 0; i < in.size(); ++i) {
        const char c = in[i];
        if (c == '\\' && i + 1 < in.size()) {
            const char n = in[i + 1];
            const char lower = (char) tolower((unsigned char) n);
            const char * body = lower == 'd' ? "0-9" : lower == 'w' ? "a-zA-Z0-9_" : lower == 's' ? " \\t\\n\\r\\f\\v" : nullptr;
            if (body != nullptr) {
                const bool neg = n != lower;
                if (in_cls) {
                    if (neg) { throw std::runtime_error("structured_outputs.regex: negated shorthand inside a character class is not supported"); }
                    out += body;
                } else {
                    out += std::string(neg ? "[^" : "[") + body + "]";
                }
                ++i;
                continue;
            }
            out += c;
            out += n;
            ++i;
            continue;
        }
        if (c == '[' && !in_cls) { in_cls = true; } else if (c == ']' && in_cls) { in_cls = false; }
        out += c;
    }
    return out;
}

static std::string vllm_regex_grammar(const std::string & pattern) {
    std::string p = vllm_expand_shorthand(pattern);
    if (p.empty() || p[0] != '^') { p = "^" + p; }
    if (p.back() != '$') { p += "$"; }
    const std::string g = json_schema_to_grammar(json{{"type", "string"}, {"pattern", p}});
    std::string out;
    bool ok = false;
    size_t start = 0;
    while (start < g.size()) {
        size_t end = g.find('\n', start);
        if (end == std::string::npos) { end = g.size(); }
        std::string line = g.substr(start, end - start);
        const std::string pre = "root ::= \"\\\"\" (";
        if (line.rfind(pre, 0) == 0) {
            size_t close = line.rfind(") \"\\\"\"");
            if (close == std::string::npos || close < pre.size()) {
                throw std::runtime_error("structured_outputs.regex: unexpected converter output");
            }
            line = "root ::= " + line.substr(pre.size(), close - pre.size());
            ok = true;
        }
        out += line + "\n";
        start = end + 1;
    }
    if (!ok) {
        throw std::runtime_error("structured_outputs.regex: pattern not supported by llama.cpp's regex converter");
    }
    return out;
}

static void vllm_no_additional(json & s) {
    if (s.is_object()) {
        if (json_value(s, "type", std::string()) == "object" && !s.contains("additionalProperties")) { s["additionalProperties"] = false; }
        for (auto kv : s.items()) { vllm_no_additional(kv.value()); }
    } else if (s.is_array()) {
        for (auto & v : s) { vllm_no_additional(v); }
    }
}

// whitespace variants are user grammars: no chat-template prefill (vLLM does none), which a no-space grammar refuses
static bool vllm_ws_custom(const json & so) {
    return json_value(so, "disable_any_whitespace", false) || !json_value(so, "whitespace_pattern", std::string()).empty();
}

static std::string vllm_json_grammar(json schema, const json & so) {
    if (json_value(so, "disable_additional_properties", false)) { vllm_no_additional(schema); }
    std::string g = json_schema_to_grammar(schema);
    const bool no_ws = json_value(so, "disable_any_whitespace", false);
    const std::string wsp = json_value(so, "whitespace_pattern", std::string());
    if (!no_ws && wsp.empty()) { return g; }
    std::string out, space_rules;
    if (no_ws) {
        space_rules = "space ::= \"\"\n";
    } else {
        std::string r = vllm_regex_grammar(wsp);
        size_t pos;
        while ((pos = r.find("root")) != std::string::npos) { r.replace(pos, 4, "space"); }
        space_rules = r;
    }
    size_t start = 0;
    while (start < g.size()) {
        size_t end = g.find('\n', start);
        if (end == std::string::npos) { end = g.size(); }
        const std::string line = g.substr(start, end - start);
        if (line.rfind("space ::=", 0) != 0) { out += line + "\n"; }
        start = end + 1;
    }
    return out + space_rules;
}

static void vllm_set_grammar(task_params & params, common_grammar_type type, std::string g, const char * what) {
    if (!common_grammar_value(params.sampling.grammar).empty()) {
        throw std::runtime_error(std::string("Conflicting controls: ") + what + " and another grammar/json_schema");
    }
    params.sampling.grammar = {type, std::move(g)};
}

// ---- local patch 0055 (engine parity): vLLM structural_tag -> llama grammar ----
// xgrammar structural-tag formats compiled to GBNF. Free text is a character automaton over the trigger words
// (Aho-Corasick): text between tags never contains a trigger, a completed trigger always continues into a tag, excluded
// strings can never complete.
static std::u32string vllm_u32(const std::string & s) {
    std::u32string out;
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        uint32_t cp;
        int n;
        if (c < 0x80)              { cp = c;        n = 1; }
        else if ((c >> 5) == 0x6)  { cp = c & 0x1f; n = 2; }
        else if ((c >> 4) == 0xe)  { cp = c & 0x0f; n = 3; }
        else if ((c >> 3) == 0x1e) { cp = c & 0x07; n = 4; }
        else { throw std::runtime_error("structural_tag: invalid UTF-8 in a trigger/end/exclude string"); }
        if (i + n > s.size()) { throw std::runtime_error("structural_tag: truncated UTF-8 in a trigger/end/exclude string"); }
        for (int k = 1; k < n; ++k) { cp = (cp << 6) | ((unsigned char) s[i + k] & 0x3f); }
        out.push_back(cp);
        i += n;
    }
    return out;
}

static std::string vllm_cp_esc(uint32_t c) {
    char buf[16];
    if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')) { buf[0] = (char) c; buf[1] = 0; }
    else if (c < 0x100)   { snprintf(buf, sizeof(buf), "\\x%02X", (unsigned) c); }
    else if (c < 0x10000) { snprintf(buf, sizeof(buf), "\\u%04X", (unsigned) c); }
    else                  { snprintf(buf, sizeof(buf), "\\U%08X", (unsigned) c); }
    return buf;
}

static std::string vllm_join(const std::vector<std::string> & v, const char * sep) {
    std::string out;
    for (size_t i = 0; i < v.size(); ++i) { out += (i ? sep : "") + v[i]; }
    return out;
}

static bool vllm_gbnf_word(char c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-';
}

struct vllm_st_compiler {
    const common_grammar_builder & b;
    std::list<common_chat_schema_document> docs;
    int n = 0;

    explicit vllm_st_compiler(const common_grammar_builder & b) : b(b) {}

    std::string fresh(const char * base) { return "st" + std::to_string(n++) + "-" + base; }

    std::string rule(const std::string & name, const std::string & body) {
        const std::string got = b.add_rule(name, body);
        if (got != name) { throw std::runtime_error("structural_tag: grammar rule name clash on " + name); }
        return got;
    }

    static std::string lit(const std::string & s) { return s.empty() ? std::string("\"\"") : gbnf_format_literal(s); }
    static std::string lit_cp(uint32_t c) { return "\"" + vllm_cp_esc(c) + "\""; }

    std::string any_text() {
        const std::string nm = fresh("any");
        return rule(nm, "| . " + nm);
    }

    // text with no occurrence of words[i] except as its last characters, after which cont[i] follows ("" = this rule
    // ends there); excluded words never complete; end_ok lets the text stop anywhere
    std::string scan(const std::vector<std::u32string> & words, const std::vector<std::string> & cont,
                     const std::vector<bool> & excluded, bool end_ok) {
        struct node { std::map<uint32_t, int> next; int fail = 0; int out = -1; };
        std::vector<node> t(1);
        std::set<uint32_t> sigma;
        for (size_t w = 0; w < words.size(); ++w) {
            if (words[w].empty()) { throw std::runtime_error("structural_tag: empty trigger/end/exclude string"); }
            int u = 0;
            for (uint32_t c : words[w]) {
                sigma.insert(c);
                auto it = t[u].next.find(c);
                if (it == t[u].next.end()) {
                    t.emplace_back();
                    const int v = (int) t.size() - 1;
                    t[u].next[c] = v;
                    u = v;
                } else {
                    u = it->second;
                }
            }
            if (t[u].out < 0) { t[u].out = (int) w; }
        }
        std::deque<int> q;
        for (auto & kv : t[0].next) { q.push_back(kv.second); }
        while (!q.empty()) {
            const int u = q.front();
            q.pop_front();
            if (t[u].out < 0 && t[t[u].fail].out >= 0) { t[u].out = t[t[u].fail].out; }
            for (auto & kv : t[u].next) {
                const int v = kv.second;
                if (u != 0) {
                    int f = t[u].fail;
                    while (f != 0 && !t[f].next.count(kv.first)) { f = t[f].fail; }
                    auto it = t[f].next.find(kv.first);
                    t[v].fail = (it != t[f].next.end() && it->second != v) ? it->second : 0;
                }
                q.push_back(v);
            }
        }
        auto delta = [&](int u, uint32_t c) {
            while (u != 0 && !t[u].next.count(c)) { u = t[u].fail; }
            auto it = t[u].next.find(c);
            return it == t[u].next.end() ? 0 : it->second;
        };
        const std::string base = fresh("text");
        auto nm = [&](int u) { return base + "-" + std::to_string(u); };
        std::string other = "[^";
        for (uint32_t c : sigma) { other += vllm_cp_esc(c); }
        other += "]";
        if (sigma.empty()) { other = "."; }
        for (int u = 0; u < (int) t.size(); ++u) {
            if (t[u].out >= 0) { continue; }
            std::vector<std::string> alts;
            for (uint32_t c : sigma) {
                const int v = delta(u, c);
                const int w = t[v].out;
                if (w >= 0) {
                    if (excluded[w]) { continue; }
                    alts.push_back(lit_cp(c) + (cont[w].empty() ? std::string() : " " + cont[w]));
                } else {
                    alts.push_back(lit_cp(c) + " " + nm(v));
                }
            }
            alts.push_back(other + " " + nm(0));
            rule(nm(u), (end_ok ? std::string("| ") : std::string()) + vllm_join(alts, " | "));
        }
        return nm(0);
    }

    // a GBNF grammar (root rule required) imported under a private prefix
    std::string import(const std::string & g) {
        const std::string pre = fresh("g") + "-";
        struct def { std::string name; size_t body, start; };
        std::vector<def> defs;
        const size_t N = g.size();
        auto skip_quoted = [&](size_t i, char close) {
            ++i;
            while (i < N && g[i] != close) { i += g[i] == '\\' ? 2 : 1; }
            return std::min(N, i + 1);
        };
        for (size_t i = 0; i < N;) {
            const char c = g[i];
            if (c == '#') { while (i < N && g[i] != '\n') { ++i; } continue; }
            if (c == '"') { i = skip_quoted(i, '"'); continue; }
            if (c == '[') { i = skip_quoted(i, ']'); continue; }
            if (vllm_gbnf_word(c)) {
                const size_t s = i;
                while (i < N && vllm_gbnf_word(g[i])) { ++i; }
                size_t k = i;
                while (k < N && (g[k] == ' ' || g[k] == '\t')) { ++k; }
                if (g.compare(k, 3, "::=") == 0) {
                    defs.push_back({g.substr(s, i - s), k + 3, s});
                    i = k + 3;
                }
                continue;
            }
            ++i;
        }
        std::set<std::string> names;
        for (const auto & d : defs) { names.insert(d.name); }
        if (!names.count("root")) { throw std::runtime_error("structural_tag: grammar has no root rule"); }
        for (size_t d = 0; d < defs.size(); ++d) {
            const size_t end = d + 1 < defs.size() ? defs[d + 1].start : N;
            const std::string src = g.substr(defs[d].body, end - defs[d].body);
            std::string body;
            for (size_t i = 0; i < src.size();) {
                const char c = src[i];
                if (c == '#') { while (i < src.size() && src[i] != '\n') { ++i; } continue; }
                if (c == '"' || c == '[') {
                    const char close = c == '"' ? '"' : ']';
                    size_t j = i + 1;
                    while (j < src.size() && src[j] != close) { j += src[j] == '\\' ? 2 : 1; }
                    j = std::min(src.size(), j + 1);
                    body += src.substr(i, j - i);
                    i = j;
                    continue;
                }
                if (vllm_gbnf_word(c)) {
                    size_t j = i;
                    while (j < src.size() && vllm_gbnf_word(src[j])) { ++j; }
                    const std::string w = src.substr(i, j - i);
                    body += names.count(w) ? pre + w : w;
                    i = j;
                    continue;
                }
                body += (c == '\n' || c == '\r') ? ' ' : c;
                ++i;
            }
            rule(pre + defs[d].name, body);
        }
        return pre + "root";
    }

    static std::vector<std::string> ends_of(const json & f) {
        std::vector<std::string> out;
        const json & e = f.at("end");
        if (e.is_string()) { out.push_back(e.get<std::string>()); }
        else { for (const auto & x : e) { out.push_back(x.get<std::string>()); } }
        if (out.empty()) { throw std::runtime_error("structural_tag: tag end must be a string or a non-empty list"); }
        return out;
    }

    // any text up to (and including) the first of the end strings; "" = end of generation
    std::string any_until(const std::vector<std::string> & ends) {
        std::vector<std::u32string> w;
        std::vector<std::string> c;
        std::vector<bool> x;
        bool to_eos = false;
        for (const auto & e : ends) {
            if (e.empty()) { to_eos = true; continue; }
            w.push_back(vllm_u32(e));
            c.push_back("");
            x.push_back(false);
        }
        if (w.empty()) { return any_text(); }
        return scan(w, c, x, to_eos);
    }

    std::string until(const json & content, const std::vector<std::string> & ends) {
        const std::string ct = json_value(content, "type", std::string());
        if (ct == "any_text") { return any_until(ends); }
        if (ct == "sequence") {
            const json & el = content.at("elements");
            if (!el.empty() && json_value(el.back(), "type", std::string()) == "any_text") {
                std::vector<std::string> parts;
                for (size_t i = 0; i + 1 < el.size(); ++i) { parts.push_back(gen(el[i])); }
                parts.push_back(any_until(ends));
                return "(" + vllm_join(parts, " ") + ")";
            }
        }
        std::vector<std::string> alts;
        for (const auto & e : ends) { alts.push_back(lit(e)); }
        return "(" + gen(content) + " (" + vllm_join(alts, " | ") + "))";
    }

    std::string tag(const json & f) {
        return "(" + lit(f.at("begin").get<std::string>()) + " " + until(f.at("content"), ends_of(f)) + ")";
    }

    std::string triggered(const json & f, bool lazy) {
        std::vector<std::string> triggers;
        for (const auto & t : f.at("triggers")) { triggers.push_back(t.get<std::string>()); }
        if (triggers.empty()) { throw std::runtime_error("structural_tag: triggered_tags needs at least one trigger"); }
        const json & tags = f.at("tags");
        const bool at_least_one = json_value(f, "at_least_one", false);
        const bool stop_after_first = json_value(f, "stop_after_first", false);
        std::vector<std::string> excludes;
        for (const auto & x : json_value(f, "excludes", json::array())) { excludes.push_back(x.get<std::string>()); }
        for (const auto & tg : tags) {
            const std::string begin = tg.at("begin").get<std::string>();
            bool ok = false;
            for (const auto & t : triggers) { ok = ok || begin.rfind(t, 0) == 0; }
            if (!ok) { throw std::runtime_error("structural_tag: tag begin '" + begin + "' does not start with any trigger"); }
        }
        const std::string post = stop_after_first ? std::string() : fresh("free");
        std::vector<std::string> after;
        for (const auto & t : triggers) {
            std::vector<std::string> alts;
            for (const auto & tg : tags) {
                const std::string begin = tg.at("begin").get<std::string>();
                if (begin.rfind(t, 0) != 0) { continue; }
                const std::string rest = begin.substr(t.size());
                alts.push_back((rest.empty() ? std::string() : lit(rest) + " ") + until(tg.at("content"), ends_of(tg)));
            }
            if (alts.empty()) { throw std::runtime_error("structural_tag: trigger '" + t + "' starts no tag"); }
            after.push_back(rule(fresh("after"), "(" + vllm_join(alts, " | ") + ")" + (post.empty() ? std::string() : " " + post)));
        }
        std::vector<std::u32string> words;
        std::vector<std::string> cont;
        std::vector<bool> excl;
        for (size_t i = 0; i < triggers.size(); ++i) { words.push_back(vllm_u32(triggers[i])); cont.push_back(after[i]); excl.push_back(false); }
        for (const auto & x : excludes) { words.push_back(vllm_u32(x)); cont.push_back(""); excl.push_back(true); }
        if (!post.empty()) { rule(post, scan(words, cont, excl, true)); }
        if (lazy) {
            std::vector<std::string> alts;
            for (size_t i = 0; i < triggers.size(); ++i) { alts.push_back(lit(triggers[i]) + " " + after[i]); }
            return "(" + vllm_join(alts, " | ") + ")";
        }
        if (!at_least_one) { return post.empty() ? scan(words, cont, excl, true) : post; }
        return scan(words, cont, excl, false);
    }

    std::string gen(const json & f) {
        const std::string type = json_value(f, "type", std::string());
        if (type == "const_string") { return lit(f.at("value").get<std::string>()); }
        if (type == "json_schema") {
            docs.push_back(common_chat_schema_from_json(f.at("json_schema")));
            return b.add_schema(fresh("json"), *docs.back().root);
        }
        if (type == "regex") { return import(vllm_regex_grammar(f.at("pattern").get<std::string>())); }
        if (type == "grammar") {
            const std::string g = f.at("grammar").get<std::string>();
            if (g.find("::=") == std::string::npos) {
                throw std::runtime_error("structural_tag: only GBNF/EBNF ('::=') grammars run on llama.cpp; Lark grammars need llguidance");
            }
            return import(g);
        }
        if (type == "any_text") { return any_text(); }
        if (type == "sequence" || type == "or") {
            std::vector<std::string> parts;
            for (const auto & e : f.at("elements")) { parts.push_back(gen(e)); }
            if (parts.empty()) { return "\"\""; }
            return "(" + vllm_join(parts, type == "or" ? " | " : " ") + ")";
        }
        if (type == "tag") { return tag(f); }
        if (type == "triggered_tags") { return triggered(f, false); }
        if (type == "tags_with_separator") {
            std::vector<std::string> alts;
            for (const auto & tg : f.at("tags")) { alts.push_back(tag(tg)); }
            if (alts.empty()) { throw std::runtime_error("structural_tag: tags_with_separator needs at least one tag"); }
            const std::string one = "(" + vllm_join(alts, " | ") + ")";
            const bool at_least_one = json_value(f, "at_least_one", false);
            if (json_value(f, "stop_after_first", false)) { return at_least_one ? one : "(" + one + ")?"; }
            const std::string many = one + " (" + lit(f.at("separator").get<std::string>()) + " " + one + ")*";
            return at_least_one ? "(" + many + ")" : "(" + many + ")?";
        }
        if (type == "qwen_xml_parameter") {
            const json & schema = f.at("json_schema");
            std::set<std::string> required;
            for (const auto & r : json_value(schema, "required", json::array())) { required.insert(r.get<std::string>()); }
            const std::string ws = "[ \\t\\n]*";
            std::vector<std::string> parts;
            const json properties = json_value(schema, "properties", json::object());
            for (const auto & kv : properties.items()) {
                const json & ps = kv.value();
                std::string val;
                if (json_value(ps, "type", std::string()) == "string") {
                    val = scan({vllm_u32("</parameter>")}, {""}, {false}, false);
                } else {
                    docs.push_back(common_chat_schema_from_json(ps));
                    val = b.add_schema(fresh("xmlp"), *docs.back().root) + " " + ws + " " + lit("</parameter>");
                }
                const std::string item = lit("<parameter=" + kv.key() + ">") + " " + ws + " " + val + " " + ws;
                parts.push_back(required.count(kv.key()) ? item : "(" + item + ")?");
            }
            return parts.empty() ? std::string("\"\"") : "(" + vllm_join(parts, " ") + ")";
        }
        throw std::runtime_error("structural_tag: unsupported format type '" + type + "'");
    }
};

static void vllm_structural(task_params & params, json st) {
    if (st.is_string()) { st = json::parse(st.get<std::string>()); }
    if (!st.is_object()) { throw std::runtime_error("structural_tag must be an object"); }
    json f;
    if (st.contains("format")) {
        f = st.at("format");
    } else if (st.contains("structures")) {
        json tags = json::array();
        for (const auto & s : st.at("structures")) {
            tags.push_back(json{{"type", "tag"}, {"begin", s.at("begin")},
                                {"content", json{{"type", "json_schema"}, {"json_schema", json_value(s, "schema", json::object())}}},
                                {"end", s.at("end")}});
        }
        f = json{{"type", "triggered_tags"}, {"triggers", json_value(st, "triggers", json::array())}, {"tags", tags}};
    } else {
        throw std::runtime_error("structural_tag: expected 'format' or 'structures' + 'triggers'");
    }
    const bool lazy = json_value(f, "type", std::string()) == "triggered_tags" && !json_value(f, "at_least_one", false)
                      && json_value(f, "excludes", json::array()).empty();
    const std::string g = build_grammar([&](const common_grammar_builder & b) {
        vllm_st_compiler c(b);
        const std::string root = lazy ? c.triggered(f, true) : c.gen(f);
        b.add_rule("root", root);
    });
    vllm_set_grammar(params, COMMON_GRAMMAR_TYPE_USER, g, "structured_outputs.structural_tag");
    params.vllm.st_grammar = g;
    params.vllm.st_lazy = lazy;
    params.vllm.st_triggers.clear();
    if (lazy) {
        for (const auto & t : f.at("triggers")) {
            params.vllm.st_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, t.get<std::string>()});
        }
    }
    params.sampling.grammar_lazy = lazy;
    params.sampling.grammar_triggers = params.vllm.st_triggers;
}

static void vllm_structured(task_params & params, json so) {
    static const char * kinds[] = {"json", "regex", "choice", "grammar", "json_object", "structural_tag"};
    std::string kind;
    for (const char * k : kinds) {
        if (so.contains(k) && !so.at(k).is_null() && !(so.at(k).is_boolean() && !so.at(k).get<bool>())) {
            if (!kind.empty()) { throw std::runtime_error("structured_outputs: exactly one of json, regex, choice, grammar, json_object, structural_tag"); }
            kind = k;
        }
    }
    if (kind.empty()) { return; }
    if (kind == "json") {
        json schema = so.at("json");
        if (schema.is_string()) { schema = json::parse(schema.get<std::string>()); }
        vllm_set_grammar(params, vllm_ws_custom(so) ? COMMON_GRAMMAR_TYPE_USER : COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, vllm_json_grammar(schema, so), "structured_outputs.json");
    } else if (kind == "json_object") {
        vllm_set_grammar(params, vllm_ws_custom(so) ? COMMON_GRAMMAR_TYPE_USER : COMMON_GRAMMAR_TYPE_OUTPUT_FORMAT, vllm_json_grammar(json{{"type", "object"}}, so), "structured_outputs.json_object");
    } else if (kind == "regex") {
        vllm_set_grammar(params, COMMON_GRAMMAR_TYPE_USER, vllm_regex_grammar(so.at("regex").get<std::string>()), "structured_outputs.regex");
    } else if (kind == "choice") {
        std::string g = "root ::= ";
        bool first = true;
        for (const auto & c : so.at("choice")) {
            g += (first ? "" : " | ") + vllm_gbnf_literal(c.get<std::string>());
            first = false;
        }
        if (first) { throw std::runtime_error("structured_outputs.choice must be a non-empty list"); }
        vllm_set_grammar(params, COMMON_GRAMMAR_TYPE_USER, g, "structured_outputs.choice");
    } else if (kind == "grammar") {
        const std::string g = so.at("grammar").get<std::string>();
        if (g.find("::=") == std::string::npos) {
            throw std::runtime_error("structured_outputs.grammar: only GBNF/EBNF ('::=') grammars run on llama.cpp; Lark grammars need llguidance");
        }
        vllm_set_grammar(params, COMMON_GRAMMAR_TYPE_USER, g, "structured_outputs.grammar");
    } else {
        vllm_structural(params, so.at("structural_tag")); // local patch 0055
    }
}

