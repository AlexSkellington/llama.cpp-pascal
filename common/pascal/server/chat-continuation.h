// continued assistant message marked as input again.
// Alex_C.T Pascal fork, D5 category "server". Fragment of common/chat.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/server.md.
// Some parsers append the continued assistant message to the prompt as part of generation_prompt, as template
// text. Mark its reasoning and content as input again, so they are tokenized like the rest of the messages.
// (port of chat_mark_continuation from upstream ggml-org/llama.cpp 8ea3a8cca)
static void chat_mark_continuation(common_chat_prompt & prompt, const std::string & generation_prompt, const common_chat_msg & msg) {
    if (prompt.parts.empty() || generation_prompt.empty()) {
        return;
    }
    auto & last = prompt.parts.back();
    if (last.is_input() || !string_ends_with(last.text, generation_prompt)) {
        return;
    }

    // find the spans from the end: [tmpl] reasoning [tmpl] content [tmpl]
    struct span {
        size_t pos;
        size_t len;
    };
    std::vector<span> spans;
    size_t end = generation_prompt.size();
    for (const std::string & text : { msg.render_content(), msg.reasoning_content }) {
        if (text.empty() || end < text.size()) {
            continue;
        }
        const size_t pos = generation_prompt.rfind(text, end - text.size());
        if (pos != std::string::npos) {
            spans.push_back({ pos, text.size() });
            end = pos;
        }
    }
    if (spans.empty()) {
        return;
    }
    // found back to front; push_back + reverse avoids a GCC 13 -O3 false -Wstringop-overflow on insert at begin()
    std::reverse(spans.begin(), spans.end());

    last.text.resize(last.text.size() - generation_prompt.size());
    if (last.text.empty()) {
        prompt.parts.pop_back();
    }
    size_t start = 0;
    for (const auto & s : spans) {
        prompt.append(generation_prompt.substr(start, s.pos - start));
        prompt.append(generation_prompt.substr(s.pos, s.len), COMMON_CHAT_MARK_INPUT);
        start = s.pos + s.len;
    }
    prompt.append(generation_prompt.substr(start));
}

