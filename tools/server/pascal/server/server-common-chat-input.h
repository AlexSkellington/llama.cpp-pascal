// tokenizing message text that spells a control token on its own (--chat-input-special).
// Alex_C.T Pascal fork, D5 category "server". Fragment of tools/server/server-common.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/server.md.
server_tokens tokenize_chat_prompt(
        const llama_vocab * vocab,
        mtmd_context * mctx,
        const common_chat_prompt & prompt,
        const std::vector<raw_buffer> & files,
        bool add_special,
        const mtmd_helper_init_opt & init_opt,
        bool is_placeholder,
        const std::string & media_marker) {
    // Only message text that spells a control token is tokenized on its own. Every other input part is
    // joined back to the template text around it, so a prompt without such text gives exactly the tokens of
    // the default path (common_tokenize of the whole string): no boundary changes, same prefix cache.
    common_chat_prompt merged;
    for (const auto & part : prompt.parts) {
        bool protect = false;
        if (part.is_input()) {
            protect = common_tokenize(vocab, part.text, false, true) != common_tokenize(vocab, part.text, false, false);
        }
        merged.append(part.text, protect ? COMMON_CHAT_MARK_INPUT : 0u);
    }

    if (mctx == nullptr) {
        // BOS and EOS go around the whole sequence, not around each part, as common_tokenize() of the full text
        llama_tokens tokens;
        if (add_special && llama_vocab_get_add_bos(vocab)) {
            tokens.push_back(llama_vocab_bos(vocab));
        }
        for (const auto & part : merged.parts) {
            auto tmp = common_tokenize(vocab, part.text, /* add_special */ false, /* parse_special */ !part.is_input());
            tokens.insert(tokens.end(), tmp.begin(), tmp.end());
        }
        if (add_special && llama_vocab_get_add_eos(vocab)) {
            tokens.push_back(llama_vocab_eos(vocab));
        }
        return server_tokens(tokens, false);
    }

    // split every part at the media marker; the server puts the marker into the message text, so it is
    // usually inside an input part
    struct segment {
        std::string text;
        bool        is_input;
        bool        is_media;
    };
    std::vector<segment> segs;
    const std::string marker = media_marker.empty() ? get_media_marker() : media_marker;
    for (const auto & part : merged.parts) {
        size_t start = 0;
        if (!marker.empty()) {
            size_t pos;
            while ((pos = part.text.find(marker, start)) != std::string::npos) {
                if (pos > start) {
                    segs.push_back({ part.text.substr(start, pos - start), part.is_input(), false });
                }
                segs.push_back({ "", false, true });
                start = pos + marker.size();
            }
        }
        if (start < part.text.size()) {
            segs.push_back({ part.text.substr(start), part.is_input(), false });
        }
    }

    // these will be freed upon going out of scope
    mtmd::bitmaps bitmaps;
    std::vector<mtmd_helper::video_ptr> videos;
    for (auto & file : files) {
        auto out = mtmd_helper_bitmap_init_from_buf(mctx, file.data(), file.size(), is_placeholder, init_opt);
        if (!out.bitmap) {
            throw std::runtime_error("Failed to load image or audio file");
        }
        bitmaps.entries.emplace_back(out.bitmap);
        if (out.video_ctx) {
            videos.emplace_back(out.video_ctx);
        }
    }

    const size_t n_media = std::count_if(segs.begin(), segs.end(), [](const segment & s) { return s.is_media; });
    if (n_media != bitmaps.entries.size()) {
        throw std::runtime_error(string_format("number of media markers (%zu) does not match number of files (%zu)", n_media, bitmaps.entries.size()));
    }

    std::vector<mtmd_input_text> texts(segs.size());
    std::vector<mtmd_input_part> parts(segs.size());
    std::vector<const mtmd_input_part *> parts_ptr(segs.size());
    size_t i_bm = 0;
    for (size_t i = 0; i < segs.size(); ++i) {
        if (segs[i].is_media) {
            parts[i] = { nullptr, bitmaps.entries[i_bm++].ptr.get() };
        } else {
            texts[i] = { segs[i].text.data(), segs[i].text.size(), /* add_special */ false, /* parse_special */ !segs[i].is_input };
            parts[i] = { &texts[i], nullptr };
        }
        parts_ptr[i] = &parts[i];
    }

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts_ptr.data(), parts_ptr.size(), add_special) != 0) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    return server_tokens(chunks, true);
}

