// Qwen4 chat session test.
// Alex_C.T Pascal fork, D5 category "server". Fragment of tests/test-chat.cpp: included there at its old position (it uses the definitions above that point), not a standalone header. Moved verbatim; docs/backend/pascal/server.md.
// Qwen4 writes "<think>" + reasoning + "</think>" + content with no separators
static void test_qwen4_chat_session() {
    LOG_DBG("%s\n", __func__);
    auto tmpls = read_templates("models/templates/Qwen4-35B-A3B.jinja");

    common_chat_templates_inputs inputs;
    inputs.messages         = { message_user };
    inputs.tools            = { special_function_tool };
    inputs.reasoning_format = COMMON_REASONING_FORMAT_AUTO;

    {
        common_chat_session session(tmpls.get(), nullptr, inputs);
        assert_equals(std::string("<|im_start|>assistant\n<think>"), session.generation_prompt());
        // the reasoning budget closes with the bare tag, the template never writes a newline before it
        assert_equals(json(std::vector<std::string>{ "</think>", "<tool_call>" }).dump(), json(session.thinking_end_tags()).dump());

        const std::string output =
            "I'm\nthinking</think>"
            "Let me check."
            "<tool_call>\n"
            "<function=special_function>\n"
            "<parameter=arg1>\n1\n</parameter>\n"
            "</function>\n"
            "</tool_call>";
        for (size_t i = 0; i < output.size(); i += 3) {
            session.feed(common_chat_input(output.substr(i, 3)));
        }
        assert_msg_equals(simple_assist_msg("Let me check.", "I'm\nthinking", "special_function", "{\"arg1\":1}"), session.finish());
    }

    // thinking off renders an empty think block, the output is content only
    {
        common_chat_templates_inputs off = inputs;
        off.enable_thinking = false;
        common_chat_session session(tmpls.get(), nullptr, off);
        assert_equals(std::string("<|im_start|>assistant\n<think></think>"), session.generation_prompt());
        session.feed(common_chat_input("Hello, world!"));
        assert_msg_equals(simple_assist_msg("Hello, world!"), session.finish());
    }

    // a continued message is written back the way the template renders it
    {
        common_chat_templates_inputs cont;
        cont.messages               = { message_user, message_assist_prefill_content };
        cont.add_generation_prompt  = false;
        cont.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
        cont.reasoning_format       = COMMON_REASONING_FORMAT_AUTO;

        common_chat_session session(tmpls.get(), nullptr, cont);
        assert_equals(std::string("<|im_start|>assistant\n<think>I'm thinking</think>Hello, "), session.generation_prompt());
        session.feed(common_chat_input("world!"));
        assert_msg_equals(simple_assist_msg("Hello, world!", "I'm thinking"), session.msg());
    }

    // tool results are their own turn, "<|im_start|>tool"
    {
        bool found = false;
        common_chat_session session(tmpls.get(), nullptr, inputs);
        for (const auto & d : session.message_delimiters().delimiters) {
            found |= d.role == COMMON_CHAT_ROLE_TOOL && d.delimiter == "<|im_start|>tool\n";
        }
        assert_equals(true, found);
    }
}

