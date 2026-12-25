// SPDX-License-Identifier: MIT
// NUL-safe, negative-return-guarded vocab-only llama.cpp wrapper for exact DeepSeek-V4.1 UTF-8 BPE tokenization.

#include "llama.h"
#include <cstdint>
#include <cstdio>

namespace {
llama_model* g_ds_model = nullptr;
const llama_vocab* g_ds_vocab = nullptr;
int32_t g_ds_n_vocab = 0;
} // namespace

extern "C" {

int ds_vocab_open(const char* gguf_path) {
    if (!gguf_path) return -1;
    if (g_ds_model) {
        llama_model_free(g_ds_model);
        g_ds_model = nullptr;
        g_ds_vocab = nullptr;
        g_ds_n_vocab = 0;
    }
    llama_backend_init();
    llama_log_set(
        [](ggml_log_level level, const char* text, void*) {
            if (level >= GGML_LOG_LEVEL_ERROR) std::fputs(text, stderr);
        },
        nullptr
    );
    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    g_ds_model = llama_model_load_from_file(gguf_path, mp);
    if (!g_ds_model) return -2;
    g_ds_vocab = llama_model_get_vocab(g_ds_model);
    if (!g_ds_vocab) return -3;
    g_ds_n_vocab = llama_vocab_n_tokens(g_ds_vocab);
    return 0;
}

void ds_vocab_close() {
    if (g_ds_model) {
        llama_model_free(g_ds_model);
        g_ds_model = nullptr;
        g_ds_vocab = nullptr;
        g_ds_n_vocab = 0;
    }
}

int ds_vocab_n_tokens() {
    if (!g_ds_vocab) return -1;
    return g_ds_n_vocab;
}

int ds_vocab_token_to_piece(int32_t token_id, uint8_t* out_buf, int32_t buf_cap) {
    if (!g_ds_vocab || !out_buf || buf_cap <= 0 || token_id < 0 || token_id >= g_ds_n_vocab) return -1;
    return llama_token_to_piece(g_ds_vocab, token_id, reinterpret_cast<char*>(out_buf), buf_cap, 0, false);
}

int ds_vocab_tokenize(const uint8_t* utf8_ptr, int32_t utf8_len, int32_t* out_ids, int32_t out_cap) {
    if (!g_ds_vocab || !utf8_ptr || utf8_len <= 0 || !out_ids || out_cap <= 0) return 0;
    return llama_tokenize(
        g_ds_vocab,
        reinterpret_cast<const char*>(utf8_ptr),
        utf8_len,
        out_ids,
        out_cap,
        /*add_special=*/false,
        /*parse_special=*/false
    );
}

} // extern "C"
