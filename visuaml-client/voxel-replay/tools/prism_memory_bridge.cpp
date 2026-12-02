// Thin C ABI for the pinned Prism llama.cpp build used by probe_bonsai_memory.py.
#include "llama.h"
#include "prism_gdn_capture.h"
#include <windows.h>
#include <algorithm>
#include <cstdlib>
#include <string>

#define BRIDGE extern "C" __declspec(dllexport)
#define LLAMA_APIS(X) \
    X(llama_backend_init) X(llama_model_default_params) X(llama_context_default_params) \
    X(llama_model_load_from_file) X(llama_init_from_model) X(llama_model_free) X(llama_free) \
    X(llama_model_get_vocab) X(llama_model_n_layer) X(llama_model_meta_val_str) X(llama_vocab_n_tokens) \
    X(llama_tokenize) X(llama_token_to_piece) X(llama_get_memory) X(llama_memory_clear) \
    X(llama_batch_get_one) X(llama_decode) X(llama_get_logits_ith) X(llama_synchronize) \
    X(llama_state_seq_get_size_ext) X(llama_state_seq_get_data_ext) X(llama_state_seq_set_data_ext)

namespace {
#define DECLARE(name) decltype(&name) fn_##name;
LLAMA_APIS(DECLARE)
#undef DECLARE
llama_model * model = nullptr;
llama_context * context = nullptr;
const llama_vocab * vocab = nullptr;
PrismGdnCapture capture;
}

BRIDGE void prism_close() {
    if (context) fn_llama_free(context);
    if (model) fn_llama_model_free(model);
    capture.close();
    context = nullptr;
    model = nullptr;
    vocab = nullptr;
}

BRIDGE int prism_open(const wchar_t * runtime, const char * model_path) {
    if (model || context) return -1;
    HMODULE llama = GetModuleHandleW(L"llama.dll");
    HMODULE ggml = GetModuleHandleW(L"ggml.dll");
    if (!llama || !ggml) return -2;
#define LOAD(name) fn_##name = reinterpret_cast<decltype(fn_##name)>(GetProcAddress(llama, #name)); if (!fn_##name) return -3;
    LLAMA_APIS(LOAD)
#undef LOAD
    auto load_backends = reinterpret_cast<decltype(&ggml_backend_load_all_from_path)>(
        GetProcAddress(ggml, "ggml_backend_load_all_from_path"));
    if (!load_backends) return -4;
    const int count = WideCharToMultiByte(CP_UTF8, 0, runtime, -1, nullptr, 0, nullptr, nullptr);
    if (!count) return -5;
    std::string backend_path(count, '\0');
    WideCharToMultiByte(CP_UTF8, 0, runtime, -1, backend_path.data(), count, nullptr, nullptr);
    load_backends(backend_path.c_str());
    fn_llama_backend_init();

    auto mp = fn_llama_model_default_params();
    mp.n_gpu_layers = 99;
    model = fn_llama_model_load_from_file(model_path, mp);
    if (!model) return -6;
    auto cp = fn_llama_context_default_params();
    cp.n_ctx = 512;
    cp.n_batch = 128;
    cp.n_ubatch = 128;
    cp.n_rs_seq = 0;
    cp.n_seq_max = 1;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    if (const char * trace_path = std::getenv("VISUAML_PRISM_GDN_CAPTURE")) {
        const HMODULE base = GetModuleHandleW(L"ggml-base.dll");
        capture.get = reinterpret_cast<decltype(capture.get)>(GetProcAddress(base, "ggml_backend_tensor_get"));
        capture.file = std::fopen(trace_path, "wb");
        if (!capture.get || !capture.file) {
            prism_close();
            return -8;
        }
        cp.cb_eval = PrismGdnCapture::observe;
        cp.cb_eval_user_data = &capture;
    }
    context = fn_llama_init_from_model(model, cp);
    if (!context) {
        prism_close();
        return -7;
    }
    vocab = fn_llama_model_get_vocab(model);
    return 0;
}

BRIDGE int prism_tokenize(const char * text, int size, int * tokens, int capacity) {
    return fn_llama_tokenize(vocab, text, size, tokens, capacity, false, false);
}

BRIDGE int prism_token_piece(int token, char * text, int capacity) {
    return fn_llama_token_to_piece(vocab, token, text, capacity, 0, false);
}

BRIDGE int prism_metadata(const char * key, char * value, int capacity) {
    return fn_llama_model_meta_val_str(model, key, value, capacity);
}

BRIDGE int prism_layers() { return fn_llama_model_n_layer(model); }

BRIDGE void prism_clear() {
    fn_llama_memory_clear(fn_llama_get_memory(context), true);
}

BRIDGE int prism_decode(int * tokens, int count, int old_token, int new_token, float * margin, int * best) {
    const int code = fn_llama_decode(context, fn_llama_batch_get_one(tokens, count));
    if (code != 0) return code;
    const float * logits = fn_llama_get_logits_ith(context, -1);
    if (!logits) return -9;
    const int n = fn_llama_vocab_n_tokens(vocab);
    if (old_token < 0 || new_token < 0 || old_token >= n || new_token >= n) return -10;
    *margin = logits[new_token] - logits[old_token];
    *best = static_cast<int>(std::max_element(logits, logits + n) - logits);
    return 0;
}

BRIDGE size_t prism_state_size(bool partial) {
    return fn_llama_state_seq_get_size_ext(context, 0, partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : 0);
}

BRIDGE size_t prism_state_get(bool partial, unsigned char * data, size_t bytes) {
    fn_llama_synchronize(context);
    return fn_llama_state_seq_get_data_ext(context, data, bytes, 0, partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : 0);
}

BRIDGE size_t prism_state_set(bool partial, const unsigned char * data, size_t bytes) {
    return fn_llama_state_seq_set_data_ext(context, data, bytes, 0, partial ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : 0);
}
