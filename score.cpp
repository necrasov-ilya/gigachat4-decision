// One line of JSON in each direction per batch. Only the last token of each
// independent sequence requests logits. No sampling or generated tokens.
#include "fit.h"
#include "llama.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::json;
constexpr int capacity = 4096;
constexpr int sequences = 8;

struct Backend {
    Backend() { llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

struct Batch {
    llama_batch value = llama_batch_init(capacity, 0, 1);
    ~Batch() { llama_batch_free(value); }
};

static json evaluate(llama_context * ctx, int vocab, llama_batch & batch, const json & requests) {
    if (requests.empty() || requests.size() > sequences) throw std::runtime_error("invalid batch size");
    const auto token = [vocab](const json & v) {
        const auto id = v.get<llama_token>();
        if (id < 0 || id >= vocab) throw std::runtime_error("token outside vocabulary");
        return id;
    };
    batch.n_tokens = 0;
    int last[sequences];
    for (size_t s = 0; s < requests.size(); ++s) {
        const auto & prompt = requests[s].at(0);
        if (prompt.empty() || prompt.size() > size_t(capacity - batch.n_tokens)) {
            throw std::runtime_error("invalid prompt length");
        }
        for (size_t pos = 0; pos < prompt.size(); ++pos) {
            const int i = batch.n_tokens++;
            batch.token[i] = token(prompt[pos]);
            batch.pos[i] = pos;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = s;
            batch.logits[i] = pos + 1 == prompt.size();
        }
        last[s] = batch.n_tokens - 1;
    }
    llama_memory_clear(llama_get_memory(ctx), true);
    if (llama_decode(ctx, batch) != 0) throw std::runtime_error("llama_decode failed");
    auto result = json::array();
    for (size_t s = 0; s < requests.size(); ++s) {
        const float * logits = llama_get_logits_ith(ctx, last[s]);
        if (!logits) throw std::runtime_error("missing logits");
        // Normalize over the whole vocabulary, not just A/B/…: the client can
        // measure how much probability mass survives restricting the answer.
        const double max_logit = *std::max_element(logits, logits + vocab);
        double z = 0;
        for (int i = 0; i < vocab; ++i) z += std::exp(logits[i] - max_logit);
        const double log_z = max_logit + std::log(z);
        auto answers = json::array();
        for (const auto & label : requests[s].at(1)) {
            const double logp = logits[token(label)] - log_z;
            if (!std::isfinite(logp)) throw std::runtime_error("nonfinite log probability");
            answers.push_back(logp);
        }
        result.push_back(std::move(answers));
    }
    return result;
}

int main(int argc, char ** argv) try {
    if (argc != 2) throw std::runtime_error("usage: score MODEL.gguf");
    Backend backend;
    auto mp = llama_model_default_params();
    mp.load_mtp = false;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = capacity;
    cp.n_ubatch = 512;
    cp.n_seq_max = sequences;
    cp.n_threads = cp.n_threads_batch = 12;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.kv_unified = true;
    std::vector<float> splits(llama_max_devices());
    std::vector<size_t> margins(llama_max_devices(), 1024u << 20);
    std::vector<llama_model_tensor_buft_override> overrides(llama_max_tensor_buft_overrides());
    if (common_fit_params({argv[1]}, &mp, &cp, splits.data(), overrides.data(), margins.data(),
                          capacity, nullptr, GGML_LOG_LEVEL_WARN) != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        throw std::runtime_error("model does not fit");
    }
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("could not load model");
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) throw std::runtime_error("could not create context");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    Batch batch;
    std::cout << json({capacity, sequences}) << std::endl;
    for (std::string line; std::getline(std::cin, line);) {
        std::cout << evaluate(ctx.get(), vocab, batch.value, json::parse(line)) << std::endl;
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << "score: " << e.what() << '\n';
    return 1;
}
