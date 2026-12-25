#include "speculative.h"

#include "common.h"
#include "ddtree.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h" // staging API: llama_set_embeddings_nextn / llama_get_embeddings_nextn_ith (used by MTP)

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <map>
#include <cinttypes>
#include <vector>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",          COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",  COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",  COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",     COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",  COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2", COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"ngram-simple",  COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",   COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v", COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",     COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",   COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static bool turbo4_mtp_experimental_enabled() {
    const char * value = std::getenv("LLAMA_TURBO4_MTP_EXPERIMENTAL");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

static bool turbo4_draft_experimental_enabled() {
    const char * value = std::getenv("LLAMA_TURBO4_DRAFT_EXPERIMENTAL");
    return value != nullptr && std::strcmp(value, "1") == 0;
}

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

static bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;

    size_t n_call_begin   = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft   = 0; // number of times this implementation was called for generation.
    size_t n_call_process = 0; // number of times process() ran (feature inject / combined take).
    size_t n_call_accept  = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us   = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us   = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_process_us = 0; // total time spent in process() (inject / combined take) in microseconds.
    int64_t t_accept_us  = 0; // total time spent in accumulation of this implementation in microseconds.

    // Optional fine-grained counters (draft-dflash populates these).
    int64_t t_draft_decode_us = 0;
    int64_t t_draft_sample_us = 0;
    int64_t t_ddtree_us       = 0; // top-K extract + tree build
    size_t  n_draft_blocks    = 0;
    size_t  n_draft_block_tok = 0;
    size_t  n_draft_out_tok   = 0;
    size_t  n_ddtree_builds   = 0;
    size_t  n_ddtree_nodes    = 0; // sum of tree.n_nodes over builds
    size_t  n_process_combined   = 0;
    size_t  n_process_standalone = 0;

    common_speculative_impl(common_speculative_type type, uint32_t n_seq) : type(type), n_seq(n_seq) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const llama_batch & batch) = 0;

    virtual bool process_tree_path(
            const llama_batch & /*batch*/,
            const std::vector<int32_t> & /*rows*/) { return true; }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // true if this implementation requires the target context to extract post-norm embeddings
    virtual bool need_embd() const = 0;

    // true if this implementation requires the target context to extract pre-norm embeddings
    virtual bool need_embd_nextn() const { return false; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = llama_batch_init(llama_n_batch(ctx_dft), 0, 1);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers = {
                COMMON_SAMPLER_TYPE_TOP_K,
            };

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    ~common_speculative_impl_draft_simple() override {
        llama_batch_free(batch);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & batch) override {
        auto * ctx_dft = params.ctx_dft;

        llama_batch batch_dft = batch;
        batch_dft.logits = nullptr;

        const int ret = llama_decode(ctx_dft, batch_dft);

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch - it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]     the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos        process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N x n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] - pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] - number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd_dec, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; eagle3 decoder needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_encode() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data() + (size_t) i * n_embd_enc,
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };
            const int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                SPC_ERR("llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge - when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop - for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state - stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        common_batch_clear(batch);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge - complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.pos[beg]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    common_batch_add(batch, batch_in.token[beg], pending_pos, { seq_id }, /*logits=*/ false);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                                pending_g_last[seq_id].data(), row_bytes);
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                common_batch_add(batch, batch_in.token[k + 1], batch_in.pos[k], { seq_id }, /*logits=*/ false);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                            g_embd + (size_t) k * n_embd_dec, row_bytes);
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.pos[beg];
            pending_pos_last[seq_id] = batch_in.pos[end];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.n_tokens > 0) {
            const int32_t rc = llama_decode(ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.n_tokens, (int) batch_in.pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            common_batch_add(batch, dp.id_last, pending_pos_last[seq_id], { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec,
                        pending_g_last[seq_id].data(),
                        row_bytes);
        }

        if (batch.n_tokens == 0) {
            return;
        }

        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            SPC_ERR("llama_decode returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                common_batch_add(batch, id, pending_pos_last[seq_id] + (i + 1), { seq_id }, true);
                std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd_dec, prenorm, row_bytes);
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ret = llama_decode(ctx_dft, batch);
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }

    bool need_embd() const override {
        return false;
    }
};

// DFlash2 drafts carry a selector lattice, top-k candidates per block position (0 = not a DFlash2 draft)
static int32_t common_speculative_dflash2_top_k(const llama_model * model) {
    char buf[32] = {};
    if (model == nullptr || llama_model_meta_val_str(model, "dflash.selector_top_k", buf, sizeof(buf)) < 0) {
        return 0;
    }
    return std::atoi(buf);
}

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    llama_batch batch;        // noise tokens
    llama_batch batch_inject; // target features for KV cache injection

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    bool combined_graph = false;

    // LLAMA_SPEC_DFLASH_CHAIN_P_MIN (default 0): a draft ends before the token that takes the product of its
    // probabilities below this value, so only confident drafts pay for the wider verify batches up to n_max.
    // The first token (and the first n_min) keep the p_min rule.
    float chain_p_min = 0.0f;

    // DDTree mode (env LLAMA_DFLASH_DDTREE=1).
    // Extract exact per-position top-K log-probabilities, build a best-first
    // tree, and emit the top-1 chain.
    bool  ddtree_mode       = false;
    bool  ddtree_full_chain = true;  // ignore p_min early-exit when building chain
    bool  ddtree_chain_seed = true;
    int   ddtree_k          = 8;
    int   ddtree_budget     = 12;
    float ddtree_temp       = 1.0f;

    // Last built trees per seq (for tree-attention verify).
    std::vector<common_ddtree> ddtree_last;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size
    int32_t n_vocab    = 0;

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    const bool is_dspark;
    bool sample_from_anchor = true;

    // DFlash2: the draft graph returns a selector lattice instead of logits, walked in draft()
    const bool is_dflash2;
    int32_t    selector_top_k = 0;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    // scratch for full-vocab logits copy [L * n_vocab]
    std::vector<float> logits_buf;
    std::vector<float>   top_lp_buf;
    std::vector<int32_t> top_ids_buf;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
        : common_speculative_impl(type, n_seq)
        , params(params.draft)
        , is_dspark(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
        , is_dflash2(type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n == 0) {
            throw std::runtime_error("DFlash model has no target layer IDs");
        }

        const int32_t n_layer_tgt = llama_model_n_layer(model_tgt);
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < 0 || target_layer_ids[k] >= n_layer_tgt) {
                throw std::runtime_error(
                        "DFlash target layer ID " + std::to_string(target_layer_ids[k]) +
                        " is outside the target model's " + std::to_string(n_layer_tgt) + " layers");
            }
        }

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
        }
        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        if (block_size < (is_dspark && sample_from_anchor ? 1 : 2)) {
            throw std::runtime_error("invalid DFlash block size: " + std::to_string(block_size));
        }
        if (mask_token_id < 0) {
            throw std::runtime_error("DFlash model has no mask token");
        }

        selector_top_k = common_speculative_dflash2_top_k(model_dft);
        if (is_dflash2 && selector_top_k <= 0) {
            throw std::runtime_error("draft-dflash2 requires a DFlash2 draft model (no selector metadata)");
        }
        if (!is_dflash2 && selector_top_k > 0) {
            throw std::runtime_error("a DFlash2 draft model requires draft-dflash or draft-dflash2, not " +
                    common_speculative_type_to_str(type));
        }

        n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_dft));

        // DDTree env config (matches Lucebox flags where possible)
        {
            const char * en = std::getenv("LLAMA_DFLASH_DDTREE");
            ddtree_mode = en && en[0] != '\0' && en[0] != '0';
            if (const char * v = std::getenv("LLAMA_DFLASH_DDTREE_K")) {
                ddtree_k = std::max(1, std::atoi(v));
            }
            if (const char * v = std::getenv("LLAMA_DFLASH_DDTREE_BUDGET")) {
                ddtree_budget = std::max(1, std::atoi(v));
            }
            if (const char * v = std::getenv("LLAMA_DFLASH_DDTREE_TEMP")) {
                ddtree_temp = std::max(1e-3f, (float) std::atof(v));
            }
            if (const char * v = std::getenv("LLAMA_DFLASH_DDTREE_CHAIN_SEED")) {
                ddtree_chain_seed = !(v[0] == '0');
            }
            if (const char * v = std::getenv("LLAMA_DFLASH_DDTREE_FULL_CHAIN")) {
                ddtree_full_chain = !(v[0] == '0');
            }
            if (ddtree_mode && is_dflash2) {
                LOG_WRN("%s: DDTree reads the draft logits, a DFlash2 draft drafts from its selector lattice - DDTree disabled\n", __func__);
                ddtree_mode = false;
            }
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f, backend_sampling=%d\n",
                __func__, this->params.n_max, this->params.n_min, this->params.p_min,
                (int) this->params.backend_sampling);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u, sample_from_anchor=%s\n",
                __func__, block_size, mask_token_id, target_layer_ids_n, sample_from_anchor ? "true" : "false");
        if (is_dflash2) {
            LOG_INF("%s: - dflash2 selector top_k=%d\n", __func__, selector_top_k);
        }
        if (ddtree_mode) {
            LOG_INF("%s: - ddtree=ON K=%d budget=%d temp=%.2f chain_seed=%d full_chain=%d\n",
                    __func__, ddtree_k, ddtree_budget, ddtree_temp,
                    (int) ddtree_chain_seed, (int) ddtree_full_chain);
        }

        // DFlash: [id_last, MASK*(block_size-1)]. Anchor-first DSpark drafts a full block_size.
        const int32_t n_draft_max = is_dspark && sample_from_anchor ? block_size : block_size - 1;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }

        batch        = llama_batch_init(llama_n_batch(ctx_dft), 0,          n_seq);
        batch_inject = llama_batch_init(llama_n_batch(ctx_dft), n_embd_dec, n_seq);

        ddtree_last.resize(n_seq);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            // When DDTree is on, keep a larger top-K so candidate fallback stays useful.
            sparams.top_k    = ddtree_mode ? std::max(10, ddtree_k) : 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // Offload classic-chain top-k reduction to the backend. DDTree needs
        // full-vocabulary logits to retain probability mass across depths,
        // DFlash2 reads its lattice and never samples the logits.
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && !ddtree_mode && !is_dflash2) {
            const int backend_k = 10;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(backend_k));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    LOG_WRN("%s: backend offload failed for seq_id=%d; using CPU sampler\n", __func__, (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        } else if (this->params.backend_sampling && ddtree_mode) {
            LOG_INF("%s: - backend sampling disabled for exact DDTree probabilities\n", __func__);
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);
        if (const char * v = std::getenv("LLAMA_SPEC_DFLASH_CHAIN_P_MIN")) {
            chain_p_min = (float) std::atof(v);
        }
        // Stock DFlash is bidirectional (non-causal). JetSpec causal heads set
        // dflash.causal_head=true in GGUF, or LLAMA_DFLASH_CAUSAL=1 overrides.
        bool dflash_causal = false;
        if (const char * v = std::getenv("LLAMA_DFLASH_CAUSAL")) {
            dflash_causal = v[0] == '1';
        } else {
            char buf[16] = {0};
            if (llama_model_meta_val_str(llama_get_model(ctx_dft), "dflash.causal_head", buf, sizeof(buf)) >= 0) {
                dflash_causal = buf[0] == '1' || buf[0] == 't' || buf[0] == 'T';
            }
        }
        llama_set_causal_attn(ctx_dft, dflash_causal);
        LOG_INF("%s: DFlash draft causal_attn = %d, chain_p_min = %.2f\n", __func__, (int) dflash_causal, chain_p_min);

        combined_graph = llama_attach_dflash(ctx_tgt, ctx_dft);
    }

    const common_ddtree * get_tree(llama_seq_id seq_id) const {
        if (seq_id < 0 || seq_id >= (llama_seq_id) ddtree_last.size()) {
            return nullptr;
        }
        const auto & t = ddtree_last[(size_t) seq_id];
        return t.n_nodes > 0 ? &t : nullptr;
    }

    ~common_speculative_impl_draft_dflash() override {
        if (combined_graph && this->params.ctx_tgt) {
            llama_detach_dflash(this->params.ctx_tgt, this->params.ctx_dft);
        }

        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        llama_batch_free(batch);
        llama_batch_free(batch_inject);
    }

    // true if chain_p_min ends a draft of n_kept tokens before the next one, which takes the product to p_chain
    bool chain_ends(int32_t n_kept, float p_chain) const {
        return n_kept >= std::max(1, params.n_min) && p_chain < chain_p_min;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        // Per-request verify host timers (begin_batch / process_ubatch / reuse).
        llama_dflash_clear_verify_timers(params.ctx_tgt);

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max >= 0 && pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - clearing draft so combined inject can reseed\n",
                    __func__, (int) pos_max, N - 1);
            llama_memory_seq_rm(llama_get_memory(params.ctx_dft), seq_id, 0, -1);
        } else if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - DFlash draft KV does not cover the prompt. "
                    "Drafts will degrade (typical drop ~40 t/s -> ~30 t/s).\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process_rows(
            const llama_batch & batch_in,
            llama_seq_id seq_id,
            const std::vector<int32_t> & rows) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        for (int32_t offset = 0; offset < (int32_t) rows.size(); offset += n_ubatch) {
            const int32_t n_chunk = std::min(n_ubatch, (int32_t) rows.size() - offset);

            features_buf.resize((size_t) n_chunk * n_embd_enc);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layer) {
                    GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                }
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const int32_t row = rows[(size_t) offset + i];
                    float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                    const float * src = layer + (size_t) row * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }

            llama_batch enc_batch = {
                /*.n_tokens =*/ n_chunk,
                /*.token    =*/ nullptr,
                /*.embd     =*/ features_buf.data(),
                /*.pos      =*/ nullptr,
                /*.n_seq_id =*/ nullptr,
                /*.seq_id   =*/ nullptr,
                /*.logits   =*/ nullptr,
            };

            int32_t rc = llama_encode(ctx_dft, enc_batch);
            if (rc != 0) {
                LOG_ERR("%s: llama_encode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }

            const float * inp_g = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(inp_g && "DFlash encoder produced no output.");

            batch_inject.n_tokens = n_chunk;
            std::memcpy(batch_inject.embd, inp_g, (size_t) n_chunk * n_embd_dec * sizeof(float));

            for (int32_t i = 0; i < n_chunk; ++i) {
                const int32_t row = rows[(size_t) offset + i];
                batch_inject.pos[i]       = batch_in.pos[row];
                batch_inject.n_seq_id[i]  = 1;
                batch_inject.seq_id[i][0] = seq_id;
                batch_inject.logits[i]    = false;
            }
            rc = llama_decode(ctx_dft, batch_inject);
            if (rc != 0) {
                LOG_ERR("%s: llama_decode(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        __func__, rc, (int) n_chunk, (int) offset);
                return false;
            }
        }

        return true;
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        if (combined_graph && llama_take_dflash_injected(this->params.ctx_tgt)) {
            n_process_combined++;
            return true;
        }

        if ((batch_in.token == nullptr) == (batch_in.embd == nullptr)) {
            return true;
        }

        n_process_standalone++;
        std::vector<std::vector<int32_t>> rows((size_t) n_seq);
        for (int32_t k = 0; k < batch_in.n_tokens; ++k) {
            GGML_ASSERT(batch_in.n_seq_id[k] == 1);
            const llama_seq_id seq_id = batch_in.seq_id[k][0];
            if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
                rows[(size_t) seq_id].push_back(k);
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (rows[(size_t) seq_id].empty()) {
                continue;
            }
            // llama_decode(ctx_dft) requires Y = X + 1. Skip a jump (stale
            // draft after LCP). Consecutive leftover, including pos 0 into
            // an empty draft, must still inject or DFlash has no prompt KV.
            if (batch_in.pos) {
                const llama_pos y = batch_in.pos[rows[(size_t) seq_id][0]];
                llama_memory_t mem_dft = llama_get_memory(this->params.ctx_dft);
                llama_pos x = llama_memory_seq_pos_max(mem_dft, seq_id);
                // Empty draft can start at any pos (checkpoint tail / LCP). A live
                // draft still requires Y = X + 1 so llama_decode does not see a jump.
                if (common_dflash_pos_jump(x, y)) {
                    llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
                    x = llama_memory_seq_pos_max(mem_dft, seq_id);
                }
                if (common_dflash_pos_jump(x, y)) {
                    SPC_WRN("skip standalone inject seq %d: draft pos_max=%d token pos=%d\n",
                            (int) seq_id, (int) x, (int) y);
                    continue;
                }
            }
            if (!process_rows(batch_in, seq_id, rows[(size_t) seq_id])) {
                return false;
            }
        }
        return true;
    }

    bool process_tree_path(
            const llama_batch & batch_in,
            const std::vector<int32_t> & rows) override {
        if (rows.empty() || batch_in.n_tokens <= 0 ||
                (batch_in.token == nullptr) == (batch_in.embd == nullptr)) {
            return false;
        }
        const int32_t first = rows[0];
        if (first < 0 || first >= batch_in.n_tokens || batch_in.n_seq_id[first] != 1) {
            return false;
        }
        const llama_seq_id seq_id = batch_in.seq_id[first][0];
        llama_pos prev = -1;
        for (int32_t row : rows) {
            if (row < 0 || row >= batch_in.n_tokens || batch_in.n_seq_id[row] != 1 ||
                    batch_in.seq_id[row][0] != seq_id || (prev >= 0 && batch_in.pos[row] != prev + 1)) {
                return false;
            }
            prev = batch_in.pos[row];
        }
        n_process_standalone++;
        return process_rows(batch_in, seq_id, rows);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // build one batch holding every drafting sequence's noise block into a single decode)
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        int32_t n_active = 0;
        for (const auto & dp : dparams) {
            n_active += dp.drafting;
        }
        const int32_t n_block_extra = (is_dspark && sample_from_anchor) ? 0 : 1;
        const int32_t n_draft_cap = n_active > 0 ?
                std::max(0, (int32_t) std::min(llama_n_batch(ctx_dft), llama_n_ubatch(ctx_dft)) / n_active - n_block_extra) : 0;

        // the DFlash2 selector splits the batch into blocks of one size
        int32_t n_draft_dflash2 = std::min(params.n_max, n_draft_cap);
        if (is_dflash2) {
            for (const auto & dp : dparams) {
                if (dp.drafting && dp.n_max > 0) {
                    n_draft_dflash2 = std::min(n_draft_dflash2, dp.n_max);
                }
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            llama_memory_t mem_dft = llama_get_memory(ctx_dft);
            llama_pos x = llama_memory_seq_pos_max(mem_dft, seq_id);
            const llama_pos y = (llama_pos) dp.n_past;
            if (common_dflash_pos_jump(x, y)) {
                llama_memory_seq_rm(mem_dft, seq_id, -1, -1);
                SPC_WRN("skip draft seq %d: wiped stale kv pos_max=%d n_past=%d\n",
                        (int) seq_id, (int) x, (int) y);
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.n_past;

            int32_t n_draft = params.n_max;
            if (dp.n_max > 0) {
                n_draft = std::min(n_draft, dp.n_max);
            }
            n_draft = std::min(n_draft, n_draft_cap);
            if (is_dflash2) {
                n_draft = n_draft_dflash2;
            }
            if (n_draft <= 0 || n_draft < params.n_min) {
                continue;
            }

            const int32_t n_block_tokens = n_draft + n_block_extra;
            i_block_beg[seq_id] = batch.n_tokens;
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                common_batch_add(batch, i == 0 ? dp.id_last : mask_token_id, n + i, { seq_id }, is_dspark || i != 0);
            }
        }

        if (batch.n_tokens == 0) {
            return;
        }

        n_draft_blocks++;
        n_draft_block_tok += (size_t) batch.n_tokens;

        // decode all sequence's noise block in a single batch
        // First sample() below forces completion of the draft graph; attribute
        // wall time up to (and including) that first sample to decode, the rest to sample.
        const int64_t t_dec0 = ggml_time_us();
        int ret = llama_decode(ctx_dft, batch);
        if (ret != 0) {
            t_draft_decode_us += ggml_time_us() - t_dec0;
            LOG_WRN("%s: llama_decode returned %d\n", __func__, ret);
            return;
        }

        int64_t t_after_first_sample = -1;
        int64_t t_ddtree_local = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];
            const int32_t L              = n_block_tokens - n_block_extra;

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;
            result.clear();

            if (is_dspark) {
                const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);
                    if (t_after_first_sample < 0) {
                        t_after_first_sample = ggml_time_us();
                    }

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }

                ddtree_last[(size_t) seq_id] = {};
            } else if (is_dflash2) {
                // walk the selector lattice: a row holds the top-k candidate ids of its position and their
                // scores given each candidate of the previous position (any row for the anchor)
                const int32_t K = selector_top_k;
                int32_t pred = 0;
                float p_chain = 1.0f;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    const float * row = llama_get_embeddings_nextn_ith(ctx_dft, beg + i);
                    if (t_after_first_sample < 0) {
                        t_after_first_sample = ggml_time_us();
                    }
                    if (row == nullptr) {
                        break;
                    }

                    const float * scores = row + K + (size_t) pred * K;
                    pred = (int32_t) std::distance(scores, std::max_element(scores, scores + K));

                    // softmax of the scores at the argmax
                    float p = 1.0f;
                    if (params.p_min > 0.0f || chain_p_min > 0.0f) {
                        float sum = 0.0f;
                        for (int32_t k = 0; k < K; ++k) {
                            sum += std::exp(scores[k] - scores[pred]);
                        }
                        p = 1.0f / sum;
                    }

                    const llama_token id = (llama_token) row[pred];

                    LOG_DBG(" - seq_id %d, dflash2 pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, i - 1, id, p, common_token_to_piece(ctx_dft, id).c_str());

                    p_chain *= p;
                    if (!common_spec_dflash_keep_draft_token((int32_t) result.size(), params.n_min, p, params.p_min) ||
                            chain_ends((int32_t) result.size(), p_chain)) {
                        break;
                    }

                    result.push_back(id);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }

                ddtree_last[(size_t) seq_id] = {};
            } else if (ddtree_mode && L > 0 && n_vocab > 0) {
                const int budget = std::max(1, ddtree_budget);
                const int draft_depth = std::min(L, budget);
                const int K = std::max(1, std::min({ ddtree_k, n_vocab, budget }));

                logits_buf.resize((size_t) L * (size_t) n_vocab);
                top_lp_buf.resize((size_t) L * (size_t) K);
                top_ids_buf.resize((size_t) L * (size_t) K);

                llama_synchronize(ctx_dft);
                if (t_after_first_sample < 0) {
                    t_after_first_sample = ggml_time_us();
                }

                for (int32_t i = 0; i < L; ++i) {
                    const float * logits = llama_get_logits_ith(ctx_dft, beg + 1 + i);
                    if (logits == nullptr) {
                        throw std::runtime_error("DFlash DDTree logits are unavailable");
                    }
                    std::memcpy(
                            logits_buf.data() + (size_t) i * n_vocab,
                            logits,
                            (size_t) n_vocab * sizeof(float));
                }

                const int64_t t_tree0 = ggml_time_us();
                common_ddtree_extract_topk(
                        logits_buf.data(), L, n_vocab, K,
                        top_lp_buf.data(), top_ids_buf.data(), ddtree_temp);
                common_ddtree tree = common_ddtree_build(
                        top_lp_buf.data(), top_ids_buf.data(),
                        L, K, budget, ddtree_chain_seed);
                t_ddtree_local += ggml_time_us() - t_tree0;

                for (int32_t i = 0; i < L; ++i) {
                    for (int k = 0; k < std::min(3, K); ++k) {
                        const size_t idx = (size_t) i * K + k;
                        LOG_DBG(" - seq_id %d, ddtree cand %3d, pos %3d: %6d (%8.3f)\n",
                                seq_id, k, i, top_ids_buf[idx], std::exp(top_lp_buf[idx]));
                    }
                }

                n_ddtree_builds++;
                n_ddtree_nodes += (size_t) tree.n_nodes;

                // Emit top-1 chain (rank-0 path). Optionally early-exit on p_min
                // unless full_chain is set (Lucebox always drafts the full block).
                for (int d = 0; d < draft_depth; ++d) {
                    const int32_t id = top_ids_buf[(size_t) d * (size_t) K + 0];
                    const float   lp = top_lp_buf[(size_t) d * (size_t) K + 0];
                    const float   p  = std::exp(lp);

                    LOG_DBG(" - seq_id %d, ddtree pos %3d: %6d (p=%8.3f lp=%8.3f) tree_nodes=%d\n",
                            seq_id, d, id, p, lp, tree.n_nodes);

                    if (!ddtree_full_chain &&
                            !common_spec_dflash_keep_draft_token(
                                    (int32_t) result.size(), params.n_min, p, params.p_min)) {
                        break;
                    }
                    // Keep sampler state consistent with classic path
                    common_sampler_accept(smpl, id, true);
                    result.push_back(id);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }

                LOG_DBG("%s: ddtree seq=%d L=%d K=%d budget=%d nodes=%d chain_len=%zu\n",
                        __func__, (int) seq_id, L, K, budget, tree.n_nodes, result.size());
                ddtree_last[(size_t) seq_id] = std::move(tree);
            } else {
                // Classic chain: p_min on the first n_min tokens, then fill n_max or up to chain_p_min.
                float p_chain = 1.0f;
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);
                    if (t_after_first_sample < 0) {
                        t_after_first_sample = ggml_time_us();
                    }

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    p_chain *= cur_p->data[0].p;
                    if (!common_spec_dflash_keep_draft_token(
                            (int32_t) result.size(), params.n_min, cur_p->data[0].p, params.p_min) ||
                            chain_ends((int32_t) result.size(), p_chain)) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }

                ddtree_last[(size_t) seq_id] = {};
            }

            n_draft_out_tok += result.size();
        }

        t_ddtree_us += t_ddtree_local;

        const int64_t t_end = ggml_time_us();
        if (t_after_first_sample < 0) {
            t_draft_decode_us += t_end - t_dec0;
        } else {
            t_draft_decode_us += t_after_first_sample - t_dec0;
            // sample time excludes pure tree-build (tracked separately) when possible
            const int64_t sample_span = t_end - t_after_first_sample;
            t_draft_sample_us += std::max<int64_t>(0, sample_span - t_ddtree_local);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    llama_batch batch;

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    int32_t process_chunk_max = 8;   // LLAMA_MTP_PROCESS_CHUNK
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // LLAMA_MTP_DEFER_PROCESS: decode-sized catch-up batches (at most defer_max tokens) are
    // not decoded in process(). Their rows wait here, accept() drops the rejected ones, and the
    // next draft() decodes the rest together with the draft row: one MTP graph (one LM head)
    // per step instead of a catch-up graph plus a draft graph. Single-head, non-shared mode only.
    bool    defer_process = false;
    int32_t defer_max     = 16;      // LLAMA_MTP_DEFER_MAX

    // LLAMA_MTP_CATCHUP_KV_ONLY: 0 (default) catch-up decodes output their last row, which nothing reads.
    // >= 1: they request no outputs; graphs that support it (qwen4exp, qwen35moe) then only write the MTP
    // layer's K/V, the only state later draft steps read. 2 is read by those graphs (output rows only in the
    // FFN and head of a draft decode with catch-up rows).
    int32_t catchup_kv_only = 0;

    // LLAMA_SPEC_MTP_NEXT_P_MIN (default 0): draft tokens after the first only follow a token whose top candidate
    // had at least this probability, so a larger n_max pays its wider verify batches only for confident drafts
    float next_p_min = 0.0f;

    // LLAMA_MTP_KV_HASH=1 (debug, default 0): logs a hash of each sequence's draft cache after the catch-up of a
    // full-size batch, to compare the MTP K/V of two runs (e.g. LLAMA_MTP_CATCHUP_KV_ONLY on and off)
    bool kv_hash = false;
    struct deferred_row {
        llama_token token;
        llama_pos   pos;
    };
    std::vector<std::vector<deferred_row>> defer_rows;    // [n_seq], contiguous increasing pos
    std::vector<std::vector<float>>        defer_h;       // [n_seq][rows*n_embd], input h per row
    std::vector<int32_t>                   defer_last_n;  // rows the last process() added per seq

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        // the h_nextn rows are n_embd_out wide: n_embd, or n_embd*hc for hyper-connection models (qwen4exp)
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        if (const char * v = std::getenv("LLAMA_SPEC_MTP_NEXT_P_MIN")) {
            next_p_min = (float) std::atof(v);
        }

        // LLAMA_MTP_PROCESS_CHUNK: max tokens per MTP catch-up decode (0 = the draft ubatch)
        if (const char * v = std::getenv("LLAMA_MTP_PROCESS_CHUNK"); v && v[0] != '\0') {
            process_chunk_max = std::max(0, std::atoi(v));
        }

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        const int32_t n_b = (int32_t) llama_n_batch(ctx_dft);
        batch = llama_batch_init(/*n_tokens=*/ n_b, /*embd=*/ n_embd, /*n_seq_max=*/ 1);
        // llama_batch_init allocates only one of token/embd; MTP needs both.
        // TODO: fix, how to call without malloc
        batch.token = (llama_token *) malloc(sizeof(llama_token) * n_b);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        if (const char * v = std::getenv("LLAMA_MTP_DEFER_PROCESS"); v && v[0] != '\0') {
            defer_process = std::atoi(v) != 0;
        }
        if (const char * v = std::getenv("LLAMA_MTP_DEFER_MAX"); v && v[0] != '\0') {
            defer_max = std::max(1, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_MTP_CATCHUP_KV_ONLY"); v && v[0] != '\0') {
            catchup_kv_only = std::max(0, std::atoi(v));
        }
        if (const char * v = std::getenv("LLAMA_MTP_KV_HASH"); v && v[0] != '\0') {
            kv_hash = std::atoi(v) != 0;
        }
        if (defer_process && (is_mem_shared || chain_heads)) {
            defer_process = false; // shared KV skips the catch-up; chained heads decode per head
        }
        // deferred rows + the draft row of every seq must fit one draft decode
        defer_max = std::min(defer_max, std::max(1, (int32_t) llama_n_batch(ctx_dft)/(int32_t) n_seq - 1));
        defer_rows.assign(n_seq, {});
        defer_h.assign(n_seq, {});
        defer_last_n.assign(n_seq, 0);
        if (defer_process) {
            SPC_INF("MTP catch-up deferred into the draft decode (batches up to %d tokens)\n", defer_max);
        }
        if (catchup_kv_only > 0) {
            SPC_INF("MTP catch-up decodes request no outputs (LLAMA_MTP_CATCHUP_KV_ONLY=%d, chunk %d)\n",
                    catchup_kv_only, process_chunk_max);
        }

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();

        if (batch.token != nullptr) {
            free(batch.token);
            batch.token = nullptr;
        }
        llama_batch_free(batch);
    }

    // Appends the deferred rows of seq_id to `batch` (no logits) after removing any draft KV
    // from their first position on: the rows define the draft KV from there.
    bool add_deferred_rows(llama_seq_id seq_id) {
        auto & rows = defer_rows[seq_id];
        if (rows.empty()) {
            return true;
        }
        if (!llama_memory_seq_rm(llama_get_memory(params.ctx_dft), seq_id, rows.front().pos, -1)) {
            SPC_WRN("%s", "draft KV refuses a partial removal; MTP catch-up deferral disabled\n");
            defer_process = false;
            return false;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        for (size_t r = 0; r < rows.size(); ++r) {
            common_batch_add(batch, rows[r].token, rows[r].pos, { seq_id }, false);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                    defer_h[seq_id].data() + r * n_embd, row_bytes);
        }
        return true;
    }

    void clear_deferred(llama_seq_id seq_id) {
        defer_rows[seq_id].clear();
        defer_h[seq_id].clear();
        defer_last_n[seq_id] = 0;
    }

    // Drops the deferred rows of seq_id from position p0 on: a batch starting at p0 (a new
    // request, a checkpoint restore) defines the draft KV from there.
    void truncate_deferred(llama_seq_id seq_id, llama_pos p0) {
        auto & rows = defer_rows[seq_id];
        size_t keep = rows.size();
        while (keep > 0 && rows[keep - 1].pos >= p0) {
            keep--;
        }
        rows.resize(keep);
        defer_h[seq_id].resize(keep * n_embd);
        defer_last_n[seq_id] = std::min<int32_t>(defer_last_n[seq_id], (int32_t) keep);
    }

    // Decodes all deferred rows now (their own graph, logits on the last row like the plain
    // catch-up). Used before full-size batches and when rows pile up without a draft decode.
    bool flush_deferred() {
        common_batch_clear(batch);
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (!add_deferred_rows(seq_id)) {
                break;
            }
        }
        bool ok = true;
        if (batch.n_tokens > 0) {
            batch.logits[batch.n_tokens - 1] = catchup_kv_only == 0;
            const int32_t rc = llama_decode(params.ctx_dft, batch);
            if (rc != 0) {
                SPC_ERR("deferred MTP catch-up decode failed rc=%d\n", (int) rc);
                ok = false;
            }
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            clear_deferred(seq_id);
        }
        common_batch_clear(batch);
        return ok;
    }

    // Stashes the catch-up rows of a decode-sized target batch instead of decoding them.
    // Row k pairs token k with the target h of row k-1 (the seq's first row: pending_h).
    bool defer_batch(const llama_batch & batch_in, const float * h_tgt) {
        bool overflow = false;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            defer_last_n[seq_id] = 0;
            const int32_t beg = i_batch_beg[seq_id];
            if (beg < 0) {
                continue;
            }
            auto & rows = defer_rows[seq_id];
            auto & hs   = defer_h[seq_id];
            // a re-decode (checkpoint restore) replaces rows from its first position on
            truncate_deferred(seq_id, batch_in.pos[beg]);
            defer_last_n[seq_id] = 0;
            for (int32_t k = beg; k <= i_batch_end[seq_id]; ++k) {
                if (batch_in.seq_id[k][0] != seq_id) {
                    continue;
                }
                rows.push_back({ batch_in.token[k], batch_in.pos[k] });
                const float * h = k == beg ? pending_h[seq_id].data() : h_tgt + (size_t) (k - 1) * n_embd;
                hs.insert(hs.end(), h, h + n_embd);
                defer_last_n[seq_id]++;
            }
            overflow = overflow || (int32_t) rows.size() > defer_max;
        }
        // rows piled up without a draft decode: decode them now. Rejected rows among them stay
        // in the draft KV until the server trims it, as without deferral.
        return overflow ? flush_deferred() : true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (!defer_rows[seq_id].empty()) {
            pos_max = std::max(pos_max, defer_rows[seq_id].back().pos);
        }

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / logits=1 on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const llama_batch & batch_in) override {
        if (batch_in.n_tokens <= 0) {
            return true;
        }

        // TODO: how to make it work with vision tokens?
        if (batch_in.token == nullptr || batch_in.embd != nullptr) {
            return true;
        }

        const int32_t n_tokens = batch_in.n_tokens;

        // remember the frist and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                GGML_ASSERT(batch_in.n_seq_id[k] == 1);

                if (batch_in.seq_id[k][0] == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            // The draft batch is the decode-sized context. Prefill ubatches are larger.
            // Each chunk is one MTP decode with logits for its last row, so small
            // chunks re-read the MTP weights and the LM head often during prefill
            // (LLAMA_MTP_CATCHUP_KV_ONLY: no logits, only the MTP K/V is written).
            int32_t n_chunk_max = std::min(
                    (int32_t) llama_n_batch(ctx_dft),
                    (int32_t) llama_n_ubatch(ctx_dft));
            if (process_chunk_max > 0 && n_chunk_max > process_chunk_max) {
                n_chunk_max = process_chunk_max;
            }
            n_chunk_max = std::max(1, n_chunk_max);
            const float * h_tgt = llama_get_embeddings_nextn(ctx_tgt);
            if (h_tgt == nullptr) {
                SPC_ERR("target nextn embeddings missing for %d tokens\n", n_tokens);
                return false;
            }

            // LLAMA_MTP_DEFER_PROCESS: small batches wait for the next draft decode;
            // full-size batches first decode whatever still waits
            bool deferred = false;
            if (defer_process) {
                // rows left from an earlier request (or a re-decoded range) are superseded by
                // this batch; flushing them would put stale positions above its start
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        truncate_deferred(seq_id, batch_in.pos[i_batch_beg[seq_id]]);
                    }
                }
            }
            if (defer_process && n_tokens <= defer_max) {
                if (!defer_batch(batch_in, h_tgt)) {
                    return false;
                }
                deferred = true;
            } else if (defer_process) {
                if (!flush_deferred()) {
                    return false;
                }
            }

            // shift the tgt embeddings to the right by one position
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            auto set_h = [&](int idx, const float * h_row) {
                std::memcpy(batch.embd + (size_t) idx * n_embd, h_row, row_bytes);
            };

            auto * mem_dft = llama_get_memory(ctx_dft);
            bool ok = true;

            for (int32_t begin = 0; !deferred && begin < n_tokens && ok; begin += n_chunk_max) {
                const int32_t n = std::min(n_chunk_max, n_tokens - begin);
                common_batch_clear(batch);
                for (int32_t j = 0; j < n; ++j) {
                    const int k = begin + j;
                    common_batch_add(batch, batch_in.token[k], batch_in.pos[k], { batch_in.seq_id[k][0] }, j == n - 1 && catchup_kv_only == 0);
                }

                if (begin == 0) {
                    if (n > 1) {
                        std::memcpy(batch.embd + n_embd, h_tgt, row_bytes * (size_t) (n - 1));
                    }
                } else {
                    std::memcpy(batch.embd, h_tgt + (size_t) (begin - 1) * n_embd, row_bytes * (size_t) n);
                }

                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < begin || i_batch_beg[seq_id] >= begin + n) {
                        continue;
                    }
                    set_h(i_batch_beg[seq_id] - begin, pending_h[seq_id].data());
                }

                for (int head = 0; head < n_mtp_layers; ++head) {
                    if (chain_heads) {
                        // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                            int32_t local = -1;
                            for (int32_t j = 0; j < n; ++j) {
                                if (batch_in.seq_id[begin + j][0] == seq_id) {
                                    local = j;
                                    break;
                                }
                            }
                            if (local < 0) {
                                continue;
                            }
                            llama_memory_seq_rm(mem_dft, seq_id, batch.pos[local], -1);
                        }
                        llama_set_nextn_layer_offset(ctx_dft, head);
                    }

                    const int32_t rc = llama_decode(ctx_dft, batch);
                    if (rc != 0) {
                        SPC_ERR("llama_decode(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                                head, (int) rc, (int) batch_in.pos[begin]);
                        ok = false;
                        break;
                    }
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
            if (kv_hash && !deferred) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] < 0) {
                        continue;
                    }
                    std::vector<uint8_t> state(llama_state_seq_get_size(ctx_dft, seq_id));
                    const size_t n_state = llama_state_seq_get_data(ctx_dft, state.data(), state.size(), seq_id);
                    uint64_t h = 1469598103934665603ULL;
                    for (size_t i = 0; i < n_state; ++i) {
                        h = (h ^ state[i]) * 1099511628211ULL;
                    }
                    SPC_INF("MTP KV hash seq %d after pos %d: %016llx (%zu bytes)\n", (int) seq_id,
                            (int) batch_in.pos[i_batch_end[seq_id]], (unsigned long long) h, n_state);
                }
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            verify_h_rows[seq_id] = n_rows;
            verify_h[seq_id].resize((size_t) n_rows * n_embd);

            for (int32_t i = 0; i < n_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, i_batch_beg[seq_id] + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (n_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        common_batch_clear(batch);

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            // LLAMA_MTP_DEFER_PROCESS: the accepted catch-up rows go in front of the draft row
            if (defer_process) {
                auto & rows = defer_rows[seq_id];
                size_t keep = rows.size();
                while (keep > 0 && rows[keep - 1].pos >= dp.n_past) {
                    keep--;
                }
                rows.resize(keep);
                defer_h[seq_id].resize(keep * n_embd);
                add_deferred_rows(seq_id);
            }

            common_batch_add(batch, dp.id_last, dp.n_past, { seq_id }, true);
            std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, pending_h[seq_id].data(), row_bytes);

            i_last[seq_id] = batch.n_tokens - 1;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // rows of seqs that do not draft this round ride along in the same decode
        const bool defer_in_batch = defer_process && n_drafting > 0;
        if (defer_in_batch) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    add_deferred_rows(seq_id);
                }
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < n_past
            // (prompt + accepted prefix) - nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is n_past, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].n_past, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_decode(ctx_dft, batch);
            if (i == 0 && defer_in_batch) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    clear_deferred(seq_id);
                }
            }
            if (ret != 0) {
                SPC_ERR("llama_decode[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            common_batch_clear(batch);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                if (dp.smpl && dp.probs) {
                    dp.probs->emplace_back();
                    id = common_sampler_draw_draft(dp.smpl, *cur_p, dp.probs->back());
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);

                // LLAMA_SPEC_MTP_NEXT_P_MIN: a further draft token only after a confident one
                if (params.n_max <= (int) result.size() || cur_p->data[0].p < next_p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        common_batch_add(batch, tok, dp.n_past + t, { seq_id }, t == n_rows - 1);
                        std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd,
                                    chain_h[seq_id].data() + (size_t) t * n_embd, row_bytes);
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    common_batch_add(batch, id, dp.n_past, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                } else {
                    common_batch_add(batch, id, dp.n_past + i + 1, { seq_id }, true);
                    std::memcpy(batch.embd + (size_t) (batch.n_tokens - 1) * n_embd, h_row, row_bytes);
                }

                i_last[seq_id] = batch.n_tokens - 1;
            }

            if (batch.n_tokens == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);

        // deferred catch-up rows of rejected drafts never reach the draft KV
        if (defer_last_n[seq_id] > 0) {
            const int32_t n_drop = defer_last_n[seq_id] - std::min<int32_t>(n_accepted + 1, defer_last_n[seq_id]);
            auto & rows = defer_rows[seq_id];
            const size_t keep = rows.size() - std::min<size_t>(rows.size(), (size_t) n_drop);
            rows.resize(keep);
            defer_h[seq_id].resize(keep * n_embd);
            defer_last_n[seq_id] = 0;
        }
    }

    bool need_embd() const override {
        return false;
    }

    bool need_embd_nextn() const override {
        return true;
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    bool save_dynamic;
    bool save_static;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft,
            const std::string & path_static,
            const std::string & path_dynamic,
            bool save_dynamic,
            bool save_static)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq)
        , params(params.ngram_cache)
        , n_draft(n_draft)
        , save_dynamic(save_dynamic)
        , save_static(save_static)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                path_static.empty() ? "none" : path_static.c_str(),
                path_dynamic.empty() ? "none" : path_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!path_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(path_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (...) {
                SPC_ERR("failed to open static lookup cache: %s", path_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!path_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(path_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (...) {
                SPC_ERR("failed to open dynamic lookup cache: %s", path_dynamic.c_str());
                GGML_ABORT("Couldn't read dynamic lookup cache");
            }
        }
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        if (sinfo.cache_size < prompt.size() + 1) {
            llama_tokens tokens_new;
            tokens_new.reserve(prompt.size() + 1 - sinfo.cache_size);
            for (size_t j = sinfo.cache_size; j < prompt.size(); ++j) {
                tokens_new.push_back(prompt[j]);
            }
            tokens_new.push_back(dparams.id_last); // add the last token

            // Update context ngram cache with new dparams.prompt:
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    tokens_new, tokens_new.size(), false);
            sinfo.cache_size = prompt.size() + 1;
        }

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const llama_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }

    bool need_embd() const override {
        return false;
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static common_speculative_impl_ngram_cache create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq,
        const std::string & path_static,
        const std::string & path_dynamic) {
    uint16_t n_draft = 8; // TODO get from config?

    // TODO bool param in common/common.h to set save_static/save_dynamic?
    bool save_static = false;
    bool save_dynamic = false;

    common_speculative_impl_ngram_cache state(config.params, n_seq, n_draft, path_static, path_dynamic, save_static, save_dynamic);

    return state;
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:          return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:  return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:  return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:     return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:  return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:  return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:  return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:   return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:     return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:   return "ngram-cache";
        default:                                    return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch == "dflash") {
        const auto type = gguf_find_tensor(gguf_ctx.get(), "markov_w1.weight") >= 0
                        ? COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK
                        : gguf_find_tensor(gguf_ctx.get(), "selector_hidden.weight") >= 0
                        ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2
                        : COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
        SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n",
                common_speculative_type_to_str(type).c_str());
        return { type };
    }

    const int64_t n_layer_id = gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str());
    if (n_layer_id < 0 || gguf_get_kv_type(gguf_ctx.get(), n_layer_id) != GGUF_TYPE_UINT32) {
        return {};
    }

    const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), n_layer_id);
    if (block_count == 0) {
        return {};
    }

    const std::string nextn = "blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight";
    if (gguf_find_tensor(gguf_ctx.get(), nextn.c_str()) >= 0) {
        SPC_INF("%s", "auto-detected speculative type 'draft-mtp' from the draft model metadata\n");
        return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    }

    return {};
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    if (has_draft) {
        result.devices               = params_spec.devices;
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;

    const bool spec_mtp = std::find(
            params.speculative.types.begin(),
            params.speculative.types.end(),
            COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const bool spec_dflash = std::any_of(
            params.speculative.types.begin(),
            params.speculative.types.end(),
            common_speculative_type_is_dflash_family);

    if (spec_dflash || spec_mtp) {
        if (params.cmoe_n_batch_decode > 0 && params.cmoe_n_ubatch_decode > 0) {
            // Draft forwards are a few tokens. The target prefill ubatch must not size this context.
            const int64_t block_tokens = (int64_t) std::max(1, params.n_parallel) *
                    ((int64_t) std::max(0, params_spec.n_max) + 1);
            const int32_t n_batch_draft = (int32_t) std::min<int64_t>(
                    result.n_batch, std::max<int64_t>(params.cmoe_n_batch_decode, block_tokens));
            const int32_t n_ubatch_draft = (int32_t) std::min<int64_t>(
                    result.n_ubatch, std::max<int64_t>(params.cmoe_n_ubatch_decode, block_tokens));

            result.n_batch  = std::max(n_batch_draft, n_ubatch_draft);
            result.n_ubatch = n_ubatch_draft;
        }
    }

    if (spec_dflash) {
        const auto limits = common_speculative_get_draft_output_limits(
                result.n_batch, params.n_parallel, params_spec.n_max);
        result.n_outputs_max = limits.total;
        result.n_sampling_outputs_per_seq_max = limits.per_seq;
    } else {
        result.n_outputs_max = params.n_parallel;
        result.n_sampling_outputs_per_seq_max = 1;
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    const bool spec_dflash = std::any_of(params.speculative.types.begin(),
                                         params.speculative.types.end(),
                                         common_speculative_type_is_dflash_family);
    GGML_ASSERT(has_draft || spec_mtp);

    // params here is already the speculative/draft param view: cache_type_* is draft KV.
    if (params.cache_type_k == GGML_TYPE_TURBO4_K || params.cache_type_v == GGML_TYPE_TURBO4_K) {
        const bool mtp_only = spec_mtp &&
            std::all_of(params.speculative.types.begin(), params.speculative.types.end(), [](common_speculative_type type) {
                return type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || type == COMMON_SPECULATIVE_TYPE_NONE;
            });
        const bool dflash_only = spec_dflash &&
            std::all_of(params.speculative.types.begin(), params.speculative.types.end(), [](common_speculative_type type) {
                return common_speculative_type_is_dflash_family(type) || type == COMMON_SPECULATIVE_TYPE_NONE;
            });
        if (!turbo4_draft_experimental_enabled()) {
            LOG_ERR("%s: turbo4_k draft KV requires LLAMA_TURBO4_DRAFT_EXPERIMENTAL=1\n", __func__);
            return;
        }
        if (!mtp_only && !dflash_only) {
            LOG_ERR("%s: turbo4_k draft KV requires draft-mtp only or draft-dflash only\n", __func__);
            return;
        }
    }

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = llama_model_load_from_file(params.model.path.c_str(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

common_speculative_output_limits common_speculative_get_draft_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        bool has_draft_simple = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE));
        bool has_draft_eagle3 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3)) && params.draft.ctx_dft != nullptr;
        bool has_draft_mtp    = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_MTP))    && params.draft.ctx_dft != nullptr;
        bool has_draft_dflash = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dspark = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)) && params.draft.ctx_dft != nullptr;
        bool has_draft_dflash2 = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)) && params.draft.ctx_dft != nullptr;

        // draft-dflash runs a DFlash2 draft as DFlash2
        if (has_draft_dflash && common_speculative_dflash2_top_k(llama_get_model(params.draft.ctx_dft)) > 0) {
            has_draft_dflash  = false;
            has_draft_dflash2 = true;
        }

        bool has_ngram_cache   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_CACHE));
        bool has_ngram_simple  = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE));
        bool has_ngram_map_k   = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K));
        bool has_ngram_map_k4v = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V));
        bool has_ngram_mod     = (enabled_configs & (1u << COMMON_SPECULATIVE_TYPE_NGRAM_MOD));

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 12);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        if (has_ngram_simple) {
            // This implementation can guess a lot of tokens without any draft model.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, params));
        }
        if (has_ngram_map_k) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K, params));
        }
        if (has_ngram_map_k4v) {
            // This implementation can guess tokens with high acceptance rate but is more expensive.
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, params));
        }
        if (has_ngram_mod) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, params));
        }
        if (has_ngram_cache) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, params));
        }
        if (has_draft_simple) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, params));
        }
        if (has_draft_eagle3) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, params));
        }
        if (has_draft_mtp) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, params));
        }
        if (has_draft_dflash) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, params));
        }
        if (has_draft_dspark) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, params));
        }
        if (has_draft_dflash2) {
            configs.push_back(common_speculative_config(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, params));
        }
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(
                        config.params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram     = */ ngram_size_key,
                    /* .size_mgram     = */ mgram_size_value,
                    /* .search_window  = */ 0,
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                auto state = create_state_ngram_cache(
                        config, n_seq,
                        params.ngram_cache.lookup_cache_static,
                        params.ngram_cache.lookup_cache_dynamic);
                impls.push_back(std::make_unique<common_speculative_impl_ngram_cache>(state));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    auto * result = new common_speculative {
        /* .dparams   = */ common_speculative_draft_params_vec(n_seq),
        /* .impls     = */ std::move(impls),
        /* .impl_last = */ std::vector<common_speculative_impl *>(n_seq, nullptr)
    };

    return result;
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        // Per-generation accumulators so print_stats / get_perf describe this request.
        // (n_parallel > 1 shares one spec; timers are process-global for that case.)
        if (impl->gen_perf) {
            impl->n_call_begin   = 0;
            impl->n_call_draft   = 0;
            impl->n_call_process = 0;
            impl->n_call_accept  = 0;
            impl->n_gen_drafts   = 0;
            impl->n_acc_drafts   = 0;
            impl->n_gen_tokens   = 0;
            impl->n_acc_tokens   = 0;
            impl->n_acc_tokens_per_pos.clear();
            impl->t_begin_us   = 0;
            impl->t_draft_us   = 0;
            impl->t_process_us = 0;
            impl->t_accept_us  = 0;
            impl->t_draft_decode_us = 0;
            impl->t_draft_sample_us = 0;
            impl->t_ddtree_us       = 0;
            impl->n_draft_blocks    = 0;
            impl->n_draft_block_tok = 0;
            impl->n_draft_out_tok   = 0;
            impl->n_ddtree_builds   = 0;
            impl->n_ddtree_nodes    = 0;
            impl->n_process_combined   = 0;
            impl->n_process_standalone = 0;
        }

        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const llama_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_process_us, !impl->gen_perf);
        result = result && impl->process(batch);
        impl->n_call_process++;
    }

    return result;
}

bool common_speculative_process_tree_path(
        common_speculative * spec,
        const llama_batch & batch,
        const std::vector<int32_t> & rows) {
    if (spec == nullptr) {
        return true;
    }

    bool result = true;
    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_process_us, !impl->gen_perf);
        result = result && impl->process_tree_path(batch, rows);
        impl->n_call_process++;
    }
    return result;
}

bool common_speculative_need_embd(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd()) {
            return true;
        }
    }

    return false;
}

bool common_speculative_need_embd_nextn(common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->need_embd_nextn()) {
            return true;
        }
    }

    return false;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    GGML_ASSERT(impl);

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3)
                << impl->t_begin_us / 1000.0 << ", "
                << impl->t_draft_us / 1000.0 << ", "
                << impl->t_process_us / 1000.0 << ", "
                << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,draft,inject,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,p,a) = %4zu %6zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_process, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());

        // DFlash step breakdown: draft vs inject (process). Verify is timed on the server.
        if (common_speculative_type_is_dflash_family(impl->type) && impl->gen_perf &&
                (impl->n_call_draft > 0 || impl->n_call_process > 0)) {
            const double draft_ms   = impl->t_draft_us   / 1000.0;
            const double inject_ms  = impl->t_process_us / 1000.0;
            const double dec_ms     = impl->t_draft_decode_us / 1000.0;
            const double smp_ms     = impl->t_draft_sample_us / 1000.0;
            const double n_draft    = (double) std::max<size_t>(impl->n_call_draft, 1);
            const double n_proc     = (double) std::max<size_t>(impl->n_call_process, 1);
            const double n_blocks   = (double) std::max<size_t>(impl->n_draft_blocks, 1);
            const double mean_block = impl->n_draft_blocks > 0
                ? (double) impl->n_draft_block_tok / (double) impl->n_draft_blocks : 0.0;
            const double mean_out   = impl->n_draft_blocks > 0
                ? (double) impl->n_draft_out_tok / (double) impl->n_draft_blocks : 0.0;

            const double tree_ms = impl->t_ddtree_us / 1000.0;
            const double n_trees = (double) std::max<size_t>(impl->n_ddtree_builds, 1);
            const double mean_nodes = impl->n_ddtree_builds > 0
                ? (double) impl->n_ddtree_nodes / (double) impl->n_ddtree_builds : 0.0;

            SPC_INF(
                "dflash timing: draft=%7.1f ms (%5.2f ms/call, decode=%5.2f sample=%5.2f ddtree=%5.2f)  "
                "inject=%7.1f ms (%5.2f ms/call, combined=%zu standalone=%zu)  "
                "blocks=%zu mean_block_tok=%.2f mean_draft_out=%.2f\n",
                draft_ms, draft_ms / n_draft, dec_ms / n_blocks, smp_ms / n_blocks, tree_ms / n_trees,
                inject_ms, inject_ms / n_proc,
                impl->n_process_combined, impl->n_process_standalone,
                impl->n_draft_blocks, mean_block, mean_out);
            if (impl->n_ddtree_builds > 0) {
                SPC_DBG("dflash ddtree: builds=%zu mean_nodes=%.1f total_tree_ms=%.1f\n",
                        impl->n_ddtree_builds, mean_nodes, tree_ms);
            }
            SPC_INF("%s",
                "dflash timing note: with LLAMA_DFLASH_COMBINED=1, inject~=take+sync after target "
                "decode (fused K/V write is inside verify, timed on the server as verify_ms)\n");
        }
    }
}

bool common_speculative_get_perf(
        const common_speculative * spec,
        common_speculative_type type,
        common_speculative_perf & out) {
    out = {};
    if (spec == nullptr || spec->impls.empty()) {
        return false;
    }

    const common_speculative_impl * impl = nullptr;
    if (type == COMMON_SPECULATIVE_TYPE_NONE) {
        impl = spec->impls.front().get();
    } else {
        for (const auto & candidate : spec->impls) {
            if (candidate->type == type) {
                impl = candidate.get();
                break;
            }
        }
    }
    if (impl == nullptr) {
        return false;
    }

    out.type              = impl->type;
    out.n_call_draft      = impl->n_call_draft;
    out.n_call_process    = impl->n_call_process;
    out.t_draft_us        = impl->t_draft_us;
    out.t_process_us      = impl->t_process_us;
    out.t_draft_decode_us = impl->t_draft_decode_us;
    out.t_draft_sample_us = impl->t_draft_sample_us;
    out.t_ddtree_us       = impl->t_ddtree_us;
    out.n_draft_blocks    = impl->n_draft_blocks;
    out.n_draft_block_tok = impl->n_draft_block_tok;
    out.n_draft_out_tok   = impl->n_draft_out_tok;
    out.n_ddtree_builds   = impl->n_ddtree_builds;
    out.n_ddtree_nodes    = impl->n_ddtree_nodes;
    out.n_process_combined   = impl->n_process_combined;
    out.n_process_standalone = impl->n_process_standalone;
    return true;
}

bool common_speculative_get_tree(
        common_speculative * spec,
        llama_seq_id seq_id,
        const common_ddtree ** out_tree) {
    if (out_tree) {
        *out_tree = nullptr;
    }
    if (spec == nullptr || out_tree == nullptr) {
        return false;
    }
    for (auto & impl : spec->impls) {
        if (!common_speculative_type_is_dflash_family(impl->type)) {
            continue;
        }
        auto * dflash = dynamic_cast<common_speculative_impl_draft_dflash *>(impl.get());
        if (!dflash) {
            continue;
        }
        const common_ddtree * t = dflash->get_tree(seq_id);
        if (t) {
            *out_tree = t;
            return true;
        }
    }
    return false;
}
