#include "server-context.h"
#include "server-chat.h"
#include "server-common.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-schema.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "src/llama-ext.h"
#include "src/llama-expert-tier.h"
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "decision-engine.h"
#include "server-power.h"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <filesystem>
#include <utility>
#include <fstream>

#if defined(GGML_USE_CUDA) && __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define SERVER_CONTEXT_HAS_NVTX 1
#else
#define SERVER_CONTEXT_HAS_NVTX 0
#endif

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

using json = nlohmann::ordered_json;

constexpr int HTTP_POLLING_SECONDS = 1;

// Lucebox-style single-batch tree-attention verify (env LLAMA_DFLASH_TREE_VERIFY=1).
// Requires DDTree draft (LLAMA_DFLASH_DDTREE=1) and hybrid tree GDN/SSM + KQ mask.
static bool llama_dflash_tree_verify_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_DFLASH_TREE_VERIFY");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

static bool llama_dflash_tree_direct_commit_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_DFLASH_TREE_DIRECT_COMMIT");
        return value != nullptr && value[0] != '\0' && value[0] != '0';
    }();
    return enabled;
}

static bool server_nsys_trace_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_NSYS_TRACE");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    return enabled;
}

struct server_nsys_range {
    bool active;

    explicit server_nsys_range(const char * name) : active(name != nullptr && server_nsys_trace_enabled()) {
#if SERVER_CONTEXT_HAS_NVTX
        if (active) {
            nvtxRangePushA(name);
        }
#else
        (void) name;
        active = false;
#endif
    }

    ~server_nsys_range() {
#if SERVER_CONTEXT_HAS_NVTX
        if (active) {
            nvtxRangePop();
        }
#endif
    }
};

// Side context for POST /v1/decision. It does not share sequences with the chat slots,
// so n_seq_max on the chat context stays at n_parallel.
static llama_context_params decision_context_params(const common_params & params, bool offload_kqv) {
    llama_context_params cparams = llama_context_default_params();
    const uint32_t n_seq = (uint32_t) params.n_seq_decision;
    const uint32_t n_batch = 256;
    cparams.n_ctx = 8192;
    if (params.n_ctx > 0 && (uint32_t) params.n_ctx < cparams.n_ctx) {
        cparams.n_ctx = (uint32_t) params.n_ctx;
    }
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    cparams.n_seq_max = n_seq;
    cparams.n_outputs_max = n_seq;
    cparams.n_rs_seq = 0;
    cparams.n_threads = params.cpuparams.n_threads;
    cparams.n_threads_batch = params.cpuparams_batch.n_threads == -1 ?
            params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.flash_attn_type = params.flash_attn_type;
    cparams.type_k = params.cache_type_k;
    cparams.type_v = params.cache_type_v;
    cparams.offload_kqv = offload_kqv && !params.no_kv_offload;
    if (!cparams.offload_kqv) {
        if (cparams.type_k == GGML_TYPE_TURBO4_K) {
            cparams.type_k = GGML_TYPE_Q8_0;
        }
        if (cparams.type_v == GGML_TYPE_TURBO4_K) {
            cparams.type_v = GGML_TYPE_Q8_0;
        }
    }
    cparams.op_offload = !params.no_op_offload;
    cparams.kv_unified = true;
    cparams.swa_full = params.swa_full;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base = params.rope_freq_base;
    cparams.rope_freq_scale = params.rope_freq_scale;
    cparams.yarn_ext_factor = params.yarn_ext_factor;
    cparams.yarn_attn_factor = params.yarn_attn_factor;
    cparams.yarn_beta_fast = params.yarn_beta_fast;
    cparams.yarn_beta_slow = params.yarn_beta_slow;
    cparams.yarn_orig_ctx = params.yarn_orig_ctx;
    cparams.embeddings = false;
    cparams.no_perf = true;
    return cparams;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    int32_t n_draft = common_speculative_n_max(&params.speculative);

    // Tree-attention verify packs root plus up to BUDGET tree nodes, all with logits.
    // Size backend-sampling / output buffers for the full tree batch.
    if (llama_dflash_tree_verify_enabled()) {
        int32_t budget = 12;
        if (const char * v = std::getenv("LLAMA_DFLASH_DDTREE_BUDGET")) {
            budget = std::max(1, std::atoi(v));
        }
        // root + budget nodes
        n_draft = std::max(n_draft, budget);
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, n_draft);

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    llama_batch batch;
    bool batch_rendered = false;

    struct token {
        int32_t id_slot;
        llama_token token;
        llama_pos pos;
        bool output;
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    server_batch() {
        batch.token = nullptr; // sentinel: uninitialized batch
    }

    ~server_batch() {
        if (batch.token != nullptr) {
            llama_batch_free(batch);
        }
    }

    void init(int32_t n_tokens_alloc) {
        this->n_tokens_alloc = n_tokens_alloc;
        batch = llama_batch_init(n_tokens_alloc, 0, 1);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output) {
        GGML_ASSERT(batch.token != nullptr);
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, pos, output });
        return true;
    }

    void clear() {
        tokens.clear();
        common_batch_clear(batch);
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
        batch_rendered    = false;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void render() {
        GGML_ASSERT(batch.token != nullptr);
        common_batch_clear(batch);
        for (int32_t i = 0; i < size(); i++) {
            const auto & t = tokens[i];
            common_batch_add(batch, t.token, t.pos, { t.id_slot }, t.output);
        }
        batch_rendered = true;
    }

    llama_batch get_view(int32_t off, int32_t n_tokens) const {
        GGML_ASSERT(batch.token != nullptr);
        GGML_ASSERT(batch_rendered);
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        llama_batch view = {
            n_tokens,
            batch.token    + off,
            nullptr,
            batch.pos      + off,
            batch.n_seq_id + off,
            batch.seq_id   + off,
            batch.logits   + off,
        };

        return view;
    }
};

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;
    std::vector<std::vector<llama_token_data>> spec_draft_probs; // see common_speculative_draft_params
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    // True tree-attention verify (single batch, ancestor mask + GDN parent_ids).
    bool                  spec_tree_verify = false;
    common_ddtree         spec_tree;
    common_prompt_checkpoint spec_ckpt;
    // When GDN cannot roll back the target, keep DFlash KV up to this pos.
    llama_pos spec_dft_rm_pos = -1;

    // TODO: move members that belong to the task (such as `generated_text`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx       = 0;  // context size per slot
    int32_t n_keep      = 0;
    int32_t n_decoded   = 0;
    int32_t n_remaining = -1;
    int32_t i_batch     = -1;

    int32_t n_prompt_tokens_cache     = 0;
    int32_t n_prompt_tokens_processed = 0;

    size_t last_nl_pos = 0;

    std::string  generated_text;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        if (ctx_dft) {
            llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens,
            uint32_t n_rs, bool keep_lcp_without_ckpt) {
        bool res = prompt_cache.load(prompt, tokens, ctx_tgt, ctx_dft, id, n_rs, keep_lcp_without_ckpt);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        common_context_seq_rm(ctx_tgt, id, -1, -1);
        if (ctx_dft) {
            common_context_seq_rm(ctx_dft, id, -1, -1);
        }

        prompt.clear();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;
    bool backend_sampling = false;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // stats
    size_t n_sent_text = 0; // number of sent text character

    // TODO @ngxson : move all metrics to a sub-struct for clarity
    int64_t t_start_process_prompt;
    int64_t t_start_generation;
    int64_t t_print_last = 0;
    int32_t n_decoded_last = 0;

    double t_prompt_processing = 0.0; // ms
    double t_token_generation = 0.0;  // ms

    std::function<void(int /* id_slot */)> callback_on_release;

    // Speculative decoding stats
    int32_t n_draft_total = 0;      // Total draft tokens generated
    int32_t n_draft_accepted = 0;   // Draft tokens actually accepted
    int32_t n_draft_verif_steps = 0; // Total draft token verification steps by the target model
    int32_t n_tree_nodes_verified = 0;
    int32_t n_tree_direct_commits = 0;
    std::vector<int32_t> n_accepted_per_pos; // Accepted tokens per draft position

    // Generation-phase target verify wall time (us). Accumulated around llama_decode
    // when this slot is generating. Does not include process()/inject by itself.
    int64_t t_verify_us = 0;
    int32_t n_verify_calls = 0;

    int32_t spec_adaptive_max = 0;
    int32_t spec_adaptive_cap = 0;
    int32_t spec_adaptive_best = 0;
    int32_t spec_adaptive_stage = 0;
    int32_t spec_adaptive_start_n = 0;
    int64_t spec_adaptive_start_us = 0;
    double spec_adaptive_high_us = 0.0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        n_prompt_tokens_cache = 0;

        last_nl_pos    = 0;
        generated_text = "";
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_i_batch.clear();
            spec_tree_verify = false;
            spec_tree = {};
            spec_ckpt.clear();
            spec_dft_rm_pos = -1;
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        // clear speculative decoding stats
        n_draft_total = 0;
        n_draft_accepted = 0;
        n_draft_verif_steps = 0;
        n_tree_nodes_verified = 0;
        n_tree_direct_commits = 0;
        n_accepted_per_pos.clear();
        t_verify_us = 0;
        n_verify_calls = 0;
        spec_adaptive_cap = spec_adaptive_best = spec_adaptive_max;
        spec_adaptive_stage = 0;
        spec_adaptive_start_n = 0;
        spec_adaptive_start_us = 0;
        spec_adaptive_high_us = 0.0;

        task_prev = std::move(task);
        task.reset();

        llama_set_sampler(ctx_tgt, id, nullptr);
        backend_sampling = false;

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;
        std::vector<llama_token> text_tokens;
        text_tokens.reserve(prompt.tokens.size());

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                text_tokens.push_back(id);
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        // Full prompt so a follow-up that already ends inside <think> still
        // gets a fresh budget; accept() would spend it on the previous block.
        common_sampler_prime_reasoning_budget(smpl.get(), text_tokens.data(), text_tokens.size());

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd() || (spec && common_speculative_need_embd(spec));
    }

    bool need_embd_nextn() const {
        GGML_ASSERT(task);
        return spec && common_speculative_need_embd_nextn(spec);
    }

    // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
    // also we cannot split if the pooling would require any past tokens
    // (MTP supports splitting — uses task->need_embd() not need_embd())
    bool can_split() const {
        GGML_ASSERT(task);

        return
            !task->need_embd() ||
            (llama_get_memory(ctx_tgt) && llama_pooling_type(ctx_tgt) == LLAMA_POOLING_TYPE_LAST);
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        return task->type == other_slot.task->type && are_lora_equal(lora, other_slot.lora);
    }

    bool has_budget(const common_params & global_params) {
        GGML_ASSERT(task);

        if (task->params.n_predict == -1 && global_params.n_predict == -1) {
            return true; // limitless
        }

        n_remaining = -1;

        if (task->params.n_predict != -1) {
            n_remaining = task->params.n_predict - n_decoded;
        } else if (global_params.n_predict != -1) {
            n_remaining = global_params.n_predict - n_decoded;
        }

        return n_remaining > 0; // no budget
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    void update_dflash_adaptive() {
        const int64_t now = ggml_time_us();
        if (spec_adaptive_start_us == 0) {
            spec_adaptive_cap = spec_adaptive_max;
            spec_adaptive_stage = 0;
            spec_adaptive_start_us = now;
            spec_adaptive_start_n = n_decoded;
            return;
        }

        // Sample at the next draft boundary, including rollback and empty-draft steps.
        const int32_t n_tokens = n_decoded - spec_adaptive_start_n;
        const int32_t window = spec_adaptive_stage == 2 ? 256 : 32;
        if (n_tokens < window) {
            return;
        }

        const double us_per_token = double(now - spec_adaptive_start_us) / n_tokens;
        if (spec_adaptive_stage == 0) {
            spec_adaptive_high_us = us_per_token;
            spec_adaptive_cap = 2;
            spec_adaptive_stage = 1;
        } else if (spec_adaptive_stage == 1) {
            if (spec_adaptive_best == spec_adaptive_max && us_per_token < 0.95 * spec_adaptive_high_us) {
                spec_adaptive_best = 2;
            } else if (spec_adaptive_best == 2 && spec_adaptive_high_us < 0.95 * us_per_token) {
                spec_adaptive_best = spec_adaptive_max;
            }
            spec_adaptive_cap = spec_adaptive_best;
            spec_adaptive_stage = 2;
            SLT_INF(*this, "adaptive DFlash: cap %d = %.2f ms/tok, cap 2 = %.2f ms/tok, selected %d\n",
                    spec_adaptive_max, spec_adaptive_high_us / 1000.0, us_per_token / 1000.0, spec_adaptive_cap);
        } else {
            spec_adaptive_cap = spec_adaptive_max;
            spec_adaptive_stage = 0;
        }
        spec_adaptive_start_us = now;
        spec_adaptive_start_n = n_decoded;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        if (spec_tree_verify && spec_tree.n_nodes > 0) {
            // Lucebox-style tree batch: flat depth order [root, node1..nodeN].
            // Positions follow depth, while parent IDs and visibility use flat indices.
            SLT_DBG(*this, "generate_tree: id=%d, n_nodes=%d, pos_next=%d\n",
                    sampled, spec_tree.n_nodes, prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());
            GGML_ASSERT((int) spec_tree.parents.size() == 1 + spec_tree.n_nodes);
            GGML_ASSERT((int) spec_tree.token_ids.size() == spec_tree.n_nodes);

            const llama_pos pos0 = prompt.tokens.pos_next();
            const auto positions = common_ddtree_positions(spec_tree, pos0);
            GGML_ASSERT((int) positions.size() == 1 + spec_tree.n_nodes);

            // Root (sampled)
            spec_i_batch.push_back(batch.size());
            add_ok &= batch.add(id, sampled, positions[0], true);

            // Tree nodes in stable depth order.
            for (int i = 0; i < spec_tree.n_nodes; i++) {
                spec_i_batch.push_back(batch.size());
                add_ok &= batch.add(this->id, spec_tree.token_ids[i], positions[(size_t) i + 1], true);
            }

            // Optimistic prompt insert for size bookkeeping (rolled back after follow).
            prompt.tokens.push_back(sampled);
            for (int i = 0; i < spec_tree.n_nodes; i++) {
                prompt.tokens.push_back(spec_tree.token_ids[i]);
            }
            // Keep spec_draft = all tree node tokens for n_draft accounting.
            spec_draft.assign(spec_tree.token_ids.begin(), spec_tree.token_ids.end());
        } else if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true);

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);

            prompt.tokens.push_back(sampled);
        } else {
            // Chain verification.
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true);
            }

            prompt.tokens.push_back(sampled);
            prompt.tokens.insert(spec_draft);
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");
    }

    void release() {
        if (is_processing()) {
            GGML_ASSERT(task);

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used        =  ggml_time_us();
            t_token_generation = (ggml_time_us() - t_start_generation) / 1e3;

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            if (task->is_child()) {
                prompt_clear();
            }

            reset();

            llama_expert_tier::request_end();
            callback_on_release(id);
        }
    }

    result_timings get_timings() const {
        result_timings timings;
        timings.cache_n = n_prompt_tokens_cache;

        timings.prompt_n            = n_prompt_tokens_processed;
        timings.prompt_ms           = t_prompt_processing;
        timings.prompt_per_token_ms = t_prompt_processing / n_prompt_tokens_processed;
        timings.prompt_per_second   = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        timings.predicted_n            = n_decoded;
        timings.predicted_ms           = t_token_generation;
        timings.predicted_per_token_ms = t_token_generation / n_decoded;
        timings.predicted_per_second   = 1e3 / t_token_generation * n_decoded;

        // Add speculative metrics
        if (n_draft_total > 0) {
            timings.draft_n          = n_draft_total;
            timings.draft_n_accepted = n_draft_accepted;
            timings.draft_tree_nodes = n_tree_nodes_verified;
        }

        if (n_verify_calls > 0) {
            timings.verify_ms      = t_verify_us / 1000.0;
            timings.n_verify_calls = n_verify_calls;
        }

        if (spec) {
            common_speculative_perf perf;
            const bool have_perf =
                common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, perf) ||
                common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, perf) ||
                common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, perf) ||
                common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_NONE, perf);
            if (have_perf) {
                timings.draft_ms             = perf.t_draft_us / 1000.0;
                timings.inject_ms            = perf.t_process_us / 1000.0;
                timings.draft_decode_ms      = perf.t_draft_decode_us / 1000.0;
                timings.draft_sample_ms      = perf.t_draft_sample_us / 1000.0;
                timings.n_draft_calls        = (int32_t) perf.n_call_draft;
                timings.n_inject_calls       = (int32_t) perf.n_call_process;
                timings.n_process_combined   = (int32_t) perf.n_process_combined;
                timings.n_process_standalone = (int32_t) perf.n_process_standalone;
            }
        }

        return timings;
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (n_decoded < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = 1e3 / (t_token_generation)   * (n_decoded);
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (n_decoded - n_decoded_last);

        t_print_last = t_now;
        n_decoded_last = n_decoded;

        SLT_INF(*this, "n_decoded = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", n_decoded, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;
        const double f_progress = (float) prompt.n_tokens() / task->n_tokens();

        if (t_prompt_processing < 3000.0) {
            return;
        }

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                n_prompt_tokens_processed, f_progress, t_prompt_processing / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt        =       t_prompt_processing / n_prompt_tokens_processed;
        const double n_prompt_second = 1e3 / t_prompt_processing * n_prompt_tokens_processed;

        const double t_gen        =       t_token_generation / n_decoded;
        const double n_gen_second = 1e3 / t_token_generation * n_decoded;

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_processing, n_prompt_tokens_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_token_generation, n_decoded, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_processing + t_token_generation, n_prompt_tokens_processed + n_decoded);

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            if (n_tree_nodes_verified > 0) {
                SLT_INF(*this, "tree nodes verified = %10d\n", n_tree_nodes_verified);
                SLT_INF(*this, "tree direct commits = %10d\n", n_tree_direct_commits);
            }
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        if (n_verify_calls > 0 || n_draft_total > 0) {
            const double verify_ms = t_verify_us / 1000.0;
            const double n_ver     = (double) std::max(n_verify_calls, 1);
            SLT_INF(*this,
                    "spec verify time = %10.2f ms / %5d calls (%8.2f ms per verify step)\n",
                    verify_ms, n_verify_calls, verify_ms / n_ver);

            common_speculative_perf perf;
            if (spec && (common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK, perf) ||
                         common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2, perf) ||
                         common_speculative_get_perf(spec, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, perf))) {
                const double draft_ms  = perf.t_draft_us / 1000.0;
                const double inject_ms = perf.t_process_us / 1000.0;
                const double n_d       = (double) std::max<size_t>(perf.n_call_draft, 1);
                const double n_i       = (double) std::max<size_t>(perf.n_call_process, 1);
                const double step_ms   = (draft_ms / n_d) + (verify_ms / n_ver) + (inject_ms / n_i);
                SLT_INF(*this,
                        "spec phase ms/step ~= draft %5.2f + verify %5.2f + inject %5.2f = %5.2f  "
                        "(combined_inject=%zu standalone_inject=%zu)\n",
                        draft_ms / n_d, verify_ms / n_ver, inject_ms / n_i, step_ms,
                        perf.n_process_combined, perf.n_process_standalone);
            }

            llama_dflash_verify_timers vt {};
            if (llama_dflash_get_verify_timers(ctx_tgt, &vt) && vt.n_process_ubatch > 0) {
                const double n_pu = (double) std::max(vt.n_process_ubatch, 1);
                const double n_rb = (double) std::max(vt.n_graph_rebuild, 1);
                SLT_INF(*this,
                        "spec verify host = begin_batch %5.2f ms/call  process_ubatch %5.2f ms/call  "
                        "rebuild %5.2f ms/rebuild  reuse/rebuild = %d/%d\n",
                        vt.begin_batch_ms / std::max(vt.n_begin_batch, 1),
                        vt.process_ubatch_ms / n_pu,
                        vt.graph_rebuild_ms / n_rb,
                        vt.n_graph_reuse, vt.n_graph_rebuild);
            }
        }

        common_speculative_print_stats(spec);
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = n_prompt_tokens_processed;
            res["n_prompt_tokens_cache"]     = n_prompt_tokens_cache;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = {
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining},
                    {"n_decoded",      n_decoded},
                }
            };

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated_text.empty() ? debug_generated_text : generated_text;
            }
        }

        return res;
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        common_context_seq_rm(ctx_tgt, other.id,     -1, -1);
        common_context_seq_cp(ctx_tgt, id, other.id, -1, -1);

        if (ctx_dft) {
            common_context_seq_rm(ctx_dft, other.id,     -1, -1);
            common_context_seq_cp(ctx_dft, id, other.id, -1, -1);
        }

        other.n_decoded   = n_decoded;
        other.n_remaining = n_remaining;
        other.i_batch     = i_batch;

        other.t_start_process_prompt    = t_start_process_prompt;
        other.t_prompt_processing       = t_prompt_processing;
        other.n_prompt_tokens_cache     = n_prompt_tokens_cache;
        other.n_prompt_tokens_processed = n_prompt_tokens_processed;

        other.prompt = prompt.clone();
        other.init_sampler();
    }

    // returns 0 on success
    // caller need to update prompt.tokens after a successful call to keep track of the processing progress
    int process_mtmd_chunk(size_t idx, size_t & n_tokens_out) {
        GGML_ASSERT(mctx);
        const auto & input_tokens = task->tokens;
        const auto & chunk = input_tokens.find_chunk(idx);
        int32_t res = 0;

        auto try_decode = [&]() -> int32_t {
            if (mbatch) {
                float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
                if (embd) {
                    void * cb_data = spec;
                    static auto cb = [](llama_batch batch, void * user_data) {
                        common_speculative * spec = static_cast<common_speculative *>(user_data);
                        if (!common_speculative_process(spec, batch)) {
                            return 1;
                        }
                        return 0;
                    };

                    llama_pos new_n_past; // unused for now
                    res = mtmd_helper_decode_image_chunk(
                        mctx,
                        ctx_tgt,
                        chunk.get(),
                        embd,
                        prompt.tokens.pos_next(),
                        id,
                        llama_n_batch(ctx_tgt),
                        &new_n_past,
                        cb,
                        cb_data
                    );
                    if (res != 0) {
                        SLT_ERR(*this, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                        return -1;
                    }
                    n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                    return 0; // success
                }
            }
            return 1; // (non-error) need to create & encode batch
        };

        // if the batch is already exist, try searching & encode
        res = try_decode();
        if (res == 0) {
            return 0;
        }
        if (res < 0) {
            // fatal error
            return res;
        }

        // otherwise, the batch is either uninitialized or is used up
        // we need to create & encode a new batch
        mbatch.reset(mtmd_batch_init(mctx));
        res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
        GGML_ASSERT(res == 0); // we should never have an empty batch

        // try batching as much as possible
        int n_added = 1;
        size_t idx_cur = idx;
        while (res == 0) {
            auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
            if (next_chunk == nullptr) {
                break;
            }
            res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
            n_added += (res == 0 ? 1 : 0);
            idx_cur = next_idx;
            SLT_DBG(*this, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
            // if res != 0, batch is full or chunk is not compatible -> this loop breaks
        }

        // TODO @ngxson : move this log line to debug when it become more stable
        SLT_TRC(*this, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

        const int64_t t_encode_start = ggml_time_us();
        res = mtmd_batch_encode(mbatch.get());
        if (res != 0) {
            SLT_ERR(*this, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
            return -1;
        }
        SLT_INF(*this, "media encode: %d chunk(s), first chunk %d tokens, %.1f ms\n", n_added,
                (int) mtmd_input_chunk_get_n_tokens(chunk.get()), (ggml_time_us() - t_encode_start) / 1000.0);

        return try_decode();
    }
};

//
// server_metrics
//

struct server_metrics {
    int64_t t_start = 0;

    uint64_t n_prompt_tokens_processed_total = 0;
    uint64_t t_prompt_processing_total       = 0;
    uint64_t n_tokens_predicted_total        = 0;
    uint64_t t_tokens_generation_total       = 0;

    uint64_t n_tokens_max = 0;

    uint64_t n_prompt_tokens_processed = 0;
    uint64_t t_prompt_processing       = 0;

    uint64_t n_tokens_predicted  = 0;
    uint64_t t_tokens_generation = 0;

    uint64_t n_decode_total     = 0;
    uint64_t n_busy_slots_total = 0;

    void init() {
        t_start = ggml_time_us();
    }

    void on_prompt_eval(const server_slot & slot) {
        n_prompt_tokens_processed_total += slot.n_prompt_tokens_processed;
        n_prompt_tokens_processed       += slot.n_prompt_tokens_processed;
        t_prompt_processing             += slot.t_prompt_processing;
        t_prompt_processing_total       += slot.t_prompt_processing;

        n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
    }

    void on_prediction(const server_slot & slot) {
        n_tokens_predicted_total   += slot.n_decoded;
        n_tokens_predicted         += slot.n_decoded;
        t_tokens_generation        += slot.t_token_generation;
        t_tokens_generation_total  += slot.t_token_generation;
    }

    void on_decoded(const std::vector<server_slot> & slots) {
        n_decode_total++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                n_busy_slots_total++;
            }
            n_tokens_max = std::max(n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }
    }

    void reset_bucket() {
        n_prompt_tokens_processed = 0;
        t_prompt_processing       = 0;
        n_tokens_predicted        = 0;
        t_tokens_generation       = 0;
    }
};


//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    const llama_vocab * vocab = nullptr;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;
    std::unique_ptr<llama_decision::engine> decision_engine; // bound to ctx_decision
    llama_context * ctx_decision = nullptr; // separate from the chat context; freed before the model

    std::unique_ptr<server_power> power;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    bool ctx_tgt_is_hybrid = false;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    bool cmoe_phase_batching = false;
    bool cmoe_phase_prefill  = false;
    // Set after a prefill OOM whose tokens could not be rolled back.
    // The rest of that request stays on the decode ubatch.
    bool cmoe_prefill_oom    = false;
    bool cmoe_restart_prompt = false;
    // LLAMA_CMOE_PREFILL_STEPDOWN (default 1): a prefill ubatch that does not
    // fit is halved down to the decode ubatch before decode takes over.
    // cmoe_prefill_cap keeps the size that fit until the slots go idle, so
    // later batches do not retry a reserve that failed (-1 = decode only).
    bool    cmoe_prefill_stepdown = true;
    int32_t cmoe_prefill_cap      = 0;
    int32_t cmoe_prefill_batch  = 0;
    int32_t cmoe_prefill_ubatch = 0;
    int32_t cmoe_decode_batch   = 0;
    int32_t cmoe_decode_ubatch  = 0;
    int32_t cmoe_active_batch   = 0;
    int32_t cmoe_active_ubatch  = 0;

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;
    int slots_debug = 0;
    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    json json_ui_settings = json::object();

    // Necessary similarity of prompt for slot selection
    float slot_prompt_similarity = 0.0f;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void configure_cmoe_phase_batching() {
        cmoe_phase_batching = false;
        cmoe_phase_prefill = false;
        cmoe_active_batch = (int32_t) llama_n_batch(ctx_tgt);
        cmoe_active_ubatch = (int32_t) llama_n_ubatch(ctx_tgt);

        if (params_base.cmoe_n_batch_prefill == 0) {
            return;
        }

        if (params_base.n_parallel != 1) {
            SRV_WRN("%s", "cmoe phase batching disabled: only -np 1 is supported by the experimental MVP\n");
            return;
        }

        if (const char * v = std::getenv("LLAMA_CMOE_PREFILL_STEPDOWN"); v && *v) {
            cmoe_prefill_stepdown = std::atoi(v) != 0;
        }
        cmoe_prefill_cap = 0;

        cmoe_prefill_batch  = params_base.cmoe_n_batch_prefill;
        cmoe_prefill_ubatch = params_base.cmoe_n_ubatch_prefill;
        cmoe_decode_batch   = params_base.cmoe_n_batch_decode;
        cmoe_decode_ubatch  = params_base.cmoe_n_ubatch_decode;

        const int32_t max_batch  = (int32_t) llama_n_batch(ctx_tgt);
        const int32_t max_ubatch = (int32_t) llama_n_ubatch(ctx_tgt);
        auto clamp_phase = [&](const char * name, int32_t & batch, int32_t & ubatch) {
            if (batch > max_batch) {
                SRV_WRN("clamping cmoe %s batch from %d to %d (context reserve)\n",
                        name, batch, max_batch);
                batch = max_batch;
            }
            if (ubatch > max_ubatch) {
                SRV_WRN("clamping cmoe %s ubatch from %d to %d (context reserve)\n",
                        name, ubatch, max_ubatch);
                ubatch = max_ubatch;
            }
            if (batch > ubatch) {
                batch = ubatch;
            }
        };
        clamp_phase("prefill", cmoe_prefill_batch, cmoe_prefill_ubatch);
        clamp_phase("decode", cmoe_decode_batch, cmoe_decode_ubatch);
        if (cmoe_prefill_batch <= 0 || cmoe_prefill_ubatch <= 0 ||
                cmoe_decode_batch <= 0 || cmoe_decode_ubatch <= 0) {
            SRV_WRN("%s", "cmoe phase batching disabled: invalid phase limit after clamp\n");
            return;
        }

        cmoe_phase_batching = true;
        SRV_INF("cmoe phase batching enabled: prefill=%d/%d decode=%d/%d reserve=%d/%d stepdown=%d\n",
                cmoe_prefill_batch, cmoe_prefill_ubatch,
                cmoe_decode_batch, cmoe_decode_ubatch,
                max_batch, max_ubatch, cmoe_prefill_stepdown ? 1 : 0);
    }

    void set_cmoe_batch_phase(bool prefill) {
        if (!cmoe_phase_batching) {
            cmoe_active_batch = (int32_t) llama_n_batch(ctx_tgt);
            cmoe_active_ubatch = (int32_t) llama_n_ubatch(ctx_tgt);
            return;
        }

        if (prefill && cmoe_prefill_cap < 0) {
            prefill = false;
        }
        int32_t batch = prefill ? cmoe_prefill_batch : cmoe_decode_batch;
        int32_t ubatch = prefill ? cmoe_prefill_ubatch : cmoe_decode_ubatch;
        if (prefill && cmoe_prefill_cap > 0 && cmoe_prefill_cap < ubatch) {
            ubatch = cmoe_prefill_cap;
            batch = std::min(batch, ubatch);
        }
        const bool cap_draft_ubatch = ctx_dft && (
                std::any_of(params_base.speculative.types.begin(),
                        params_base.speculative.types.end(),
                        common_speculative_type_is_dflash_family) ||
                std::find(params_base.speculative.types.begin(),
                        params_base.speculative.types.end(),
                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end());
        auto activate = [&](int32_t u) {
            const uint32_t draft_u = cap_draft_ubatch ?
                    std::min<uint32_t>(u, llama_n_ubatch(ctx_dft)) : (uint32_t) u;
            return llama_set_runtime_ubatch(ctx_tgt, (uint32_t) u) &&
                    (!ctx_dft || llama_set_runtime_ubatch(ctx_dft, draft_u));
        };
        bool ok = activate(ubatch);
        if (!ok && prefill && cmoe_prefill_stepdown) {
            const int32_t want = ubatch;
            for (int32_t u = ubatch / 2; u > cmoe_decode_ubatch; u /= 2) {
                if (activate(u)) {
                    SRV_WRN("cmoe prefill %d/%d failed to reserve; stepping down to %d\n",
                            batch, want, u);
                    ubatch = u;
                    batch = std::min(batch, u);
                    ok = true;
                    break;
                }
            }
        }
        if (prefill && cmoe_prefill_stepdown) {
            // ubatch fit (maybe after the step down) or nothing above decode did
            cmoe_prefill_cap = ok ? ubatch : -1;
        }
        if (!ok) {
            if (prefill && cmoe_decode_ubatch > 0) {
                SRV_WRN("cmoe prefill %d/%d failed to reserve; falling back to decode %d/%d\n",
                        batch, ubatch, cmoe_decode_batch, cmoe_decode_ubatch);
                prefill = false;
                batch = cmoe_decode_batch;
                ubatch = cmoe_decode_ubatch;
                if (!activate(ubatch)) {
                    throw std::runtime_error(string_format(
                            "failed to activate cmoe decode batch %d/%d after prefill reserve OOM",
                            batch, ubatch));
                }
            } else {
                throw std::runtime_error(string_format(
                        "failed to activate cmoe %s batch %d/%d",
                        prefill ? "prefill" : "decode", batch, ubatch));
            }
        }

        if (prefill != cmoe_phase_prefill ||
                batch != cmoe_active_batch || ubatch != cmoe_active_ubatch) {
            SRV_INF("cmoe phase switch: %s batch=%d/%d\n",
                    prefill ? "prefill" : "decode", batch, ubatch);
        }

        cmoe_phase_prefill = prefill;
        cmoe_active_batch = batch;
        cmoe_active_ubatch = ubatch;
    }

    int32_t slot_prefix_checkpoint_tokens(const server_slot & slot, int32_t n_lcp) const {
        std::vector<int64_t> n_tokens;
        n_tokens.reserve(slot.prompt.checkpoints.size());
        for (const auto & cur : slot.prompt.checkpoints) {
            n_tokens.push_back(cur.n_tokens);
        }
        return common_prefix_checkpoint_tokens(n_tokens, n_lcp);
    }

    const common_prompt_checkpoint * slot_prefix_checkpoint(const server_slot & slot, int32_t n_keep) const {
        const common_prompt_checkpoint * best = nullptr;
        for (const auto & cur : slot.prompt.checkpoints) {
            if (cur.n_tokens > 0 && cur.n_tokens <= n_keep &&
                    (best == nullptr || cur.n_tokens >= best->n_tokens)) {
                best = &cur;
            }
        }
        return best;
    }

    // Tokens STARTED can actually keep. GDN can only roll back n_rs_seq tokens;
    // a larger tail trim restores the deepest semantic checkpoint, else 0.
    // Do not use prompt.n_tokens() here: that still includes generated tokens
    // that keep_first(n_lcp) will drop.
    int32_t slot_reusable_prefix_tokens(const server_slot & slot, const server_tokens & tokens_new) const {
        if (slot.prompt.n_tokens() <= 0) {
            return 0;
        }
        const int n_lcp = (int) slot.prompt.tokens.get_common_prefix(tokens_new);
        if (n_lcp <= 0) {
            return 0;
        }
        const int32_t n_ckpt = slot_prefix_checkpoint_tokens(slot, n_lcp);
        if (!common_keep_lcp_without_checkpoint(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa)) {
            return n_lcp;
        }
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_max < 0) {
            return common_estimate_reuse_prefix_tokens(
                    n_lcp, slot.prompt.n_tokens(), n_ckpt, llama_n_rs_seq(ctx_tgt), true);
        }
        const llama_pos p0 = slot.prompt.tokens.pos_next(n_lcp);
        const bool rollback_exceeds = common_recurrent_rollback_exceeds(pos_max, p0, llama_n_rs_seq(ctx_tgt));
        return common_reuse_prefix_tokens(n_lcp, rollback_exceeds, n_ckpt);
    }

    int32_t slot_reusable_prefix_tokens(const server_slot & slot) const {
        if (!slot.task || !slot.task->params.cache_prompt) {
            return 0;
        }
        return slot_reusable_prefix_tokens(slot, slot.task->tokens);
    }

    bool slot_will_keep_lcp(const server_slot & slot) const {
        return slot_reusable_prefix_tokens(slot) > 0;
    }

    // STARTED runs before continue_from_cached. A blown reasoning budget
    // retokenizes history (LCP~12) so n_left looks huge and used to force
    // prefill 1856; continue then keeps n_cached and only the last user turn.
    bool slot_started_will_continue(const server_slot & slot, int32_t & last_user) const {
        last_user = -1;
        if (!slot.task || slot.state != SLOT_STATE_STARTED ||
                !slot.task->params.cache_prompt ||
                !slot.task->params.cache_continue ||
                slot.prompt.tokens.empty() ||
                slot.prompt.tokens.has_media() ||
                slot.task->tokens.has_media()) {
            return false;
        }
        last_user = slot.task->params.message_spans.last_user_message_pos();
        const int32_t n_cached = slot.prompt.n_tokens();
        const int32_t n_new = slot.task->n_tokens();
        if (last_user <= 0 || n_cached <= 64) {
            return false;
        }
        const int32_t n_tok = (int32_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens);
        return common_prompt_should_continue_cached(n_tok, n_cached, last_user, n_new);
    }

    bool cmoe_request_is_prefilling() const {
        for (const auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }
            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                continue;
            }
            if (slot.state != SLOT_STATE_STARTED &&
                    slot.state != SLOT_STATE_PROCESSING_PROMPT) {
                continue;
            }
            if (!slot.task) {
                continue;
            }
            int32_t n_have = 0;
            int32_t n_left = 0;
            int32_t cont_user = -1;
            if (slot.state == SLOT_STATE_STARTED && slot_started_will_continue(slot, cont_user)) {
                n_have = slot.prompt.n_tokens();
                n_left = slot.task->n_tokens() - cont_user;
            } else if (slot.state == SLOT_STATE_STARTED) {
                n_have = slot_reusable_prefix_tokens(slot);
                n_left = slot.task->n_tokens() - n_have;
            } else {
                n_have = slot.prompt.n_tokens();
                n_left = slot.task->n_tokens() - n_have;
            }
            if (n_left < 0) {
                n_left = 0;
            }
            if (common_cmoe_prefer_prefill(
                    n_left, n_have, cmoe_decode_ubatch, cmoe_prefill_ubatch, cmoe_phase_prefill)) {
                return true;
            }
        }
        return false;
    }

    void release_decision_context() {
        decision_engine.reset();
        if (ctx_decision != nullptr) {
            llama_free(ctx_decision);
            ctx_decision = nullptr;
        }
    }

    // Best-effort. A failure here must not take the chat context down with it.
    void open_decision_context() {
        release_decision_context();
        if (params_base.n_seq_decision < 3 || model_tgt == nullptr) {
            return;
        }
        const llama_context_params gpu = decision_context_params(params_base, true);
        ctx_decision = llama_init_from_model(model_tgt, gpu);
        bool cpu_kv = !gpu.offload_kqv;
        if (ctx_decision == nullptr && gpu.offload_kqv) {
            SRV_WRN("%s", "decision context did not fit on the GPU; keeping its KV cache on the CPU\n");
            ctx_decision = llama_init_from_model(model_tgt, decision_context_params(params_base, false));
            cpu_kv = true;
        }
        if (ctx_decision == nullptr) {
            SRV_ERR("%s", "POST /v1/decision is unavailable: the decision context could not be created\n");
            return;
        }
        SRV_INF("POST /v1/decision ready (%d sequences, ctx %u, %s KV)\n",
                params_base.n_seq_decision, llama_n_ctx(ctx_decision), cpu_kv ? "CPU" : "GPU");
    }

    void destroy() {
        release_decision_context();
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        // Exclude model/context warm-up graphs from persistent expert usage.
        // Real inference becomes collectable at request_begin().
        llama_expert_tier::configure_request_scoped(true);

        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        auto ensure_power = [&]() {
            if (!power) {
                power = std::make_unique<server_power>(params_base.power_busy_cmd, params_base.power_idle_cmd, params_base.power_idle_delay_ms);
            }
        };
        const char * on_load = std::getenv("LLAMA_POWER_ON_LOAD");
        const bool power_on_load = on_load && std::strcmp(on_load, "1") == 0;
        if (power_on_load) {
            ensure_power();
            power->busy();
        }

        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_sampling_outputs_per_seq_max = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool spec_dflash = std::any_of(params_base.speculative.types.begin(),
                                           params_base.speculative.types.end(),
                                           common_speculative_type_is_dflash_family);
        const bool has_spec = has_draft || spec_mtp;
        const bool has_any_spec = std::any_of(
            params_base.speculative.types.begin(), params_base.speculative.types.end(), [](common_speculative_type type) {
                return type != COMMON_SPECULATIVE_TYPE_NONE;
            });

        if ((params_base.cache_type_k == GGML_TYPE_TURBO4_K || params_base.cache_type_v == GGML_TYPE_TURBO4_K) && has_any_spec) {
            const char * mtp_value = std::getenv("LLAMA_TURBO4_MTP_EXPERIMENTAL");
            const char * dflash_value = std::getenv("LLAMA_TURBO4_DFLASH_EXPERIMENTAL");
            const bool mtp_only = spec_mtp &&
                std::all_of(params_base.speculative.types.begin(), params_base.speculative.types.end(), [](common_speculative_type type) {
                    return type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || type == COMMON_SPECULATIVE_TYPE_NONE;
                });
            const bool dflash_only = spec_dflash &&
                std::all_of(params_base.speculative.types.begin(), params_base.speculative.types.end(), [](common_speculative_type type) {
                    return common_speculative_type_is_dflash_family(type) || type == COMMON_SPECULATIVE_TYPE_NONE;
                });
            const bool turbo4_spec_enabled =
                (mtp_value != nullptr && std::strcmp(mtp_value, "1") == 0 && mtp_only) ||
                (dflash_value != nullptr && std::strcmp(dflash_value, "1") == 0 && dflash_only);
            if (!turbo4_spec_enabled) {
                SRV_ERR("%s", "target turbo4_k speculative decoding requires either draft-mtp only with "
                        "LLAMA_TURBO4_MTP_EXPERIMENTAL=1 or draft-dflash only with "
                        "LLAMA_TURBO4_DFLASH_EXPERIMENTAL=1\n");
                return false;
            }
        }

        if (has_any_spec &&
            (params_base.speculative.draft.cache_type_k == GGML_TYPE_TURBO4_K ||
             params_base.speculative.draft.cache_type_v == GGML_TYPE_TURBO4_K)) {
            const char * value = std::getenv("LLAMA_TURBO4_DRAFT_EXPERIMENTAL");
            const bool enabled = value != nullptr && std::strcmp(value, "1") == 0;
            const bool mtp_only = spec_mtp &&
                std::all_of(params_base.speculative.types.begin(), params_base.speculative.types.end(), [](common_speculative_type type) {
                    return type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP || type == COMMON_SPECULATIVE_TYPE_NONE;
                });
            const bool dflash_only = spec_dflash &&
                std::all_of(params_base.speculative.types.begin(), params_base.speculative.types.end(), [](common_speculative_type type) {
                    return common_speculative_type_is_dflash_family(type) || type == COMMON_SPECULATIVE_TYPE_NONE;
                });
            if (!enabled || !(mtp_only || dflash_only)) {
                SRV_ERR("%s", "turbo4_k draft KV requires draft-mtp only or draft-dflash only and "
                        "LLAMA_TURBO4_DRAFT_EXPERIMENTAL=1\n");
                return false;
            }
        }

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // optionally get the memory usage of mmproj
        if (has_mmproj && params_base.fit_params) {
            int64_t t_start = ggml_time_us();
            auto mmproj_mem = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            int64_t t_elapsed = ggml_time_us() - t_start;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // optionally reserve VRAM for the draft / MTP context before fitting the target model
        if (params_base.fit_params) {
            if (has_spec) {
                // MTP draft context lives on the target model, only context+compute are new
                bool measure_model_bytes = has_draft;

                common_params params_dft = common_base_params_to_speculative(params_base);

                auto mparams_dft = common_model_params_to_llama(params_dft);
                auto cparams_dft = common_context_params_to_llama(params_dft);
                if (spec_mtp) {
                    cparams_dft.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
                }
                cparams_dft.n_rs_seq = 0;

                std::vector<ggml_backend_dev_t> devs;
                uint32_t hp_ngl = 0;
                uint32_t hp_nct = 0;
                uint32_t hp_nex = 0;
                try {
                    auto dmd = common_get_device_memory_data(
                        params_dft.model.path.c_str(), &mparams_dft, &cparams_dft,
                        devs, hp_ngl, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);

                    GGML_ASSERT(!params_base.fit_params_target.empty());
                    size_t total = 0;

                    std::vector<ggml_backend_dev_t> tgt_devices = params.devices;

                    if (tgt_devices.empty()) {
                        for(size_t i = 0; i < ggml_backend_dev_count(); ++i) {
                           tgt_devices.push_back(ggml_backend_dev_get(i));
                        }
                    }

                    for (size_t j = 0; j < devs.size(); ++j) {
                        const size_t bytes = (measure_model_bytes ? dmd[j].model : 0) + dmd[j].context + dmd[j].compute;
                        total += bytes;
                        for (size_t i = 0; i < tgt_devices.size(); i++) {
                            if (tgt_devices[i] == devs[j]) {
                                SRV_DBG("[spec] adding %.2f MiB to fit_params_target for device %s\n",
                                        bytes / (1024.0 * 1024.0), ggml_backend_dev_name(devs[j]));
                                params_base.fit_params_target[i] += bytes;
                                break;
                            }
                        }
                    }
                    SRV_TRC("[spec] estimated memory usage of %s is %.2f MiB\n",
                            has_draft ? "draft model" : "MTP context",
                            total / (1024.0 * 1024.0));
                } catch (const std::exception & e) {
                    SRV_WRN("[spec] failed to measure %s memory: %s\n",
                            has_draft ? "draft model" : "MTP context", e.what());
                }
            }
        }

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        // the previous context, if any, is released by this assignment
        release_decision_context();
        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // Necessary similarity of prompt for slot selection
        slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        int n_ctx_slot = llama_n_ctx_seq(ctx_tgt);
        if (n_ctx_slot > n_ctx_train) {
            SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n", n_ctx_slot, n_ctx_train);
            n_ctx_slot = n_ctx_train;
        }

        slots.clear();

        ctx_tgt_is_hybrid = llama_model_is_hybrid(model_tgt);
        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (!common_prompt_kv_shift_safe(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa)) {
            if (params_base.n_cache_reuse > 0) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported with recurrent/hybrid GDN state, it will be disabled");
            }
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "context shift is not supported with recurrent/hybrid GDN state, it will be disabled");
            }
        }
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot, params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        const char * adaptive = std::getenv("LLAMA_DFLASH_ADAPTIVE");
        const char * ddtree = std::getenv("LLAMA_DFLASH_DDTREE");
        const bool adaptive_requested = adaptive != nullptr && std::strcmp(adaptive, "1") == 0;
        const auto & adaptive_types = params_base.speculative.types;
        const bool adaptive_dflash_only =
                std::find(adaptive_types.begin(), adaptive_types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) != adaptive_types.end() &&
                std::all_of(adaptive_types.begin(), adaptive_types.end(), [](common_speculative_type type) {
                    return type == COMMON_SPECULATIVE_TYPE_NONE || type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;
                });
        int32_t adaptive_max = 0;
        if (adaptive_requested && spec && ctx_dft && params_base.n_parallel == 1 && adaptive_dflash_only &&
                params_base.speculative.draft.n_max > 2 && params_base.speculative.draft.n_min <= 2 &&
                !llama_dflash_tree_verify_enabled() && (ddtree == nullptr || ddtree[0] == '\0' || ddtree[0] == '0')) {
            int32_t block_size = 16;
            char block_size_text[32] = {};
            if (llama_model_meta_val_str(llama_get_model(ctx_dft), "dflash.block_size",
                    block_size_text, sizeof(block_size_text)) >= 0) {
                block_size = std::atoi(block_size_text);
            }
            // Classic DFlash reserves one position for the last accepted token.
            const uint32_t draft_batch = std::min<uint32_t>({5, llama_n_batch(ctx_dft), llama_n_ubatch(ctx_dft)});
            if (block_size > 1 && draft_batch > 1) {
                adaptive_max = std::min({4, params_base.speculative.draft.n_max, block_size - 1, (int32_t) draft_batch - 1});
            }
        }
        const bool adaptive_enabled = adaptive_max > 2;
        if (adaptive_requested && !adaptive_enabled) {
            SRV_WRN("%s", "adaptive DFlash disabled: requires one slot, classic draft-dflash only, effective n_max > 2 and n_min <= 2\n");
        }
        if (adaptive_enabled) {
            SRV_INF("adaptive DFlash enabled: caps 2/%d, probe 32 tokens, hold 256 tokens, hysteresis 5%%\n",
                    adaptive_max);
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot;
            slot.spec_adaptive_max = adaptive_enabled ? adaptive_max : 0;

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            configure_cmoe_phase_batching();
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            batch.init(std::max(n_batch, params_base.n_parallel));
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        if (!params_base.model_alias.empty()) {
            // backward compat: use first alias as model name
            model_name = *params_base.model_alias.begin();
        } else if (!params_base.model.get_name().empty()) {
            model_name = params_base.model.get_name();
        } else {
            // fallback: derive model name from file name
            auto model_path = std::filesystem::path(params_base.model.path);
            model_name = model_path.filename().string();
        }

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // After the chat context and any draft context, so a decision allocation
        // cannot take the VRAM those already reserved. Failure stays on the CPU.
        open_decision_context();

        // propagate new defaults back to caller
        params = params_base;

        ensure_power();
        if (power_on_load) {
            power->idle();
        }

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task) {
            process_single_task(std::move(task));
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mctx ? mtmd_support_vision(mctx) : false,
                /* allow_audio           */ mctx ? mtmd_support_audio (mctx) : false,
                /* allow_video           */ mctx ? mtmd_helper_support_video(mctx) : false,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* force_pure_content    */ params_base.force_pure_content_parser
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning");
                bool enabled = it != params_base.default_template_kwargs.end();
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_available_slot(const server_task & task) {
        server_slot * ret = nullptr;

        bool update_cache = false;

        // if a specific slot is requested, use it (still goes through cache update logic below)
        if (task.id_slot != -1) {
            ret = get_slot_by_id(task.id_slot);
            if (ret) {
                SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
            }
        }

        // find the slot that has at least n% prompt similarity
        if (slot_prompt_similarity != 0.0f) {
            float related_best = 0;
            int32_t keep_best = -1;

            for (server_slot & slot : slots) {
                if (task.id_slot != -1 && slot.id != task.id_slot) {
                    continue;
                }

                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                const auto & tokens = slot.prompt.tokens;

                // skip the slot if it does not contains cached tokens
                if (tokens.empty()) {
                    continue;
                }

                const int n_lcp = (int) tokens.get_common_prefix(task.tokens);
                if (n_lcp <= 0) {
                    continue;
                }
                // Relatedness stays token-LCP so a long agent prompt still matches
                // the slot; GDN rank is the prefix we can actually keep.
                const float related = float(n_lcp) / task.tokens.size();
                if (related <= slot_prompt_similarity) {
                    continue;
                }
                const int32_t n_keep = slot_reusable_prefix_tokens(slot, task.tokens);
                if (n_keep > keep_best || (n_keep == keep_best && related > related_best)) {
                    keep_best = n_keep;
                    related_best = related;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                const float f_keep = float(keep_best) / ret->prompt.tokens.size();

                if (task.id_slot == -1) {
                    SLT_INF(*ret, "selected slot by LCP similarity, related = %.3f (> %.3f thold), reuse = %d, f_keep = %.3f\n",
                            related_best, slot_prompt_similarity, keep_best, f_keep);
                }

                // if we are about to lose a large portion of the existing context - save it in the prompt cache
                if (f_keep < 0.5f) {
                    update_cache = true;
                }
            }
        }

        // find the slot that has been least recently used
        if (ret == nullptr) {
            int64_t t_last = -1;

            for (server_slot & slot : slots) {
                // skip the slot if it is not available
                if (slot.is_processing()) {
                    continue;
                }

                // select the current slot if the criteria match
                if (!ret || slot.t_last_used <= t_last) {
                    t_last = slot.t_last_used;
                    ret = &slot;
                }
            }

            if (ret != nullptr) {
                SLT_INF(*ret, "selected slot by LRU, t_last = %" PRId64 "\n", t_last);

                update_cache = true;
            }
        }

        if (ret) {
            update_cache = update_cache && prompt_cache;

            // cache prompts only for completion tasks
            update_cache = update_cache && task.type == SERVER_TASK_TYPE_COMPLETION;

            if (update_cache) {
                SRV_TRC("%s", "updating prompt cache\n");

                const int64_t t_start = ggml_time_us();

                ret->prompt_save(*prompt_cache);

                if (!ret->prompt_load(*prompt_cache, task.tokens,
                            llama_n_rs_seq(ctx_tgt),
                            common_keep_lcp_without_checkpoint(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa))) {
                    ret->prompt_clear();
                }

                prompt_cache->update();

                SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
            }
        }

        return ret;
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        bool res = false;

        if (!params_base.kv_unified) {
            return res;
        }

        for (auto & slot : slots) {
            if (slot.is_processing()) {
                continue;
            }

            if (slot.prompt.n_tokens() > 0) {
                SRV_WRN("purging slot %d with %zu tokens\n", slot.id, slot.prompt.tokens.size());

                slot.prompt_clear();

                res = true;

                // clear slots one by one
                break;
            }
        }

        return res;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        // process per-request lora adapters
        if (!task.params.lora.empty()) {
            auto task_loras = construct_lora_list(task.params.lora);
            if (!are_lora_equal(task_loras, slot.lora)) {
                // if lora has changed, check to see if the cache should be cleared
                if (lora_should_clear_cache(slot.lora, task_loras)) {
                    SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.lora.size(), task.params.lora.size());
                    slot.prompt.clear();
                } else {
                    SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
                }
                slot.lora = task_loras;
            }
        } else {
            slot.lora = params_base.lora_adapters;
        }

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        llama_expert_tier::request_begin();

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        // LLAMA_REASONING_CTX_RESERVE=N: the reasoning budget leaves N tokens of the slot context after the prompt for
        // the answer, so a long reasoning cannot fill the context in the middle of an answer or a tool call (0 = off)
        static const int32_t reasoning_ctx_reserve = [] {
            const char * e = getenv("LLAMA_REASONING_CTX_RESERVE");
            return e ? std::max(0, atoi(e)) : 0;
        }();
        if (reasoning_ctx_reserve > 0 && task.need_sampling() && !task.params.sampling.reasoning_budget_start.empty()) {
            const int32_t room   = std::max<int32_t>(0, slot.n_ctx - (int32_t) task.tokens.size() - reasoning_ctx_reserve);
            int32_t &     budget = task.params.sampling.reasoning_budget_tokens;
            if (budget < 0 || budget > room) {
                SLT_INF(slot, "reasoning budget %d -> %d (prompt %zu, context %d, reserve %d)\n",
                        budget, room, task.tokens.size(), slot.n_ctx, reasoning_ctx_reserve);
                budget = room;
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                slot.backend_sampling = llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
                slot.backend_sampling = false;
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());
        } else {
            slot.smpl.reset();
        }

        slot.task = std::make_unique<const server_task>(std::move(task));

        slot.state = slot.task->is_child()
            ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
            : SLOT_STATE_STARTED;

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    // Comment banners (---, ===, box-drawing dashes) are one codepoint repeated.
    static bool generated_text_is_codepoint_fill(const char * s, size_t n) {
        if (n == 0) {
            return false;
        }
        const unsigned char * p = (const unsigned char *) s;
        size_t clen = 1;
        if (p[0] >= 0x80) {
            if ((p[0] & 0xE0) == 0xC0) {
                clen = 2;
            } else if ((p[0] & 0xF0) == 0xE0) {
                clen = 3;
            } else if ((p[0] & 0xF8) == 0xF0) {
                clen = 4;
            } else {
                return false;
            }
        }
        if (clen > n || (n % clen) != 0) {
            return false;
        }
        for (size_t i = clen; i < n; i += clen) {
            if (std::memcmp(p, p + i, clen) != 0) {
                return false;
            }
        }
        return true;
    }

    static bool generated_text_is_repeat_loop(const std::string & text) {
        const size_t n = text.size();
        if (n < 64) {
            return false;
        }
        for (size_t unit = 8; unit <= 32; ++unit) {
            const size_t need = unit * 8;
            if (n < need) {
                continue;
            }
            const char * base = text.data() + n - need;
            bool same = true;
            for (size_t i = 1; i < 8; ++i) {
                if (std::memcmp(base, base + i * unit, unit) != 0) {
                    same = false;
                    break;
                }
            }
            if (same && !generated_text_is_codepoint_fill(base, need)) {
                return true;
            }
        }
        return false;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        maybe_checkpoint_generated(slot, result.tok);

        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated_text += token_str;
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated_text) < slot.generated_text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated_text.size());

            const std::string str_test = slot.generated_text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated_text.erase(
                    slot.generated_text.begin() + pos + stop_pos,
                    slot.generated_text.end());
                pos = std::min(slot.n_sent_text, slot.generated_text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated_text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (slot.has_next_token && generated_text_is_repeat_loop(slot.generated_text)) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;
            SLT_WRN(slot, "stopped by repeated n-gram loop (n_decoded = %d)\n", slot.n_decoded);
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_decoded = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), slot.n_decoded, slot.n_ctx);
        }

        // check the limits
        if (slot.n_decoded > 0 && slot.has_next_token && !slot.has_budget(params_base)) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_decoded = %d, n_predict = %d\n", slot.n_decoded, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated_text.size() && (slot.generated_text[pos] == ' ' || slot.generated_text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated_text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated_text.erase(pos, std::string::npos);

                        SLT_DBG(slot, "stopped by indentation limit, n_decoded = %d, n_indent = %d\n", slot.n_decoded, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated_text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && (ggml_time_us() - slot.t_start_generation > 1000.0f*slot.task->params.t_max_predict_ms)) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_decoded = %d, t_max_predict_ms = %d ms\n", slot.n_decoded, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_decoded = %d, n_remaining = %d, next token: %5d '%s'\n", slot.n_decoded, slot.n_remaining, result.tok, token_str.c_str());

        if (!slot.has_next_token) {
            // Next-turn radix node. Do not density-skip: a short reply is still
            // the prefix the follow-up will reuse.
            maybe_checkpoint_now(slot, "turn end", 0);
        }

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    // Gate slot save/restore/erase on slot content (does it hold media),
    // not model capability: a multimodal model may hold a pure-text slot.
    bool check_slot_no_media(const server_slot & slot, const int id_task) {
        if (slot.prompt.tokens.has_media()) {
            send_error(id_task,
                "This operation is not supported while the slot holds image/audio tokens (a pure-text prefix is supported)",
                ERROR_TYPE_NOT_SUPPORTED);
            return false;
        }
        return true;
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.n_prompt_tokens_cache;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = (ggml_time_us() - slot.t_start_process_prompt) / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = tkn.text_to_send;
            res->tokens  = { tkn.tok };
        }

        res->n_decoded             = slot.n_decoded;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->timings = slot.get_timings();
        }

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated_text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = "";
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated_text);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->timings         = slot.get_timings();
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.n_decoded;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.n_prompt_tokens_cache;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        // rank pooling yields the classifier head: n_cls_out logits per sequence
        const bool rank = llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_RANK;
        const int n_embd_out = rank ? (int) llama_model_n_cls_out(model_tgt) : llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.seq_id[i][0]);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // classifier logits are returned raw
            if (rank) {
                res->embedding.emplace_back(embd, embd + n_embd_out);
                break;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const llama_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.n_tokens; ++i) {
            if (!batch.logits[i] || batch.seq_id[i][0] != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.seq_id[i][0]);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.token[i], batch.seq_id[i][0]);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (auto & slot : slots) {
            if (!slot.is_processing() && slot.id != exclude_id_slot) {
                free_slots.push_back(&slot);
            }
            if (free_slots.size() >= n_slots_needed) {
                break;
            }
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max, int64_t min_gap = 32) {
        const int id_task = slot.task->id;
        const int64_t n_cur = slot.prompt.n_tokens() - n_tokens_cur;
        if (n_cur <= 0) {
            return;
        }
        if (!slot.prompt.checkpoints.empty() &&
                common_checkpoint_too_dense(n_cur, slot.prompt.checkpoints.back().n_tokens, min_gap)) {
            return;
        }

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task
        int64_t last = -1;
        for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
            if (it->id_task != id_task && last >= 0 && it->n_tokens <= last + params_base.checkpoint_min_step) {
                SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        it->pos_min, it->pos_max, it->n_tokens, (float) it->size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            last = it->n_tokens;
            ++it;
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            std::vector<int64_t> n_tokens;
            n_tokens.reserve(slot.prompt.checkpoints.size());
            for (const auto & cur : slot.prompt.checkpoints) {
                n_tokens.push_back(cur.n_tokens);
            }
            const int32_t idx = common_checkpoint_evict_index(n_tokens);
            auto it = slot.prompt.checkpoints.begin();
            if (idx > 0) {
                std::advance(it, idx);
            }

            SLT_TRC(slot, "erasing context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    it->pos_min, it->pos_max, it->n_tokens, (float) it->size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(it);
        }

        auto & cur = slot.prompt.checkpoints.emplace_back();

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    bool spec_needs_target_checkpoint(size_t n_rollback) const {
        return ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
              (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && n_rollback > llama_n_rs_seq(ctx_tgt));
    }

    bool slot_needs_partial_checkpoint(const server_slot & slot) const {
        if (params_base.n_ctx_checkpoints <= 0 || !slot.task) {
            return false;
        }
        if (slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
            return false;
        }
        return ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
               ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
               n_swa > 0;
    }

    // LLAMA_SERVER_CKPT_WINDOW_POS_MIN=1 (default 0): a context checkpoint of a hybrid model records the oldest
    // position of its attention window (llama_memory_seq_pos_min_window). seq_pos_min of the hybrid memory is the
    // recurrent tail, so the restore test (pos_min < pos_next - n_swa) passed only checkpoints at least n_swa
    // tokens before the common prefix: Inkling/Caveling re-processed 1-2k tokens per tool round and a follow-up
    // turn often from 0 (no checkpoint far enough back).
    // LLAMA_SERVER_APPEND_REUSE: 1 (default) keeps the cached prompt without a checkpoint when the new one only extends it
    static bool append_reuse() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_SERVER_APPEND_REUSE");
            return e == nullptr || atoi(e) != 0;
        }();
        return on;
    }

    static bool checkpoint_window_pos_min() {
        static const bool window = [] {
            const char * e = getenv("LLAMA_SERVER_CKPT_WINDOW_POS_MIN");
            return e != nullptr && atoi(e) != 0;
        }();
        return window;
    }

    llama_pos checkpoint_pos_min(const server_slot & slot) const {
        llama_memory_t mem = llama_get_memory(ctx_tgt);
        return checkpoint_window_pos_min() && ctx_tgt_is_hybrid ? llama_memory_seq_pos_min_window(mem, slot.id)
                                                                : llama_memory_seq_pos_min(mem, slot.id);
    }

    void maybe_checkpoint_now(server_slot & slot, const char * reason, int64_t min_gap = 32) {
        if (!slot_needs_partial_checkpoint(slot)) {
            return;
        }
        if (slot.prompt.n_tokens() <= 0) {
            return;
        }
        if (!slot.prompt.checkpoints.empty() &&
                slot.prompt.checkpoints.back().n_tokens == slot.prompt.n_tokens()) {
            return;
        }
        const auto pos_min = checkpoint_pos_min(slot);
        const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
        if (pos_min < 0) {
            return;
        }
        create_checkpoint(slot, 0, pos_min, pos_max, min_gap);
        SLT_DBG(slot, "%s checkpoint at n_tokens = %d\n", reason, slot.prompt.n_tokens());
    }

    // Snapshot GDN/SWA state before a generated tool marker is decoded.
    // process_token runs after sampling and before handle_last_sampled_token, so
    // prompt.tokens and KV still cover the prefix up to the marker.
    void maybe_checkpoint_generated(server_slot & slot, llama_token tok) {
        if (!slot.task || !slot.task->params.message_spans.is_decode_checkpoint_token(tok)) {
            return;
        }
        // Speculative accept inserts verified tokens before process_token.
        // Those are already in KV; a snapshot here would include the marker.
        // Skip and wait for a pre-decode sample (non-spec or the unverified tail).
        if (slot.prompt.n_tokens() > 0 && slot.prompt.tokens[slot.prompt.n_tokens() - 1] == tok) {
            return;
        }
        maybe_checkpoint_now(slot, "decode semantic");
    }

    // POST /decision: answer a finite JSON schema in one batched pass on this thread.
    // Sequences belong to ctx_decision, not to the chat slots (see tools/parallel-decision).
    json handle_decision(const json & body) {
        if (params_base.n_seq_decision < 3) {
            throw std::invalid_argument("decisions are disabled (--decision-seqs 0)");
        }
        if (ctx_decision == nullptr) {
            throw std::runtime_error("decision context is not loaded");
        }
        // one decision per context; all contexts share the schema, the instructions and the cached prefix
        if (!body.contains("contexts") || !body.at("contexts").is_array() || body.at("contexts").empty() || body.at("contexts").size() > 256) {
            throw std::invalid_argument("\"contexts\" must be an array of 1-256 strings");
        }
        std::vector<std::string> contexts;
        for (const auto & c : body.at("contexts")) {
            if (!c.is_string() || c.get<std::string>().empty()) {
                throw std::invalid_argument("every entry of \"contexts\" must be a non-empty string");
            }
            contexts.push_back(c.get<std::string>());
        }
        if (!body.contains("schema")) {
            throw std::invalid_argument("\"schema\" must be provided");
        }
        // Intern-Decision is not scored as JSON token paths. Its checkpoint reads the
        // distribution at each <decision> marker in one forward.
        if (llama_decision::is_intern_decision(llama_model_get_vocab(llama_get_model(ctx_decision)))) {
            return llama_decision::decide_intern(ctx_decision, body, model_name);
        }
        if (!decision_engine) {
            decision_engine = std::make_unique<llama_decision::engine>(ctx_decision, /*seq_base=*/ 0,
                                                                        params_base.n_seq_decision);
        }
        const auto cs = llama_decision::compile_schema(body.at("schema"), body.value("instructions", std::string()));
        std::string shared;
        std::vector<std::string> dynamic;
        for (const auto & c : contexts) {
            auto [head, tail] = llama_decision::render_prompt(chat_params.tmpls.get(), chat_params.use_jinja, cs.system_text, c);
            if (dynamic.empty()) {
                shared = head;
            } else if (head != shared) {
                throw std::runtime_error("the chat template renders a different prefix per context");
            }
            dynamic.push_back(tail);
        }
        llama_decision::options opt;
        opt.mode        = body.value("mode", std::string("auto"));
        opt.tree_max    = (size_t) body.value("tree_max", 128);
        opt.allow_cache = body.value("cache_prompt", true);

        // The decision context is created with n_batch == n_ubatch, so hybrid branches
        // stay in one micro-batch without touching the chat context's phase.
        const llama_decision::batch_result b = decision_engine->decide_batch(shared, dynamic, cs.inputs, opt);

        size_t context_tokens = 0;
        for (const auto & r : b.items) {
            context_tokens += r.context_tokens;
        }
        json usage = json::object();
        usage["prompt_tokens"]  = (long long) (b.shared_tokens + context_tokens);
        usage["cached_tokens"]  = (long long) (b.cache_hit ? b.shared_tokens : 0);
        usage["context_tokens"] = (long long) context_tokens;
        usage["scored_rows"]    = b.rows;
        json timings = json::object();
        timings["prefill_ms"] = b.prefill_ms;
        timings["scoring_ms"] = b.scoring_ms;
        timings["total_ms"]   = b.prefill_ms + b.scoring_ms;
        timings["rounds"]     = b.rounds;
        timings["per_decision_ms"] = (b.prefill_ms + b.scoring_ms) / (double) b.items.size();

        json results = json::array();
        for (const auto & r : b.items) {
            json item = llama_decision::assemble(cs, r);
            item["usage"] = { { "context_tokens", (long long) r.context_tokens }, { "scored_rows", r.rows } };
            results.push_back(item);
        }
        json out = json::object();
        out["object"]  = "decision";
        out["results"] = results;
        out["model"]   = model_name;
        out["created"] = (long long) std::time(nullptr);
        out["usage"]   = usage;
        out["timings"] = timings;
        return out;
    }

    void process_single_task(server_task && task) {
        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_DECISION:
                power->busy();
                break;
            default:
                break;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
                {
                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    server_slot * slot = get_available_slot(task);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        std::vector<server_slot *> child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    if (params_base.cache_idle_slots) {
                        for (auto & slot : slots) {
                            if (!slot.is_processing()) {
                                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                                if (slot.prompt_save(*prompt_cache)) {
                                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                                    prompt_cache->update();
                                }

                                if (params_base.kv_unified) {
                                    // [TAG_IDLE_SLOT_CLEAR]
                                    slot.prompt_clear();
                                }
                            }
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %s on unknown completion id=%s, no live slot\n",
                                task.params.control_action.c_str(), task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == "reasoning_end") {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    json slots_data = json::array();

                    int n_idle_slots       = 0;
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        json slot_data = slot.to_json(slots_debug == 0);

                        if (slot.is_processing()) {
                            n_processing_slots++;
                        } else {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot_data);
                    }
                    SRV_DBG("n_idle_slots = %d, n_processing_slots = %d\n", n_idle_slots, n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->slots_data          = std::move(slots_data);
                    res->n_idle_slots        = n_idle_slots;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->t_start             = metrics.t_start;

                    res->n_prompt_tokens_processed_total = metrics.n_prompt_tokens_processed_total;
                    res->t_prompt_processing_total       = metrics.t_prompt_processing_total;
                    res->n_tokens_predicted_total        = metrics.n_tokens_predicted_total;
                    res->t_tokens_generation_total       = metrics.t_tokens_generation_total;

                    res->n_tokens_max = metrics.n_tokens_max;

                    res->n_prompt_tokens_processed = metrics.n_prompt_tokens_processed;
                    res->t_prompt_processing       = metrics.t_prompt_processing;
                    res->n_tokens_predicted        = metrics.n_tokens_predicted;
                    res->t_tokens_generation       = metrics.t_tokens_generation;

                    res->n_decode_total          = metrics.n_decode_total;
                    res->n_busy_slots_total      = metrics.n_busy_slots_total;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (!check_slot_no_media(*slot, task.id)) {
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    const llama_tokens tokens = slot->prompt.tokens.get_text_tokens();
                    const size_t token_count = tokens.size();
                    const size_t nwrite = llama_state_seq_save_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), token_count);

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = token_count;
                    res->n_bytes  = nwrite;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    // drop the slot's old sequence first (target and draft): the
                    // load does not remove cells past the restored prefix, and a
                    // later conversation would attend to them
                    slot->prompt_clear();

                    llama_tokens tokens;
                    tokens.resize(slot->n_ctx);
                    size_t token_count = 0;
                    size_t nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, tokens.data(), tokens.size(), &token_count);
                    if (nread == 0) {
                        slot->prompt_clear();
                        send_error(task, "Unable to restore slot, no available space in KV cache or invalid slot save file", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    tokens.resize(token_count);
                    slot->prompt.tokens.insert(tokens);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = token_count;
                    res->n_bytes  = nread;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    // Gate on slot content, consistent with save/restore.
                    if (!check_slot_no_media(*slot, task.id)) {
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_DECISION:
                {
                    try {
                        auto res  = std::make_unique<server_task_result_decision>();
                        res->id   = task.id;
                        res->data = handle_decision(task.decision_request);
                        queue_results.send(std::move(res));
                    } catch (const std::invalid_argument & e) {
                        send_error(task, e.what(), ERROR_TYPE_INVALID_REQUEST);
                    } catch (const json::exception & e) {
                        send_error(task, std::string("invalid decision request: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
                    } catch (const std::exception & e) {
                        send_error(task, e.what(), ERROR_TYPE_SERVER);
                    }
                } break;
        }
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(slot);
            } catch (const std::exception & e) {
                SLT_ERR(slot, "got exception: %s\n", e.what());
                send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
                // The failed batch may be partly in memory, so the cached prompt no
                // longer matches it; reusing it aborted the next request.
                slot.prompt_clear();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // check if all slots are idle
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing()) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                cmoe_prefill_oom = false;
                cmoe_prefill_cap = 0;
                SRV_TRC("%s", "all slots are idle\n");
                power->idle();
                return; // skip further processing

            } else {
                power->busy();
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        const bool request_is_prefilling = !cmoe_prefill_oom && cmoe_request_is_prefilling();
        set_cmoe_batch_phase(request_is_prefilling);

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
            batch.render();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        llama_batch batch_view;
        int32_t off_next = 0;
        int32_t n_batch = cmoe_phase_batching ? cmoe_active_batch : (int32_t) llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            server_nsys_range nsys_range(request_is_prefilling ? "wackmall.target.prefill" : "wackmall.target.decode");
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch_view = batch.get_view(off, n_tokens);
                bool ok = decode(n_batch, off, batch_view);
                if (cmoe_restart_prompt) {
                    // The prompt was cleared. This batch still holds the old positions.
                    cmoe_restart_prompt = false;
                    break;
                }
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = cmoe_phase_batching ? cmoe_active_batch : (int32_t) llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off, batch_view);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    void pre_decode() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift ||
                        !common_prompt_kv_shift_safe(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa)) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                common_context_seq_rm (ctx_tgt, slot.id, n_keep            , n_keep + n_discard);
                common_context_seq_add(ctx_tgt, slot.id, n_keep + n_discard, slot.prompt.n_tokens(), -n_discard);

                if (ctx_dft) {
                    common_context_seq_rm (ctx_dft, slot.id, n_keep            , n_keep + n_discard);
                    common_context_seq_add(ctx_dft, slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);
                }

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
                slot.spec_adaptive_start_us = 0;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                int n_draft_max = slot.get_n_draft_max();
                if (slot.spec_adaptive_max > 0 && slot.spec_draft.empty()) {
                    if (n_draft_max >= slot.spec_adaptive_max) {
                        slot.update_dflash_adaptive();
                    } else {
                        slot.spec_adaptive_start_us = 0;
                    }
                    n_draft_max = std::min(n_draft_max, slot.spec_adaptive_cap);
                }

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        if (use_ckpt_tgt || use_ckpt_dft) {
                            slot.spec_ckpt.update_pos(
                                    slot.prompt.n_tokens(),
                                    llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));
                        } else {
                            // Host committed pos. GPU seq_pos is skipped on
                            // GDN/RS, but draft noise trim still needs
                            // pos_max or seq_rm(1,-1) drops prompt KV.
                            const llama_pos pos_next = slot.prompt.tokens.pos_next();
                            slot.spec_ckpt.update_pos(
                                    slot.prompt.n_tokens(),
                                    0,
                                    pos_next > 0 ? pos_next - 1 : 0);
                        }
                        if (use_ckpt_dft) {
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        }

                        const llama_tokens * spec_prompt = nullptr;
                        if (!slot.prompt.tokens.has_media()) {
                            spec_prompt = &slot.prompt.tokens.get_tokens();
                        } else {
                            slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                            spec_prompt = &slot.spec_prompt;
                        }

                        // a checkpoint restore verifies the accepted tokens again and has no draft distribution for them
                        const bool couple = common_sampler_can_couple(slot.smpl.get()) && !spec_needs_target_checkpoint(1);

                        slot.spec_draft_probs.clear();
                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .n_past   = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .smpl     = */ couple ? slot.smpl.get() : nullptr,
                            /* .probs    = */ couple ? &slot.spec_draft_probs : nullptr,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        {
            server_nsys_range nsys_range(spec ? "wackmall.draft" : nullptr);
            common_speculative_draft(spec.get());
        }

        // Pull the full tree for single-batch tree-attention verify.
        iterate(drafting, [&](server_slot & slot) {
            slot.spec_tree_verify = false;
            slot.spec_tree = {};
            if (slot.spec_draft.empty() || !spec) {
                return;
            }

            if (llama_dflash_tree_verify_enabled() && generating.size() == 1) {
                const common_ddtree * tree = nullptr;
                if (common_speculative_get_tree(spec.get(), slot.id, &tree) &&
                        tree != nullptr && tree->n_nodes > 0) {
                    const int32_t N = 1 + tree->n_nodes;
                    const int32_t tree_n_batch = cmoe_phase_batching ? cmoe_active_batch : (int32_t) llama_n_batch(ctx_tgt);
                    const int32_t tree_n_ubatch = cmoe_phase_batching ? cmoe_active_ubatch : (int32_t) llama_n_ubatch(ctx_tgt);
                    if (N > tree_n_batch || N > tree_n_ubatch) {
                        SLT_WRN(slot, "ddtree tree-verify disabled for step: N=%d exceeds n_batch=%d or n_ubatch=%d\n",
                                N, tree_n_batch, tree_n_ubatch);
                    } else {
                        slot.spec_tree = *tree; // copy: draft storage is reused next round
                        // Visibility must be N*N.
                        GGML_ASSERT((int) slot.spec_tree.visibility.size() == N * N);
                        slot.spec_tree_verify = true;
                        SLT_DBG(slot, "ddtree tree-verify: n_nodes=%d budget_parent=%d\n",
                                slot.spec_tree.n_nodes, N);
                        return;
                    }
                }
            }
        });

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            // Acceptance opportunities are bounded by path depth, not tree width.
            slot.n_draft_total += (int32_t) draft.size();
            if (slot.spec_tree_verify) {
                slot.n_tree_nodes_verified += slot.spec_tree.n_nodes;
            }

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }

                const llama_pos trim_p0 = common_spec_draft_noise_trim_p0(
                        slot.prompt.tokens.pos_next(), ckpt.pos_max);
                if (trim_p0 > 0) {
                    common_context_seq_rm(ctx_dft, slot.id, trim_p0, -1);
                }
            }

            if (!draft.empty() || slot.spec_tree_verify) {
                // Keep a fallback checkpoint until the direct tree commit and
                // selected-row DFlash injection have both succeeded.
                const bool need_tree_path_ckpt = slot.spec_tree_verify;
                const bool use_ckpt_tgt = need_tree_path_ckpt || spec_needs_target_checkpoint(draft.size());

                const bool use_ckpt_dft =
                   need_tree_path_ckpt ||
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                }
            }
        });

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        const bool has_tree_verify = std::any_of(generating.begin(), generating.end(), [](const server_slot * slot) {
            return slot->spec_tree_verify;
        });
        if (has_tree_verify) {
            GGML_ASSERT(generating.size() == 1);
            GGML_ASSERT(batch.size() == (int32_t) generating[0]->spec_tree.parents.size());
        }

        // process in chunks of params.n_batch
        int32_t n_batch  = cmoe_phase_batching ? cmoe_active_batch : (int32_t) llama_n_batch(ctx_tgt);
        int32_t n_ubatch = cmoe_phase_batching ? cmoe_active_ubatch : (int32_t) llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // next, batch any pending prompts without exceeding n_batch
        if ((params_base.cont_batching && !has_tree_verify) || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            iterate(slots, [&](server_slot & slot) {
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (!slot.is_processing()) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.t_start_process_prompt = ggml_time_us();
                        slot.t_start_generation = 0;

                        if (slot.task->params.cache_prompt &&
                                !slot.prompt.tokens.empty() &&
                                !slot.prompt.tokens.has_media() &&
                                !slot.task->tokens.has_media()) {
                            const int32_t last_user = slot.task->params.message_spans.last_user_message_pos();
                            const int32_t n_new = slot.task->n_tokens();
                            const int32_t n_cached = slot.prompt.n_tokens();
                            server_tokens incoming;
                            const bool maybe_cont = slot.task->params.cache_continue && last_user > 0 && n_cached > 64;
                            if (maybe_cont) {
                                incoming = slot.task->tokens.clone();
                            }
                            const size_t n_tok = slot.prompt.tokens.get_common_prefix(slot.task->tokens);
                            const size_t n_keep = slot.task->tokens.align_text_prefix(slot.prompt.tokens, vocab);
                            if (n_keep > n_tok) {
                                SLT_INF(slot, "prompt cache text-align n_keep = %zu (token-LCP was %zu, n_tokens = %d)\n",
                                        n_keep, n_tok, slot.task->n_tokens());
                            }
                            if (maybe_cont && common_prompt_should_continue_cached(
                                        (int32_t) n_keep, n_cached, last_user, n_new)) {
                                slot.task->tokens.continue_from_cached(
                                        slot.prompt.tokens, incoming, last_user, vocab);
                                SLT_INF(slot, "prompt cache continue n_cached = %d last_user = %d n_tokens = %d (token-LCP was %zu)\n",
                                        n_cached, last_user, slot.task->n_tokens(), n_tok);
                            }
                        }

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;
                        int n_draft_keep = 0;
                        slot.spec_dft_rm_pos = -1;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt)) {
                            send_error(slot, "the current context does not logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd &&
                                    common_prompt_kv_shift_safe(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa);

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            common_context_seq_rm (ctx_tgt, slot.id, head_p, head_c);
                                            common_context_seq_add(ctx_tgt, slot.id, head_c, head_c + n_match, kv_shift);

                                            if (ctx_dft) {
                                                common_context_seq_rm (ctx_dft, slot.id, head_p, head_c);
                                                common_context_seq_add(ctx_dft, slot.id, head_c, head_c + n_match, kv_shift);
                                            }

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            // the largest pos_min required for a checkpoint to be useful
                            const auto pos_min_thold = std::max(0, pos_next - n_swa - (has_new_tokens ? 0 : 1));

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - 4, 0);
                                    const int np1 = std::min<int>(n_past + 6, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                // checkpoints with the attention window's pos_min (LLAMA_SERVER_CKPT_WINDOW_POS_MIN, hybrid)
                                const bool window_ckpt = ctx_tgt_is_hybrid && checkpoint_window_pos_min();
                                // The memory ends where the new tokens start: nothing is rolled back, so the state is complete. A slot
                                // file holds only the attention window (pos_min = pos_next - n_swa + 1) and failed the test below.
                                const bool append = append_reuse() && has_new_tokens && n_past == slot.prompt.n_tokens() &&
                                    llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id) + 1 == pos_next;
                                if (!append && pos_min >= pos_min_thold) {
                                    // search for a context checkpoint
                                    const auto it = std::find_if(
                                        slot.prompt.checkpoints.rbegin(),
                                        slot.prompt.checkpoints.rend(),
                                        [&](const auto & cur) {
                                            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
                                            SLT_TRC(slot, "checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
                                            if (window_ckpt) {
                                                // the recurrent state holds pos_max: resume at pos_max + 1, with a token left to process
                                                return cur.pos_max + 1 <= pos_next - (has_new_tokens ? 0 : 1) &&
                                                       (cur.pos_min < pos_min_thold || cur.pos_min == 0);
                                            }
                                            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
                                            if (cur.pos_max > pos_next) {
                                                return false;
                                            }
                                            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
                                        }
                                    );

                                    bool do_reset = it == slot.prompt.checkpoints.rend();

                                    if (!do_reset) {
                                        // restore the context checkpoint
                                        it->load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        it->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, it->data_spec);

                                        pos_next = window_ckpt ? std::min(pos_next, it->pos_max + 1)
                                                               : std::min(pos_next, std::max(it->pos_min + 1, it->pos_max));
                                        n_past   = std::min(slot.prompt.tokens.size_up_to_pos(pos_next), (size_t) it->n_tokens);
                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", it->pos_min, it->pos_max, it->n_tokens, n_past, (float) it->size() / 1024 / 1024);
                                    }

                                    if (do_reset) {
                                        // Hybrid seq_pos_min is max(attn, recurrent). Recurrent
                                        // only has the tail, so this branch always fires and used
                                        // to wipe a keepable LCP (f_keep ~ 1, then n_past = 0).
                                        // SWA still needs a checkpoint. GDN can roll back n_rs.
                                        if (common_keep_lcp_without_checkpoint(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa)) {
                                            SLT_INF(slot, "no checkpoint at n_past = %d pos_min = %d thold = %d; keeping LCP\n",
                                                    n_past, (int) pos_min, (int) pos_min_thold);
                                        } else {
                                            SLT_INF(slot, "forcing full prompt re-processing due to lack of cache data (see %s)\n",
                                                    "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                            pos_next = 0;
                                            n_past = 0;
                                        }
                                    }
                                }
                            }

                            // [TAG_PROMPT_LOGITS]
                            if (n_past == slot.task->n_tokens() && n_past > 0) {
                                SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                                n_past--;
                                SLT_WRN(slot, "n_past was set to %d\n", n_past);
                                pos_next = slot.prompt.tokens.pos_next(n_past);
                            }

                            // Hybrid GDN can only roll back n_rs_seq tokens (DFlash n_max).
                            // Cancel mid-generation then LCP-reuse of the prefix needs a much
                            // larger tail trim; seq_rm either aborts or leaves attn/recurrent
                            // state inconsistent and the next prefill decode IMAs.
                            // Clear target and draft together. Keeping a DFlash prefix while
                            // the target rebuilds raced the next 1024-wide GDN prefill.
                            if (n_past > 0 && common_keep_lcp_without_checkpoint(ctx_tgt_seq_rm_type, ctx_tgt_is_hybrid, n_swa)) {
                                const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                                const llama_pos p0_rm = slot.prompt.tokens.pos_next(n_past);
                                if (common_recurrent_rollback_exceeds(pos_max, p0_rm, llama_n_rs_seq(ctx_tgt))) {
                                    const common_prompt_checkpoint * ckpt = slot_prefix_checkpoint(slot, n_past);
                                    if (ckpt) {
                                        ckpt->load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        ckpt->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                        common_speculative_set_state(spec.get(), slot.id, ckpt->data_spec);
                                        n_past = (int) ckpt->n_tokens;
                                        pos_next = slot.prompt.tokens.pos_next(n_past);
                                        n_draft_keep = 0;
                                        SLT_INF(slot, "LCP needs recurrent rollback > n_rs_seq = %u; restored prefix checkpoint n_tokens = %" PRId64 " pos_max = %d\n",
                                                llama_n_rs_seq(ctx_tgt), ckpt->n_tokens, ckpt->pos_max);
                                    } else {
                                        SLT_INF(slot, "LCP n_past = %d needs recurrent rollback %d > n_rs_seq = %u; reprocessing prompt\n",
                                                n_past, (int) (pos_max - (p0_rm - 1)), llama_n_rs_seq(ctx_tgt));
                                        n_draft_keep = 0;
                                        pos_next = 0;
                                        n_past = 0;
                                        common_context_seq_rm(ctx_tgt, slot.id, -1, -1);
                                        if (ctx_dft) {
                                            common_context_seq_rm(ctx_dft, slot.id, -1, -1);
                                        }
                                    }
                                }
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = *it;
                                    if (cur.pos_max > pos_next) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        bool clear_dft = false;
                        if (n_past > 0 && ctx_dft) {
                            const llama_pos dft_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), slot.id);
                            const int32_t n_left_now = slot.task->n_tokens() - n_past;
                            // Wide prefill does not standalone-inject, so a kept
                            // draft prefix would jump on first decode. Decode
                            // leftovers inject consecutively; keep that prefix.
                            const bool leftover_prefill = common_cmoe_prefer_prefill(
                                    n_left_now, n_past, cmoe_decode_ubatch, cmoe_prefill_ubatch, false);
                            if (common_spec_clear_draft_kv(
                                    common_spec_draft_covers_keep(dft_max, n_past), leftover_prefill)) {
                                SLT_INF(slot, "clearing draft (dft_max = %d, n_past = %d, n_left = %d)\n",
                                        (int) dft_max, n_past, n_left_now);
                                clear_dft = true;
                            }
                        }

                        if (n_draft_keep <= 0) {
                            n_draft_keep = n_past;
                        }
                        if (clear_dft) {
                            n_draft_keep = 0;
                        }
                        slot.spec_dft_rm_pos = slot.prompt.tokens.pos_next(n_draft_keep);

                        slot.n_prompt_tokens_cache = n_past;
                        slot.n_prompt_tokens_processed = 0;

                        SLT_INF(slot, "prompt reuse n_past = %d / %d (n_left = %d)\n",
                                n_past, slot.task->n_tokens(), slot.task->n_tokens() - n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        if (batch.size() + slot.task->n_tokens() > n_batch) {
                            return;
                        }
                    }

                    const int64_t t_now = ggml_time_us();
                    slot.t_prompt_processing = (t_now - slot.t_start_process_prompt) / 1e3;
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    common_context_seq_rm(ctx_tgt, slot.id, p0, -1);
                    if (ctx_dft) {
                        // spec_dft_rm_pos == 0 clears the whole draft while target keeps LCP.
                        // Apply that wipe once; later prompt chunks only trim [p0, end).
                        const llama_pos p0_dft = slot.spec_dft_rm_pos >= 0 ?
                                slot.spec_dft_rm_pos : p0;
                        common_context_seq_rm(ctx_dft, slot.id, p0_dft, -1);
                        slot.spec_dft_rm_pos = -1;
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;
                    // GDN/RS: do not split ubatches at SWA/role offsets (IMA + extra
                    // graphs). Follow-up may run this path in decode phase to keep
                    // CUDA graphs; the same skip applies. last_user/turn-end still snapshot.
                    const bool cmoe_rs_prefill =
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    bool has_mtmd = false;

                    // check if we should process the image
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the image
                        size_t n_tokens_out = 0;
                        int32_t res = slot.process_mtmd_chunk(cur_token_idx, n_tokens_out);
                        if (res != 0) {
                            SLT_ERR(slot, "failed to process image, res = %d\n", res);
                            send_error(slot, "failed to process image", ERROR_TYPE_SERVER);
                            slot.release();
                            // leave this slot: the loop would read the released task
                            return;
                        }

                        slot.n_prompt_tokens_processed += n_tokens_out;

                        // add the image chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            slot.prompt.tokens.push_back(chunk.get()); // copy
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    // Ngram leftover: fill at spec-verify n_tokens so CUDA graphs
                    // stay captured. DFlash/MTP keeps the full decode ubatch;
                    // 3-token GDN leftovers scramble recurrent state.
                    int32_t n_prompt_fill = n_batch;
                    const int32_t spec_n_max = common_speculative_n_max(&params_base.speculative);
                    const bool decode_leftover = cmoe_phase_batching && !cmoe_phase_prefill;
                    const bool ngram_leftover = common_cmoe_use_ngram_leftover_graph(
                            decode_leftover, ctx_dft != nullptr);
                    if (ngram_leftover) {
                        n_prompt_fill = std::min(n_prompt_fill, common_cmoe_graph_batch(
                                cmoe_decode_ubatch, spec_n_max));
                    }
                    const bool leftover_spec_logits = common_cmoe_leftover_match_spec_logits(
                            ngram_leftover, spec_n_max);

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_prompt_fill) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            slot.prompt.tokens.pos_next(),
                            slot.need_embd() || leftover_spec_logits);
                        slot.prompt.tokens.push_back(cur_tok);

                        slot.n_prompt_tokens_processed++;

                        // End the ubatch only at last-user or a spaced role/tool node.
                        // Breaking at every historical role split GDN prefill into
                        // many graphs; FreeToken restores the shared prefix node.
                        if (do_checkpoint) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;
                            const int64_t n_last = checkpoints.empty() ? (int64_t) -1 : checkpoints.back().n_tokens;
                            if (common_checkpoint_should_split_ubatch(
                                    common_checkpoint_should_break(
                                            pos == last_user_pos,
                                            spans.is_prefix_anchor(pos),
                                            last_user_pos >= 0,
                                            n_last,
                                            pos,
                                            params_base.checkpoint_min_step),
                                    n_last,
                                    pos,
                                    slot.task->n_tokens(),
                                    32,
                                    cmoe_rs_prefill)) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        // Skip on hybrid GDN wide prefill: those offsets split the
                        // ubatch and were the IMA path. Anchors above still break.
                        // n_ubatch changes with cmoe phase batching, so this must not be static.
                        // Phase batching keeps only the last offset: the held-back tail ran as an
                        // extra decode-phase chunk, a full expert pass (~2 s) on CPU-MoE models.
                        if (do_checkpoint && !cmoe_rs_prefill) {
                            const int checkpoint_offsets[] = {4, 4 + n_ubatch};
                            const int n_offsets = cmoe_phase_batching ? 1 : 2;

                            bool should_break = false;
                            for (int i = 0; i < n_offsets; ++i) {
                                const int offset = checkpoint_offsets[i];
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_anchor = spans.is_prefix_anchor(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    const bool prompt_done = slot.prompt.n_tokens() == slot.task->n_tokens();

                    // entire prompt has been processed
                    if (prompt_done) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        slot.n_decoded = 0;
                        slot.i_batch   = batch.size() - 1;

                        slot.init_sampler();
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    {
                        const int64_t n_last = slot.prompt.checkpoints.empty()
                            ? (int64_t) -1 : slot.prompt.checkpoints.back().n_tokens;
                        const bool want_break = common_checkpoint_should_break(
                                is_last_user_message,
                                is_anchor,
                                last_user_pos >= 0,
                                n_last,
                                n_tokens_start,
                                params_base.checkpoint_min_step);
                        do_checkpoint = do_checkpoint && common_checkpoint_should_snapshot(
                                want_break,
                                prompt_done,
                                near_prompt_end,
                                cmoe_rs_prefill,
                                last_user_pos >= 0,
                                n_last >= 0);
                    }

                    llama_pos pos_min = -1;
                    llama_pos pos_max = -1;
                    if (do_checkpoint) {
                        pos_min = checkpoint_pos_min(slot);
                        pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);
                        if (pos_min < 0) {
                            do_checkpoint = false;
                        }
                    }
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        // last-user is the truncation radix node. Do not
                        // density-skip it: a follow-up that edits the last
                        // assistant reply must restore here, not an old prefix.
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max,
                                is_last_user_message ? 0 : 32);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
        }
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off, llama_batch & batch_view) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // Attribute generation-phase target decode wall time to active generating slots.
        // With combined DFlash the fused inject runs in this graph; process() may only sync later.
        const bool any_generating = std::any_of(slots.begin(), slots.end(), [](const server_slot & s) {
            return s.state == SLOT_STATE_GENERATING;
        });
        const int64_t t_dec0 = any_generating ? ggml_time_us() : 0;

        // Apply tree inputs for the isolated slot that packed a flat tree batch.
        server_slot * tree_slot = nullptr;
        for (auto & slot : slots) {
            if (slot.spec_tree_verify && !slot.spec_i_batch.empty() &&
                    !slot.spec_tree.parents.empty()) {
                tree_slot = &slot;
                break;
            }
        }
        if (tree_slot) {
            const int32_t n_tree = (int32_t) tree_slot->spec_tree.parents.size();
            if (batch_view.n_tokens != n_tree || batch_view.n_seq_id == nullptr) {
                throw std::runtime_error("tree verify batch was split or has no sequence metadata");
            }
            for (int32_t i = 0; i < n_tree; ++i) {
                if (batch_view.n_seq_id[i] != 1 || batch_view.seq_id[i][0] != tree_slot->id) {
                    throw std::runtime_error("tree verify batch is not isolated to one sequence");
                }
            }
            if (!llama_set_tree_parent_ids(ctx_tgt, tree_slot->spec_tree.parents.data(), n_tree) ||
                    !llama_set_tree_visibility(
                    ctx_tgt,
                    tree_slot->spec_tree.visibility.data(),
                    n_tree)) {
                llama_set_tree_parent_ids(ctx_tgt, nullptr, 0);
                throw std::runtime_error("invalid tree verify inputs");
            }
        }

        const int ret = llama_decode(ctx_tgt, batch_view);

        if (tree_slot && ret == 0) {
            llama_synchronize(ctx_tgt);
        }

        if (cmoe_phase_prefill &&
                llama_get_runtime_ubatch(ctx_tgt) < (uint32_t) cmoe_prefill_ubatch) {
            // Graph reserve may shrink the live ubatch; stay in prefill and retry 1024 next request.
            SRV_WRN("cmoe prefill ubatch fell back to %u (wanted %d); staying in prefill\n",
                    llama_get_runtime_ubatch(ctx_tgt), cmoe_prefill_ubatch);
        }

        if (tree_slot) {
            llama_set_tree_parent_ids(ctx_tgt, nullptr, 0);
            llama_set_tree_visibility(ctx_tgt, nullptr, 0);
        }

        if (any_generating && ret == 0) {
            const int64_t dt = ggml_time_us() - t_dec0;
            for (auto & slot : slots) {
                if (slot.state == SLOT_STATE_GENERATING) {
                    slot.t_verify_us += dt;
                    slot.n_verify_calls++;
                }
            }
        }

        metrics.on_decoded(slots);

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    if (cmoe_phase_prefill && !cmoe_prefill_oom) {
                        const int32_t half = cmoe_active_ubatch / 2;
                        set_cmoe_batch_phase(false);
                        // Hybrid caches accept a wide ubatch before the graph runs.
                        // seq_rm cannot undo that, so the same positions are invalid.
                        llama_pos batch_pos = std::numeric_limits<llama_pos>::max();
                        if (batch_view.pos) {
                            for (int32_t i = 0; i < batch_view.n_tokens; ++i) {
                                batch_pos = std::min(batch_pos, batch_view.pos[i]);
                            }
                        }
                        bool stuck = false;
                        if (auto * mem = llama_get_memory(ctx_tgt)) {
                            for (auto & slot : slots) {
                                if (slot.is_processing() && llama_memory_seq_pos_max(mem, slot.id) >= batch_pos) {
                                    stuck = true;
                                    break;
                                }
                            }
                        }
                        if (!stuck) {
                            if (cmoe_prefill_stepdown && half > cmoe_decode_ubatch) {
                                // the reserve fit, but not the memory that the ops need on top of it
                                cmoe_prefill_cap = half;
                                set_cmoe_batch_phase(true);
                                if (cmoe_phase_prefill) {
                                    SRV_WRN("prefill compute OOM (ret = %d); retrying the batch at ubatch %d\n", ret, cmoe_active_ubatch);
                                    return false;
                                }
                            }
                            SRV_ERR("prefill compute OOM (ret = %d); falling back to decode ubatch\n", ret);
                            return false;
                        }
                        if (cmoe_prefill_stepdown && half > cmoe_decode_ubatch) {
                            // the reserve fit, but not the memory that the ops need on top of it
                            cmoe_prefill_cap = half;
                            SRV_WRN("prefill OOM (ret = %d) left sequence positions in place; restarting the prompt at ubatch %d\n", ret, half);
                        } else {
                            cmoe_prefill_oom = true;
                            SRV_WRN("prefill OOM (ret = %d) left sequence positions in place; restarting the prompt at decode ubatch\n", ret);
                        }
                        for (auto & slot : slots) {
                            if (slot.is_processing()) {
                                slot.prompt_clear();
                            }
                        }
                        cmoe_restart_prompt = true;
                        return false;
                    }
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (tree_slot == nullptr && !common_speculative_process(spec.get(), batch_view)) {
            SRV_WRN("%s", "failed to process speculative batch; continuing without draft update\n");
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off, llama_batch & batch_view) {
        // for checking if a given batch index is inside batch_view
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch_view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;
                maybe_checkpoint_now(slot, "prompt end", 0);

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.n_decoded += 1;

            if (slot.n_decoded == 1) {
                slot.t_start_generation = t_now;
                slot.t_print_last = t_now;
                slot.n_decoded_last = 0;
                slot.t_prompt_processing = (slot.t_start_generation - slot.t_start_process_prompt) / 1e3;
                metrics.on_prompt_eval(slot);
            }

            slot.t_token_generation = std::max<int64_t>(1, t_now - slot.t_start_generation) / 1e3;

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                metrics.on_prediction(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // Tree-attention verify: walk tree logits, then commit the accepted path.
            if (slot.spec_tree_verify && slot.spec_tree.n_nodes > 0) {
                const int N = 1 + slot.spec_tree.n_nodes;
                GGML_ASSERT((int) slot.spec_i_batch.size() == N);
                GGML_ASSERT(!slot.spec_ckpt.empty());

                // Walk from the root using the target posterior at each visited node.
                llama_tokens accepted;
                accepted.reserve((size_t) N);
                std::vector<int32_t> accepted_path = { 0 };
                accepted_path.reserve((size_t) N);
                int current = 0;
                while (true) {
                    GGML_ASSERT(current >= 0 && current < N);
                    const llama_token id = common_sampler_sample(
                            slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch[(size_t) current]);
                    if (id < 0 || id >= llama_vocab_n_tokens(vocab)) {
                        throw std::runtime_error(string_format(
                                "tree verifier sampled invalid token %d at node %d (batch row %d, direct commits %d)",
                                id, current, slot.spec_i_batch[(size_t) current], slot.n_tree_direct_commits));
                    }
                    const auto & children = slot.spec_tree.child_maps[(size_t) current];
                    auto it = children.find(id);
                    if (it == children.end()) {
                        common_sampler_accept(slot.smpl.get(), id, true);
                        accepted.push_back(id);
                        break;
                    }
                    common_sampler_accept(slot.smpl.get(), id, true);
                    accepted.push_back(id);
                    current = it->second;
                    accepted_path.push_back(current);
                }
                GGML_ASSERT(!accepted.empty());

                const size_t n_acc_draft = accepted.size() - 1; // excludes bonus token
                const llama_token root_tok = slot.sampled;

                if (trace > 0) {
                    SLT_DBG(slot, "tree-verify: accepted %zu/%d draft tokens (N=%d)\n",
                            n_acc_draft, slot.spec_tree.n_nodes, N);
                }

                bool direct_committed = false;
                // A root-only tree path is cheaper and more stable to re-decode.
                if (n_acc_draft > 0 && llama_dflash_tree_direct_commit_enabled() &&
                        llama_can_commit_tree_path(slot.ctx_tgt, N)) {
                    std::vector<int32_t> rows;
                    rows.reserve(accepted_path.size());
                    for (int32_t flat : accepted_path) {
                        rows.push_back(slot.spec_i_batch[(size_t) flat] - off);
                    }
                    const bool target_committed = llama_commit_tree_path(
                            slot.ctx_tgt, slot.id, accepted_path.data(), (int32_t) accepted_path.size());
                    const bool injected = target_committed &&
                        common_speculative_process_tree_path(spec.get(), batch_view, rows);
                    direct_committed = target_committed && injected;
                    if (direct_committed) {
                        slot.n_tree_direct_commits++;
                        const auto & ckpt = slot.spec_ckpt;
                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        slot.prompt.tokens.push_back(root_tok);
                        for (size_t i = 0; i < n_acc_draft; ++i) {
                            slot.prompt.tokens.push_back(accepted[i]);
                        }
                    }
                }

                if (!direct_committed) {
                    const auto & ckpt = slot.spec_ckpt;
                    ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    common_context_seq_rm(slot.ctx_tgt, slot.id, ckpt.pos_max + 1, -1);
                    if (slot.ctx_dft) {
                        ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        common_context_seq_rm(slot.ctx_dft, slot.id, ckpt.pos_max + 1, -1);
                    }
                    slot.prompt.tokens.keep_first(ckpt.n_tokens);

                    const int32_t n_commit = 1 + (int32_t) n_acc_draft;
                    llama_batch commit = llama_batch_init(n_commit, 0, 1);
                    common_batch_clear(commit);
                    llama_pos pos = slot.prompt.tokens.pos_next();
                    common_batch_add(commit, root_tok, pos++, { slot.id }, n_acc_draft == 0);
                    slot.prompt.tokens.push_back(root_tok);
                    for (size_t i = 0; i < n_acc_draft; i++) {
                        const bool last = (i + 1 == n_acc_draft);
                        common_batch_add(commit, accepted[i], pos++, { slot.id }, last);
                        slot.prompt.tokens.push_back(accepted[i]);
                    }
                    llama_set_tree_parent_ids(slot.ctx_tgt, nullptr, 0);
                    llama_set_tree_visibility(slot.ctx_tgt, nullptr, 0);
                    const int64_t t_commit0 = ggml_time_us();
                    const int rc = llama_decode(slot.ctx_tgt, commit);
                    bool injected = false;
                    if (rc == 0) {
                        llama_synchronize(slot.ctx_tgt);
                    }
                    slot.t_verify_us += ggml_time_us() - t_commit0;
                    if (rc == 0) {
                        injected = common_speculative_process(spec.get(), commit);
                    }
                    llama_batch_free(commit);
                    if (rc != 0 || !injected) {
                        throw std::runtime_error(string_format(
                                "tree verify commit failed: decode=%d injection=%d", rc, (int) injected));
                    }
                }

                common_speculative_accept(spec.get(), slot.id, (uint16_t) n_acc_draft);

                // Trim draft-model memory past committed end.
                common_context_seq_rm(slot.ctx_tgt, slot.id, slot.prompt.tokens.pos_next(), -1);
                if (slot.ctx_dft) {
                    common_context_seq_rm(slot.ctx_dft, slot.id, slot.prompt.tokens.pos_next(), -1);
                }

                const int64_t t_now = ggml_time_us();
                slot.t_token_generation = std::max<int64_t>(1, t_now - slot.t_start_generation) / 1e3;
                slot.n_draft_accepted += (int32_t) n_acc_draft;
                slot.n_draft_verif_steps += 1;
                if (slot.n_accepted_per_pos.empty()) {
                    slot.n_accepted_per_pos.resize(common_speculative_n_max(&params_base.speculative), 0);
                }
                for (size_t i = 0; i < n_acc_draft && i < slot.n_accepted_per_pos.size(); ++i) {
                    slot.n_accepted_per_pos[i]++;
                }

                slot.sampled = accepted.back();

                for (size_t i = 0; i < accepted.size(); ++i) {
                    completion_token_output result;
                    result.tok          = accepted[i];
                    result.text_to_send = common_token_to_piece(
                            slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                    result.prob         = 1.0f;
                    slot.n_decoded += 1;
                    if (!process_token(result, slot)) {
                        slot.print_timings();
                        send_final_response(slot);
                        metrics.on_prediction(slot);
                        slot.release();
                        return;
                    }
                }

                slot.print_timings_tg();
                SLT_DBG(slot, "tree-verify done: accepted %zu/%d, new n_tokens=%d\n",
                        n_acc_draft, slot.spec_tree.n_nodes, slot.prompt.n_tokens());

                slot.spec_tree_verify = false;
                slot.spec_tree = {};
                slot.spec_i_batch.clear();
                slot.spec_draft.clear();
                return;
            }

            // save the original draft size (optimistically inserted into prompt)
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // verify and try to accept the draft
            {
                // Only a checkpoint restore replays accepted tokens. The rollback is at most n_draft.
                common_sampler_ptr smpl_save;
                if (spec_needs_target_checkpoint(n_draft)) {
                    smpl_save.reset(common_sampler_clone(slot.smpl.get()));
                }

                GGML_ASSERT(slot.spec_i_batch.size() == n_draft + 1);
                auto accepted = common_sampler_sample_and_accept_n(
                        slot.smpl.get(), slot.ctx_tgt, slot.spec_i_batch, slot.spec_draft, false, &slot.spec_draft_probs);
                slot.spec_i_batch.clear();

                GGML_ASSERT(accepted.size() >= 1);

                const size_t n_draft_eff = n_draft;

                const uint32_t n_rollback = (uint32_t) (n_draft_eff + 1 - accepted.size());

                // check for partial draft acceptance
                if (n_rollback > 0) {
                    if (spec_needs_target_checkpoint(n_rollback)) {
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n",
                                    accepted.size() - 1, n_draft_eff);
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_draft = std::move(accepted);
                        slot.spec_draft_probs.clear();

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        {
                            ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                            common_context_seq_rm(slot.ctx_tgt, slot.id, ckpt.pos_max + 1, -1);
                        }

                        if (slot.ctx_dft) {
                            ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);

                            common_context_seq_rm(slot.ctx_dft, slot.id, ckpt.pos_max + 1, -1);
                        }

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        if (slot.backend_sampling) {
                            slot.backend_sampling = llama_set_sampler(
                                slot.ctx_tgt, slot.id, common_sampler_get(smpl_save.get()));
                        }

                        slot.smpl = std::move(smpl_save);

                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft_eff);
                }

                common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);

                slot.spec_draft = std::move(accepted);

            }

            const int64_t t_now = ggml_time_us();

            const auto ids = std::move(slot.spec_draft);

            slot.t_token_generation = std::max<int64_t>(1, t_now - slot.t_start_generation) / 1e3;

            // update how many tokens out of those tested were accepted
            slot.n_draft_accepted += ids.size() - 1;
            slot.n_draft_verif_steps += 1;

            if (slot.n_accepted_per_pos.empty()) {
                slot.n_accepted_per_pos.resize(common_speculative_n_max(&params_base.speculative), 0);
            }
            for (size_t i = 0; i < ids.size() - 1 && i < slot.n_accepted_per_pos.size(); ++i) {
                slot.n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - (int32_t) n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            common_context_seq_rm(slot.ctx_tgt, slot.id, slot.prompt.tokens.pos_next(), -1);
            if (slot.ctx_dft) {
                common_context_seq_rm(slot.ctx_dft, slot.id, slot.prompt.tokens.pos_next(), -1);
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // TODO: set result.probs

                slot.n_decoded += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    metrics.on_prediction(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) ids.size() - 1, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    int get_slot_n_ctx() {
        return slots.back().n_ctx;
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
    // release the busy state now: a delayed idle transition must not be lost on shutdown
    impl->power.reset();
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    return server_context_meta {
        /* build_info             */ std::string(llama_build_info()),
        /* model_name             */ impl->model_name,
        /* model_aliases          */ impl->model_aliases,
        /* model_tags             */ impl->model_tags,
        /* model_path             */ impl->params_base.model.path,
        /* has_mtmd               */ impl->mctx != nullptr,
        /* has_inp_image          */ impl->chat_params.allow_image,
        /* has_inp_audio          */ impl->chat_params.allow_audio,
        /* has_inp_video          */ impl->chat_params.allow_video,
        /* json_ui_settings       */ impl->json_ui_settings,
        /* slot_n_ctx             */ impl->get_slot_n_ctx(),
        /* pooling_type           */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params            */ impl->chat_params,
        /* chat_template_caps     */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str          */ bos_token_str,
        /* eos_token_str          */ eos_token_str,
        /* fim_pre_token          */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token          */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token          */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token          */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token          */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token          */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog         */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type       */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens   */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train      */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp       */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params         */ llama_model_n_params(impl->model_tgt),
        /* model_size             */ llama_model_size(impl->model_tgt),
        /* model_ftype            */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
    impl->queue_tasks.on_sleeping_state([this](bool sleeping) {
        if (sleeping) {
            impl->callback_state(SERVER_STATE_SLEEPING, {});
        }
        // for sleeping == false, event is emitted by load_model()
    });
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        // message delimiters for checkpointing
        auto delimiters = common_chat_msg_delimiters_parse(json_value(data, "message_delimiters", json::array()));
        delimiters.tokenize(ctx_server.vocab);

        llama_tokens think_start;
        const auto think_start_tag = json_value(data, "thinking_start_tag", std::string());
        if (!think_start_tag.empty()) {
            think_start = common_tokenize(ctx_server.vocab, think_start_tag, false, true);
        }
        std::vector<llama_tokens> think_ends;
        if (data.contains("thinking_end_tags") && data.at("thinking_end_tags").is_array()) {
            for (const auto & tag : data.at("thinking_end_tags")) {
                if (!tag.is_string()) {
                    continue;
                }
                const auto text = tag.get<std::string>();
                if (text.empty()) {
                    continue;
                }
                think_ends.push_back(common_tokenize(ctx_server.vocab, text, false, true));
            }
        }

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            if (const int n_moved = task.tokens.diffpin_float(ctx_server.vocab)) {
                SRV_INF("diffpin: moved %d tokens to the end of the head\n", n_moved);
            }
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->slot_n_ctx,
                    meta->logit_bias_eog,
                    data);
            // GDN/RS: common_init zeros n_cache_reuse. Do not let a request re-enable KV shift.
            if (params.n_cache_reuse == 0) {
                task.params.n_cache_reuse = 0;
            }

            task.params.message_spans = task.tokens.find_message_spans(delimiters, think_start, think_ends);
            auto add_marker_tool_anchors = [&](const std::string & text) {
                if (!common_chat_looks_like_marker(text)) {
                    return;
                }
                const llama_tokens toks = common_tokenize(ctx_server.vocab, text, false, true);
                // get_tokens() asserts when mtmd placeholders are present; scan text tokens only.
                const llama_tokens mtmd_text = task.tokens.has_mtmd ? task.tokens.get_text_tokens() : llama_tokens{};
                const llama_tokens & prompt_tokens = task.tokens.has_mtmd ? mtmd_text : task.tokens.get_tokens();
                task.params.message_spans.add_token_pattern_anchors(
                        prompt_tokens, toks, COMMON_CHAT_ANCHOR_TOOL);
            };
            if (data.contains("preserved_tokens") && data.at("preserved_tokens").is_array()) {
                for (const auto & tag : data.at("preserved_tokens")) {
                    if (!tag.is_string()) {
                        continue;
                    }
                    add_marker_tool_anchors(tag.get<std::string>());
                }
            }
            for (const auto & trig : task.params.sampling.grammar_triggers) {
                if (trig.type != COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN &&
                        trig.type != COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
                    continue;
                }
                add_marker_tool_anchors(trig.value);
            }

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks));
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }
                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // metrics definition: https://prometheus.io/docs/practices/naming/#metric-names
        json all_metrics_def = json {
            {"counter", {{
                    {"name",  "prompt_tokens_total"},
                    {"help",  "Number of prompt tokens processed."},
                    {"value",  (uint64_t) res_task->n_prompt_tokens_processed_total}
            }, {
                    {"name",  "prompt_seconds_total"},
                    {"help",  "Prompt process time"},
                    {"value",  (uint64_t) res_task->t_prompt_processing_total / 1.e3}
            }, {
                    {"name",  "tokens_predicted_total"},
                    {"help",  "Number of generation tokens processed."},
                    {"value",  (uint64_t) res_task->n_tokens_predicted_total}
            }, {
                    {"name",  "tokens_predicted_seconds_total"},
                    {"help",  "Predict process time"},
                    {"value",  (uint64_t) res_task->t_tokens_generation_total / 1.e3}
            }, {
                    {"name",  "n_decode_total"},
                    {"help",  "Total number of llama_decode() calls"},
                    {"value",  res_task->n_decode_total}
            }, {
                    {"name",  "n_tokens_max"},
                    {"help",  "Largest observed n_tokens."},
                    {"value",  res_task->n_tokens_max}
            }}},
            {"gauge", {{
                    {"name",  "prompt_tokens_seconds"},
                    {"help",  "Average prompt throughput in tokens/s."},
                    {"value",  res_task->n_prompt_tokens_processed ? 1.e3 / res_task->t_prompt_processing * res_task->n_prompt_tokens_processed : 0.}
            },{
                    {"name",  "predicted_tokens_seconds"},
                    {"help",  "Average generation throughput in tokens/s."},
                    {"value",  res_task->n_tokens_predicted ? 1.e3 / res_task->t_tokens_generation * res_task->n_tokens_predicted : 0.}
            },{
                    {"name",  "requests_processing"},
                    {"help",  "Number of requests processing."},
                    {"value",  (uint64_t) res_task->n_processing_slots}
            },{
                    {"name",  "requests_deferred"},
                    {"help",  "Number of requests deferred."},
                    {"value",  (uint64_t) res_task->n_tasks_deferred}
            },{
                    {"name",  "n_busy_slots_per_decode"},
                    {"help",  "Average number of busy slots per llama_decode() call"},
                    {"value",  (float) res_task->n_busy_slots_total / std::max((float) res_task->n_decode_total, 1.f)}
            }}}
        };

        std::stringstream prometheus;

        for (const auto & el : all_metrics_def.items()) {
            const auto & type        = el.key();
            const auto & metrics_def = el.value();

            for (const auto & metric_def : metrics_def) {
                const std::string name = metric_def.at("name");
                const std::string help = metric_def.at("help");

                auto value = json_value(metric_def, "value", 0.);
                prometheus << "# HELP llamacpp:" << name << " " << help  << "\n"
                            << "# TYPE llamacpp:" << name << " " << type  << "\n"
                            << "llamacpp:"        << name << " " << value << "\n";
            }
        }

        res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->t_start);
        res->content_type = "text/plain; version=0.0.4";
        res->status = 200;
        res->data = prometheus.str();
        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_METRICS);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        // TODO: get rid of this dynamic_cast
        auto * res_task = dynamic_cast<server_task_result_metrics*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->slots_data);
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        task_params tparams;
        tparams.sampling = params.sampling;
        json default_generation_settings_for_props = json {
            { "params", tparams.to_json(true) },
            { "n_ctx",  meta->slot_n_ctx },
        };

        std::string tmpl_default = common_chat_templates_source(meta->chat_params.tmpls.get(), "");
        std::string tmpl_tools   = common_chat_templates_source(meta->chat_params.tmpls.get(), "tool_use");

        json props = {
            { "default_generation_settings", default_generation_settings_for_props },
            { "total_slots",                 params.n_parallel },
            { "model_alias",                 meta->model_name },
            { "model_ftype",                 meta->model_ftype },
            { "model_path",                  meta->model_path },
            { "modalities",                  json {
                {"vision", meta->has_inp_image},
                {"video",  meta->has_inp_video},
                {"audio",  meta->has_inp_audio},
            } },
            { "media_marker",                get_media_marker() },
            { "endpoint_slots",              params.endpoint_slots },
            { "endpoint_props",              params.endpoint_props },
            { "endpoint_metrics",            params.endpoint_metrics },
            { "ui",                          params.ui },
            { "ui_settings",                 meta->json_ui_settings },
            { "chat_template",               tmpl_default },
            { "chat_template_caps",          meta->chat_template_caps },
            { "bos_token",                   meta->bos_token_str },
            { "eos_token",                   meta->eos_token_str },
            { "build_info",                  meta->build_info },
            { "is_sleeping",                 queue_tasks.is_sleeping() },
            { "cors_proxy_enabled",          params.ui_mcp_proxy },
        };
        if (params.use_jinja) {
            if (!tmpl_tools.empty()) {
                props["chat_template_tool_use"] = tmpl_tools;
            }
        }
        res->ok(props);
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, ctx_server.mctx, req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = action;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, ctx_server.mctx, req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR);
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(ctx_server.vocab, ctx_server.mctx, req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        json models = {
            {"models", {
                {
                    {"name",  meta->model_name},
                    {"model", meta->model_name},
                    {"modified_at", ""},
                    {"size", ""},
                    {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                    {"type", "model"},
                    {"description", ""},
                    {"tags", {""}},
                    {"capabilities", meta->has_mtmd ? json({"completion","multimodal"}) : json({"completion"})},
                    {"parameters", ""},
                    {"details", {
                        {"parent_model", ""},
                        {"format", "gguf"},
                        {"family", ""},
                        {"families", {""}},
                        {"parameter_size", ""},
                        {"quantization_level", ""}
                    }}
                }
            }},
            {"object", "list"},
            {"data", {
                get_model_info(),
            }}
        };

        res->ok(models);
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens");
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_decision = [this](const server_http_req & req) {
        auto res = create_response();
        json body;
        try {
            body = json::parse(req.body);
        } catch (const json::exception & e) {
            res->error(format_error_response(std::string("invalid decision request: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        server_task task(SERVER_TASK_TYPE_DECISION);
        task.id               = res->rd.get_new_id();
        task.decision_request = std::move(body);
        res->rd.post_task(std::move(task));

        auto result = res->rd.next(req.should_stop);
        if (!result) {
            return res; // the client went away
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_rerank = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
            res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);

        // if true, use TEI API format, otherwise use Jina API format
        // Jina: https://jina.ai/reranker/
        // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
        bool is_tei_format = body.contains("texts");

        json query;
        if (body.count("query") == 1) {
            query = body.at("query");
            if (!query.is_string()) {
                res->error(format_error_response("\"query\" must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        } else {
            res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::vector<std::string> documents = json_value(body, "documents",
                                             json_value(body, "texts", std::vector<std::string>()));
        if (documents.empty()) {
            res->error(format_error_response("\"documents\" must be a non-empty string array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        int top_n = json_value(body, "top_n", (int)documents.size());

        // create and queue the task
        json responses = json::array();
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            tasks.reserve(documents.size());
            for (size_t i = 0; i < documents.size(); i++) {
                auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query, documents[i]);
                server_task task = server_task(SERVER_TASK_TYPE_RERANK);
                task.id     = rd.get_new_id();
                task.tokens = std::move(tmp);
                tasks.push_back(std::move(task));
            }
            rd.post_tasks(std::move(tasks));
        }

        // wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);

        // collect results
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
                responses.push_back(res->to_json());
            }
        }

        // write JSON response
        json root = format_response_rerank(
            body,
            meta->model_name,
            responses,
            is_tei_format,
            documents,
            top_n);

        res->ok(root);
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

json server_routes::get_model_info() const {
    return json {
        {"id",       meta->model_name},
        {"aliases",  meta->model_aliases},
        {"tags",     meta->model_tags},
        {"object",   "model"},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta->model_vocab_type},
            {"n_vocab",     meta->model_vocab_n_tokens},
            {"n_ctx",       meta->slot_n_ctx},
            {"n_ctx_train", meta->model_n_ctx_train},
            {"n_embd",      meta->model_n_embd_inp},
            {"n_params",    meta->model_n_params},
            {"size",        meta->model_size},
            {"ftype",       meta->model_ftype},
        }},
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    auto tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true);
    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize");
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const llama_vocab * vocab, mtmd_context * mctx, const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    json body_parsed = oaicompat_chat_params_parse(
            body,
            meta->chat_params,
            files);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(mctx, prompt.get<std::string>(), files, true).size();
    } else {
        n_tokens = tokenize_mixed(vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}
