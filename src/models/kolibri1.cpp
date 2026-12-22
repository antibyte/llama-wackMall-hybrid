#include "models.h"
#include "llama-expert-lookahead.h"
#include "llama-expert-tier.h"
#include "llama-kv-cache-iswa.h"

#include <map>

// Aleph Alpha Kolibri 1
// Qwen3-MoE GQA with per-head q/k RMSNorm.
// Sliding-window layers use RoPE; full-attention layers use no positional encoding.
// Sandwich norms around attention and the MoE block.
// Every layer is MoE plus one ungated shared expert.
// Router: top-k on (logits + expert_bias), weights are unbiased sigmoid(logits).
//
// Kolibri-1.1 (Bienenelfe 1.1, ported from ggml-org/llama.cpp#32891): a dense FFN prefix, and sparse attention
// in the full-attention layers. A query routes over the first KV head with the 12 queries of its group. The score
// of a key is the mean over these 12 heads: ReLU(q*k)/sqrt(n_embd_head), with q and k rounded to NVFP4. It then
// attends to the top_k best keys, its first N_SINK and its last N_RECENT keys. Indexers choose the pool of keys to
// select from: the whole context, or for contexts longer than the pool, the best blocks of consecutive keys, scored
// by the mean of their keys. Reindexers select from the pool of the preceding indexer. Some full-attention layers
// read the K/V of an earlier one. The sparse layers attend over K/V rounded to NVFP4.

// the leading and the most recent keys every sparse query attends to
static constexpr int32_t KOLIBRI_N_SINK   = 8;
static constexpr int32_t KOLIBRI_N_RECENT = 128;

void llama_model_kolibri1::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,                hparams.expert_gating_func);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,               hparams.expert_weights_norm, false);
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW,          hparams.n_swa);

    hparams.n_expert_shared = 1;
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,               hparams.n_expert_shared, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    if (hparams.n_ff_shexp == 0) {
        // test-llama-archs omits this key; real GGUFs store the shared expert width
        hparams.n_ff_shexp = hparams.n_ff_exp * hparams.n_expert_shared;
    }

    if (hparams.n_swa == 0) {
        throw std::runtime_error("kolibri1: sliding_window must be > 0");
    }
    if (hparams.n_expert_shared != 1) {
        throw std::runtime_error(format("kolibri1: expected exactly 1 shared expert, got %u", hparams.n_expert_shared));
    }
    // upstream-converted GGUFs (Aleph-Alpha/Bienenelfe-1.1-GGUF, bartowski) store SIGMOID, but upstream's kolibri1
    // graph always selects on logits + bias and weights by the unbiased sigmoid, which is SIGMOID_LOGIT_ADD here
    if (hparams.expert_gating_func == LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID) {
        hparams.expert_gating_func = LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID_LOGIT_ADD;
    }
    if (hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID_LOGIT_ADD) {
        throw std::runtime_error(format("kolibri1: expected expert_gating_func %d (sigmoid_logit_add), got %u",
                    (int) LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID_LOGIT_ADD, hparams.expert_gating_func));
    }

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    uint32_t swa_period = 5;
    if (ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, swa_period, false)) {
        hparams.set_swa_pattern(swa_period);
    } else if (!ml.get_key_or_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, hparams.n_layer())) {
        hparams.set_swa_pattern(5);
    }

    hparams.rope_freq_base_train_swa  = hparams.rope_freq_base_train;
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA, hparams.rope_freq_base_train_swa, false);

    // Kolibri-1.1: a dense FFN prefix
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT, hparams.n_layer_dense_lead, false);
    if (hparams.n_layer_dense_lead >= hparams.n_layer() || (hparams.n_layer_dense_lead > 0 && hparams.n_ff(0) == 0)) {
        throw std::runtime_error("kolibri1: invalid dense prefix configuration");
    }

    // Kolibri-1.1: sparse attention in the full-attention layers
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k, false);
    if (hparams.indexer_top_k > 0) {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   n_pool_block);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, n_pool_blocks);
        ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer());
        ml.get_key_or_arr(LLM_KV_ATTENTION_KV_SOURCE_MAP, hparams.kv_source_impl,       hparams.n_layer());

        if (n_pool_block == 0 || n_pool_blocks == 0 || hparams.n_embd_head_k() % 16 != 0 ||
                hparams.n_embd_head_k() != hparams.n_embd_head_v()) {
            throw std::runtime_error("Kolibri-1.1: invalid sparse attention configuration");
        }

        bool has_indexer = false;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            const uint32_t il_src = hparams.kv_source(il);
            const bool     swa    = hparams.is_swa(il);
            // reindexers need a preceding indexer, K/V come from an earlier full-attention layer
            if ((swa && (hparams.is_indexer_full(il) || il_src != il)) ||
                (!swa && !hparams.is_indexer_full(il) && !has_indexer) ||
                (!swa && (il_src > il || hparams.is_swa(il_src) || !hparams.has_kv(il_src)))) {
                throw std::runtime_error(format("Kolibri-1.1: invalid indexer or KV source for layer %u", il));
            }
            has_indexer |= !swa && hparams.is_indexer_full(il);
        }
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_kolibri1::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    if (n_expert == 0 || n_expert_used == 0) {
        throw std::runtime_error("kolibri1: n_expert and n_expert_used must be > 0");
    }

    const int64_t n_ff_exp   = hparams.n_ff_exp;
    const int64_t n_ff_shexp = hparams.n_ff_shexp;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, 0);

        // Kolibri-1.1: layers reading the K/V of another layer have no K/V projections
        if (hparams.has_kv(i)) {
            create_tensor_qkv(layer, i, n_embd, n_embd_head_k * n_head, n_embd_k_gqa, n_embd_v_gqa, 0);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);
        } else {
            layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", i), {n_embd, n_embd_head_k * n_head}, 0);
        }
        layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_k * n_head, n_embd}, 0);

        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, 0);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, 0);

        // Kolibri-1.1: the leading layers of a dense prefix have a dense FFN instead of the MoE
        if ((uint32_t) i < hparams.n_layer_dense_lead) {
            const int64_t n_ff = hparams.n_ff(i);
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff}, 0);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff, n_embd}, 0);
            continue;
        }

        layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, 0);
        layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, 0);

        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,   n_embd, n_expert}, 0);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {  n_embd, n_ff_exp, n_expert}, 0);

        layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {    n_embd, n_ff_shexp}, 0);
        layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_shexp,     n_embd}, 0);
        layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {    n_embd, n_ff_shexp}, 0);
    }
}

// per-ubatch selection inputs of the sparse layers, from the positions of the cells of the base cache
class llama_model_kolibri1::llm_graph_input_sparse : public llm_graph_input_i {
public:
    llm_graph_input_sparse(const llama_kv_cache_context * mctx) : mctx(mctx) {}
    virtual ~llm_graph_input_sparse() = default;

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    ggml_tensor * cand      = nullptr; // F16 [n_kv, n_tokens]   0 for the keys a query selects from, else -inf
    ggml_tensor * always    = nullptr; // I32 [N_SINK + N_RECENT, n_tokens] cells every query attends to, -1 if none
    ggml_tensor * blk_cells = nullptr; // I32 [n_pool_block, n_blk] cells of each block of positions, nullptr without pool
    ggml_tensor * blk_mask  = nullptr; // F16 [n_blk, n_tokens]  0 for the complete blocks of a query, else -inf

    const llama_kv_cache_context * mctx;
};

void llama_model_kolibri1::llm_graph_input_sparse::set_input(const llama_ubatch * ubatch) {
    const int64_t n_kv     = cand->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const ggml_fp16_t keep = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t drop = ggml_fp32_to_fp16(-INFINITY);

    // indexer rules are stated in sequence positions, so we need a mapping to
    // translate between cells and positions within the sequences of the ubatch
    std::map<llama_seq_id, std::vector<int32_t>> cell_to_pos;
    std::map<llama_seq_id, std::vector<int32_t>> pos_to_cell;
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        auto & pc = pos_to_cell[s];
        pc.resize(std::max<size_t>(pc.size(), ubatch->pos[i] + 1), -1);
    }
    for (auto & [s, pc] : pos_to_cell) {
        const auto & cells = mctx->get_cells(s);
        auto & cp = cell_to_pos[s];
        cp.assign(n_kv, -1);
        for (int64_t c = 0; c < n_kv; ++c) {
            if (!cells.is_empty(c) && cells.seq_has(c, s)) {
                const llama_pos p = cells.pos_get(c);
                cp[c] = p;
                if ((size_t) p < pc.size()) {
                    pc[p] = c;
                }
            }
        }
    }

    GGML_ASSERT(ggml_backend_buffer_is_host(cand->buffer) && ggml_backend_buffer_is_host(always->buffer));
    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & cp = cell_to_pos[s];
        const auto & pc = pos_to_cell[s];
        ggml_fp16_t * row = (ggml_fp16_t *) cand->data + i*n_kv;
        // the candidates of a query at position p are the positions [N_SINK, p - N_RECENT] of its sequence;
        // the sink and recent tokens are always attended to (see `always`), so the indexer never selects them
        if (i > 0 && ubatch->seq_id[i - 1][0] == s && ubatch->pos[i - 1] == p - 1) {
            // fast path: copy the row of the previous position and add the one position that left its recent window
            std::copy(row - n_kv, row, row);
            const llama_pos pk = p - KOLIBRI_N_RECENT;
            if (pk >= KOLIBRI_N_SINK && pc[pk] >= 0) {
                row[pc[pk]] = keep;
            }
        } else {
            // slow path: initialize the row based on the cell-to-position mapping
            for (int64_t c = 0; c < n_kv; ++c) {
                row[c] = cp[c] >= KOLIBRI_N_SINK && cp[c] <= p - KOLIBRI_N_RECENT ? keep : drop;
            }
        }
        int32_t * dst = (int32_t *) always->data + i*always->ne[0];
        for (int32_t j = 0; j < KOLIBRI_N_SINK; ++j) {
            dst[j] = j <= p ? pc[j] : -1;
        }
        for (int32_t j = 0; j < KOLIBRI_N_RECENT; ++j) {
            const llama_pos pj = p - KOLIBRI_N_RECENT + 1 + j;
            dst[KOLIBRI_N_SINK + j] = pj >= 0 ? pc[pj] : -1;
        }
    }

    if (blk_cells && blk_cells->buffer) {
        const int64_t bs    = blk_cells->ne[0];
        const int64_t n_blk = blk_cells->ne[1];

        // the complete blocks of each sequence, the padding blocks and the blocks with a missing position are never live
        GGML_ASSERT(ggml_backend_buffer_is_host(blk_cells->buffer) && ggml_backend_buffer_is_host(blk_mask->buffer));
        int32_t * cells = (int32_t *) blk_cells->data;
        std::fill(cells, cells + bs*n_blk, 0);
        std::vector<llama_seq_id> blk_seq(n_blk, -1);
        std::vector<llama_pos>    blk_end(n_blk, 0);
        int64_t b = 0;
        for (const auto & [s, pc] : pos_to_cell) {
            // block j of a sequence covers positions [j*bs, (j+1)*bs - 1] of the sequence
            // n_blk bounds the blocks of the sequences that do not share cells
            for (int64_t j = 0; j < (int64_t) pc.size()/bs && b < n_blk; ++j, ++b) {
                bool complete = true;
                for (int64_t k = 0; k < bs; ++k) {
                    const int32_t c = pc[j*bs + k];
                    complete &= c >= 0;
                    cells[b*bs + k] = std::max(c, 0);
                }
                blk_seq[b] = complete ? s : -1;
                blk_end[b] = (j + 1)*bs - 1;
            }
        }

        // update the block mask based on the sequence and block end positions
        ggml_fp16_t * data = (ggml_fp16_t *) blk_mask->data;
        for (int64_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];
            for (int64_t j = 0; j < n_blk; ++j) {
                data[i*n_blk + j] = blk_seq[j] == s && blk_end[j] <= p ? keep : drop;
            }
        }
    }
}

bool llama_model_kolibri1::llm_graph_input_sparse::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx)->get_base();

    // the pool inputs exist for a fixed n_kv only
    return cand->ne[0] == mctx->get_n_kv() && cand->ne[1] == params.ubatch.n_tokens;
}

ggml_tensor * llama_model_kolibri1::graph::build_attn_sparse(
        const llama_model_kolibri1 & mk,
        llm_graph_input_attn_kv_iswa * inp_attn,
        llm_graph_input_sparse * inp_sparse,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * & pool,
                float   kq_scale,
                  int   il) const {
    const auto * mctx_cur = inp_attn->mctx->get_base();
    const auto & layer    = mk.layers[il];

    const int64_t n_embd_head = q_cur->ne[0];
    const int64_t n_route     = n_head/n_head_kv; // the query heads of the first KV head

    if (k_cur) {
        k_cur = ggml_round_nvfp4(ctx0, k_cur);
        v_cur = ggml_round_nvfp4(ctx0, v_cur);
        cb(k_cur, "Kcur_nvfp4", il);
        cb(v_cur, "Vcur_nvfp4", il);

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, inp_attn->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, inp_attn->get_v_idxs(), il));
    }

    ggml_tensor * k = mctx_cur->get_k(ctx0, il); // [n_embd_head, n_head_kv, n_kv, 1]
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);
    GGML_ASSERT(k->ne[3] == 1 && "Kolibri-1.1 sparse attention requires a single KV stream");

    const int64_t n_kv = k->ne[2];

    // the cache holds the K/V rounded to NVFP4, so the first KV head is the routing key
    ggml_tensor * k_route = ggml_view_4d(ctx0, k, n_embd_head, 1, n_kv, 1, k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * q_route = ggml_view_3d(ctx0, q_cur, n_embd_head, n_route, n_tokens, q_cur->nb[1], q_cur->nb[2], 0);
    q_route = ggml_round_nvfp4(ctx0, q_route);
    cb(q_route, "q_route", il);

    // the mean of the scores of the routing heads
    ggml_tensor * w_route = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_route, n_tokens);
    w_route = ggml_fill(ctx0, w_route, 1.0f/(n_route*sqrtf((float) n_embd_head)));

    if (hparams.is_indexer_full(il)) {
        pool = inp_sparse->cand;

        // the pool of a long context: the keys of the best blocks
        if (ggml_tensor * blk_cells = inp_sparse->blk_cells) {
            const int64_t bs    = blk_cells->ne[0];
            const int64_t n_blk = blk_cells->ne[1];

            // training averages the routing keys before their NVFP4 rounding, the cache holds the rounded keys only;
            // upstream evals of round(mean(round(keys))) show negligible differences

            // the keys of the blocks are gathered from the cache and averaged to form the block representation,
            // member by member, so that the members of the blocks form contiguous slabs
            ggml_tensor * k_route_2d = ggml_view_2d(ctx0, k, n_embd_head, n_kv, k->nb[2], 0);
            ggml_tensor * members = ggml_cont(ctx0, ggml_transpose(ctx0, blk_cells)); // [n_blk, bs]
            ggml_tensor * k_mem = ggml_get_rows(ctx0, k_route_2d, ggml_reshape_1d(ctx0, members, bs*n_blk));
            ggml_tensor * k_blk = nullptr;
            for (int64_t m = 0; m < bs; ++m) {
                ggml_tensor * slab = ggml_view_2d(ctx0, k_mem, n_embd_head, n_blk, k_mem->nb[1], m*n_blk*k_mem->nb[1]);
                k_blk = k_blk ? ggml_add(ctx0, k_blk, slab) : slab;
            }
            k_blk = ggml_round_nvfp4(ctx0, ggml_scale(ctx0, k_blk, 1.0f/bs));
            k_blk = ggml_reshape_4d(ctx0, k_blk, n_embd_head, 1, n_blk, 1);
            cb(k_blk, "k_pool_blocks", il);

            ggml_tensor * blk_score = ggml_lightning_indexer(ctx0, q_route, k_blk, w_route, inp_sparse->blk_mask);
            cb(blk_score, "pool_block_score", il);

            ggml_tensor * blk_top = ggml_top_k(ctx0, blk_score, std::min<int64_t>(mk.n_pool_blocks, n_blk));
            pool = ggml_top_k_mask(ctx0, inp_sparse->cand, blk_top, blk_score, blk_cells, nullptr);
            cb(pool, "pool", il);
        }
    }
    GGML_ASSERT(pool != nullptr);

    // LLAMA_KOLIBRI1_SPARSE_QCHUNK=N (default 0 = off): the indexer scores, the top-k selection, the sparse mask and
    // the attention run per N queries. The [n_kv, n_tokens] temporaries of a layer shrink to [n_kv, N], so a large
    // context leaves more VRAM for hot experts; the candidate pool shared by the layers stays [n_kv, n_tokens].
    static const int64_t q_chunk = [] {
        const char * env = getenv("LLAMA_KOLIBRI1_SPARSE_QCHUNK");
        return env ? std::max<int64_t>(0, atoll(env)) : 0;
    }();
    const int64_t chunk = q_chunk > 0 && q_chunk < n_tokens ? q_chunk : n_tokens;

    // the selected keys and the keys every query attends to, the selection and the inputs are causal
    ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, 1), 0.0f);

    // the chunks write into one output made before the first chunk, so that the temporaries of every chunk reuse
    // one region (outputs concatenated between the temporaries fragmented the compute buffer: +140 MiB per chunk)
    ggml_tensor * cur = nullptr;
    const bool into_out = chunk < n_tokens && ggml_is_contiguous(q_cur);
    if (into_out) {
        cur = ggml_reshape_2d(ctx0, ggml_scale(ctx0, q_cur, 0.0f), q_cur->ne[0]*q_cur->ne[1], n_tokens);
        cb(cur, "kqv_chunks", il);
        ggml_build_forward_expand(gf, cur);
    }
    for (int64_t i0 = 0; i0 < n_tokens; i0 += chunk) {
        const int64_t nt = std::min(chunk, n_tokens - i0);

        // the queries [i0, i0 + nt) of every per-token input (all are contiguous in the token dimension)
        auto rows = [&](ggml_tensor * t) {
            if (nt == n_tokens) {
                return t;
            }
            return t->ne[2] == 1 ? ggml_view_2d(ctx0, t, t->ne[0], nt, t->nb[1], i0*t->nb[1])
                                 : ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], nt, t->nb[1], t->nb[2], i0*t->nb[2]);
        };

        ggml_tensor * score = ggml_lightning_indexer(ctx0, rows(q_route), k_route, rows(w_route), rows(pool)); // [n_kv, nt]
        cb(score, "route_score", il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, std::min<int64_t>(hparams.indexer_top_k, n_kv));
        cb(top_k, "route_top_k", il);

        ggml_tensor * kq_mask = ggml_top_k_mask(ctx0, keep, top_k, score, nullptr, rows(inp_sparse->always));
        kq_mask = ggml_reshape_4d(ctx0, kq_mask, n_kv, nt, 1, 1);
        cb(kq_mask, "kq_mask_sparse", il);

        ggml_tensor * out = build_attn_mha(rows(q_cur), k, v, nullptr, kq_mask, nullptr, nullptr, kq_scale, il);
        cb(out, "kqv_chunk", il);
        if (into_out) {
            GGML_ASSERT(out->ne[0] == cur->ne[0] && out->type == cur->type);
            cur = ggml_set_2d_inplace(ctx0, cur, out, cur->nb[1], i0*cur->nb[1]);
        } else {
            cur = cur ? ggml_concat(ctx0, cur, out, 1) : out;
        }
        if (nt < n_tokens) {
            // chunk by chunk in the graph order: the graph visits the later sources first, which would run every
            // chunk's attention before the first write and keep all their outputs alive
            ggml_build_forward_expand(gf, cur);
        }
    }
    cb(cur, "kqv_out", il);

    return build_lora_mm(layer.wo, cur, layer.wo_s);
}

std::unique_ptr<llm_graph_context> llama_model_kolibri1::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_kolibri1::graph::graph(const llama_model & model, const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL;

    inpL = build_inp_embd(model.tok_embd);

    ggml_tensor * inp_pos     = build_inp_pos();
    auto        * inp_attn    = build_attn_inp_kv_iswa();

    const auto & mk = static_cast<const llama_model_kolibri1 &>(model);

    // Kolibri-1.1 with sparse attention
    llm_graph_input_sparse * inp_sparse = nullptr;
    if (hparams.indexer_top_k > 0) {
        const auto * mctx_base = inp_attn->mctx->get_base();
        const int64_t n_kv = mctx_base->get_n_kv();

        auto inp = std::make_unique<llm_graph_input_sparse>(mctx_base);

        inp->cand = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_kv, n_tokens);
        ggml_set_input(inp->cand);

        inp->always = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, KOLIBRI_N_SINK + KOLIBRI_N_RECENT, n_tokens);
        ggml_set_input(inp->always);

        // the pool is the whole context unless a query can see more keys than the pool holds
        if (n_kv > (int64_t) mk.n_pool_block*mk.n_pool_blocks) {
            const int64_t n_blk = n_kv/mk.n_pool_block;

            inp->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, mk.n_pool_block, n_blk);
            ggml_set_input(inp->blk_cells);

            inp->blk_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_blk, n_tokens);
            ggml_set_input(inp->blk_mask);
        }

        inp_sparse = (llm_graph_input_sparse *) res->add_input(std::move(inp));
    }

    // key pool of the closest preceding indexer
    ggml_tensor * pool = nullptr;

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const float kq_scale = 1.0f/sqrtf(float(n_embd_head));

    const bool lookahead_active = llama_expert_lookahead::graph_enabled(params.ubatch.n_tokens, params.ubatch.n_seqs, false);
    const int  lookahead_distance = lookahead_active ? llama_expert_lookahead::distance() : 0;
    const int  lookahead_top_m = lookahead_active ? llama_expert_lookahead::top_m((int) n_expert) : 0;
    const bool lookahead_trace = lookahead_active && llama_expert_lookahead::enabled();

    const int prefetch_top_m = llama_expert_tier::page_prefetch_top_m(n_tokens);

    // Predicts the routing of a later layer from this layer's residual stream:
    // the target layer's ffn_norm weight and router on the current hidden state.
    // logits_only: the raw router logits, the page cache adds the bias and selects.
    auto build_predicted_experts = [&](ggml_tensor * source, int target_layer, int top_m, bool logits_only = false) {
        const auto & target = model.layers[target_layer];
        ggml_tensor * predictor_input = build_norm(source, target.ffn_norm, NULL, LLM_NORM_RMS, target_layer);
        ggml_tensor * logits = build_lora_mm(target.ffn_gate_inp, predictor_input);
        ggml_mul_mat_set_prec(logits, GGML_PREC_F32);
        if (logits_only) {
            return logits;
        }
        logits = ggml_add(ctx0, logits, target.ffn_exp_probs_b);
        cb(logits, "lookahead_logits", target_layer);
        return ggml_argsort_top_k(ctx0, logits, top_m);
    };

    auto build_lookahead_prediction = [&](ggml_tensor * source, int source_layer) {
        if (!lookahead_active || lookahead_top_m <= 0) {
            return;
        }
        const int target_layer = source_layer + lookahead_distance;
        if (target_layer >= n_layer || (uint32_t) target_layer < hparams.n_layer_dense_lead ||
                !llama_expert_lookahead::predictor_enabled(target_layer)) {
            return;
        }
        ggml_tensor * predicted_ids = build_predicted_experts(source, target_layer, lookahead_top_m);
        cb(predicted_ids, "lookahead_topk", target_layer);
        ggml_build_forward_expand(gf, predicted_ids);
        if (lookahead_trace) {
            ggml_set_output(predicted_ids);
            res->add_lookahead_prediction({ source_layer, target_layer, lookahead_top_m, predicted_ids, nullptr, nullptr });
        }
    };

    for (int il = 0; il < n_layer; ++il) {
        res->t_layer_inp[il] = inpL;

        const auto & layer = model.layers[il];

        // sliding layers: RoPE; full-attention layers: no positional encoding
        const bool use_rope = hparams.is_swa(il);

        ggml_tensor * inpSA = inpL;

        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        {
            // Kolibri-1.1: layers reading the K/V of another layer project only their queries
            ggml_tensor * Qcur;
            ggml_tensor * Kcur = nullptr;
            ggml_tensor * Vcur = nullptr;
            if (hparams.has_kv(il)) {
                auto qkv = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);
                Qcur = qkv.q;
                Kcur = qkv.k;
                Vcur = qkv.v;

                Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
                cb(Kcur, "Kcur_normed", il);
            } else {
                Qcur = ggml_reshape_3d(ctx0, build_lora_mm(layer.wq, cur, layer.wq_s), n_embd_head, n_head, n_tokens);
            }

            Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            cb(Qcur, "Qcur_normed", il);

            if (use_rope) {
                GGML_ASSERT(Kcur && "sliding layers have their own K/V");
                const float freq_base_l  = model.get_rope_freq_base (cparams, il);
                const float freq_scale_l = model.get_rope_freq_scale(cparams, il);

                Qcur = ggml_rope_ext(
                        ctx0, Qcur, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                Kcur = ggml_rope_ext(
                        ctx0, Kcur, inp_pos, nullptr,
                        n_rot, rope_type, n_ctx_orig, freq_base_l, freq_scale_l,
                        ext_factor, attn_factor, beta_fast, beta_slow);
                cb(Qcur, "Qcur_rope", il);
                cb(Kcur, "Kcur_rope", il);
            }

            if (inp_sparse && !hparams.is_swa(il)) {
                cur = build_attn_sparse(mk, inp_attn, inp_sparse, Qcur, Kcur, Vcur, pool, kq_scale, il);
            } else {
                cur = build_attn(inp_attn,
                        layer.wo, NULL, layer.wo_s,
                        Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            }
            cb(cur, "attn_out", il);
        }

        cur = build_norm(cur, layer.attn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_post_norm", il);

        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
        }

        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpSA);
        cb(ffn_inp, "ffn_inp", il);

        if (llama_expert_lookahead::point() == llama_expert_lookahead::prediction_point::post_attn) {
            build_lookahead_prediction(ffn_inp, il);
        }

        // read the next layer's predicted cold experts from disk while this layer computes
        ggml_tensor * page_prefetch = nullptr;
        if (prefetch_top_m > 0 && il + 1 < n_layer && (uint32_t) (il + 1) >= hparams.n_layer_dense_lead) {
            const auto & next = model.layers[il + 1];
            ggml_tensor * predicted = build_predicted_experts(ffn_inp, il + 1, prefetch_top_m,
                    llama_expert_tier::page_prefetch_wants_logits());
            cb(predicted, "page_prefetch_ids", il + 1);
            page_prefetch = llama_expert_tier::build_page_prefetch(ctx0,
                    next.ffn_gate_exps, next.ffn_up_exps, next.ffn_down_exps, predicted);
        }

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        // Kolibri-1.1: the dense prefix
        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up,   NULL, NULL,
                    layer.ffn_gate, NULL, NULL,
                    layer.ffn_down, NULL, NULL,
                    NULL,
                    LLM_FFN_SILU, LLM_FFN_PAR, il);
            cb(cur, "ffn_out", il);

            cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
            cb(cur, "ffn_post_norm", il);

            cur = ggml_add(ctx0, cur, ffn_inp);
            cur = build_cvec(cur, il);
            cb(cur, "l_out", il);

            inpL = cur;
            continue;
        }

        ggml_tensor * actual_ids = nullptr;
        ggml_tensor * actual_weights = nullptr;

        ggml_tensor * moe_out = build_moe_ffn(cur,
                layer.ffn_gate_inp,
                layer.ffn_up_exps,
                layer.ffn_gate_exps,
                layer.ffn_down_exps,
                layer.ffn_exp_probs_b,
                n_expert, n_expert_used,
                LLM_FFN_SILU,
                hparams.expert_weights_norm,
                0.0f,
                (llama_expert_gating_func_type) hparams.expert_gating_func,
                il,
                nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                lookahead_trace ? &actual_ids : nullptr,
                lookahead_trace ? &actual_weights : nullptr,
                lookahead_trace && llama_expert_lookahead::layer_enabled(il),
                page_prefetch);
        cb(moe_out, "ffn_moe_out", il);
        if (lookahead_trace && llama_expert_lookahead::layer_enabled(il)) {
            // the allocator reuses the router buffers before the trace reads them
            ggml_tensor * ids_snapshot = ggml_dup(ctx0, actual_ids);
            ggml_tensor * weights_snapshot = ggml_dup(ctx0, actual_weights);
            ggml_set_output(ids_snapshot);
            ggml_set_output(weights_snapshot);
            ggml_build_forward_expand(gf, ids_snapshot);
            ggml_build_forward_expand(gf, weights_snapshot);
            res->set_lookahead_actual(il, ids_snapshot, weights_snapshot);
        }

        ggml_tensor * ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   NULL, NULL,
                layer.ffn_gate_shexp, NULL, NULL,
                layer.ffn_down_shexp, NULL, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);

        cur = build_norm(cur, layer.ffn_post_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_post_norm", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        if (llama_expert_lookahead::point() == llama_expert_lookahead::prediction_point::post_moe) {
            build_lookahead_prediction(cur, il);
        }

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
