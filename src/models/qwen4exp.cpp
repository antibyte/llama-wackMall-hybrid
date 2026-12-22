// Qwen4 (qwen4exp), ported from upstream ggml-org/llama.cpp (src/models/qwen4exp.cpp, 74e7f4465) to this fork.
//
// Layout: 10 x (3 Gated DeltaNet + 1 gated full attention), each followed by a MoE with a gated shared expert.
// Every block sits between two low-rank hyper-connection mixers that keep hc residual streams [n_embd, hc, T];
// the final mixer replaces the output norm. Layer 1 adds a per-layer n-gram hash embedding (PLE) with its own
// causal conv history, and one MTP block follows the trunk.
//
// Qwen Sparse Attention (QSA): each full-attention layer keeps the top indexer_top_k/kpool pools of kpool
// consecutive cells (in sequence order) plus the token's own incomplete pool. A pool is scored by one key: the
// mean of its members' raw indexer keys, RMS-normed and rotated to its first member's position. The raw keys
// live in the KV cache (k_idx); the pooled keys are rebuilt per ubatch. LLAMA_QWEN4_QSA=0 attends densely.
// The MTP block is a QSA layer too: it pools the keys of the draft cache (LLAMA_QWEN4_MTP_QSA).

#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-recurrent.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>

// LLAMA_QWEN4_QSA: 1 (default) runs Qwen Sparse Attention as the model was trained, 0 attends densely
static bool qwen4exp_qsa_enabled() {
    const char * v = std::getenv("LLAMA_QWEN4_QSA");
    return !(v && v[0] == '0');
}

// LLAMA_QWEN4_QSA_FUSED: 1 (default) scores the pools with the fused lightning indexer op (no [n_pool, 4*T]
// intermediates, which ran out of VRAM in 64k prefills), 0 with plain mul_mat/relu/sum ops
static bool qwen4exp_qsa_fused() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_QWEN4_QSA_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}

// LLAMA_QWEN4_QSA_GATHER: ubatches of at most this many tokens (default 8, 0 = off) gather the K/V rows of the
// selected cells and attend over those only, instead of masking all n_kv cells: decode and MTP verify at long
// context read ~2k cells per layer instead of all of them.
// LLAMA_QWEN4_QSA_GATHER_MIN_KV: the gather starts at this many KV cells (default 4096); below it the masked
// attention over n_kv cells is about as cheap.
static int qwen4exp_qsa_gather_max() {
    static const int n = [] {
        const char * v = std::getenv("LLAMA_QWEN4_QSA_GATHER");
        return v ? std::max(0, atoi(v)) : 8;
    }();
    return n;
}

static int qwen4exp_qsa_gather_min_kv() {
    static const int n = [] {
        const char * v = std::getenv("LLAMA_QWEN4_QSA_GATHER_MIN_KV");
        return v ? std::max(0, atoi(v)) : 4096;
    }();
    return n;
}

// LLAMA_QWEN4_POOL_FUSED: 1 (default) builds the pooled indexer keys with one ggml_get_rows_mean_rms_norm per
// layer (gather, mean, norm and weight in one pass); 0 with get_rows, adds, scale and rms_norm, which cost about
// 6 ms per token at 30k context
static bool qwen4exp_pool_fused() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_QWEN4_POOL_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}

// LLAMA_QWEN4_MTP_QSA: 1 (default) runs the MTP block through QSA, as the model was trained (blk.40 has its own
// indexer and compress ratio); 0 attends densely over all draft cache cells, which also fills the causal
// [n_kv, n_tokens] mask on the host for every ubatch. Measured on a GTX 1660 Ti: same draft acceptance and decode
// speed at 30k and 55k context (the host pool inputs cost ~0.15 ms per draft call, the dense mask about as much)
static bool qwen4exp_mtp_qsa() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_QWEN4_MTP_QSA");
        return !(v && v[0] == '0');
    }();
    return on;
}

// LLAMA_MTP_CATCHUP_KV_ONLY (also read by common/speculative.cpp): 0 (default) runs the whole MTP block for every row.
// 1: the MTP catch-up decodes request no outputs, and a decode without outputs only writes the MTP layer's K/V and
// indexer keys, the only state later draft steps read (no attention, FFN or head). 2: in addition, a draft decode
// that carries catch-up rows runs the FFN and the head only for its output rows
static int qwen4exp_mtp_catchup_kv_only() {
    static const int mode = [] {
        const char * v = std::getenv("LLAMA_MTP_CATCHUP_KV_ONLY");
        return v && v[0] != '\0' ? std::atoi(v) : 0;
    }();
    return mode;
}

// LLAMA_QWEN4_SKIP_KQ_MASK: 1 (default) leaves the causal [n_kv, n_tokens] mask unallocated and unfilled when every
// attention layer attends through QSA (201 MiB of VRAM at 64k context and ubatch 1536); 0 keeps it
static bool qwen4exp_skip_kq_mask() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_QWEN4_SKIP_KQ_MASK");
        return !(v && v[0] == '0');
    }();
    return on;
}

// LLAMA_QWEN4_HC_FUSED: 1 (default) mixes and combines the hyper-connection streams with the fused
// dsv4_hc_pre_gated / dsv4_hc_post ops (when the backend supports them), 0 with plain ops
static bool qwen4exp_hc_fused() {
    static const bool on = [] {
        const char * v = std::getenv("LLAMA_QWEN4_HC_FUSED");
        return !(v && v[0] == '0');
    }();
    return on;
}

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_EXPERT_FEED_FORWARD_LENGTH,        hparams.n_ff_exp, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS, hparams.n_layer_nextn, false);
    GGML_ASSERT(hparams.n_layer_nextn < hparams.n_layer_all && "n_layer_nextn must be < n_layer_all");

    // hyper-connections: hc streams mixed through a rank-hc_low_rank gate
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // the MTP block reads the hc-wide trunk residual
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    // Qwen Sparse Attention indexer
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size, false);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k, false);
    std::fill(hparams.dsv4_compress_ratios.begin(), hparams.dsv4_compress_ratios.end(), 0u);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // one block size for all QSA layers
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the raw indexer keys go into the attention KV cache (k_idx rows next to K and V);
    // LLAMA_QWEN4_KIDX_F16: 1 (default) stores them as F16 (half the VRAM), 0 as F32
    if (hparams.n_layer_nextn > 0) {
        const uint32_t il_mtp = hparams.n_layer_all - 1;
        LLAMA_LOG_INFO("%s: QSA compress ratio %u in the MTP block (layer %u)\n", __func__,
                hparams.dsv4_compress_ratios[il_mtp], il_mtp);
    }
    if (hparams.indexer_kpool > 0 && hparams.indexer_head_size > 0 && qwen4exp_qsa_enabled()) {
        hparams.indexer_kv = true;
        const char * f16 = std::getenv("LLAMA_QWEN4_KIDX_F16");
        hparams.indexer_kv_type = (f16 && f16[0] == '0') ? GGML_TYPE_F32 : GGML_TYPE_F16;
    } else {
        hparams.indexer_kpool = 0;
    }

    // PLE n-gram hash embeddings; without the key group every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,            hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64; the gather index is int32
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer and the MTP block
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history lives in the recurrent cache, which only linear layers have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // no output_norm: the final hyper-connection mixer carries it. The norm gammas are stored flat [n_embd*hc]
    // and reshaped to [n_embd, hc] in the graph.
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { hc_dim }, 0);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, 0);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, 0);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    if (hparams.ple_n_heads > 0) {
        // the head ranges set the minimum row count; the converter pads the table
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }
        // an input tensor: it stays in host memory (mmapped), get_rows reads only the hashed rows
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { (int64_t) hparams.ple_head_dim, ple_rows }, 0);
    }

    const int64_t n_ff_exp   = hparams.n_ff_exp   ? hparams.n_ff_exp   : n_ff / std::max<int64_t>(n_expert_used, 1);
    const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

    const int64_t head_k_dim = hparams.ssm_d_state;
    const int64_t head_v_dim = hparams.ssm_d_state;
    const int64_t n_k_heads  = hparams.ssm_n_group;
    const int64_t n_v_heads  = hparams.ssm_dt_rank;
    const int64_t key_dim    = head_k_dim * n_k_heads;
    const int64_t value_dim  = head_v_dim * n_v_heads;
    const int64_t conv_dim   = key_dim * 2 + value_dim;

    // matmuls that read the same input: the merged [a | b] weight the converter writes, else the separate ones
    auto create_merged = [&](int il, int flags, llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b,
            int64_t n_in, int64_t n_a, int64_t n_b, ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
        merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED);
        if (!merged) {
            a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
            b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
        }
    };

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        // two HC mixers per layer: before the token mixer and before the MoE
        layer.hc_attn_norm = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM, "weight", il), { hc_dim }, flags);
        layer.hc_attn_up   = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,   "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(il, flags, LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT,
                hc_dim, hc_lr, hc, layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm  = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,  "weight", il), { hc_dim }, flags);
        layer.hc_ffn_up    = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,    "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(il, flags, LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT,
                hc_dim, hc_lr, hc, layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q | gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            if (hparams.indexer_head_size > 0) {
                const int64_t idx_dim = hparams.indexer_head_size;
                layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags | TENSOR_NOT_REQUIRED);
                layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags | TENSOR_NOT_REQUIRED);
                layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags | TENSOR_NOT_REQUIRED);
                layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags | TENSOR_NOT_REQUIRED);
            }
        } else {
            create_merged(il, flags, LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE,
                    n_embd, conv_dim, value_dim, layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(il, flags, LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA,
                    n_embd, n_v_heads, n_v_heads, layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            const int64_t ple_in = (int64_t) hparams.ple_head_dim * hparams.ple_n_heads;
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { ple_in, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { ple_in, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { hc_dim }, flags);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { hc_dim }, flags);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { hc_dim }, flags);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { (int64_t) hparams.ple_conv_kernel, hc_dim }, flags);
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, 0);
    }

    // the MTP block: one full-attention layer fed by eh_proj([enorm(e) ; hnorm(h)]) per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, 0);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, 0);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, 0);
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, 0);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { hc_dim }, 0);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, 0);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, 0);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(*this, params);
    }
    return std::make_unique<graph>(*this, params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * qwen4exp_hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
llama_model_qwen4exp::graph::hc_mix llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor * x,
        ggml_tensor * w_norm,
        ggml_tensor * w_down,
        ggml_tensor * w_up,
        ggml_tensor * w_inject,
        ggml_tensor * w_down_inject,
        int           il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // (the converter folded each gamma to 1 + w)
    ggml_tensor * gamma = ggml_reshape_2d(ctx0, w_norm, n_embd, hc);
    ggml_build_forward_expand(gf, gamma); // not between the norm and the mul, which backends fuse
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), gamma);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo     = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows, both scaled by 1/hc
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = ggml_scale(ctx0, build_lora_mm(w_down_inject, xn), 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    // sigmoid gate, then the mean over the streams
    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && qwen4exp_hc_fused()) {
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        mixed = ggml_cont(ctx0, ggml_view_2d(ctx0, gated, n_embd, nt, gated->nb[2], 0));
        for (int64_t c = 1; c < hc; ++c) {
            mixed = ggml_add(ctx0, mixed, ggml_view_2d(ctx0, gated, n_embd, nt, gated->nb[2], c*gated->nb[1]));
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_scale(ctx0, ggml_sigmoid(ctx0, inject), 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && qwen4exp_hc_fused()) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    auto * inp = build_inp_mem_hybrid();

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(inp->get_attn()->mctx);
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the QSA layers share one set of pool inputs
    llm_graph_input_qwen4exp_qsa * qsa = nullptr;
    if (hparams.indexer_kpool > 0) {
        const auto * attn = inp->get_attn();
        int il_ref = 0;
        while (il_ref < n_layer && hparams.is_recr(il_ref)) {
            ++il_ref;
        }
        GGML_ASSERT(il_ref < n_layer && "qwen4exp QSA without an attention layer");
        qsa = build_inp_qsa(attn->mctx, !attn->self_k_rot && !attn->self_v_rot, il_ref, true);
        // QSA layers read their selection instead of the causal mask; keep the mask only if a dense layer reads it
        // (an unallocated mask is skipped by set_input)
        bool all_qsa = true;
        for (int il = 0; il < n_layer; ++il) {
            if (!hparams.is_recr(il) && hparams.dsv4_compress_ratios[il] == 0) {
                all_qsa = false;
            }
        }
        if (!all_qsa || !qwen4exp_skip_kq_mask()) {
            ggml_build_forward_expand(gf, inp->get_attn()->get_kq_mask());
        }
    }

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = qwen4exp_hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        const auto & layer = model.layers[il];

        hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                                       layer.hc_attn_inject, layer.hc_attn_down_inject, il);
        ggml_tensor * cur = attn_mix.cur;
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il,
                    hparams.dsv4_compress_ratios[il] > 0 ? qsa : nullptr);
        }

        if (il == n_layer - 1 && inp_out_ids && cparams.embeddings_nextn_masked) {
            // everything below is per token, so drop the rows that produce no output
            cur            = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                                      layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);

        cur = build_layer_ffn(ffn_mix.cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);
        cb(res_hc, "l_out", il);
    }

    // the MTP block reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (!cparams.embeddings_nextn_masked && inp_out_ids) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm
    hc_mix head_mix = build_hc_mix(res_hc, model.hc_head_norm, model.hc_head_down, model.hc_head_up,
                                   nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llama_model & model, const llm_graph_params & params) :
    graph(model, params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) hc_dim && "qwen4exp MTP hidden width mismatch");
    GGML_ASSERT(ubatch.token && "qwen4exp MTP drafts from tokens");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "qwen4exp MTP block missing");

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    // the hidden-state input is the hc-wide trunk residual
    auto inp = std::make_unique<llm_graph_input_embd_h>(hc_dim);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc_dim, n_tokens);
    ggml_set_input(inp->embd);

    inp->h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc_dim, n_tokens);
    ggml_set_input(inp->h);
    ggml_set_name(inp->h, "mtp_h_input");

    ggml_tensor * tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    // LLAMA_MTP_CATCHUP_KV_ONLY: a decode without outputs (the catch-up) leaves only K/V and indexer keys behind.
    // Its graph must not hold an unused out_ids input: set_input would find it unallocated.
    const int  kv_only_mode = qwen4exp_mtp_catchup_kv_only();
    const bool kv_only      = kv_only_mode > 0 && n_outputs == 0;

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = kv_only ? nullptr : build_inp_out_ids();

    auto * inp_attn = build_attn_inp_kv();

    // the MTP block is a QSA layer with its own indexer; its raw indexer keys live in the draft cache's k_idx rows.
    // QSA replaces the causal mask, which then stays unallocated and unfilled.
    const bool use_qsa = hparams.indexer_kpool > 0 && hparams.dsv4_compress_ratios[il] > 0 && qwen4exp_mtp_qsa() &&
            layer.index_k_proj && layer.index_q_proj;
    llm_graph_input_qwen4exp_qsa * qsa = nullptr;
    if (use_qsa && !kv_only) {
        qsa = build_inp_qsa(inp_attn->mctx, !inp_attn->self_k_rot && !inp_attn->self_v_rot, il, false);
    }

    // RMS per hc stream of the trunk residual
    ggml_tensor * h_norm = ggml_mul(ctx0,
            ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, h, n_embd, hc, n_tokens), hparams.f_norm_rms_eps),
            ggml_reshape_2d(ctx0, layer.nextn.hnorm, n_embd, hc));
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // eh_proj per stream: [enorm(e) ; hnorm(h)_s] -> [n_embd, hc, T]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_concat(ctx0, e_norm, h_norm, 0));
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up,
                                   layer.hc_attn_inject, layer.hc_attn_down_inject, il);

    if (kv_only) {
        build_layer_kv(inp_attn, attn_mix.cur, inp_pos, sections, il, use_qsa);
        return;
    }

    ggml_tensor * cur = build_layer_attn(inp_attn, attn_mix.cur, inp_pos, sections, il, qsa);

    // LLAMA_MTP_CATCHUP_KV_ONLY >= 2: everything below is per token, so drop the rows that produce no output.
    // Not in the worst-case reserve graph (n_ubatch rows): with it there, the Qwen4 target's first 2048-row prefill
    // could no longer allocate its compute buffer on a 6 GB card
    bool rows_out = false;
    if (kv_only_mode >= 2 && inp_out_ids && n_outputs < n_tokens && n_tokens < (int64_t) cparams.n_ubatch &&
            cparams.embeddings_nextn_masked) {
        cur             = ggml_get_rows(ctx0, cur, inp_out_ids);
        attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

        res_hc = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        rows_out = true;
    }

    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up,
                                  layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = build_layer_ffn(ffn_mix.cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, hc_dim, res_hc->ne[2]);
    ggml_tensor * flat_out = inp_out_ids && !rows_out ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(ggml_tensor * input, int il) {
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs,
                qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: a sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    return ggml_mul(ctx0, normalized, ggml_sigmoid(ctx0, gate));
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv *      inp,
        ggml_tensor *                  cur,
        ggml_tensor *                  inp_pos,
        int *                          sections,
        int                            il,
        llm_graph_input_qwen4exp_qsa * qsa) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    const auto & layer = model.layers[il];

    // the indexer reads the same block input as q/k/v
    // gather mode: sel holds the selected cells [n_sel, T] and sel_mask their f16 mask
    ggml_tensor * sel_mask = nullptr;
    ggml_tensor * sel = qsa ? build_qsa_sel(inp, qsa, cur, inp_pos, sections, il, &sel_mask) : nullptr;

    // a single Q projection that outputs query + gate, interleaved per head
    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur, layer.wq_s);
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head * n_head, n_tokens);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // interleaved M-RoPE
    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel_mask && !inp->self_k_rot && !inp->self_v_rot) {
        // store this ubatch's K/V, then attend over the gathered rows of the selected cells only, one stream
        // per token: q [D, n_head, 1, T], k/v [D, n_head_kv, n_sel, T], mask [n_sel, 1, 1, T]
        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);

        const auto * mctx_cur = inp->mctx;
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));

        ggml_tensor * k = mctx_cur->get_k(ctx0, il); // [D, n_head_kv, n_kv, 1]
        ggml_tensor * v = mctx_cur->get_v(ctx0, il);
        GGML_ASSERT(v->nb[1] <= v->nb[2] && "QSA gather needs a non-transposed V cache (flash attention)");

        // gather straight into f16 (or the cache's own f16/bf16): no f32 copy and no cast before the attention
        const auto gather_type = [](ggml_type t) { return t == GGML_TYPE_BF16 ? t : GGML_TYPE_F16; };
        const int64_t n_sel = sel->ne[0];
        ggml_tensor * idx = ggml_reshape_1d(ctx0, sel, n_sel*n_tokens);
        ggml_tensor * ks  = ggml_get_rows_type(ctx0, ggml_view_2d(ctx0, k, k->ne[0]*k->ne[1], k->ne[2], k->nb[2], 0), idx, gather_type(k->type));
        ggml_tensor * vs  = ggml_get_rows_type(ctx0, ggml_view_2d(ctx0, v, v->ne[0]*v->ne[1], v->ne[2], v->nb[2], 0), idx, gather_type(v->type));
        ks = ggml_reshape_4d(ctx0, ks, k->ne[0], k->ne[1], n_sel, n_tokens);
        vs = ggml_reshape_4d(ctx0, vs, v->ne[0], v->ne[1], n_sel, n_tokens);
        cb(ks, "qsa_k_sel", il);
        cb(vs, "qsa_v_sel", il);

        cur = build_attn_mha(Qcur, ks, vs, nullptr, ggml_reshape_4d(ctx0, sel_mask, n_sel, 1, 1, n_tokens),
                nullptr, nullptr, kq_scale, il);
        cb(cur, "kqv_out", il);
    } else {
        GGML_ASSERT(!sel_mask && "QSA gather with a rotated KV cache");
        // the QSA selection replaces the causal mask: every kept cell is visible to the token
        cur = build_attn(inp,
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il,
                sel ? ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1], 1, 1) : nullptr);
    }
    cb(cur, "attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(layer.wo, cur, layer.wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

// the same K/V (and raw indexer keys) as build_layer_attn writes, from the same ops in the same order
void llama_model_qwen4exp::graph::build_layer_kv(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int *                     sections,
        int                       il,
        bool                      idx_keys) {
    const int64_t n_embd_head = hparams.n_embd_head_v();

    const auto & layer    = model.layers[il];
    const auto * mctx_cur = inp->mctx;

    if (idx_keys) {
        ggml_tensor * k_raw = build_lora_mm(layer.index_k_proj, cur);
        cb(k_raw, "indexer_k_raw", il);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k_idx(ctx0,
                ggml_reshape_3d(ctx0, k_raw, hparams.indexer_head_size, 1, n_tokens), inp->get_k_idxs(), il));
    }

    ggml_tensor * Kcur = build_lora_mm(layer.wk, cur, layer.wk_s);
    ggml_tensor * Vcur = build_lora_mm(layer.wv, cur, layer.wv_s);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);

    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    if (inp->self_k_rot) {
        Kcur = llama_mul_mat_hadamard(ctx0, Kcur, inp->self_k_rot);
    }
    if (inp->self_v_rot) {
        Vcur = llama_mul_mat_hadamard(ctx0, Vcur, inp->self_v_rot);
    }

    // expand K last so its rope can fuse into the cache write
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, Kcur);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, Kcur, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il));
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    const auto & layer = model.layers[il];

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (layer.ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(layer.ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(layer.ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(layer.ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, ggml_add(ctx0, alpha, layer.ssm_dt));
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, layer.ssm_a);  // -A_log.exp() * softplus
    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);
    cb(gate, "gate", il);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = layer.ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state(inp, conv_states_all, qkv_mixed, conv_kernel_size, conv_channels, il);

    ggml_tensor * state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, conv_kernel));
    cb(conv_output, "conv_output_silu", il);

    const int64_t nb1_qkv = ggml_row_size(conv_output->type, conv_channels);

    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_output, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_output->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens, 0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_output, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_output->type, head_k_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_output));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_output, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_output->type, head_v_dim), nb1_qkv, nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_output->type, 2 * head_k_dim * num_k_heads));

    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = ggml_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = ggml_l2_norm(ctx0, k_conv, eps_norm);

    // without the fused GDN the K heads are repeated to the V heads
    if (num_k_heads != num_v_heads && (!cparams.fused_gdn_ar || !cparams.fused_gdn_ch)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, layer.ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(layer.ssm_out, final_output, layer.ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    const auto & layer = model.layers[il];
    GGML_ASSERT(layer.ffn_gate_inp != nullptr);

    // the shared expert is built before the routed experts so cold-first tiering can overlap it with the CPU experts
    ggml_tensor * ffn_shexp = nullptr;
    if (layer.ffn_up_shexp != nullptr) {
        ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp,   NULL, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, NULL, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, NULL, layer.ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // the shared expert has its own sigmoid gate (one value per token)
        ggml_tensor * shared_gate = ggml_sigmoid(ctx0, build_lora_mm(layer.ffn_gate_inp_shexp, cur));
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        moe_overlap = ffn_shexp;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s);
    cb(moe_out, "ffn_moe_out", il);

    if (ffn_shexp != nullptr) {
        cur = ggml_add(ctx0, moe_out, ffn_shexp);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs on the host (ggml has neither int64 nor xor). An EOS in the window resets it.
class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model, const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr; // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (llama_kv_cell_ext::tok)
    const llama_kv_cache_context * mctx;

    std::vector<llama_token> prev;
    std::vector<int32_t>     idx;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an embedding (image) position hashes the image token, or EOS when the file has no such key
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // apply_ubatch() already stored this ubatch, so its own tokens count as predecessors
    mctx->get_prev_tokens(*ubatch, (uint32_t) n_prev, prev);

    idx.resize(n_heads * n_tokens);

    std::array<int64_t, LLAMA_MAX_PLE_NGRAM> ctx = {};
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS;
        // the token's own EOS does not cut its context, as in the reference
        ctx[0] = ubatch->token ? ubatch->token[i] : img_tok;
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h = base + g;
                idx[i * n_heads + h] = (int32_t) (mixed % hparams.ple_head_vocab_sizes[h] + hparams.ple_head_offsets[h]);
            }
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(const llama_kv_cache_context * mctx_attn) {
    const int64_t n_heads = hparams.ple_n_heads;

    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_attn);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather, then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;

    const auto & layer = model.layers[il];

    ggml_tensor * key   = build_lora_mm(layer.ple_key,   emb);
    ggml_tensor * value = build_lora_mm(layer.ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), ggml_reshape_2d(ctx0, w, n_embd, hc));
    };

    key = grouped_norm(key, layer.ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, layer.ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // the [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens), layer.ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size: out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dil].
    // The history of the earlier ubatches is prepended from the recurrent cache (get_p_l), so a chunked
    // prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state(inp, inp->mctx->get_p_l(il),
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist + 1, hc_dim, il);

    ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
    ggml_tensor * kshape  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
    ggml_tensor * im      = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
    ggml_tensor * x       = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
    ggml_tensor * w       = ggml_reshape_3d(ctx0, layer.ple_conv1d, kern, 1, hc_dim);
    ggml_tensor * y       = ggml_mul_mat(ctx0, w, x);
    y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
    ggml_tensor * conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

// QSA pool inputs, built on the host per ubatch from the attention cells of the (single) sequence:
// pools are kpool consecutive cells in (pos, cell) order, complete pools only. A token of rank r in that order
// sees the first (r + 1) / kpool pools and keeps the last (r + 1) % kpool cells (its own incomplete pool, itself
// included) as its tail.
class llm_graph_input_qwen4exp_qsa : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_qsa(const llama_kv_cache_context * mctx, uint32_t kpool, bool hybrid) :
        mctx(mctx), kpool(kpool), hybrid(hybrid) {}
    virtual ~llm_graph_input_qwen4exp_qsa() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = hybrid ? static_cast<const llama_memory_hybrid_context *>(params.mctx)->get_attn()
                      : static_cast<const llama_kv_cache_context *>(params.mctx);
        // the gather decision depends on n_kv and n_tokens only, so it holds for a reused graph
        return n_kv == mctx->get_n_kv() && pool_mask->ne[1] == params.ubatch.n_tokens;
    }

    // the host fills two packed inputs; the tensors below are views of them, which the scheduler copies one by one
    // (a ggml_cont of each pack as the single copy measured no faster: the views' copies are small next to the
    // graph, and the shifted allocation changed which fusions passed their memory checks)
    ggml_tensor * pack_i     = nullptr; // I32 [kpool*n_pool + 4*n_pool + tail_w*n_tokens]: cells | positions | tail
    ggml_tensor * pack_m     = nullptr; // F16 [n_pool*n_tokens (+ n_tail_g*n_tokens in gather mode)]: pool mask | tail mask

    ggml_tensor * pool_cells = nullptr; // I32 [kpool*n_pool]   member cells in order, 0 for the padded pools
    ggml_tensor * pool_pos   = nullptr; // I32 [4*n_pool]       M-RoPE position of each pool's first member
    ggml_tensor * pool_mask  = nullptr; // F16 [n_pool, n_tokens] 0 for a visible pool, -inf else
    ggml_tensor * blocks     = nullptr; // I32 [kpool, n_pool]  pool_cells by pool: a padded pool scores -inf, so its
                                        //                      cells are never kept
    ggml_tensor * tail       = nullptr; // I32 [kpool-1, n_tokens] the token's tail cells, n_kv where absent
    ggml_tensor * keep       = nullptr; // F16 [n_kv] zeros: the value of a kept cell

    // gather mode (small ubatches at long context): the attention reads only the selected cells
    bool          gather   = false;
    int64_t       n_tail_g = 0;       // tail slots, kpool - 1 padded so that the selection is a multiple of 256
    ggml_tensor * tail_g   = nullptr; // I32 [n_tail_g, n_tokens] tail cells, 0 where absent
    ggml_tensor * tail_m   = nullptr; // F16 [n_tail_g, n_tokens] 0 for a tail cell, -inf for an absent one

    const llama_kv_cache_context * mctx;
    const uint32_t kpool;
    const bool     hybrid; // trunk (hybrid memory) or MTP draft (plain attention cache)
    uint32_t n_kv   = 0;
    uint32_t n_pool = 0; // ceil(n_kv / kpool), at least 1

    std::vector<std::pair<llama_pos, uint32_t>> cells;
    std::vector<int32_t>     v_i;
    std::vector<ggml_fp16_t> v_m;
};

void llm_graph_input_qwen4exp_qsa::set_input(const llama_ubatch * ubatch) {
    const uint32_t n_tokens = ubatch->n_tokens;
    const llama_seq_id seq  = ubatch->seq_id[0][0];

    for (uint32_t i = 0; i < n_tokens; ++i) {
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && ubatch->seq_id[i][0] == seq && "qwen4exp QSA runs one sequence per ubatch");
    }

    mctx->get_seq_cells(seq, cells);

    const uint32_t n_cells    = (uint32_t) cells.size();
    const uint32_t n_complete = n_cells / kpool;
    GGML_ASSERT(n_complete <= n_pool);

    // the mask op skips the n_kv sentinel; the gather needs a valid row there, which its mask then hides
    const int32_t sentinel = gather ? 0 : (int32_t) n_kv;
    const size_t  n_cp     = (size_t) kpool*n_pool;
    const size_t  tail_w   = gather ? (size_t) n_tail_g : (size_t) (kpool - 1);

    v_i.assign(n_cp + 4*(size_t) n_pool + tail_w*n_tokens, 0);
    int32_t * v_cells = v_i.data();
    int32_t * v_pos   = v_cells + n_cp;
    int32_t * v_tail  = v_pos + 4*(size_t) n_pool;
    std::fill(v_tail, v_tail + tail_w*n_tokens, sentinel);
    for (uint32_t j = 0; j < n_complete; ++j) {
        for (uint32_t k = 0; k < kpool; ++k) {
            v_cells[(size_t) j*kpool + k] = (int32_t) cells[(size_t) j*kpool + k].second;
        }
        // text positions: [p, p, p, 0], as llm_graph_input_pos expands them for the queries
        const llama_pos p = cells[(size_t) j*kpool].first;
        v_pos[0*(size_t) n_pool + j] = p;
        v_pos[1*(size_t) n_pool + j] = p;
        v_pos[2*(size_t) n_pool + j] = p;
    }

    static const ggml_fp16_t f16_zero = ggml_fp32_to_fp16(0.0f);
    static const ggml_fp16_t f16_ninf = ggml_fp32_to_fp16(-INFINITY);
    const size_t n_pm = (size_t) n_pool*n_tokens;
    v_m.assign(n_pm + (gather ? tail_w*n_tokens : 0), f16_ninf);
    ggml_fp16_t * v_mask   = v_m.data();
    ggml_fp16_t * v_tail_m = v_mask + n_pm;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos p = ubatch->pos[i];
        // the token's rank: its position in the sorted cells (positions are unique within a text sequence)
        auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(p, (uint32_t) 0));
        GGML_ASSERT(it != cells.end() && it->first == p);
        const int64_t rank = it - cells.begin();

        const uint32_t nv = std::min<uint32_t>(n_complete, (uint32_t) ((rank + 1) / kpool));
        std::fill(v_mask + (size_t) i*n_pool, v_mask + (size_t) i*n_pool + nv, f16_zero);

        const uint32_t n_tail = (uint32_t) ((rank + 1) % kpool);
        for (uint32_t k = 0; k < n_tail; ++k) {
            v_tail[i*tail_w + k] = (int32_t) cells[rank - k].second;
            if (gather) {
                v_tail_m[i*tail_w + k] = f16_zero;
            }
        }
    }

    ggml_backend_tensor_set(pack_i, v_i.data(), 0, v_i.size()*sizeof(int32_t));
    ggml_backend_tensor_set(pack_m, v_m.data(), 0, v_m.size()*sizeof(ggml_fp16_t));
}

llm_graph_input_qwen4exp_qsa * llama_model_qwen4exp::graph::build_inp_qsa(const llama_kv_cache_context * mctx_attn, bool allow_gather,
        int il_ref, bool hybrid) {
    const uint32_t kpool = hparams.indexer_kpool;

    auto inp = std::make_unique<llm_graph_input_qwen4exp_qsa>(mctx_attn, kpool, hybrid);

    inp->n_kv   = mctx_attn->get_n_kv();
    inp->n_pool = std::max<uint32_t>(1, (inp->n_kv + kpool - 1) / kpool);

    // gather when the ubatch is small, the full top_k selection exists and the cache is a plain single-stream one
    const int64_t n_top = (int64_t) hparams.indexer_top_k / kpool;
    {
        const int gmax = qwen4exp_qsa_gather_max();
        ggml_tensor * k0 = mctx_attn->get_k(ctx0, il_ref);
        inp->gather = allow_gather && gmax > 0 && n_tokens <= gmax &&
                (int64_t) inp->n_kv >= qwen4exp_qsa_gather_min_kv() &&
                (int64_t) inp->n_pool >= n_top &&
                k0 && k0->ne[3] == 1 && !mctx_attn->has_kvflash() && k0->type != GGML_TYPE_TURBO4_K;
        if (inp->gather) {
            inp->n_tail_g = GGML_PAD(n_top*kpool + kpool - 1, 256) - n_top*kpool;
        }
    }

    const int64_t n_pool = inp->n_pool;
    const int64_t n_cp   = (int64_t) kpool*n_pool;
    const int64_t tail_w = inp->gather ? inp->n_tail_g : (int64_t) kpool - 1;
    const int64_t n_pm   = n_pool*n_tokens;

    inp->pack_i = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cp + 4*n_pool + tail_w*n_tokens);
    inp->pack_m = ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, n_pm + (inp->gather ? tail_w*n_tokens : 0));
    ggml_set_input(inp->pack_i);
    ggml_set_input(inp->pack_m);
    // set_input fills both, so keep them allocated even when a layer does not read a part
    ggml_build_forward_expand(gf, inp->pack_i);
    ggml_build_forward_expand(gf, inp->pack_m);

    ggml_tensor * pi = inp->pack_i;
    ggml_tensor * pm = inp->pack_m;
    const size_t si = sizeof(int32_t);
    const size_t sm = sizeof(ggml_fp16_t);

    inp->pool_cells = ggml_view_1d(ctx0, pi, n_cp, 0);
    inp->blocks     = ggml_view_2d(ctx0, pi, kpool, n_pool, kpool*si, 0);
    inp->pool_pos   = ggml_view_1d(ctx0, pi, 4*n_pool, n_cp*si);
    inp->pool_mask  = ggml_view_2d(ctx0, pm, n_pool, n_tokens, n_pool*sm, 0);

    ggml_tensor * tail = ggml_view_2d(ctx0, pi, tail_w, n_tokens, tail_w*si, (n_cp + 4*n_pool)*si);
    if (inp->gather) {
        inp->tail_g = tail;
        inp->tail_m = ggml_view_2d(ctx0, pm, tail_w, n_tokens, tail_w*sm, n_pm*sm);
    } else {
        inp->tail = tail;
        inp->keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F16, inp->n_kv), 0.0f);
    }

    return (llm_graph_input_qwen4exp_qsa *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        llm_graph_input_attn_kv *      inp,
        llm_graph_input_qwen4exp_qsa * qsa,
        ggml_tensor *                  cur,
        ggml_tensor *                  inp_pos,
        int *                          sections,
        int                            il,
        ggml_tensor **                 gather_mask) {
    const auto & layer = model.layers[il];

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = qsa->kpool;
    const int64_t n_pool  = qsa->n_pool;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == (uint32_t) kpool);
    GGML_ASSERT(layer.index_k_proj && layer.index_q_proj && "qwen4exp QSA layer without indexer weights");

    const auto * mctx_cur = inp->mctx;

    // store the raw (un-normed, un-rotated) indexer keys of this ubatch next to K and V
    ggml_tensor * k_raw = build_lora_mm(layer.index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k_idx(ctx0, ggml_reshape_3d(ctx0, k_raw, idx_dim, 1, n_tokens), inp->get_k_idxs(), il));

    // pooled keys of all complete pools: mean of the members, normed, rotated to the first member
    ggml_tensor * k_all = mctx_cur->get_k_idx(ctx0, il); // [idx_dim, 1, n_kv, 1]
    k_all = ggml_view_2d(ctx0, k_all, idx_dim, k_all->ne[2], k_all->nb[2], 0);

    ggml_tensor * pooled = nullptr;
    if (qwen4exp_pool_fused() && layer.index_k_norm && layer.index_k_norm->type == GGML_TYPE_F32) {
        pooled = ggml_get_rows_mean_rms_norm(ctx0, k_all, qsa->pool_cells, (int) kpool, layer.index_k_norm, hparams.f_norm_rms_eps);
        cb(pooled, "indexer_k_pooled", il);
    } else {
        ggml_tensor * rows = ggml_get_rows(ctx0, k_all, qsa->pool_cells);
        rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);
        for (int64_t i = 0; i < kpool; ++i) {
            ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
            pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
        }
        pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
        pooled = build_norm(pooled, layer.index_k_norm, nullptr, LLM_NORM_RMS, il);
    }
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = ggml_rope_multi(ctx0, pooled, qsa->pool_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = build_lora_mm(layer.index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, layer.index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr,
            n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
            ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim):
    // the lightning indexer with every head weight at that scale
    ggml_tensor * score = nullptr;
    if (qwen4exp_qsa_fused()) {
        ggml_tensor * w = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
        score = ggml_lightning_indexer(ctx0, q, pooled, w, qsa->pool_mask); // [n_pool, T]
        score = ggml_reshape_2d(ctx0, score, n_pool, n_tokens);
    } else {
        ggml_tensor * s = ggml_mul_mat(ctx0, ggml_reshape_2d(ctx0, pooled, idx_dim, n_pool),
                                             ggml_reshape_2d(ctx0, q, idx_dim, n_idx_h*n_tokens)); // [n_pool, n_idx_h*T]
        s = ggml_relu(ctx0, s);
        s = ggml_reshape_3d(ctx0, s, n_pool, n_idx_h, n_tokens);
        s = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, s, 1, 0, 2, 3)));               // [1, n_pool, T]
        s = ggml_reshape_2d(ctx0, s, n_pool, n_tokens);
        s = ggml_scale(ctx0, s, 1.0f/sqrtf((float) idx_dim));
        score = ggml_add(ctx0, s, ggml_cast(ctx0, qsa->pool_mask, GGML_TYPE_F32));
    }
    cb(score, "indexer_score", il);

    const int64_t n_top = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top); // [n_top, T], unordered
    cb(top_k, "indexer_top_k", il);

    if (qsa->gather) {
        GGML_ASSERT(gather_mask);
        // the cells of the picked pools, then the tail slots: [n_top*kpool + n_tail_g, T]
        ggml_tensor * idx = ggml_get_rows(ctx0, qsa->blocks, ggml_reshape_1d(ctx0, top_k, n_top*n_tokens)); // [kpool, n_top*T]
        idx = ggml_reshape_2d(ctx0, idx, kpool*n_top, n_tokens);
        idx = ggml_concat(ctx0, idx, qsa->tail_g, 0);
        cb(idx, "indexer_sel_idx", il);

        // a picked pool is live when visible: its score is a rectified sum >= 0, an invisible one is -inf.
        // clamp to {0, -1}, then scale: -1e9 becomes -inf in the f16 mask
        ggml_tensor * m = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top, T]
        m = ggml_scale(ctx0, ggml_clamp(ctx0, m, -1.0f, 0.0f), 1e9f);
        m = ggml_repeat_4d(ctx0, m, kpool, n_top, n_tokens, 1);
        m = ggml_reshape_2d(ctx0, m, kpool*n_top, n_tokens);
        m = ggml_concat(ctx0, ggml_cast(ctx0, m, GGML_TYPE_F16), qsa->tail_m, 0);
        cb(m, "indexer_sel_mask", il);

        *gather_mask = m;
        return idx;
    }

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    ggml_tensor * sel = ggml_top_k_mask(ctx0, qsa->keep, top_k, score, qsa->blocks, qsa->tail); // [n_kv, T]
    cb(sel, "indexer_sel", il);

    return sel;
}
