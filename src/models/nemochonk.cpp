// NemoChonk (Mistral 5 Nano), ported from upstream ggml-org/llama.cpp (src/models/nemochonk.cpp) to this fork.
//
// 40 blocks: 32 gated delta-net layers (three Householder updates per token) and 8 attention layers with one KV head
// and no RoPE. 28 blocks have a latent MoE next to a shared expert, 4 a dense FFN, 8 no FFN.
// Three residual streams run through the model. Static weights read a layer input from them, mix them and write the
// layer output back.
//
// The attention layers see the indexer_top_k cells with the best indexer score. The indexer keys live in the KV cache
// (k_idx) next to K and V.

#include "models.h"
#include "llama-impl.h"
#include "llama-kv-cache.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.n_ff_exp = *std::max_element(hparams.n_ff_exp_arr.begin(), hparams.n_ff_exp_arr.begin() + hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias_space;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias_space);

    // bad metadata must be catchable: GGML_ASSERT aborts the whole process
    if (bias_space != "score") {
        throw std::runtime_error(format("unsupported NemoChonk router bias space '%s'", bias_space.c_str()));
    }
    if (hparams.ssm_d_state != 128 || hparams.ssm_n_group == 0 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group || hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID || hparams.n_expert_shared != 1 ||
        hparams.indexer_top_k == 0 || hparams.indexer_n_head == 0 || hparams.indexer_head_size == 0 ||
        hparams.moe_latent_size == 0 || hparams.n_expert_used == 0 || hparams.n_expert_used > hparams.n_expert) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }

    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        hparams.is_recr_impl[il] = hparams.n_head_kv(il) == 0;
        if (!hparams.is_recr(il) && hparams.n_head_kv(il) != 1) {
            throw std::runtime_error(format("NemoChonk layer %u has %u KV heads, expected 1", il, hparams.n_head_kv(il)));
        }
    }

    // the indexer keys go into the attention KV cache (k_idx rows next to K and V)
    hparams.indexer_kv      = true;
    hparams.indexer_kv_type = GGML_TYPE_F16;

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {hc}, 0);

    for (int i = 0; i < n_layer; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {hc}, 0);
        l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {hc}, 0);
        l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {hc, hc}, 0);

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {hparams.ssm_d_conv, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        const int64_t n_ff_exp = hparams.n_ff_exp_arr[i];
        if (hparams.n_ff(i) == 0 && n_ff_exp == 0) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {hc}, 0);
        l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {hc}, 0);
        l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {hc, hc}, 0);

        if (n_ff_exp == 0) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;

            l.hc_moe_read      = create_tensor(tn(LLM_TENSOR_HC_MOE_READ,      "weight", i), {hc}, 0);
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, n_ff_exp, n_expert}, 0);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {n_ff_exp, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, n_ff_exp}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {n_ff_exp, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

llama_model_nemochonk::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    ggml_tensor * cur;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);

    auto        * inp         = build_inp_mem_hybrid();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    const int64_t hc = hparams.dsv4_hc_mult;

    // [hc, n_embd*n_tokens]: every stream starts as the token embedding
    ggml_tensor * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, inpL, 1, n_embd*n_tokens), hc, n_embd*n_tokens, 1, 1);

    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        ggml_tensor * sum = ggml_mul_mat(ctx0, weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write = [&](ggml_tensor * mix, ggml_tensor * weights, ggml_tensor * update) {
        ggml_tensor * w = ggml_reshape_2d(ctx0, weights, 1, hc);
        ggml_tensor * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, ggml_mul_mat(ctx0, mix, streams), ggml_mul_mat(ctx0, w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];

        cur = read(l.hc_attn_read, l.attn_norm, il);
        cb(cur, "attn_norm", il);

        // shortcut MoE: the routed experts read the streams in front of the attention
        ggml_tensor * routed = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;

        ggml_build_forward_expand(gf, cur);

        cur = hparams.is_recr(il) ? build_attn_linear(inp->get_recr(), cur, il) : build_attn_sparse(inp->get_attn(), cur, il);
        write(l.hc_attn_mix, l.hc_attn_write, cur);

        if (l.ffn_norm) {
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            cb(cur, "ffn_norm", il);

            if (routed) {
                cur = build_moe(cur, routed, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr, nullptr,
                        nullptr,    nullptr, nullptr,
                        l.ffn_down, nullptr, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            cb(cur, "ffn_out", il);

            write(l.hc_ffn_mix, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }

    cur = read(model.hc_head_read, model.output_norm, -1);
    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * cur, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];

    ggml_tensor * logits = build_lora_mm(l.ffn_gate_inp, routed);
    cb(logits, "ffn_moe_logits", il);

    ggml_tensor * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr, // no gate
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    latent = build_lora_mm(l.ffn_latent_up, latent);
    cb(latent, "ffn_moe_up_latent", il);

    ggml_tensor * shared = build_ffn(cur,
            l.ffn_up_shexp,   nullptr, nullptr,
            nullptr,          nullptr, nullptr,
            l.ffn_down_shexp, nullptr, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    cb(shared, "ffn_shexp", il);

    return ggml_add(ctx0, shared, latent);
}

ggml_tensor * llama_model_nemochonk::graph::build_attn_sparse(llm_graph_input_attn_kv * inp, ggml_tensor * cur, int il) {
    const auto & l = model.layers[il];
    const auto * mctx_cur = inp->mctx;

    const int64_t n_embd_head = hparams.n_embd_head_k(il);
    const float   kq_scale    = 1.0f/sqrtf(float(n_embd_head));

    const int64_t dim   = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    ggml_tensor * k_idx = build_lora_mm(l.indexer_attn_k, cur);
    k_idx = build_norm(k_idx, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    ggml_build_forward_expand(gf, mctx_cur->cpy_k_idx(ctx0, ggml_reshape_3d(ctx0, k_idx, dim, 1, n_tokens), inp->get_k_idxs(), il));

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, cur), n_embd_head, n_head, n_tokens);
    ggml_tensor * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, cur), n_embd_head, 1, n_tokens);
    ggml_tensor * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, cur), n_embd_head, 1, n_tokens);
    cb(q, "Qcur", il);
    cb(k, "Kcur", il);
    cb(v, "Vcur", il);

    // up to top_k cells every query sees all of them
    const int64_t n_kv = mctx_cur->get_n_kv();
    if (n_kv <= (int64_t) hparams.indexer_top_k) {
        return build_attn(inp, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il);
    }

    ggml_tensor * keys = mctx_cur->get_k_idx(ctx0, il); // [dim, 1, n_kv, 1]
    GGML_ASSERT(keys->ne[3] == 1 && "NemoChonk sparse attention needs a unified KV cache");

    ggml_tensor * q_idx = build_norm(cur, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q_idx = ggml_reshape_3d(ctx0, build_lora_mm(l.indexer_attn_q_b, q_idx), dim, heads, n_tokens);

    ggml_tensor * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, cur), 1.0f/sqrtf(float(dim*heads)));

    ggml_tensor * kq_mask = inp->get_kq_mask();

    // the queries [i0, i0 + nt) of a per-token tensor
    auto rows = [&](ggml_tensor * t, int64_t i0, int64_t nt) {
        if (nt == n_tokens) {
            return t;
        }
        return t->ne[2] == 1 ? ggml_view_2d(ctx0, t, t->ne[0], nt, t->nb[1], i0*t->nb[1])
                             : ggml_view_3d(ctx0, t, t->ne[0], t->ne[1], nt, t->nb[1], t->nb[2], i0*t->nb[2]);
    };

    // the picked cells keep their causal mask value, all others are hidden
    auto build_mask = [&](int64_t i0, int64_t nt) {
        ggml_tensor * causal = rows(kq_mask, i0, nt);
        ggml_tensor * score  = ggml_lightning_indexer(ctx0, rows(q_idx, i0, nt), keys, rows(weights, i0, nt),
                causal->type == GGML_TYPE_F16 ? causal : ggml_cast(ctx0, causal, GGML_TYPE_F16)); // [n_kv, nt]
        cb(score, "indexer_score", il);

        ggml_tensor * top_k = ggml_top_k(ctx0, score, hparams.indexer_top_k);
        cb(top_k, "indexer_top_k", il);

        ggml_tensor * mask = ggml_top_k_mask(ctx0, causal, top_k, nullptr, nullptr, nullptr);
        cb(mask, "indexer_mask", il);
        return mask;
    };

    // LLAMA_NEMOCHONK_SPARSE_QCHUNK=N (default 0 = off): scores, selection, mask and attention run per N queries.
    // Their [n_kv, n_tokens] temporaries shrink to [n_kv, N], as in Kolibri-1.1.
    static const int64_t q_chunk = [] {
        const char * env = getenv("LLAMA_NEMOCHONK_SPARSE_QCHUNK");
        return env ? std::max<int64_t>(0, atoll(env)) : 0;
    }();
    if (q_chunk == 0 || q_chunk >= n_tokens) {
        return build_attn(inp, l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr, kq_scale, il, build_mask(0, n_tokens));
    }

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, inp->get_k_idxs(), il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, inp->get_v_idxs(), il));
    k = mctx_cur->get_k(ctx0, il);
    v = mctx_cur->get_v(ctx0, il);

    // one output made before the first chunk, so that the temporaries of all chunks reuse one region
    ggml_tensor * out = ggml_reshape_2d(ctx0, ggml_scale(ctx0, q, 0.0f), n_embd_head*n_head, n_tokens);
    cb(out, "kqv_chunks", il);
    ggml_build_forward_expand(gf, out);

    for (int64_t i0 = 0; i0 < n_tokens; i0 += q_chunk) {
        const int64_t nt = std::min(q_chunk, n_tokens - i0);

        ggml_tensor * part = build_attn_mha(rows(q, i0, nt), k, v, nullptr, build_mask(i0, nt), nullptr, nullptr, kq_scale, il);
        cb(part, "kqv_chunk", il);

        out = ggml_set_2d_inplace(ctx0, out, part, out->nb[1], i0*out->nb[1]);
        ggml_build_forward_expand(gf, out); // chunk by chunk in the graph order
    }
    cb(out, "kqv_out", il);

    return build_lora_mm(l.wo, out);
}

ggml_tensor * llama_model_nemochonk::graph::build_attn_linear(llm_graph_input_rs * inp, ggml_tensor * cur, int il) {
    const auto & l = model.layers[il];

    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t s = ubatch.n_seqs;

    const int64_t channels = h*(d + r*(d + v));

    GGML_ASSERT(ubatch.equal_seqs() && (int64_t) ubatch.n_seq_tokens*s == n_tokens);

    // t tokens per sequence: conv_in(qkv) puts the convolution history in front, attn(q, k, v, g, b) is the delta net
    auto run = [&](ggml_tensor * x, int64_t t, auto && conv_in, auto && attn) {
        ggml_tensor * qkv = ggml_concat(ctx0, build_lora_mm(l.wq, x), build_lora_mm(l.wk, x), 0);
        qkv = ggml_concat(ctx0, qkv, build_lora_mm(l.wv, x), 0);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);

        ggml_tensor * conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_in(qkv), l.ssm_conv1d));
        cb(conv, "conv_output_silu", il);

        // [width, h, steps, t*s]
        auto part = [&](int64_t offset, int64_t width, int64_t steps) {
            return ggml_view_4d(ctx0, conv, width, h, steps, t*s,
                    width*conv->nb[0], width*h*conv->nb[0], conv->nb[1], offset*conv->nb[0]);
        };
        auto l2_norm = [&](ggml_tensor * y) {
            return ggml_scale(ctx0, ggml_rms_norm(ctx0, y, 1e-6f/float(d)), 1.0f/sqrtf(float(d)));
        };

        ggml_tensor * q     = l2_norm(part(0,   d, 1));
        ggml_tensor * k     = l2_norm(part(h*d, d, r));
        ggml_tensor * value = part(h*d*(1 + r), v, r);

        ggml_tensor * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));

        ggml_tensor * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
        g = ggml_mul(ctx0, g, l.ssm_a);
        if (hparams.ssm_decay_min < 0.0f) {
            g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
        }

        // a token is r delta-net steps: the first one decays the state, the last one reads it
        q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, r - 1, 0, 0, 0);
        g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, h, 1, t*s), 0, r - 1, 0, 0);

        // the delta-net op expects a square state
        value = ggml_pad(ctx0, value, d - v, 0, 0, 0);

        ggml_tensor * out = attn(
                ggml_reshape_4d(ctx0, q,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, k,     d, h, t*r, s),
                ggml_reshape_4d(ctx0, value, d, h, t*r, s),
                ggml_reshape_4d(ctx0, g,     1, h, t*r, s),
                ggml_reshape_4d(ctx0, beta,  1, h, t*r, s));

        out = ggml_view_3d(ctx0, out, v, h, t*s, out->nb[1], r*out->nb[2], (r - 1)*out->nb[2]);
        out = ggml_cont_2d(ctx0, out, v*h, t*s);
        out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
        out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, t*s), hparams.f_norm_rms_eps);
        out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, t*s), l.ssm_norm);

        return build_lora_mm(l.wo, out);
    };

    ggml_tensor * r_all = inp->mctx->get_r_l(il);
    ggml_tensor * s_all = inp->mctx->get_s_l(il);

    ggml_tensor * state = ggml_reshape_4d(ctx0, build_rs(inp, s_all, hparams.n_embd_s(), s), d, d, h, s);

    // LLAMA_NEMOCHONK_GDP_CHUNK=N (default 0 = off): a prompt batch of one sequence runs this layer N tokens at a time
    // and hands both states on. The projections, the convolution and the padded steps take about 0.3 MiB per token.
    static const int64_t t_chunk = [] {
        const char * env = getenv("LLAMA_NEMOCHONK_GDP_CHUNK");
        return env ? std::max<int64_t>(0, atoll(env)) : 0;
    }();
    if (t_chunk == 0 || t_chunk >= n_tokens || s != 1 || cparams.n_rs_seq > 0) {
        cur = run(cur, n_tokens/s,
                [&](ggml_tensor * qkv) {
                    return build_conv_state(inp, r_all, qkv, hparams.ssm_d_conv, channels, il);
                },
                [&](ggml_tensor * q, ggml_tensor * k, ggml_tensor * value, ggml_tensor * g, ggml_tensor * b) {
                    return build_recurrent_attn(inp, s_all, q, k, value, g, b, state, il);
                });
        cb(cur, "linear_attn_out", il);
        return cur;
    }

    const int64_t n_hist = hparams.ssm_d_conv - 1;

    ggml_tensor * hist = ggml_reshape_3d(ctx0, build_rs(inp, r_all, n_hist*channels, 1), n_hist, channels, 1);

    // one output made before the first chunk, so that the temporaries of all chunks reuse one region
    ggml_tensor * out = ggml_scale(ctx0, cur, 0.0f);
    cb(out, "linear_attn_chunks", il);
    ggml_build_forward_expand(gf, out);

    for (int64_t i0 = 0; i0 < n_tokens; i0 += t_chunk) {
        const int64_t nt = std::min(t_chunk, n_tokens - i0);

        ggml_tensor * part = run(ggml_view_2d(ctx0, cur, n_embd, nt, cur->nb[1], i0*cur->nb[1]), nt,
                [&](ggml_tensor * qkv) {
                    ggml_tensor * conv = ggml_concat(ctx0, hist, ggml_transpose(ctx0, qkv), 0);
                    hist = ggml_cont(ctx0, ggml_view_3d(ctx0, conv, n_hist, channels, 1, conv->nb[1], conv->nb[2], nt*conv->nb[0]));
                    return conv;
                },
                [&](ggml_tensor * q, ggml_tensor * k, ggml_tensor * value, ggml_tensor * g, ggml_tensor * b) {
                    auto res_gdn = build_delta_net(q, k, value, g, b, state, il);
                    state = ggml_reshape_4d(ctx0, ggml_cont(ctx0, res_gdn.second), d, d, h, 1);
                    return res_gdn.first;
                });

        out = ggml_set_2d_inplace(ctx0, out, part, out->nb[1], i0*out->nb[1]);
        ggml_build_forward_expand(gf, hist);
        ggml_build_forward_expand(gf, state);
        ggml_build_forward_expand(gf, out); // chunk by chunk in the graph order
    }

    const auto kv_head = inp->mctx->get_head();
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, hist,  ggml_view_1d(ctx0, r_all, ggml_nelements(hist),  kv_head*r_all->nb[1])));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, state, ggml_view_1d(ctx0, s_all, ggml_nelements(state), kv_head*s_all->nb[1])));
    cb(out, "linear_attn_out", il);

    return out;
}
