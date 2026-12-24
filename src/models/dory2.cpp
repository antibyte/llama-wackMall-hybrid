// Dory 2.0, ported from ggml-org/llama.cpp PR 32766 (src/models/dory2.cpp) to this fork.
//
// An input block, a shared block that runs num_loops times and an output block. The layers are gated delta-product
// layers (M), attention without RoPE (*) and MLPs (-). From the shared block on, a vector made from the loop number and
// the loop count scales, shifts and gates each layer.
//
// The file stores the shared block once. The graph has one virtual layer per run, so all layers must be on one device.

#include "models.h"
#include "llama-impl.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

void llama_model_dory2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_INPUT_LAYER_COUNT,             n_input);
    ml.get_key(LLM_KV_RECURRENT_LAYER_COUNT,         n_recurrent);
    ml.get_key(LLM_KV_OUTPUT_LAYER_COUNT,            n_output);
    ml.get_key(LLM_KV_NUM_LOOPS,                     n_loops);
    ml.get_key(LLM_KV_LAYER_PATTERN,                 pattern);
    ml.get_key(LLM_KV_LOOP_CONDITIONING_HIDDEN_SIZE, n_cond);
    ml.get_key(LLM_KV_LOOP_CONDITIONING_MAX_LOOPS,   max_loops);
    ml.get_key(LLM_KV_LOOP_ADAPTER_RANK,             adapter_rank);
    ml.get_key(LLM_KV_LOOP_INPUT_MIXING,             input_mixing);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,   hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,               hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,                hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,                hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,            hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,               hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_HOUSEHOLDER_COUNT,         hparams.ssm_householder_count);

    std::string cache_mode;
    ml.get_key(LLM_KV_RECURRENT_KV_CACHE_MODE, cache_mode);
    if (cache_mode != "per_loop" && cache_mode != "last_loop") {
        throw std::runtime_error("Dory 2.0 recurrent_kv_cache_mode must be per_loop or last_loop");
    }

    const uint64_t n_physical = uint64_t(n_input) + n_recurrent + n_output;
    const uint64_t n_virtual  = uint64_t(n_input) + uint64_t(n_recurrent)*n_loops + n_output;
    if (!n_recurrent || !n_loops || !max_loops || n_virtual > LLAMA_MAX_LAYERS ||
            n_physical != hparams.n_layer_all || pattern.size() != n_physical ||
            pattern.find_first_not_of("M*-") != std::string::npos ||
            !n_cond || n_cond % 2 || n_cond > hparams.n_embd || adapter_rank > hparams.n_embd) {
        throw std::runtime_error("invalid Dory 2.0 recurrence metadata");
    }

    const uint32_t nh = hparams.n_head(0);
    const uint32_t nk = hparams.n_head_kv(0);
    const uint32_t nf = hparams.n_ff(0);
    const uint32_t hv = hparams.ssm_dt_rank;
    const uint32_t hk = hparams.ssm_n_group;
    const uint32_t sk = hparams.ssm_d_state;
    const uint32_t m  = hparams.ssm_householder_count;
    if (!nh || !nk || nh % nk || !nf || !hparams.n_embd_head_k() || hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            !(hparams.f_norm_rms_eps > 0 && std::isfinite(hparams.f_norm_rms_eps))) {
        throw std::runtime_error("invalid Dory 2.0 attention dimensions");
    }
    if (!hv || !hk || hv % hk || !sk || !m || m > 16 || hparams.ssm_d_conv < 2 || !hparams.ssm_d_inner ||
            hparams.ssm_d_inner % hv || hparams.ssm_d_inner % hk ||
            uint64_t(sk)*hparams.ssm_d_inner > std::numeric_limits<uint32_t>::max() ||
            (uint64_t(m)*hparams.ssm_d_inner + uint64_t(m + 1)*hk*sk)*(hparams.ssm_d_conv - 1) > std::numeric_limits<uint32_t>::max()) {
        throw std::runtime_error("invalid Dory 2.0 delta-product dimensions");
    }

    for (uint32_t i = 0; i < n_input; ++i) {
        physical.push_back(i);
    }
    for (uint32_t k = 0; k < n_loops; ++k) {
        for (uint32_t i = 0; i < n_recurrent; ++i) {
            physical.push_back(n_input + i);
        }
    }
    for (uint32_t i = 0; i < n_output; ++i) {
        physical.push_back(n_input + n_recurrent + i);
    }

    hparams.n_layer_all = (uint32_t) n_virtual;
    for (uint32_t il = 0; il < n_virtual; ++il) {
        const uint32_t p      = physical[il];
        const char     kind   = pattern[p];
        const bool     shared = kind == '*' && p >= n_input && p < n_input + n_recurrent;

        // last_loop: the runs of a shared attention layer write to one KV slot. The delta-product states stay per run.
        cache_layer.push_back(shared && cache_mode == "last_loop" ? p : il);

        hparams.n_head_arr[il]    = nh;
        hparams.n_head_kv_arr[il] = kind == '*' ? nk : 0;
        hparams.n_ff_arr[il]      = kind == '-' ? nf : 0;
        hparams.is_recr_impl[il]  = kind == 'M';
    }
    type = LLM_TYPE_4B;
}

void llama_model_dory2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const auto load_linear = [&](linear & l, llm_tensor role, int64_t n_in, int64_t n_out, int p = -1) {
        l.weight = create_tensor(tn(role, "weight", p), {n_in, n_out}, 0);
        l.bias   = create_tensor(tn(role, "bias",   p), {n_out}, 0);
    };

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, TENSOR_NOT_REQUIRED);
    if (!output) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);
    }

    load_linear(cond_up,      LLM_TENSOR_LOOP_COND_UP,     2*n_cond, n_cond);
    load_linear(cond_down,    LLM_TENSOR_LOOP_COND_DOWN,   n_cond,   n_cond);
    load_linear(entry_gamma,  LLM_TENSOR_LOOP_ENTRY_GAMMA, n_cond,   n_embd);
    load_linear(entry_beta,   LLM_TENSOR_LOOP_ENTRY_BETA,  n_cond,   n_embd);
    load_linear(exit_gate,    LLM_TENSOR_LOOP_EXIT_GATE,   n_cond,   n_embd);
    if (input_mixing) {
        load_linear(input_mix, LLM_TENSOR_LOOP_INPUT_MIX,  n_cond,   n_embd);
    }
    load_linear(state_update, LLM_TENSOR_STATE_UPDATE,     n_embd,   n_embd);
    entry_norm  = create_tensor(tn(LLM_TENSOR_LOOP_ENTRY_NORM, "weight"), {n_embd}, 0);
    state_alpha = create_tensor(tn(LLM_TENSOR_STATE_ALPHA,     "weight"), {n_embd}, 0);

    const int64_t hv = hparams.ssm_dt_rank;
    const int64_t kd = int64_t(hparams.ssm_n_group)*hparams.ssm_d_state;
    const int64_t vd = hparams.ssm_d_inner;
    const int64_t m  = hparams.ssm_householder_count;

    cond.resize(n_layer);
    std::vector<int> first(pattern.size(), -1);
    for (int il = 0; il < n_layer; ++il) {
        const int p = (int) physical[il];
        if (first[p] >= 0) {
            layers[il] = layers[first[p]];
            cond[il]   = cond[first[p]];
            continue;
        }
        first[p] = il;

        auto & l = layers[il];
        auto & c = cond[il];

        l.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", p), {n_embd}, 0);
        if (p >= (int) n_input) {
            load_linear(c.gamma, LLM_TENSOR_LOOP_GAMMA, n_cond, n_embd, p);
            load_linear(c.beta,  LLM_TENSOR_LOOP_BETA,  n_cond, n_embd, p);
            load_linear(c.gate,  LLM_TENSOR_LOOP_GATE,  n_cond, n_embd, p);
            if (adapter_rank) {
                load_linear(c.adapter_gate, LLM_TENSOR_LOOP_ADAPTER_GATE, n_cond, adapter_rank, p);
                c.adapter_up   = create_tensor(tn(LLM_TENSOR_LOOP_ADAPTER_UP,   "weight", p), {adapter_rank, n_embd}, 0);
                c.adapter_down = create_tensor(tn(LLM_TENSOR_LOOP_ADAPTER_DOWN, "weight", p), {n_embd, adapter_rank}, 0);
            }
        }

        switch (pattern[p]) {
            case '-':
                l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", p), {n_embd, hparams.n_ff(il)}, 0);
                l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", p), {hparams.n_ff(il), n_embd}, 0);
                break;
            case '*':
                create_tensor_qkv(l, p, n_embd, n_head*n_embd_head_k, hparams.n_embd_k_gqa(il), hparams.n_embd_v_gqa(il), 0);
                l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", p), {n_head*n_embd_head_k, n_embd}, 0);
                break;
            default:
                // the order in memory, see join_projections()
                l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", p), {n_embd, m*vd}, 0);
                l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", p), {n_embd, m*kd}, 0);
                l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", p), {n_embd, kd}, 0);
                l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", p), {n_embd, m*hv}, 0);
                l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", p), {n_embd, hv}, 0);
                l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", p), {n_embd, vd}, 0);
                l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,           p), {hv}, 0);
                l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   p), {hv}, 0);
                l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", p), {hparams.ssm_d_conv, m*vd + (m + 1)*kd}, 0);
                l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", p), {vd}, 0);
                l.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,      "weight", p), {vd, n_embd}, 0);
                break;
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_dory2::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(*this, params);
}

// progress: number of this loop / loops, budget: loops / largest loop count of the training
static std::pair<float, float> loop_position(const llama_model_dory2 & model, uint32_t loop) {
    return {
        float(loop + 1)/float(model.n_loops),
        float(std::min(model.n_loops, model.max_loops))/float(model.max_loops),
    };
}

bool llama_model_dory2::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) {
        return false;
    }
    const auto enabled = [](const char * name) {
        const char * env = getenv(name);
        return !env || atoi(env) != 0;
    };
    if (!ml.no_alloc && enabled("LLAMA_DORY2_STATIC_COND")) {
        build_static_values();
    }
    if (!ml.no_alloc && enabled("LLAMA_DORY2_JOIN_ROWS")) {
        join_projections();
    }
    return true;
}

void llama_model_dory2::join_projections() {
    joined.assign(pattern.size(), {});
    joined_ctx.reset(ggml_init({ggml_tensor_overhead()*2*pattern.size(), nullptr, true}));

    // no copy: the result shows the memory of the parts
    const auto join = [&](std::initializer_list<ggml_tensor *> parts) -> ggml_tensor * {
        const ggml_tensor * first = *parts.begin();
        ggml_backend_buffer_type_t buft = first->buffer ? ggml_backend_buffer_get_type(first->buffer) : nullptr;
        ggml_backend_dev_t         dev  = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        // other buffer types may keep the rows in a layout of their own
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU || buft != ggml_backend_dev_buffer_type(dev)) {
            return nullptr;
        }
        const char * end  = (const char *) first->data;
        int64_t      rows = 0;
        for (const ggml_tensor * t : parts) {
            if (t->buffer != first->buffer || t->type != first->type || t->ne[0] != first->ne[0] || t->data != end ||
                    ggml_n_dims(t) > 2 || !ggml_is_contiguous(t)) {
                return nullptr;
            }
            end  += ggml_nbytes(t);
            rows += t->ne[1];
        }
        ggml_tensor * res = ggml_new_tensor_2d(joined_ctx.get(), first->type, first->ne[0], rows);
        ggml_format_name(res, "%s (joined)", first->name);
        return ggml_backend_tensor_alloc(first->buffer, res, first->data) == GGML_STATUS_SUCCESS ? res : nullptr;
    };

    size_t n_joined = 0;
    for (size_t il = 0; il < physical.size(); ++il) {
        const uint32_t p = physical[il];
        const auto   & l = layers[il];
        if (pattern[p] == '-' || joined[p].qkv) {
            continue;
        }
        if (pattern[p] == '*') {
            if (l.wq && l.wk && l.wv && !l.wq_b && !l.wk_b && !l.wv_b) {
                joined[p].qkv = join({l.wq, l.wk, l.wv});
            }
        } else {
            joined[p].qkv = join({l.wv, l.wk, l.wq});
            joined[p].all = join({l.wv, l.wk, l.wq, l.ssm_beta, l.ssm_alpha, l.wg});
        }
        n_joined += joined[p].qkv != nullptr;
    }
    LLAMA_LOG_INFO("%s: projections of %zu layers joined\n", __func__, n_joined);
}

// The conditions do not depend on the tokens. In the graph they take ten small ops per layer, so compute them here.
void llama_model_dory2::build_static_values() {
    using vec = std::vector<float>;

    const auto read = [](const ggml_tensor * t) {
        std::vector<uint8_t> raw(ggml_nbytes(t));
        ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
        vec res(ggml_nelements(t));
        if (t->type == GGML_TYPE_F32) {
            memcpy(res.data(), raw.data(), raw.size());
        } else {
            ggml_get_type_traits(t->type)->to_float(raw.data(), res.data(), res.size());
        }
        return res;
    };
    // one result per input
    const auto apply = [&](const linear & l, const std::vector<vec> & inputs) {
        const vec weight = read(l.weight);
        const vec bias   = read(l.bias);
        std::vector<vec> res;
        for (const vec & x : inputs) {
            vec y(bias);
            for (size_t r = 0; r < y.size(); ++r) {
                double sum = 0.0;
                for (size_t i = 0; i < x.size(); ++i) {
                    sum += double(weight[r*x.size() + i])*x[i];
                }
                y[r] += float(sum);
            }
            res.push_back(std::move(y));
        }
        return res;
    };
    const auto scaled = [](const vec & weight, vec x, float add) {
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = weight[i]*(x[i] + add);
        }
        return x;
    };

    // values are placed next to the bias that they come from
    struct pending {
        ggml_tensor ** dst;
        vec            data;
    };
    std::vector<std::pair<ggml_backend_buffer_type_t, std::vector<pending>>> groups;
    const auto put = [&](ggml_tensor ** dst, const linear & from, vec data) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(from.bias->buffer);
        auto it = std::find_if(groups.begin(), groups.end(), [&](const auto & g) { return g.first == buft; });
        if (it == groups.end()) {
            it = groups.insert(groups.end(), {buft, {}});
        }
        it->second.push_back({dst, std::move(data)});
    };

    const size_t half = n_cond/2;
    std::vector<vec> conditions;
    for (uint32_t k = 0; k < n_loops; ++k) {
        const auto [progress, budget] = loop_position(*this, k);
        vec x(4*half);
        for (size_t i = 0; i < half; ++i) {
            const float freq = expf(-logf(100.0f)*float(i)/float(half));
            x[i]          = cosf(freq*100.0f*progress);
            x[i +   half] = sinf(freq*100.0f*progress);
            x[i + 2*half] = cosf(freq*100.0f*budget);
            x[i + 3*half] = sinf(freq*100.0f*budget);
        }
        conditions.push_back(std::move(x));
    }
    conditions = apply(cond_up, conditions);
    for (vec & c : conditions) {
        for (float & x : c) {
            x = x/(1.0f + expf(-x));
        }
    }
    conditions = apply(cond_down, conditions);

    static_loops.resize(n_loops);
    static_layers.resize(physical.size());

    vec alpha = read(state_alpha);
    for (float & x : alpha) {
        x = log1pf(expf(-fabsf(x))) + std::max(x, 0.0f);
    }
    const vec  norm  = read(entry_norm);
    const auto gate  = apply(exit_gate,   conditions);
    const auto gamma = apply(entry_gamma, conditions);
    const auto beta  = apply(entry_beta,  conditions);
    const auto mix   = input_mixing ? apply(input_mix, conditions) : std::vector<vec>();
    for (uint32_t k = 0; k < n_loops; ++k) {
        loop_values & val = static_loops[k];
        put(&val.step, exit_gate, scaled(alpha, gate[k], k == 0 ? 1.0f : 0.0f));
        if (k > 0) {
            put(&val.norm,  entry_gamma, scaled(norm, gamma[k], 1.0f));
            put(&val.shift, entry_beta,  beta[k]);
            if (input_mixing) {
                put(&val.mix, input_mix, mix[k]);
            }
        }
    }

    const vec ones(hparams.n_embd, 1.0f);
    for (uint32_t p = n_input; p < pattern.size(); ++p) {
        // runs of this layer and their conditions, the output block uses the last one
        const bool shared = p < n_input + n_recurrent;
        const auto cs     = shared ? conditions : std::vector<vec>{conditions.back()};
        const auto first  = shared ? p : p + n_recurrent*(n_loops - 1);

        const conditioning & c = cond[first];
        const vec  norm    = read(layers[first].attn_norm);
        const auto gamma   = apply(c.gamma, cs);
        const auto beta    = apply(c.beta,  cs);
        const auto gate    = apply(c.gate,  cs);
        const auto adapter = adapter_rank ? apply(c.adapter_gate, cs) : std::vector<vec>();
        for (size_t k = 0; k < cs.size(); ++k) {
            layer_values & val = static_layers[first + k*n_recurrent];
            put(&val.norm,  c.gamma, scaled(norm, gamma[k], 1.0f));
            put(&val.shift, c.beta,  beta[k]);
            put(&val.gate,  c.gate,  scaled(ones, gate[k], 1.0f));
            if (adapter_rank) {
                put(&val.adapter, c.adapter_gate, adapter[k]);
            }
        }
    }

    size_t size = 0;
    for (auto & [buft, items] : groups) {
        ggml_context_ptr ctx { ggml_init({ggml_tensor_overhead()*items.size(), nullptr, true}) };
        for (auto & it : items) {
            *it.dst = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, it.data.size());
        }
        ggml_backend_buffer_ptr buf { ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
        if (!buf) {
            throw std::runtime_error("failed to allocate the Dory 2.0 loop conditions");
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (auto & it : items) {
            ggml_backend_tensor_set(*it.dst, it.data.data(), 0, ggml_nbytes(*it.dst));
        }
        size += ggml_backend_buffer_get_size(buf.get());
        static_bufs.emplace_back(std::move(ctx), std::move(buf));
    }
    LLAMA_LOG_INFO("%s: loop conditions for %u loops: %.2f MiB\n", __func__, n_loops, size/1024.0/1024.0);
}

ggml_tensor * llama_model_dory2::graph::build_linear(const linear & l, ggml_tensor * cur) {
    return ggml_add(ctx0, build_lora_mm(l.weight, cur), l.bias);
}

ggml_tensor * llama_model_dory2::graph::build_condition(uint32_t loop) {
    const int half = (int) model.n_cond/2;

    ggml_tensor * freq = ggml_exp(ctx0, ggml_scale(ctx0, ggml_arange(ctx0, 0, half, 1), -logf(100.0f)/half));

    const auto embed = [&](float value) {
        ggml_tensor * args = ggml_scale(ctx0, freq, 100.0f*value);
        return ggml_concat(ctx0, ggml_cos(ctx0, args), ggml_sin(ctx0, args), 0);
    };

    const auto [progress, budget] = loop_position(model, loop);
    ggml_tensor * cur = build_linear(model.cond_up, ggml_concat(ctx0, embed(progress), embed(budget), 0));
    return build_linear(model.cond_down, ggml_silu(ctx0, cur));
}

llama_model_dory2::layer_values llama_model_dory2::graph::build_layer_values(ggml_tensor * condition, int il) {
    const auto & c = model.cond[il];

    layer_values val;
    val.norm  = ggml_mul(ctx0, ggml_scale_bias(ctx0, build_linear(c.gamma, condition), 1.0f, 1.0f), model.layers[il].attn_norm);
    val.shift = build_linear(c.beta, condition);
    val.gate  = ggml_scale_bias(ctx0, build_linear(c.gate, condition), 1.0f, 1.0f);
    if (c.adapter_down) {
        val.adapter = build_linear(c.adapter_gate, condition);
    }
    return val;
}

llama_model_dory2::loop_values llama_model_dory2::graph::build_loop_values(ggml_tensor * condition, uint32_t loop) {
    loop_values val;
    // the first loop is taken over fully, later ones through a gate
    val.step = ggml_scale_bias(ctx0, build_linear(model.exit_gate, condition), 1.0f, loop == 0 ? 1.0f : 0.0f);
    val.step = ggml_mul(ctx0, val.step, ggml_softplus(ctx0, model.state_alpha));
    if (loop > 0) {
        val.norm  = ggml_scale_bias(ctx0, build_linear(model.entry_gamma, condition), 1.0f, 1.0f);
        val.norm  = ggml_mul(ctx0, val.norm, model.entry_norm);
        val.shift = build_linear(model.entry_beta, condition);
        if (model.input_mixing) {
            val.mix = build_linear(model.input_mix, condition);
        }
    }
    return val;
}

llama_model_dory2::graph::graph(const llama_model_dory2 & model, const llm_graph_params & params) :
    llm_build_delta_net_base(params), model(model) {
    ggml_tensor * cur         = build_inp_embd(model.tok_embd);
    auto        * inp         = build_inp_mem_hybrid();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // an adapter may change the weights of the conditions
    const bool is_static = !model.static_loops.empty() && loras->empty();

    int il = 0;
    for (uint32_t i = 0; i < model.n_input; ++i) {
        layer_values val;
        val.norm = model.layers[il].attn_norm;
        cur = build_layer(inp, cur, val, il++);
    }

    ggml_tensor * input_h   = cur;
    ggml_tensor * state     = cur;
    ggml_tensor * condition = nullptr;

    const auto run_block = [&](uint32_t n) {
        for (uint32_t i = 0; i < n; ++i) {
            cur = build_layer(inp, cur, is_static ? model.static_layers[il] : build_layer_values(condition, il), il);
            il++;
        }
    };

    for (uint32_t k = 0; k < model.n_loops; ++k) {
        condition = is_static ? nullptr : build_condition(k);
        const loop_values val = is_static ? model.static_loops[k] : build_loop_values(condition, k);

        ggml_tensor * loop_input = ggml_add(ctx0, state, input_h);

        cur = loop_input;
        if (k > 0) {
            cur = ggml_add(ctx0, build_norm(cur, val.norm, nullptr, LLM_NORM_RMS, il), val.shift);
            if (val.mix) {
                cur = ggml_add(ctx0, cur, ggml_mul(ctx0, input_h, val.mix));
            }
        }
        run_block(model.n_recurrent);

        ggml_tensor * step = ggml_mul(ctx0, ggml_sigmoid(ctx0, build_linear(model.state_update, loop_input)), val.step);
        state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_sub(ctx0, cur, state), step));
        cb(state, "loop_state", (int) k);
    }

    cur = state;
    run_block(model.n_output);

    if (inp_out_ids) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

ggml_tensor * llama_model_dory2::graph::build_layer(
        llm_graph_input_mem_hybrid * inp, ggml_tensor * cur, const layer_values & val, int il) {
    const auto & l = model.layers[il];
    const auto & c = model.cond[il];

    ggml_tensor * residual = cur;

    cur = build_norm(cur, val.norm, nullptr, LLM_NORM_RMS, il);
    if (val.shift) {
        cur = ggml_add(ctx0, cur, val.shift);
    }
    if (val.adapter) {
        ggml_tensor * adapter = ggml_mul(ctx0, build_lora_mm(c.adapter_down, cur), val.adapter);
        cur = ggml_add(ctx0, cur, build_lora_mm(c.adapter_up, adapter));
    }
    cb(cur, "layer_inp", il);

    switch (model.pattern[model.physical[il]]) {
        case '-':
            cur = build_ffn(cur,
                    l.ffn_up,   nullptr, nullptr,
                    nullptr,    nullptr, nullptr,
                    l.ffn_down, nullptr, nullptr,
                    nullptr,
                    LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            break;
        case '*': {
            llama_layer l_qkv = l;
            if (!model.joined.empty() && loras->empty()) {
                l_qkv.wqkv = model.joined[model.physical[il]].qkv;
            }
            auto [q, k, v] = build_qkv(l_qkv, cur, hparams.n_embd_head_k(il), hparams.n_head(il), hparams.n_head_kv(il), il);
            cur = build_attn(inp->get_attn(), l.wo, nullptr, nullptr, q, k, v, nullptr, nullptr, nullptr,
                    1.0f/sqrtf(float(hparams.n_embd_head_k(il))), (int) model.cache_layer[il]);
        } break;
        default:
            cur = build_gdp(inp->get_recr(), cur, il);
            break;
    }

    if (val.gate) {
        cur = ggml_mul(ctx0, cur, val.gate);
    }
    cur = ggml_add(ctx0, residual, cur);
    cb(cur, "l_out", il);
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llama_model_dory2::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * cur, int il) {
    const auto & l = model.layers[il];

    const int64_t sk = hparams.ssm_d_state;
    const int64_t hk = hparams.ssm_n_group;
    const int64_t hv = hparams.ssm_dt_rank;
    const int64_t sv = hparams.ssm_d_inner/hv;
    const int64_t m  = hparams.ssm_householder_count;
    const int64_t s  = ubatch.n_seqs;
    const int64_t t  = ubatch.n_seq_tokens;
    const int64_t kd = sk*hk;
    const int64_t vd = sv*hv;
    const int64_t channels = m*vd + (m + 1)*kd;

    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    ggml_tensor * r_all = inp->mctx->get_r_l(il);
    ggml_tensor * s_all = inp->mctx->get_s_l(il);

    // One token takes all projections from one product. In a batch the rows of a part do not lie together, only the conv
    // can read them that way.
    const llama_model_dory2::joined_rows joined =
        !model.joined.empty() && loras->empty() ? model.joined[model.physical[il]] : llama_model_dory2::joined_rows();
    ggml_tensor * all = joined.all && t*s == 1 ? ggml_mul_mat(ctx0, joined.all, cur) : nullptr;
    int64_t all_rows  = channels;
    const auto project = [&](ggml_tensor * w) {
        if (!all) {
            return build_lora_mm(w, cur);
        }
        ggml_tensor * res = ggml_view_2d(ctx0, all, w->ne[1], 1, all->nb[1], all_rows*all->nb[0]);
        all_rows += w->ne[1];
        return res;
    };

    ggml_tensor * mixed;
    if (all || joined.qkv) {
        mixed = all ? all : ggml_mul_mat(ctx0, joined.qkv, cur);
        mixed = ggml_view_3d(ctx0, mixed, channels, t, s, mixed->nb[1], t*mixed->nb[1], 0);
    } else {
        mixed = ggml_concat(ctx0, build_lora_mm(l.wv, cur), build_lora_mm(l.wk, cur), 0);
        mixed = ggml_concat(ctx0, mixed, build_lora_mm(l.wq, cur), 0);
        mixed = ggml_reshape_3d(ctx0, mixed, channels, t, s);
    }

    ggml_tensor * conv = build_conv_state(inp, r_all, mixed, hparams.ssm_d_conv, channels, il);
    conv = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv, l.ssm_conv1d));
    cb(conv, "conv_output_silu", il);

    // [width, heads, steps, t*s]
    const auto part = [&](int64_t offset, int64_t width, int64_t heads, int64_t steps) {
        return ggml_view_4d(ctx0, conv, width, heads, steps, t*s,
                width*conv->nb[0], width*heads*conv->nb[0], conv->nb[1], offset*conv->nb[0]);
    };
    const auto l2_norm = [&](ggml_tensor * x) {
        return ggml_scale(ctx0, ggml_rms_norm(ctx0, x, 1e-6f/float(sk)), 1.0f/sqrtf(float(sk)));
    };

    ggml_tensor * v = part(0,             sv, hv, m);
    ggml_tensor * k = l2_norm(part(m*vd,        sk, hk, m));
    ggml_tensor * q = l2_norm(part(m*(vd + kd), sk, hk, 1));

    ggml_tensor * beta = ggml_sigmoid(ctx0, project(l.ssm_beta));

    ggml_tensor * g = ggml_softplus(ctx0, ggml_add(ctx0, project(l.ssm_alpha), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);

    // a token is m delta-net steps: the first one decays the state, the last one reads it
    q = ggml_pad_ext(ctx0, q, 0, 0, 0, 0, m - 1, 0, 0, 0);
    g = ggml_pad(ctx0, ggml_reshape_3d(ctx0, g, hv, 1, t*s), 0, m - 1, 0, 0);

    // each key head serves hv/hk neighbouring value heads
    gdn_out_stride  = (int32_t) m;
    gdn_interleaved = true;

    ggml_tensor * state = ggml_reshape_4d(ctx0, build_rs(inp, s_all, hparams.n_embd_s(), s), sk, sv, hv, s);

    ggml_tensor * out = build_recurrent_attn(inp, s_all,
            ggml_reshape_4d(ctx0, q,    sk, hk, t*m, s),
            ggml_reshape_4d(ctx0, k,    sk, hk, t*m, s),
            ggml_cont_4d   (ctx0, v,    sv, hv, t*m, s),
            ggml_reshape_4d(ctx0, g,    1,  hv, t*m, s),
            ggml_reshape_4d(ctx0, beta, 1,  hv, t*m, s),
            state, il);

    out = ggml_view_3d(ctx0, out, sv, hv, t*s, out->nb[1], m*out->nb[2], (m - 1)*out->nb[2]);
    out = ggml_cont_2d(ctx0, out, vd, t*s);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, project(l.wg)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, vd/hk, hk, t*s), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, vd, t*s), l.ssm_norm);

    return build_lora_mm(l.ssm_out, out);
}
