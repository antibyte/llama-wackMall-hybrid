#include "models.h"

// Granite Docling V2 vision graph (ported from llama.cpp PR #33607):
//   1. SigLIP2-style ViT tower (LayerNorm, tanh-GELU FFN, learned positions, post-LN).
//   2. Connector: ln_in -> pixel shuffle -> projection -> fixed 2D sin/cos positions -> ln_mid -> exact GELU
//      -> mlp_fc2 -> ln_out, scaled by the text model's embedding multiplier.
//   3. One deepstack merger per tapped encoder layer: pixel shuffle -> LN -> linear_1 -> exact GELU -> linear_2.
// Every output row is [base | ds_0 | ds_1 | ...]; the Granite text graph adds ds_j before decoder layer j + 1.
// Only the coarse connector path is built (the 2B checkpoint has no fine path; the 500M one keeps pages on the
// coarse path unless the density router is asked, which the reference processor does not do by default).
// ref: https://huggingface.co/ibm-granite/granite-docling-v2-2b
ggml_cgraph * clip_graph_granite_docling_v2::build() {
    GGML_ASSERT(model.position_embeddings != nullptr);
    GGML_ASSERT(model.mm_input_norm_w != nullptr);
    GGML_ASSERT(model.mm_input_proj_w != nullptr);
    GGML_ASSERT(hparams.n_merge > 1);

    const int sf = hparams.n_merge;
    // the connector norms are nn.LayerNorm with the default eps; the tower uses the config layer_norm_eps
    const float proj_eps = 1e-5f;

    std::vector<ggml_tensor *> taps(hparams.feature_layers.size(), nullptr);
    build_vit_opts opts;
    opts.callback_layer_out = [&](ggml_tensor * cur, int il) {
        for (size_t i = 0; i < hparams.feature_layers.size(); ++i) {
            if (hparams.feature_layers[i] == il) {
                taps[i] = cur;
                cb(cur, "tap", il);
            }
        }
    };

    // All tiles of a page (and the thumbnail) are image_size x image_size, so mtmd can encode them as one
    // batch: the tower runs on [n_embd, n_patches, n_batch]; the connector works per token on n_batch * tokens
    // rows, except the pixel shuffle (per tile) and the position embedding (the same grid for every tile).
    const int px = n_patches_x;
    const int py = n_patches_y;
    GGML_ASSERT(px % sf == 0 && py % sf == 0);
    const int n_tok = (px / sf) * (py / sf); // output tokens per tile

    auto pixel_shuffle = [&](ggml_tensor * x) {
        // x: [n_embd, px * py * n_batch], tokens row-major per tile (Idefics3 pixel shuffle)
        x = ggml_reshape_4d(ctx0, x, n_embd * sf, px / sf, py, n_batch);
        x = ggml_permute(ctx0, x, 0, 2, 1, 3);
        x = ggml_cont_4d(ctx0, x, n_embd * sf * sf, py / sf, px / sf, n_batch);
        x = ggml_permute(ctx0, x, 0, 2, 1, 3);
        x = ggml_cont_2d(ctx0, x, x->ne[0], x->ne[1] * x->ne[2] * x->ne[3]);
        cb(x, "pixel_shuffle", -1);
        return x;
    };

    ggml_tensor * inp = build_inp();
    ggml_tensor * cur = build_vit(inp, n_patches, NORM_TYPE_NORMAL, hparams.ffn_op,
                                  model.position_embeddings, nullptr, opts);
    cb(cur, "vit_out", -1);

    ggml_tensor * base = ggml_reshape_2d(ctx0, cur, n_embd, (int64_t) n_patches * n_batch);
    base = build_norm(base, model.mm_input_norm_w, model.mm_input_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    base = pixel_shuffle(base);
    base = build_mm(model.mm_input_proj_w, base);

    // fixed 2D sinusoidal position embedding of one tile's merged token grid, filled on the host and
    // broadcast over the tiles of the batch
    ggml_tensor * pos_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, base->ne[0], n_tok);
    ggml_set_name(pos_embd, "gdv2_pos_embd");
    ggml_set_input(pos_embd);
    base = ggml_reshape_3d(ctx0, base, base->ne[0], n_tok, n_batch);
    base = ggml_add(ctx0, base, pos_embd);
    base = ggml_reshape_2d(ctx0, base, base->ne[0], (int64_t) n_tok * n_batch);
    cb(base, "proj_pos", -1);

    base = build_norm(base, model.mm_pre_norm_w, model.mm_pre_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    base = ggml_gelu_erf(ctx0, base);
    base = build_mm(model.mm_ffn_down_w, base);
    base = build_norm(base, model.mm_post_fc_norm_w, model.mm_post_fc_norm_b, NORM_TYPE_NORMAL, proj_eps, -1);
    cb(base, "mmproj_out", -1);

    // the text model multiplies its whole input embedding (image rows included) by embedding_multiplier;
    // llama.cpp leaves raw embeddings of deepstack models unscaled, so the base stream carries it.
    // The deepstack streams are added after decoder layers and stay unscaled.
    if (hparams.f_embedding_scale != 1.0f) {
        base = ggml_scale(ctx0, base, hparams.f_embedding_scale);
    }

    ggml_tensor * merged = base;
    for (size_t i = 0; i < hparams.feature_layers.size(); ++i) {
        const int il = hparams.feature_layers[i];
        GGML_ASSERT(taps[i] != nullptr);
        const auto & layer = model.layers[il];
        GGML_ASSERT(layer.has_deepstack());

        ggml_tensor * ds = pixel_shuffle(ggml_reshape_2d(ctx0, taps[i], n_embd, (int64_t) n_patches * n_batch));
        ds = build_norm(ds, layer.deepstack_norm_w, layer.deepstack_norm_b, NORM_TYPE_NORMAL, proj_eps, il);
        ds = build_mm(layer.deepstack_fc1_w, ds);
        ds = ggml_add(ctx0, ds, layer.deepstack_fc1_b);
        ds = ggml_gelu_erf(ctx0, ds);
        ds = build_mm(layer.deepstack_fc2_w, ds);
        ds = ggml_add(ctx0, ds, layer.deepstack_fc2_b);
        cb(ds, "deepstack_out", il);

        merged = ggml_concat(ctx0, merged, ds, 0);
    }

    // [n_mmproj_embd, tokens per tile, n_batch]
    merged = ggml_reshape_3d(ctx0, merged, merged->ne[0], n_tok, n_batch);
    ggml_build_forward_expand(gf, merged);
    return gf;
}
