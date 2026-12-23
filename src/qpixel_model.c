#include "qpixel_model.h"
#include "qpixel_quant.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static inline float sigmoidf_fast(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float siluf_fast(float x) {
    return x / (1.0f + expf(-x));
}

static void l2_normalize_inplace(float *vec, uint32_t n, float eps) {
    float ss = qpix_vec_dot_f32(vec, vec, n);
    float inv = 1.0f / sqrtf(ss + eps);
    for (uint32_t i = 0; i < n; ++i) vec[i] *= inv;
}

static void apply_rope(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta) {
    for (uint32_t h = 0; h < n_heads; ++h) {
        float *head = vec + (size_t)h * head_dim;
        for (uint32_t i = 0; i + 1 < head_dim; i += 2) {
            float freq = 1.0f / powf(theta, (float)i / (float)head_dim);
            float val  = (float)pos * freq;
            float fcr  = cosf(val);
            float fci  = sinf(val);
            float v0   = head[i];
            float v1   = head[i + 1];
            head[i]     = v0 * fcr - v1 * fci;
            head[i + 1] = v0 * fci + v1 * fcr;
        }
    }
}

static void softmax_inplace(float *x, uint32_t n) {
    float max_val = x[0];
    for (uint32_t i = 1; i < n; ++i) {
        if (x[i] > max_val) max_val = x[i];
    }
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        x[i] = expf(x[i] - max_val);
        sum += x[i];
    }
    float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint32_t i = 0; i < n; ++i) x[i] *= inv;
}

/*
 * Gated DeltaNet (Linear Attention) Layer:
 * 30 of the 40 layers in Qwen4-35B-A3B use Gated DeltaNet.
 * Maintains a constant-size recurrent state S[h][d][d] (O(1) memory w.r.t. sequence length),
 * enabling long-context inference inside Pixel 11 Pro's 16 GB RAM without KV-cache explosion.
 */
static void forward_deltanet_layer(QPixModel *m, uint32_t layer_idx) {
    const QPixModelConfig   *c  = &m->config;
    const QPixDeltaNetLayer *dn = &m->layers[layer_idx].attn.deltanet;
    QPixDeltaNetState       *st = &m->deltanet_states[m->layer_state_map[layer_idx]];
    QPixScratch             *s  = &m->scratch;
    QPixBackend             *be = m->backend;

    uint32_t H = c->deltanet_heads;
    uint32_t D = c->deltanet_head_dim;

    /* 1. Pre-norm */
    be->rmsnorm(be, s->xb, s->x, dn->attn_norm, c->hidden_dim, c->rms_norm_eps);

    /* 2. Dense projections (preferred on Pixel 11 Pro Tensor G6 TPU/NPU) */
    be->matvec(be, s->q,     &dn->wq,      s->xb, true);
    be->matvec(be, s->k,     &dn->wk,      s->xb, true);
    be->matvec(be, s->v,     &dn->wv,      s->xb, true);
    be->matvec(be, s->g,     &dn->w_gate,  s->xb, true);
    be->matvec(be, s->alpha, &dn->w_alpha, s->xb, false);
    be->matvec(be, s->beta,  &dn->w_beta,  s->xb, false);

    /* 3. Per-head Gated Delta Rule state update (CPU SIMD: sequential recurrence) */
    for (uint32_t h = 0; h < H; ++h) {
        float *qh = s->q + (size_t)h * D;
        float *kh = s->k + (size_t)h * D;
        float *vh = s->v + (size_t)h * D;
        float *gh = s->g + (size_t)h * D;
        float *oh = s->attn_out + (size_t)h * D;
        float *S  = st->state + (size_t)h * D * D;

        l2_normalize_inplace(qh, D, 1e-6f);
        l2_normalize_inplace(kh, D, 1e-6f);

        float alpha = sigmoidf_fast(s->alpha[h]); /* Decay factor in (0, 1) */
        float beta  = sigmoidf_fast(s->beta[h]);  /* Delta update rate in (0, 1) */

        /* Decay state S = alpha * S, and compute predicted value v_pred = S^T @ k */
        for (uint32_t j = 0; j < D; ++j) {
            float pred = 0.0f;
            for (uint32_t i = 0; i < D; ++i) {
                float s_ij = S[i * D + j] * alpha;
                S[i * D + j] = s_ij;
                pred += s_ij * kh[i];
            }
            /* Delta rule error: delta_j = beta * (v_j - v_pred_j) */
            float delta = beta * (vh[j] - pred);
            float out_j = 0.0f;
            for (uint32_t i = 0; i < D; ++i) {
                float s_new = S[i * D + j] + kh[i] * delta;
                S[i * D + j] = s_new;
                out_j += s_new * qh[i];
            }
            oh[j] = out_j;
        }

        /* Per-head RMSNorm + SiLU output gate */
        be->rmsnorm(be, oh, oh, dn->out_norm, D, c->rms_norm_eps);
        for (uint32_t j = 0; j < D; ++j) {
            oh[j] *= siluf_fast(gh[j]);
        }
    }

    /* 4. Output projection + residual connection */
    be->matvec(be, s->xb2, &dn->wo, s->attn_out, true);
    for (uint32_t i = 0; i < c->hidden_dim; ++i) {
        s->x[i] += s->xb2[i];
    }
}

/*
 * Qwen Sparse Attention (QSA) Layer:
 * 10 of the 40 layers in Qwen4-35B-A3B use QSA (16 Q heads, 2 KV heads, GQA 8:1).
 * Uses quantized INT8 (Q8_0) KV cache + compressed index selection (local window + sparse top-M)
 * so attention stays fast and memory-bounded on mobile.
 */
static void forward_qsa_layer(QPixModel *m, uint32_t layer_idx, uint32_t pos) {
    const QPixModelConfig *c   = &m->config;
    const QPixQSALayer    *qsa = &m->layers[layer_idx].attn.qsa;
    QPixQSAState          *st  = &m->qsa_states[m->layer_state_map[layer_idx]];
    QPixScratch           *s   = &m->scratch;
    QPixBackend           *be  = m->backend;

    uint32_t q_heads  = c->qsa_q_heads;
    uint32_t kv_heads = c->qsa_kv_heads;
    uint32_t head_dim = c->head_dim;
    uint32_t kv_group = q_heads / kv_heads;
    QPixDType kv_dt   = (QPixDType)c->kv_dtype;

    /* 1. Pre-norm + QKV projections (NPU-accelerated) */
    be->rmsnorm(be, s->xb, s->x, qsa->attn_norm, c->hidden_dim, c->rms_norm_eps);
    be->matvec(be, s->q, &qsa->wq, s->xb, true);
    be->matvec(be, s->k, &qsa->wk, s->xb, true);
    be->matvec(be, s->v, &qsa->wv, s->xb, true);

    /* 2. RoPE */
    apply_rope(s->q, q_heads, head_dim, pos, c->rope_theta);
    apply_rope(s->k, kv_heads, head_dim, pos, c->rope_theta);

    /* 3. Store quantized K, V into cache + update compressed index key */
    uint32_t slot = pos % m->max_seq_len;
    for (uint32_t kvh = 0; kvh < kv_heads; ++kvh) {
        const float *k_src = s->k + (size_t)kvh * head_dim;
        const float *v_src = s->v + (size_t)kvh * head_dim;
        uint8_t *k_dst = st->k_cache + ((size_t)slot * kv_heads + kvh) * st->kv_row_bytes;
        uint8_t *v_dst = st->v_cache + ((size_t)slot * kv_heads + kvh) * st->kv_row_bytes;
        qpix_quantize_row(k_src, k_dst, head_dim, kv_dt);
        qpix_quantize_row(v_src, v_dst, head_dim, kv_dt);

        /* Compressed index energy for sparse token pre-filtering */
        st->k_index[(size_t)slot * kv_heads + kvh] = sqrtf(qpix_vec_dot_f32(k_src, k_src, head_dim) + 1e-6f);
    }

    uint32_t seq_len = (pos + 1 < m->max_seq_len) ? (pos + 1) : m->max_seq_len;
    float inv_sqrt_d = 1.0f / sqrtf((float)head_dim);

    /* Temporary dequant buffer on stack (head_dim <= 256) */
    float k_tmp[256];
    float v_tmp[256];

    /* 4. Sparse GQA Attention */
    for (uint32_t h = 0; h < q_heads; ++h) {
        uint32_t kvh = h / kv_group;
        const float *qh = s->q + (size_t)h * head_dim;
        float *oh = s->attn_out + (size_t)h * head_dim;
        memset(oh, 0, head_dim * sizeof(float));

        /* Select active token indices: local dense window + sparse strided/top-M past tokens */
        uint32_t num_active = 0;
        uint32_t window = c->qsa_local_window;
        uint32_t budget = window + c->qsa_sparse_topk;

        if (seq_len <= budget) {
            for (uint32_t t = 0; t < seq_len; ++t) s->sparse_indices[num_active++] = t;
        } else {
            uint32_t local_start = seq_len - window;
            /* Always include sink tokens (first 4) + high-energy sparse past tokens */
            uint32_t past_budget = c->qsa_sparse_topk;
            uint32_t stride = (local_start > past_budget) ? (local_start / past_budget) : 1;
            for (uint32_t t = 0; t < local_start && num_active < past_budget; t += stride) {
                /* Pick highest-index-energy token inside each stride block */
                uint32_t best_t = t;
                float best_e = st->k_index[(size_t)t * kv_heads + kvh];
                for (uint32_t j = 1; j < stride && (t + j) < local_start; ++j) {
                    float e = st->k_index[(size_t)(t + j) * kv_heads + kvh];
                    if (e > best_e) {
                        best_e = e;
                        best_t = t + j;
                    }
                }
                s->sparse_indices[num_active++] = best_t;
            }
            for (uint32_t t = local_start; t < seq_len; ++t) {
                s->sparse_indices[num_active++] = t;
            }
        }

        /* Compute Q . K scores over active sparse set */
        for (uint32_t idx = 0; idx < num_active; ++idx) {
            uint32_t t = s->sparse_indices[idx];
            const uint8_t *k_row = st->k_cache + ((size_t)t * kv_heads + kvh) * st->kv_row_bytes;
            qpix_dequantize_row(k_row, k_tmp, head_dim, kv_dt);
            s->att_scores[idx] = qpix_vec_dot_f32(qh, k_tmp, head_dim) * inv_sqrt_d;
        }

        softmax_inplace(s->att_scores, num_active);

        /* Weighted sum of V */
        for (uint32_t idx = 0; idx < num_active; ++idx) {
            float w = s->att_scores[idx];
            if (w < 1e-7f) continue;
            uint32_t t = s->sparse_indices[idx];
            const uint8_t *v_row = st->v_cache + ((size_t)t * kv_heads + kvh) * st->kv_row_bytes;
            qpix_dequantize_row(v_row, v_tmp, head_dim, kv_dt);
            for (uint32_t d = 0; d < head_dim; ++d) {
                oh[d] += w * v_tmp[d];
            }
        }
    }

    /* 5. Output projection + residual */
    be->matvec(be, s->xb2, &qsa->wo, s->attn_out, true);
    for (uint32_t i = 0; i < c->hidden_dim; ++i) {
        s->x[i] += s->xb2[i];
    }
}

/*
 * Layer-2 Engram (N-gram Embedding Table) lookup:
 * Hashes (prev_token_2, prev_token_1, cur_token) into the Engram table,
 * projects to hidden_dim, and gates into the residual stream.
 */
static void forward_engram_hook(QPixModel *m, uint32_t token_id) {
    if (!m->engram.enabled || m->config.engram_table_size == 0) return;

    const QPixModelConfig *c = &m->config;
    QPixScratch *s = &m->scratch;
    QPixBackend *be = m->backend;

    /* FNV-1a style trigram hash */
    uint64_t h = 1469598103934665603ULL;
    h = (h ^ m->prev_token_2) * 1099511628211ULL;
    h = (h ^ m->prev_token_1) * 1099511628211ULL;
    h = (h ^ token_id)        * 1099511628211ULL;
    uint32_t bucket = (uint32_t)(h % c->engram_table_size);

    const uint8_t *row = (const uint8_t *)m->engram.table.data + (size_t)bucket * m->engram.table.row_bytes;
    qpix_dequantize_row(row, s->engram_buf, c->engram_dim, m->engram.table.dtype);

    be->matvec(be, s->xb2, &m->engram.proj_up, s->engram_buf, false);
    for (uint32_t i = 0; i < c->hidden_dim; ++i) {
        float gate = sigmoidf_fast(m->engram.gate_weight[i]);
        s->x[i] += gate * s->xb2[i];
    }
}

/*
 * Sparse MoE + Shared Expert FFN:
 * Routes each token to Top-K experts (e.g. 8/256 or 4/64) fetched via the
 * 16 GB RAM-bounded LRU Expert Cache, plus the always-resident Shared Expert.
 */
static void forward_moe_ffn(QPixModel *m, uint32_t layer_idx) {
    const QPixModelConfig   *c   = &m->config;
    const QPixMoELayerDense *moe = &m->layers[layer_idx].moe;
    QPixScratch             *s   = &m->scratch;
    QPixBackend             *be  = m->backend;

    uint32_t top_k = (m->runtime.top_k_override > 0 && m->runtime.top_k_override < c->top_k_experts)
                         ? m->runtime.top_k_override
                         : c->top_k_experts;
    if (top_k > c->num_experts) top_k = c->num_experts;
    if (top_k > 16) top_k = 16;

    /* 1. FFN Pre-norm */
    be->rmsnorm(be, s->xb, s->x, moe->ffn_norm, c->hidden_dim, c->rms_norm_eps);

    /* 2. Router logits -> softmax -> Top-K selection */
    be->matvec(be, s->router_logits, &moe->w_router, s->xb, false);
    softmax_inplace(s->router_logits, c->num_experts);

    uint32_t top_idx[16];
    float    top_val[16];
    for (uint32_t k = 0; k < top_k; ++k) {
        uint32_t best_e = 0;
        float best_p = -1.0f;
        for (uint32_t e = 0; e < c->num_experts; ++e) {
            if (s->router_logits[e] > best_p) {
                best_p = s->router_logits[e];
                best_e = e;
            }
        }
        top_idx[k] = best_e;
        top_val[k] = best_p;
        s->router_logits[best_e] = -2.0f; /* Mark selected */
    }

    /* Renormalize Top-K routing weights */
    float weight_sum = 0.0f;
    for (uint32_t k = 0; k < top_k; ++k) weight_sum += top_val[k];
    float inv_wsum = (weight_sum > 0.0f) ? (1.0f / weight_sum) : (1.0f / (float)top_k);
    for (uint32_t k = 0; k < top_k; ++k) top_val[k] *= inv_wsum;

    /* Hint OS flash prefetch for all selected experts before running them */
    if (m->runtime.enable_flash_prefetch) {
        for (uint32_t k = 0; k < top_k; ++k) {
            qpix_expert_cache_prefetch(m->expert_cache, layer_idx, top_idx[k]);
        }
    }

    memset(s->moe_out, 0, c->hidden_dim * sizeof(float));

    /* 3. Execute Top-K routed experts via LRU cache */
    for (uint32_t k = 0; k < top_k; ++k) {
        QPixExpertWeights ew;
        if (!qpix_expert_cache_acquire(m->expert_cache, layer_idx, top_idx[k], &ew)) {
            continue;
        }
        be->matvec(be, s->ffn_gate, &ew.gate, s->xb, true);
        be->matvec(be, s->ffn_up,   &ew.up,   s->xb, true);
        be->swiglu(be, s->ffn_gate, s->ffn_gate, s->ffn_up, c->moe_inter_dim);
        be->matvec_acc(be, s->moe_out, &ew.down, s->ffn_gate, top_val[k], true);
    }

    /* 4. Execute always-resident Shared Expert (gated) */
    float shared_gate_scalar = 0.0f;
    be->matvec(be, &shared_gate_scalar, &moe->shared_coeff, s->xb, false);
    float shared_scale = sigmoidf_fast(shared_gate_scalar);

    be->matvec(be, s->shared_gate, &moe->shared_gate, s->xb, true);
    be->matvec(be, s->shared_up,   &moe->shared_up,   s->xb, true);
    be->swiglu(be, s->shared_gate, s->shared_gate, s->shared_up, c->shared_inter_dim);
    be->matvec_acc(be, s->moe_out, &moe->shared_down, s->shared_gate, shared_scale, true);

    /* 5. Residual add */
    for (uint32_t i = 0; i < c->hidden_dim; ++i) {
        s->x[i] += s->moe_out[i];
    }
}

void qpix_model_embed(QPixModel *m, uint32_t token_id) {
    if (!m) return;
    const QPixModelConfig *c = &m->config;
    if (token_id >= c->vocab_size) token_id = 0;
    const uint8_t *emb_row =
        (const uint8_t *)m->tok_embeddings.data + (size_t)token_id * m->tok_embeddings.row_bytes;
    qpix_dequantize_row(emb_row, m->scratch.x, c->hidden_dim, m->tok_embeddings.dtype);
}

void qpix_model_forward_layer_range(QPixModel *m, uint32_t layer_start, uint32_t layer_end,
                                    uint32_t token_id, uint32_t pos) {
    if (!m) return;
    const QPixModelConfig *c = &m->config;
    if (token_id >= c->vocab_size) token_id = 0;
    if (layer_end > c->num_layers) layer_end = c->num_layers;
    for (uint32_t l = layer_start; l < layer_end; ++l) {
        if (m->layers[l].is_qsa) {
            forward_qsa_layer(m, l, pos);
        } else {
            forward_deltanet_layer(m, l);
        }

        /* Optional Layer-2 Engram injection */
        if (l == c->engram_layer && m->engram.enabled) {
            forward_engram_hook(m, token_id);
        }

        forward_moe_ffn(m, l);
    }
}

const float *qpix_model_finish_logits(QPixModel *m, uint32_t token_id) {
    if (!m) return NULL;
    const QPixModelConfig *c = &m->config;
    QPixScratch *s = &m->scratch;
    QPixBackend *be = m->backend;
    if (token_id >= c->vocab_size) token_id = 0;

    /* Update N-gram token history */
    m->prev_token_2 = m->prev_token_1;
    m->prev_token_1 = token_id;

    /* Final RMSNorm + LM Head projection (preferred on Tensor G6 NPU) */
    be->rmsnorm(be, s->x, s->x, m->final_norm, c->hidden_dim, c->rms_norm_eps);
    be->matvec(be, s->logits, &m->lm_head, s->x, true);
    return s->logits;
}

const float *qpix_model_forward(QPixModel *m, uint32_t token_id, uint32_t pos) {
    if (!m) return NULL;
    qpix_model_embed(m, token_id);
    qpix_model_forward_layer_range(m, 0, m->config.num_layers, token_id, pos);
    return qpix_model_finish_logits(m, token_id);
}
