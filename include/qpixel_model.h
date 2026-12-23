#ifndef QPIXEL_MODEL_H
#define QPIXEL_MODEL_H

#include "qpixel_backend.h"
#include "qpixel_config.h"
#include "qpixel_expert_cache.h"
#include "qpixel_quant.h"
#include "qpixel_tensor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Dense weights for a single Gated DeltaNet (Linear Attention) layer */
typedef struct {
    const float   *attn_norm;    /* [hidden_dim] */
    QPixMatrixView wq;           /* [dn_dim x hidden_dim] */
    QPixMatrixView wk;           /* [dn_dim x hidden_dim] */
    QPixMatrixView wv;           /* [dn_dim x hidden_dim] */
    QPixMatrixView w_alpha;      /* [dn_heads x hidden_dim] decay gate */
    QPixMatrixView w_beta;       /* [dn_heads x hidden_dim] delta update rate */
    QPixMatrixView w_gate;       /* [dn_dim x hidden_dim] output gate */
    QPixMatrixView wo;           /* [hidden_dim x dn_dim] */
    const float   *out_norm;     /* [dn_head_dim] per-head output RMSNorm */
} QPixDeltaNetLayer;

/* Dense weights for a single Qwen Sparse Attention (QSA) layer */
typedef struct {
    const float   *attn_norm;    /* [hidden_dim] */
    QPixMatrixView wq;           /* [q_heads * head_dim x hidden_dim] */
    QPixMatrixView wk;           /* [kv_heads * head_dim x hidden_dim] */
    QPixMatrixView wv;           /* [kv_heads * head_dim x hidden_dim] */
    QPixMatrixView wo;           /* [hidden_dim x q_heads * head_dim] */
} QPixQSALayer;

/* MoE + Shared Expert FFN weights for every layer */
typedef struct {
    const float   *ffn_norm;     /* [hidden_dim] */
    QPixMatrixView w_router;     /* [num_experts x hidden_dim] */
    QPixMatrixView shared_gate;  /* [shared_inter_dim x hidden_dim] */
    QPixMatrixView shared_up;    /* [shared_inter_dim x hidden_dim] */
    QPixMatrixView shared_down;  /* [hidden_dim x shared_inter_dim] */
    QPixMatrixView shared_coeff; /* [1 x hidden_dim] sigmoid gate for shared expert */
} QPixMoELayerDense;

typedef struct {
    bool is_qsa;
    union {
        QPixDeltaNetLayer deltanet;
        QPixQSALayer      qsa;
    } attn;
    QPixMoELayerDense moe;
} QPixLayerWeights;

/* Optional Layer-2 Engram (N-gram Embedding) weights */
typedef struct {
    bool           enabled;
    QPixMatrixView table;        /* [engram_table_size x engram_dim] */
    QPixMatrixView proj_up;      /* [hidden_dim x engram_dim] */
    const float   *gate_weight;  /* [hidden_dim] */
} QPixEngramWeights;

/* Recurrent state for one Gated DeltaNet layer: S[heads][head_dim][head_dim] */
typedef struct {
    float *state; /* Constant O(1) memory with respect to sequence length! */
} QPixDeltaNetState;

/* Quantized KV cache for one QSA layer */
typedef struct {
    uint8_t *k_cache; /* [max_seq_len * kv_heads * row_bytes(head_dim)] */
    uint8_t *v_cache; /* [max_seq_len * kv_heads * row_bytes(head_dim)] */
    float   *k_index; /* Compressed index key norm/centroid for sparse top-M selection */
    size_t   kv_row_bytes;
} QPixQSAState;

/* Scratch buffers allocated once for zero-malloc token generation */
typedef struct {
    float *x;
    float *xb;
    float *xb2;
    float *q;
    float *k;
    float *v;
    float *alpha;
    float *beta;
    float *g;
    float *attn_out;
    float *att_scores;
    uint32_t *sparse_indices;
    float *router_logits;
    float *moe_out;
    float *ffn_gate;
    float *ffn_up;
    float *shared_gate;
    float *shared_up;
    float *engram_buf;
    float *logits;
} QPixScratch;

typedef struct {
    QPixModelConfig   config;
    QPixRuntimeConfig runtime;
    QPixFileHeader    header;

    /* Backing file & mmap */
    int               fd;
    void             *mmap_base;
    size_t            mmap_size;
    bool              owns_mmap;

    /* Model weights */
    QPixMatrixView    tok_embeddings; /* [vocab_size x hidden_dim] */
    QPixLayerWeights *layers;
    QPixEngramWeights engram;
    const float      *final_norm;     /* [hidden_dim] */
    QPixMatrixView    lm_head;        /* [vocab_size x hidden_dim] */

    /* Demand-paged MoE expert cache */
    QPixExpertCache  *expert_cache;

    /* Compute backend (CPU SIMD or Tensor G6 NPU via LiteRT) */
    QPixBackend      *backend;

    /* Per-layer sequence states */
    uint32_t           max_seq_len;
    uint32_t           num_deltanet_layers;
    uint32_t           num_qsa_layers;
    uint32_t          *layer_state_map; /* maps layer_idx -> deltanet or qsa state index */
    QPixDeltaNetState *deltanet_states;
    QPixQSAState      *qsa_states;

    /* Engram token history (prev 2 tokens for bigram/trigram hashing) */
    uint32_t           prev_token_1;
    uint32_t           prev_token_2;

    /* Pre-allocated scratch buffers */
    QPixScratch        scratch;
} QPixModel;

/* Lifecycle */
QPixModel *qpix_model_load(const char *qpix_path, const QPixRuntimeConfig *rcfg);
void       qpix_model_reset_state(QPixModel *model);
void       qpix_model_free(QPixModel *model);

/* Single-token autoregressive forward pass -> returns pointer to logits[vocab_size] */
const float *qpix_model_forward(QPixModel *model, uint32_t token_id, uint32_t pos);

/* Pipeline-parallel layer-sharding primitives (used by qpixel_cluster.c) */
void         qpix_model_embed(QPixModel *model, uint32_t token_id);
void         qpix_model_forward_layer_range(QPixModel *model, uint32_t layer_start, uint32_t layer_end,
                                            uint32_t token_id, uint32_t pos);
const float *qpix_model_finish_logits(QPixModel *model, uint32_t token_id);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_MODEL_H */
