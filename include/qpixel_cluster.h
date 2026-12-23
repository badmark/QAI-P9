#ifndef QPIXEL_CLUSTER_H
#define QPIXEL_CLUSTER_H

#include "qpixel_model.h"
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define QPIX_CLUSTER_MAGIC       0x51504958u /* "QPIX" */
#define QPIX_CLUSTER_PROTO_VER   1u
#define QPIX_CLUSTER_MAX_WORKERS 8

typedef enum {
    QPIX_MSG_HELLO     = 1,
    QPIX_MSG_HELLO_ACK = 2,
    QPIX_MSG_RESET     = 3,
    QPIX_MSG_FWD_REQ   = 4,
    QPIX_MSG_FWD_RESP  = 5,
    QPIX_MSG_STOP      = 6,
    QPIX_MSG_ERROR     = 7
} QPixClusterMsgType;

typedef struct {
    uint32_t magic;
    uint16_t version;
    uint16_t type;
    uint32_t token_id;
    uint32_t pos;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t payload_bytes;
    uint32_t compute_us;
} QPixClusterHeader;

typedef struct {
    int      fd;
    char     host[128];
    uint16_t port;
    uint32_t layer_start;
    uint32_t layer_end;
    uint32_t last_rtt_us;
    uint32_t last_compute_us;
} QPixClusterWorkerConn;

typedef struct {
    uint32_t              leader_layer_start;
    uint32_t              leader_layer_end;
    uint32_t              num_workers;
    QPixClusterWorkerConn workers[QPIX_CLUSTER_MAX_WORKERS];
    uint64_t              total_tokens;
    uint64_t              total_rtt_us;
    uint64_t              total_worker_compute_us;
} QPixClusterPipeline;

/*
 * Run a blocking TCP shard worker serving layers [layer_start, layer_end).
 * Handles QPIX_MSG_HELLO, QPIX_MSG_RESET, QPIX_MSG_FWD_REQ, and QPIX_MSG_STOP.
 * Uses TCP_NODELAY for lowest per-token hop latency.
 * If max_connections > 0, exits cleanly after serving that many client sessions.
 */
int qpix_cluster_worker_serve(QPixModel *model,
                              const char *bind_host,
                              uint16_t port,
                              uint32_t layer_start,
                              uint32_t layer_end,
                              int max_connections);

/*
 * Open a pipeline-parallel leader connection across 1..N worker shards.
 * Leader runs [0, leader_layer_end); each worker runs [layer_starts[i], layer_ends[i]).
 */
int qpix_cluster_pipeline_open(QPixClusterPipeline *pipe,
                               const QPixModel *leader,
                               uint32_t leader_layer_end,
                               const char **worker_hosts,
                               const uint16_t *worker_ports,
                               const uint32_t *worker_layer_starts,
                               const uint32_t *worker_layer_ends,
                               uint32_t num_workers);

/* Reset DeltaNet/QSA KV states on the leader and every connected worker shard. */
int qpix_cluster_pipeline_reset(QPixModel *leader, QPixClusterPipeline *pipe);

/*
 * Single-token distributed forward pass:
 *   embed -> leader [0, leader_layer_end) -> worker[0] -> ... -> worker[N-1] -> lm_head.
 * Returns pointer to leader->scratch.logits[vocab_size], or NULL on network/protocol error.
 */
const float *qpix_cluster_pipeline_forward(QPixModel *leader,
                                           QPixClusterPipeline *pipe,
                                           uint32_t token_id,
                                           uint32_t pos);

/* Optionally ask all workers to exit cleanly, then close sockets. */
void qpix_cluster_pipeline_close(QPixClusterPipeline *pipe, bool send_stop);

#ifdef __cplusplus
}
#endif

#endif /* QPIXEL_CLUSTER_H */
