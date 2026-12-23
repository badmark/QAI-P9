#define _POSIX_C_SOURCE 200809L
#include "qpixel_cluster.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)(ts.tv_nsec / 1000L);
}

static void set_nodelay(int fd) {
    int one = 1;
    (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static int send_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, p + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static int recv_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    size_t got = 0;
    while (got < len) {
        ssize_t n = recv(fd, p + got, len - got, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        got += (size_t)n;
    }
    return 0;
}

static void init_header(QPixClusterHeader *h, uint16_t type,
                        uint32_t token_id, uint32_t pos,
                        uint32_t lstart, uint32_t lend,
                        uint32_t payload_bytes, uint32_t compute_us) {
    memset(h, 0, sizeof(*h));
    h->magic = QPIX_CLUSTER_MAGIC;
    h->version = QPIX_CLUSTER_PROTO_VER;
    h->type = type;
    h->token_id = token_id;
    h->pos = pos;
    h->layer_start = lstart;
    h->layer_end = lend;
    h->payload_bytes = payload_bytes;
    h->compute_us = compute_us;
}

static int send_packet(int fd, const QPixClusterHeader *h, const void *payload) {
    if (send_all(fd, h, sizeof(*h)) != 0) return -1;
    if (h->payload_bytes > 0 && payload != NULL) {
        if (send_all(fd, payload, h->payload_bytes) != 0) return -1;
    }
    return 0;
}

static int recv_header(int fd, QPixClusterHeader *h) {
    if (recv_all(fd, h, sizeof(*h)) != 0) return -1;
    if (h->magic != QPIX_CLUSTER_MAGIC || h->version != QPIX_CLUSTER_PROTO_VER) return -1;
    return 0;
}

static int connect_tcp(const char *host, uint16_t port) {
    char port_str[16];
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);

    struct addrinfo hints;
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;

    struct addrinfo *res = NULL;
    if (getaddrinfo(host, port_str, &hints, &res) != 0) return -1;

    int fd = -1;
    for (struct addrinfo *it = res; it != NULL; it = it->ai_next) {
        fd = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) continue;
        set_nodelay(fd);
        if (connect(fd, it->ai_addr, it->ai_addrlen) == 0) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static int listen_tcp(const char *bind_host, uint16_t port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    int one = 1;
    (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    if (bind_host && bind_host[0] != '\0' && strcmp(bind_host, "0.0.0.0") != 0) {
        if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) {
            close(fd);
            return -1;
        }
    } else {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    }

    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 8) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void handle_worker_session(QPixModel *model, int cfd,
                                  uint32_t layer_start, uint32_t layer_end,
                                  bool *stop_server) {
    const uint32_t hidden_dim = model->config.hidden_dim;
    const uint32_t act_bytes = hidden_dim * (uint32_t)sizeof(float);
    QPixClusterHeader req, resp;

    while (recv_header(cfd, &req) == 0) {
        if (req.type == QPIX_MSG_HELLO) {
            init_header(&resp, QPIX_MSG_HELLO_ACK, 0, 0, layer_start, layer_end, 0, 0);
            if (send_packet(cfd, &resp, NULL) != 0) break;
        } else if (req.type == QPIX_MSG_RESET) {
            qpix_model_reset_state(model);
            init_header(&resp, QPIX_MSG_HELLO_ACK, 0, 0, layer_start, layer_end, 0, 0);
            if (send_packet(cfd, &resp, NULL) != 0) break;
        } else if (req.type == QPIX_MSG_FWD_REQ) {
            if (req.payload_bytes != act_bytes) {
                init_header(&resp, QPIX_MSG_ERROR, 0, 0, layer_start, layer_end, 0, 0);
                (void)send_packet(cfd, &resp, NULL);
                break;
            }
            if (recv_all(cfd, model->scratch.x, act_bytes) != 0) break;

            uint32_t ls = (req.layer_start >= layer_start && req.layer_start < layer_end)
                              ? req.layer_start : layer_start;
            uint32_t le = (req.layer_end > ls && req.layer_end <= layer_end)
                              ? req.layer_end : layer_end;

            uint64_t t0 = now_us();
            qpix_model_forward_layer_range(model, ls, le, req.token_id, req.pos);
            uint32_t comp_us = (uint32_t)(now_us() - t0);

            /* Update Engram history so Layer-2 Engram matches single-node order */
            model->prev_token_2 = model->prev_token_1;
            model->prev_token_1 = req.token_id;

            init_header(&resp, QPIX_MSG_FWD_RESP, req.token_id, req.pos,
                        ls, le, act_bytes, comp_us);
            if (send_packet(cfd, &resp, model->scratch.x) != 0) break;
        } else if (req.type == QPIX_MSG_STOP) {
            *stop_server = true;
            break;
        } else {
            init_header(&resp, QPIX_MSG_ERROR, 0, 0, layer_start, layer_end, 0, 0);
            (void)send_packet(cfd, &resp, NULL);
            break;
        }
    }
}

int qpix_cluster_worker_serve(QPixModel *model,
                              const char *bind_host,
                              uint16_t port,
                              uint32_t layer_start,
                              uint32_t layer_end,
                              int max_connections) {
    if (!model || layer_start >= layer_end || layer_end > model->config.num_layers) {
        return -1;
    }

    int lfd = listen_tcp(bind_host, port);
    if (lfd < 0) return -1;

    int served = 0;
    bool stop_server = false;
    while (!stop_server && (max_connections <= 0 || served < max_connections)) {
        struct sockaddr_in caddr;
        socklen_t clen = sizeof(caddr);
        int cfd = accept(lfd, (struct sockaddr *)&caddr, &clen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        set_nodelay(cfd);
        handle_worker_session(model, cfd, layer_start, layer_end, &stop_server);
        close(cfd);
        served++;
    }

    close(lfd);
    return 0;
}

int qpix_cluster_pipeline_open(QPixClusterPipeline *pipe,
                               const QPixModel *leader,
                               uint32_t leader_layer_end,
                               const char **worker_hosts,
                               const uint16_t *worker_ports,
                               const uint32_t *worker_layer_starts,
                               const uint32_t *worker_layer_ends,
                               uint32_t num_workers) {
    if (!pipe || !leader || num_workers == 0 || num_workers > QPIX_CLUSTER_MAX_WORKERS) {
        return -1;
    }
    memset(pipe, 0, sizeof(*pipe));
    for (uint32_t i = 0; i < QPIX_CLUSTER_MAX_WORKERS; ++i) pipe->workers[i].fd = -1;

    pipe->leader_layer_start = 0;
    pipe->leader_layer_end = leader_layer_end;

    for (uint32_t i = 0; i < num_workers; ++i) {
        int fd = connect_tcp(worker_hosts[i], worker_ports[i]);
        if (fd < 0) {
            qpix_cluster_pipeline_close(pipe, false);
            return -1;
        }

        QPixClusterHeader hello, ack;
        init_header(&hello, QPIX_MSG_HELLO, 0, 0,
                    worker_layer_starts[i], worker_layer_ends[i], 0, 0);
        if (send_packet(fd, &hello, NULL) != 0 ||
            recv_header(fd, &ack) != 0 ||
            ack.type != QPIX_MSG_HELLO_ACK) {
            close(fd);
            qpix_cluster_pipeline_close(pipe, false);
            return -1;
        }

        QPixClusterWorkerConn *wc = &pipe->workers[i];
        wc->fd = fd;
        snprintf(wc->host, sizeof(wc->host), "%s", worker_hosts[i]);
        wc->port = worker_ports[i];
        wc->layer_start = worker_layer_starts[i];
        wc->layer_end = worker_layer_ends[i];
        pipe->num_workers = i + 1;
    }
    return 0;
}

int qpix_cluster_pipeline_reset(QPixModel *leader, QPixClusterPipeline *pipe) {
    if (!leader || !pipe) return -1;
    qpix_model_reset_state(leader);
    for (uint32_t i = 0; i < pipe->num_workers; ++i) {
        QPixClusterWorkerConn *wc = &pipe->workers[i];
        if (wc->fd < 0) continue;
        QPixClusterHeader req, ack;
        init_header(&req, QPIX_MSG_RESET, 0, 0, wc->layer_start, wc->layer_end, 0, 0);
        if (send_packet(wc->fd, &req, NULL) != 0 ||
            recv_header(wc->fd, &ack) != 0 ||
            ack.type != QPIX_MSG_HELLO_ACK) {
            return -1;
        }
    }
    return 0;
}

const float *qpix_cluster_pipeline_forward(QPixModel *leader,
                                           QPixClusterPipeline *pipe,
                                           uint32_t token_id,
                                           uint32_t pos) {
    if (!leader || !pipe || pipe->num_workers == 0) return NULL;
    const uint32_t act_bytes = leader->config.hidden_dim * (uint32_t)sizeof(float);

    if (token_id >= leader->config.vocab_size) token_id = 0;

    /* 1. Embedding + leader layers [0, leader_layer_end) */
    qpix_model_embed(leader, token_id);
    qpix_model_forward_layer_range(leader, pipe->leader_layer_start,
                                   pipe->leader_layer_end, token_id, pos);

    /* 2. Stream hidden state x[hidden_dim] across each remote worker shard */
    uint64_t t_pipe0 = now_us();
    uint64_t sum_worker_comp = 0;
    for (uint32_t i = 0; i < pipe->num_workers; ++i) {
        QPixClusterWorkerConn *wc = &pipe->workers[i];
        QPixClusterHeader req, resp;
        init_header(&req, QPIX_MSG_FWD_REQ, token_id, pos,
                    wc->layer_start, wc->layer_end, act_bytes, 0);

        uint64_t t0 = now_us();
        if (send_packet(wc->fd, &req, leader->scratch.x) != 0) return NULL;
        if (recv_header(wc->fd, &resp) != 0 ||
            resp.type != QPIX_MSG_FWD_RESP ||
            resp.payload_bytes != act_bytes) {
            return NULL;
        }
        if (recv_all(wc->fd, leader->scratch.x, act_bytes) != 0) return NULL;
        wc->last_rtt_us = (uint32_t)(now_us() - t0);
        wc->last_compute_us = resp.compute_us;
        sum_worker_comp += resp.compute_us;
    }
    pipe->total_tokens++;
    pipe->total_rtt_us += (now_us() - t_pipe0);
    pipe->total_worker_compute_us += sum_worker_comp;

    /* 3. Update token history & project final RMSNorm + LM head on leader */
    return qpix_model_finish_logits(leader, token_id);
}

void qpix_cluster_pipeline_close(QPixClusterPipeline *pipe, bool send_stop) {
    if (!pipe) return;
    for (uint32_t i = 0; i < pipe->num_workers; ++i) {
        QPixClusterWorkerConn *wc = &pipe->workers[i];
        if (wc->fd >= 0) {
            if (send_stop) {
                QPixClusterHeader stop_hdr;
                init_header(&stop_hdr, QPIX_MSG_STOP, 0, 0, 0, 0, 0, 0);
                (void)send_packet(wc->fd, &stop_hdr, NULL);
            }
            close(wc->fd);
            wc->fd = -1;
        }
    }
    pipe->num_workers = 0;
}
