// Optional read-only audit of the pinned Prism fused delta-rule operation.
#pragma once

#include "llama.h"
#include <cstdio>
#include <cstring>
#include <vector>

struct PrismGdnCapture {
    std::FILE * file = nullptr;
    decltype(&ggml_backend_tensor_get) get = nullptr;
    int head = 4;

    void close() {
        if (file) std::fclose(file);
        file = nullptr;
    }

    void vector(const ggml_tensor * tensor, size_t offset, size_t size) const {
        std::vector<float> values(size);
        get(tensor, values.data(), offset, size * sizeof(float));
        std::fputs("[", file);
        for (size_t i = 0; i < size; ++i) {
            if (i) std::fputc(',', file);
            std::fprintf(file, "%.9g", values[i]);
        }
        std::fputs("]", file);
    }

    static bool observe(ggml_tensor * output, bool ask, void * data) {
        auto & self = *static_cast<PrismGdnCapture *>(data);
        if (output->op != GGML_OP_GATED_DELTA_NET || !self.file) return !ask;
        const auto * q = output->src[0];
        const auto * k = output->src[1];
        const auto * v = output->src[2];
        const auto * g = output->src[3];
        const auto * b = output->src[4];
        if (v->ne[2] != 1 || v->ne[3] != 1 || self.head >= v->ne[1] ||
            q->ne[0] != v->ne[0] || g->ne[0] != 1 ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
            v->type != GGML_TYPE_F32 || g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
            output->type != GGML_TYPE_F32) return !ask;
        if (ask) return true;

        const size_t w = v->ne[0];
        const size_t h = self.head;
        const size_t qh = h % q->ne[1];
        int32_t raw = 0;
        std::memcpy(&raw, reinterpret_cast<const char *>(output->op_params) + sizeof(int32_t), sizeof(raw));
        std::fprintf(self.file, "{\"node\":\"%s\",\"query_node\":\"%s\",\"head\":%zu,\"raw_gates\":%d,\"q\":", output->name, q->name, h, raw);
        self.vector(q, qh * q->nb[1], w);
        std::fputs(",\"k\":", self.file);
        self.vector(k, qh * k->nb[1], w);
        std::fputs(",\"v\":", self.file);
        self.vector(v, h * v->nb[1], w);
        std::fputs(",\"g\":", self.file);
        self.vector(g, h * g->nb[1], 1);
        std::fputs(",\"beta\":", self.file);
        self.vector(b, h * b->nb[1], 1);
        if (raw) {
            std::fputs(",\"dt_bias\":", self.file);
            self.vector(output->src[7], h * sizeof(float), 1);
            std::fputs(",\"a\":", self.file);
            self.vector(output->src[8], h * sizeof(float), 1);
        }
        std::fputs(",\"read\":", self.file);
        self.vector(output, h * w * sizeof(float), w);
        std::fputs("}\n", self.file);
        std::fflush(self.file);
        return true;
    }
};
