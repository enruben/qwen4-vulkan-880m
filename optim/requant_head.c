// Recuantiza solo la cabeza del borrador (blk.40.nextn.shared_head_head) de un GGUF d2t; copia el resto tal cual.
//   requant_head in.gguf out.gguf q4_K|q5_K|iq4_xs|q3_K
// Build: ver optim/queue-q4head.sh
#include "ggml.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char * HEAD = "blk.40.nextn.shared_head_head.weight";

int main(int argc, char ** argv) {
    if (argc != 4) { fprintf(stderr, "uso: %s in.gguf out.gguf tipo\n", argv[0]); return 1; }
    enum ggml_type dst = GGML_TYPE_COUNT;
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * n = ggml_type_name((enum ggml_type) t);
        if (n && strcmp(n, argv[3]) == 0) dst = (enum ggml_type) t;
    }
    if (dst == GGML_TYPE_COUNT) { fprintf(stderr, "tipo desconocido %s\n", argv[3]); return 1; }
    ggml_cpu_init();

    struct ggml_context * ctx = NULL;
    struct gguf_init_params ip = { /*no_alloc*/ false, &ctx };
    struct gguf_context * in = gguf_init_from_file(argv[1], ip);
    if (!in) { fprintf(stderr, "no se puede leer %s\n", argv[1]); return 1; }

    struct gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);

    void * newdata = NULL;
    for (int64_t i = 0; i < gguf_get_n_tensors(in); i++) {
        const char * name = gguf_get_tensor_name(in, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx, name);
        if (strcmp(name, HEAD) != 0) { gguf_add_tensor(out, t); continue; }

        const int64_t ncols = t->ne[0], nrows = t->ne[1];
        float * f = malloc(sizeof(float) * ncols * nrows);
        const struct ggml_type_traits * tr = ggml_get_type_traits(t->type);
        if (!tr->to_float) { fprintf(stderr, "sin to_float para %s\n", ggml_type_name(t->type)); return 1; }
        tr->to_float(t->data, f, ncols * nrows);

        const size_t nb = ggml_row_size(dst, ncols) * nrows;
        newdata = malloc(nb);
        size_t w = ggml_quantize_chunk(dst, f, newdata, 0, nrows, ncols, NULL);
        if (w != nb) { fprintf(stderr, "tamaño %zu != %zu\n", w, nb); return 1; }

        // error relativo de la recuantización (frente a la cabeza de origen ya cuantizada)
        float * g = malloc(sizeof(float) * ncols * nrows);
        ggml_get_type_traits(dst)->to_float(newdata, g, ncols * nrows);
        double se = 0, s2 = 0;
        for (int64_t k = 0; k < ncols * nrows; k++) { double d = g[k] - f[k]; se += d * d; s2 += (double) f[k] * f[k]; }
        fprintf(stderr, "%s: %s -> %s, %lld x %lld, %.1f -> %.1f MB, rmse rel %.4f\n", name, ggml_type_name(t->type),
                ggml_type_name(dst), (long long) ncols, (long long) nrows, ggml_nbytes(t) / 1e6, nb / 1e6,
                se > 0 ? __builtin_sqrt(se / s2) : 0.0);
        free(f); free(g);

        gguf_add_tensor(out, t);
        gguf_set_tensor_type(out, name, dst);
        gguf_set_tensor_data(out, name, newdata);
    }
    if (!gguf_write_to_file(out, argv[2], false)) { fprintf(stderr, "no se puede escribir %s\n", argv[2]); return 1; }
    fprintf(stderr, "escrito %s\n", argv[2]);
    return 0;
}
