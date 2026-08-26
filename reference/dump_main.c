/* dump_main.c — differential oracle for the SQL port.
 *
 * Includes the vendored microgpt_int.c as a single TU so every static
 * (weights, KV cache, fp_rng_state) is reachable, then re-implements
 * inference_forward/generate as *traced* copies that dump every
 * intermediate value.  A built-in self-check asserts the traced run
 * reproduces the plain run's observer hash, so the trace cannot drift
 * from the real arithmetic.
 *
 * Modes:
 *   dump --vectors            fp-op test vectors (MUL/DIV1/EXP/ISQ/RNG)
 *   dump --weights  M.mgw     all tensor values + uchars + rng state
 *   dump --trace    M.mgw     full 20-sample trace (stages, logits, RNG)
 */
#include "microgpt_int.c"

#include <inttypes.h>

/* ------------------------------------------------------------------ */
/* traced forward: line-for-line copy of inference_forward() with      */
/* printf taps. Wide lane only (mgpt_weights_packed_f12 == 0).         */
/* ------------------------------------------------------------------ */

static void tdump(int sample, int pos, const char *stage, int i, int j,
                  fixed_t v) {
    printf("T %d %d %s %d %d %" PRId64 "\n", sample, pos, stage, i, j, v);
}

static void traced_forward(int sample, int token_id, int pos,
                           fixed_t *logits_out) {
    static fixed_t x[N_EMBD], tmp[MLP_DIM > N_EMBD ? MLP_DIM : N_EMBD];
    static fixed_t xr[N_EMBD], xn[N_EMBD];
    static fixed_t q[N_EMBD], k[N_EMBD], v[N_EMBD];
    static fixed_t ao[N_EMBD], al[BLOCK_SIZE];
    static fixed_t xn_m[N_EMBD], h1[MLP_DIM];

    for (int i = 0; i < N_EMBD; i++)
        x[i] = mgpt_weight_at(wte, (size_t)token_id * N_EMBD + i)
             + mgpt_weight_at(wpe, (size_t)pos * N_EMBD + i);
    for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "x0pre", i, -1, x[i]);
    rmsnorm_fwd(x, N_EMBD, x, NULL);
    for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "x0", i, -1, x[i]);

    for (int li = 0; li < N_LAYER; li++) {
        memcpy(xr, x, sizeof(xr));

        rmsnorm_fwd(x, N_EMBD, xn, NULL);
        for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "xn", i, -1, xn[i]);

        linear_fwd(xn, attn_wq[li], N_EMBD, N_EMBD, q);
        linear_fwd(xn, attn_wk[li], N_EMBD, N_EMBD, k);
        linear_fwd(xn, attn_wv[li], N_EMBD, N_EMBD, v);
        memcpy(inf_keys[li][pos], k, sizeof(k));
        memcpy(inf_vals[li][pos], v, sizeof(v));
        for (int i = 0; i < N_EMBD; i++) {
            tdump(sample, pos, "q", i, -1, q[i]);
            tdump(sample, pos, "k", i, -1, k[i]);
            tdump(sample, pos, "v", i, -1, v[i]);
        }

        int seq_len = pos + 1;
        fixed_t attn_scale = ATTN_SCALE;
        for (int h = 0; h < N_HEAD; h++) {
            int hs = h * HEAD_DIM;
            for (int s = 0; s < seq_len; s++) {
                fixed_t dot = 0;
                for (int j = 0; j < HEAD_DIM; j++)
                    dot += fp_mul(q[hs + j], inf_keys[li][s][hs + j]);
                tdump(sample, pos, "dot", h, s, dot);
                al[s] = fp_mul(dot, attn_scale);
                tdump(sample, pos, "al", h, s, al[s]);
            }
            fixed_t mx = al[0];
            for (int s = 1; s < seq_len; s++)
                if (al[s] > mx) mx = al[s];
            tdump(sample, pos, "amx", h, -1, mx);
            fixed_t sm = 0;
            for (int s = 0; s < seq_len; s++) {
                al[s] = fp_safe_exp(al[s] - mx);
                tdump(sample, pos, "aexp", h, s, al[s]);
                sm += al[s];
            }
            if (sm == 0) sm = 1;
            tdump(sample, pos, "asm", h, -1, sm);
            fixed_t inv_sm = fp_div(FP_ONE, sm);
            tdump(sample, pos, "ainv", h, -1, inv_sm);
            for (int s = 0; s < seq_len; s++) {
                al[s] = fp_mul(al[s], inv_sm);
                tdump(sample, pos, "aw", h, s, al[s]);
            }
            for (int j = 0; j < HEAD_DIM; j++) {
                fixed_t acc = 0;
                for (int s = 0; s < seq_len; s++)
                    acc += fp_mul(al[s], inf_vals[li][s][hs + j]);
                ao[hs + j] = acc;
            }
        }
        for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "ao", i, -1, ao[i]);

        linear_fwd(ao, attn_wo[li], N_EMBD, N_EMBD, tmp);
        for (int i = 0; i < N_EMBD; i++)
            x[i] = tmp[i] + xr[i];
        for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "xmid", i, -1, x[i]);

        memcpy(xr, x, sizeof(xr));
        rmsnorm_fwd(x, N_EMBD, xn_m, NULL);
        for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "xnm", i, -1, xn_m[i]);
        linear_fwd(xn_m, mlp_fc1[li], MLP_DIM, N_EMBD, h1);
        for (int i = 0; i < MLP_DIM; i++) tdump(sample, pos, "h1pre", i, -1, h1[i]);
        for (int i = 0; i < MLP_DIM; i++)
            h1[i] = h1[i] > 0 ? h1[i] : 0;
        linear_fwd(h1, mlp_fc2[li], N_EMBD, MLP_DIM, tmp);
        for (int i = 0; i < N_EMBD; i++)
            x[i] = tmp[i] + xr[i];
        for (int i = 0; i < N_EMBD; i++) tdump(sample, pos, "xout", i, -1, x[i]);
    }

    linear_fwd(x, lm_head, vocab_size, N_EMBD, logits_out);
}

/* traced generate: copy of mgpt_generate_sample with taps */
static int traced_generate(int sample, char out[BLOCK_SIZE + 1]) {
    static fixed_t logits[MAX_CHARS + 1], probs[MAX_CHARS + 1];
    fixed_t temperature = FP_ONE / 2;
    int slen = 0, token_id = BOS;
    for (int pos = 0; pos < BLOCK_SIZE; pos++) {
        int in_token = token_id;
        traced_forward(sample, token_id, pos, logits);
        mgpt_observe_logits(logits, vocab_size);
        for (int i = 0; i < vocab_size; i++)
            printf("L %d %d %d %" PRId64 "\n", sample, pos, i, logits[i]);
        fixed_t inv_t = fp_div(FP_ONE, temperature);
        for (int i = 0; i < vocab_size; i++)
            logits[i] = fp_mul(logits[i], inv_t);
        softmax_fwd(logits, vocab_size, probs);
        for (int i = 0; i < vocab_size; i++)
            printf("P %d %d %d %" PRId64 "\n", sample, pos, i, probs[i]);
        /* weighted_choice, inlined so we can tap total/u/r */
        fixed_t total = 0;
        for (int i = 0; i < vocab_size; i++) total += probs[i];
        int choice;
        fixed_t u = 0, r = 0;
        if (total == 0) {
            choice = 0;
        } else {
            u = fp_rng_uniform();
            r = fp_mul(u, total);
            fixed_t cum = 0;
            choice = vocab_size - 1;
            for (int i = 0; i < vocab_size; i++) {
                cum += probs[i];
                if (r < cum) { choice = i; break; }
            }
        }
        token_id = choice;
        printf("S %d %d %d %d %" PRId64 " %" PRId64 " %" PRId64
               " %" PRIu64 "\n",
               sample, pos, in_token, token_id, total, u, r,
               (uint64_t)fp_rng_state);
        if (token_id == BOS) break;
        if (token_id < num_uchars)
            out[slen++] = uchars_arr[token_id];
    }
    out[slen] = '\0';
    memset(inf_keys, 0, sizeof(inf_keys));
    memset(inf_vals, 0, sizeof(inf_vals));
    return slen;
}

/* ------------------------------------------------------------------ */
/* vectors                                                              */
/* ------------------------------------------------------------------ */

static uint64_t vs = UINT64_C(0x9e3779b97f4a7c15);
static uint64_t vnext(void) {
    vs ^= vs << 13; vs ^= vs >> 7; vs ^= vs << 17;
    return vs;
}
static int bits64(uint64_t m) {
    return m ? 64 - __builtin_clzll(m) : 0;
}

static void emit_mul(fixed_t a, fixed_t b) {
    printf("MUL %" PRId64 " %" PRId64 " %" PRId64 "\n", a, b, fp_mul(a, b));
}
static void emit_div1(fixed_t b) {
    if (b <= 0) return;
    printf("DIV1 %" PRId64 " %" PRId64 "\n", b, fp_div(FP_ONE, b));
}
static void emit_exp(fixed_t x) {
    printf("EXP %" PRId64 " %" PRId64 "\n", x, fp_safe_exp(x));
}
static void emit_isq(fixed_t x) {
    printf("ISQ %" PRId64 " %" PRId64 "\n", x, fp_inv_sqrt(x));
}

static void vectors(void) {
    /* MUL edges */
    static const fixed_t edge[] = {
        0, 1, -1, 2, -2, 3, -3, 65535, 65536, 65537,
        4294967295LL, 4294967296LL, 4294967297LL,
        FP_ONE - 1, FP_ONE, FP_ONE + 1, -FP_ONE, FP_HALF, -FP_HALF,
        281474976710655LL, /* 2^48-1 */
        562949953421312LL, /* 2^49  */
        (fixed_t)1 << 55, -((fixed_t)1 << 55),
    };
    int ne = (int)(sizeof(edge) / sizeof(edge[0]));
    for (int i = 0; i < ne; i++)
        for (int j = 0; j < ne; j++)
            if (bits64((uint64_t)(edge[i] < 0 ? -edge[i] : edge[i])) +
                bits64((uint64_t)(edge[j] < 0 ? -edge[j] : edge[j])) <= 110)
                emit_mul(edge[i], edge[j]);
    /* MUL randoms across magnitudes, product capped below 2^110 */
    for (int n = 0; n < 4000; n++) {
        int s1 = 1 + (int)(vnext() % 62);
        int s2 = 1 + (int)(vnext() % 62);
        uint64_t ma = vnext() >> s1, mb = vnext() >> s2;
        if (bits64(ma) + bits64(mb) > 110) { n--; continue; }
        fixed_t a = (fixed_t)ma, b = (fixed_t)mb;
        if (vnext() & 1) a = -a;
        if (vnext() & 1) b = -b;
        emit_mul(a, b);
    }
    /* DIV1: fp_div(FP_ONE, b), b > 0 (the only div shape inference uses) */
    static const fixed_t dedge[] = {
        1, 2, 3, 5, 7, 65536, 4294967296LL,
        FP_ONE - 1, FP_ONE, FP_ONE + 1, FP_HALF, 3 * FP_HALF,
        281474976710656LL * 2, 281474976710656LL * 3 + 12345,
        (fixed_t)1 << 55, ((fixed_t)1 << 62) + 999,
    };
    for (int i = 0; i < (int)(sizeof(dedge) / sizeof(dedge[0])); i++)
        emit_div1(dedge[i]);
    for (int n = 0; n < 2000; n++) {
        int s = (int)(vnext() % 63);
        fixed_t b = (fixed_t)(vnext() >> s);
        if (b <= 0) { n--; continue; }
        emit_div1(b);
    }
    /* EXP: softmax domain is x <= 0; cover clamps and both signs */
    fixed_t ten = fp_from_int(10);
    static const int64_t xedge[] = {
        0, -1, -2, 1, 2, -65536, 65536,
    };
    for (int i = 0; i < (int)(sizeof(xedge) / sizeof(xedge[0])); i++)
        emit_exp((fixed_t)xedge[i]);
    emit_exp(ten); emit_exp(ten + 1); emit_exp(ten - 1);
    emit_exp(-ten); emit_exp(-ten + 1); emit_exp(-ten - 1);
    emit_exp(2 * ten); emit_exp(-2 * ten);
    for (int n = 0; n < 2000; n++) {
        int s = 14 + (int)(vnext() % 50);
        fixed_t x = (fixed_t)(vnext() >> s);
        emit_exp(-x);
        if (n % 4 == 0) emit_exp(x);
    }
    /* ISQ: every msb 0..62 with random mantissa, plus specials */
    emit_isq(0); emit_isq(-1); emit_isq(-FP_ONE);
    emit_isq(1); emit_isq(2); emit_isq(3);
    emit_isq(FP_ONE / 100000);
    emit_isq(FP_ONE); emit_isq(FP_ONE + 1); emit_isq(FP_ONE - 1);
    emit_isq(fp_from_int(8));   /* ATTN_SCALE input */
    for (int m = 0; m < 63; m++) {
        emit_isq((fixed_t)1 << m);
        for (int n = 0; n < 40; n++) {
            uint64_t mant = vnext() & (((uint64_t)1 << m) - 1);
            emit_isq((fixed_t)(((uint64_t)1 << m) | mant));
        }
    }
    /* RNG: chains from assorted states */
    static const uint64_t seeds[] = {
        42, 1, UINT64_C(0x8000000000000000), UINT64_C(0xffffffffffffffff),
        UINT64_C(0x123456789abcdef0),
    };
    for (int i = 0; i < (int)(sizeof(seeds) / sizeof(seeds[0])); i++) {
        fp_rng_state = seeds[i];
        for (int n = 0; n < 20; n++) {
            uint64_t prev = (uint64_t)fp_rng_state;
            uint64_t next = fp_rng_next();
            printf("RNG %" PRIu64 " %" PRIu64 " %" PRId64 "\n",
                   prev, next, (fixed_t)(next >> 16));
        }
    }
}

/* ------------------------------------------------------------------ */
/* weights                                                              */
/* ------------------------------------------------------------------ */

static void dump_weights(void) {
    mgpt_tensor_t tab[MGPT_NUM_WEIGHTS];
    int nw = mgpt_tensor_table(tab);
    for (int t = 0; t < nw; t++)
        for (int r0 = 0; r0 < tab[t].rows; r0++)
            for (int c = 0; c < tab[t].cols; c++)
                printf("W %s %d %d %" PRId64 "\n", tab[t].name, r0, c,
                       mgpt_weight_at(*tab[t].slot,
                                      (size_t)r0 * tab[t].cols + c));
    for (int i = 0; i < num_uchars; i++)
        printf("U %d %d\n", i, (int)(unsigned char)uchars_arr[i]);
    printf("RSTATE %" PRIu64 "\n", (uint64_t)fp_rng_state);
    printf("CFG vocab_size %d\n", vocab_size);
    printf("CFG bos %d\n", BOS);
}

/* ------------------------------------------------------------------ */

static void *slurp(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *b = malloc((size_t)n);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { fclose(f); return NULL; }
    fclose(f);
    *len = (size_t)n;
    return b;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "--vectors") == 0) {
        vectors();
        return 0;
    }
    if (argc != 3) {
        fprintf(stderr, "usage: %s --vectors | --weights M.mgw | --trace M.mgw\n",
                argv[0]);
        return 2;
    }
    size_t len = 0;
    void *buf = slurp(argv[2], &len);
    if (!buf || mgpt_load_mem(buf, len) != 0) {
        fprintf(stderr, "cannot load %s\n", argv[2]);
        return 2;
    }
    if (strcmp(argv[1], "--weights") == 0) {
        dump_weights();
        return 0;
    }
    if (strcmp(argv[1], "--trace") == 0) {
        /* pass 1: plain run for the reference hashes */
        char name[BLOCK_SIZE + 1];
        mgpt_observer_reset();
        uint64_t sample_hash = UINT64_C(14695981039346656037);
        for (int s = 0; s < 20; s++) {
            mgpt_generate_sample(name);
            const char *c = name;
            while (*c) {
                sample_hash ^= (uint8_t)*c++;
                sample_hash *= UINT64_C(1099511628211);
            }
            sample_hash ^= (uint8_t)'\n';
            sample_hash *= UINT64_C(1099511628211);
        }
        uint64_t plain_hash = mgpt_observer_hash();
        uint32_t plain_steps = mgpt_observer_steps_count();

        /* pass 2: traced run — reload to reset RNG, then verify equal */
        if (mgpt_load_mem(buf, len) != 0) return 2;
        memset(inf_keys, 0, sizeof(inf_keys));
        memset(inf_vals, 0, sizeof(inf_vals));
        mgpt_observer_reset();
        printf("C attn_scale %" PRId64 "\n", ATTN_SCALE);
        printf("C inv_t %" PRId64 "\n", fp_div(FP_ONE, FP_ONE / 2));
        printf("C rng0 %" PRIu64 "\n", (uint64_t)fp_rng_state);
        for (int s = 0; s < 20; s++) {
            traced_generate(s, name);
            printf("NAME %02d %s\n", s + 1, name);
        }
        printf("TRACECHECK plain=%016" PRIx64 "/%u traced=%016" PRIx64
               "/%u sample=%016" PRIx64 " %s\n",
               plain_hash, plain_steps, mgpt_observer_hash(),
               mgpt_observer_steps_count(), sample_hash,
               (plain_hash == mgpt_observer_hash() &&
                plain_steps == mgpt_observer_steps_count())
                   ? "OK" : "DRIFT");
        return 0;
    }
    fprintf(stderr, "unknown mode %s\n", argv[1]);
    return 2;
}
