#include "algo.h"

typedef struct Job {
    const Conv1dState *s;
    const float *x, *taps;
    float *y;
} Job;

static void run(void *ctx, int64_t b, int64_t e)
{
    const Job *j = ctx;
    const int n = j->s->n, k = j->s->k, pad = k / 2;
    for (int64_t i = b; i < e; i++) {
        float acc = 0.f;
        for (int t = 0; t < k; t++) {
            int64_t idx = i + t - pad;
            idx = idx < 0 ? 0 : idx >= n ? n - 1 : idx;
            acc += j->taps[t] * j->x[idx];
        }
        j->y[i] = acc;
    }
}

int conv1d_f32_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p)
{
    (void)p;
    Conv1dState *s = state;
    HgtTensor *y = hgt_output(out, "y", HGT_F32, 1, s->dims);
    if (!y)
        return -1;
    Job j = { s, hgt_input(c, "x")->data, hgt_input(c, "taps")->data, y->data };
    hgt_parallel_for(cpu, s->n, run, &j);
    return 0;
}
