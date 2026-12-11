#include "algo.h"

typedef struct Job {
    const AbsdiffState *s;
    const uint8_t *in;
    uint8_t *out;
} Job;

/* One unit of work is one row of one output frame. */
static void run(void *ctx, int64_t b, int64_t e)
{
    const Job *j = ctx;
    const AbsdiffState *s = j->s;
    for (int64_t r = b; r < e; r++) {
        int64_t t = r / s->rows, y = r % s->rows;
        int64_t off = t * s->frame_bytes + y * s->row_bytes;
        const uint8_t *a = j->in + off, *bnext = a + s->frame_bytes;
        uint8_t *o = j->out + off;
        for (int i = 0; i < s->row_bytes; i++)
            o[i] = (uint8_t)(a[i] > bnext[i] ? a[i] - bnext[i] : bnext[i] - a[i]);
    }
}

int frame_absdiff_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p)
{
    (void)p;
    AbsdiffState *s = state;
    HgtTensor *o = hgt_output(out, "diff", HGT_U8, 4, s->dims);
    if (!o)
        return -1;
    Job j = { s, hgt_input(c, "video")->data, o->data };
    hgt_parallel_for(cpu, (int64_t)s->frames * s->rows, run, &j);
    return 0;
}
