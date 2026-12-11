#include "algo.h"

typedef struct Job {
    GbState *s;
    const uint8_t *src;
    uint8_t *dst;
} Job;

static int clampi(int v, int lo, int hi)
{
    return v < lo ? lo : v > hi ? hi : v;
}

static void hpass(void *ctx, int64_t b, int64_t e)
{
    const Job *j = ctx;
    const GbState *s = j->s;
    const int r = s->radius, ch = s->ch;
    for (int64_t y = b; y < e; y++) {
        const uint8_t *row = j->src + y * s->w * ch;
        uint16_t *out = s->tmp + y * s->w * ch;
        for (int x = 0; x < s->w; x++)
            for (int c = 0; c < ch; c++) {
                int acc = 0;
                for (int k = -r; k <= r; k++)
                    acc += s->weights[k + r] * row[clampi(x + k, 0, s->w - 1) * ch + c];
                out[x * ch + c] = (uint16_t)((acc + (1 << 5)) >> 6);
            }
    }
}

static void vpass(void *ctx, int64_t b, int64_t e)
{
    const Job *j = ctx;
    const GbState *s = j->s;
    const int r = s->radius, stride = s->w * s->ch;
    for (int64_t y = b; y < e; y++) {
        uint8_t *out = j->dst + y * stride;
        for (int i = 0; i < stride; i++) {
            int acc = 0;
            for (int k = -r; k <= r; k++)
                acc += s->weights[k + r] * s->tmp[(int64_t)clampi((int)y + k, 0, s->h - 1) * stride + i];
            out[i] = (uint8_t)clampi((acc + (1 << 21)) >> 22, 0, 255);
        }
    }
}

int gaussian_blur_cpu_run(void *state, const HgtCase *c, HgtCpu *cpu, HgtTensorList *out, HgtProfile *p)
{
    GbState *s = state;
    HgtTensor *dst = hgt_output(out, "dst", HGT_U8, 3, s->dims);
    if (!dst)
        return -1;
    Job j = { s, hgt_input(c, "src")->data, dst->data };
    double t0 = hgt_now_ms();
    hgt_parallel_for(cpu, s->h, hpass, &j);
    double t1 = hgt_now_ms();
    hgt_parallel_for(cpu, s->h, vpass, &j);
    hgt_prof_add(p, "hpass", t1 - t0);
    hgt_prof_add(p, "vpass", hgt_now_ms() - t1);
    return 0;
}
