#include <math.h>
#include <stdio.h>
#include <string.h>

#include "internal.h"

static double load(const HgtTensor *t, int64_t i)
{
    switch (t->dtype) {
    case HGT_U8: return ((const uint8_t *)t->data)[i];
    case HGT_I8: return ((const int8_t *)t->data)[i];
    case HGT_U16: return ((const uint16_t *)t->data)[i];
    case HGT_I16: return ((const int16_t *)t->data)[i];
    case HGT_U32: return ((const uint32_t *)t->data)[i];
    case HGT_I32: return ((const int32_t *)t->data)[i];
    case HGT_F32: return ((const float *)t->data)[i];
    }
    return 0;
}

static const HgtTensor *find(const HgtTensorList *l, const char *name)
{
    for (int i = 0; i < l->count; i++)
        if (!strcmp(l->t[i].name, name))
            return &l->t[i];
    return NULL;
}

int hgt_compare_outputs(const HgtTensorList *cpu, const HgtTensorList *gpu, const HgtTolerance *tol,
                        HgtCompare *res, int *n_res)
{
    int all = cpu->count > 0;
    *n_res = 0;
    for (int i = 0; i < cpu->count; i++) {
        const HgtTensor *a = &cpu->t[i];
        const HgtTensor *b = find(gpu, a->name);
        HgtCompare *r = &res[(*n_res)++];
        memset(r, 0, sizeof(*r));
        snprintf(r->name, sizeof(r->name), "%s", a->name);
        r->psnr_db = -1;
        r->elements = hgt_tensor_elems(a);
        r->shape_ok = b && b->dtype == a->dtype && b->ndim == a->ndim &&
                      !memcmp(b->dims, a->dims, sizeof(int64_t) * a->ndim);
        if (!r->shape_ok) {
            all = 0;
            continue;
        }
        double sq = 0;
        for (int64_t j = 0; j < r->elements; j++) {
            double va = load(a, j), vb = load(b, j);
            double d = fabs(va - vb);
            if (isnan(va) != isnan(vb))
                d = INFINITY;
            else if (isnan(va))
                d = 0;
            if (d > 0) {
                r->mismatches++;
                if (d > r->max_abs)
                    r->max_abs = d;
                double rel = d / fmax(fabs(va), 1e-12);
                if (rel > r->max_rel)
                    r->max_rel = rel;
            }
            sq += d * d;
        }
        r->rmse = r->elements ? sqrt(sq / r->elements) : 0;
        double peak = a->dtype == HGT_U8 ? 255.0 : a->dtype == HGT_U16 ? 65535.0 : 0;
        if (peak > 0)
            r->psnr_db = r->rmse > 0 ? 20 * log10(peak / r->rmse) : INFINITY;
        r->pass = r->max_abs <= tol->max_abs &&
                  (r->elements == 0 || (double)r->mismatches / r->elements <= tol->mismatch_ratio);
        all &= r->pass;
    }
    for (int i = 0; i < gpu->count; i++)
        if (!find(cpu, gpu->t[i].name))
            all = 0; /* an output only one side produced */
    return all;
}
