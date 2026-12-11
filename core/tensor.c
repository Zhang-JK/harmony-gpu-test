#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "internal.h"

static const struct {
    const char *name;
    size_t size;
} kDtypes[] = {
    [HGT_U8] = { "u8", 1 },   [HGT_I8] = { "i8", 1 },   [HGT_U16] = { "u16", 2 }, [HGT_I16] = { "i16", 2 },
    [HGT_U32] = { "u32", 4 }, [HGT_I32] = { "i32", 4 }, [HGT_F32] = { "f32", 4 },
};

size_t hgt_dtype_size(HgtDtype d)
{
    return (unsigned)d <= HGT_F32 ? kDtypes[d].size : 0;
}

const char *hgt_dtype_name(HgtDtype d)
{
    return (unsigned)d <= HGT_F32 ? kDtypes[d].name : "?";
}

int64_t hgt_tensor_elems(const HgtTensor *t)
{
    int64_t n = 1;
    for (int i = 0; i < t->ndim; i++)
        n *= t->dims[i];
    return n;
}

int64_t hgt_dim(const HgtTensor *t, int i)
{
    return i < t->ndim ? t->dims[i] : 1;
}

HgtTensor *hgt_output(HgtTensorList *out, const char *name, HgtDtype dtype, int ndim, const int64_t *dims)
{
    for (int i = 0; i < out->count; i++) {
        HgtTensor *t = &out->t[i];
        if (strcmp(t->name, name))
            continue;
        if (t->dtype != dtype || t->ndim != ndim || memcmp(t->dims, dims, sizeof(int64_t) * ndim))
            return NULL;
        return t;
    }
    if (out->count >= HGT_MAX_TENSORS || ndim < 1 || ndim > HGT_MAX_DIMS)
        return NULL;
    HgtTensor *t = &out->t[out->count];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->dtype = dtype;
    t->ndim = ndim;
    memcpy(t->dims, dims, sizeof(int64_t) * ndim);
    t->bytes = (size_t)hgt_tensor_elems(t) * hgt_dtype_size(dtype);
    t->data = calloc(1, t->bytes ? t->bytes : 1);
    if (!t->data)
        return NULL;
    out->count++;
    return t;
}

void hgt_tensor_list_free(HgtTensorList *l)
{
    for (int i = 0; i < l->count; i++)
        free(l->t[i].data);
    memset(l, 0, sizeof(*l));
}

static uint32_t rd32(const uint8_t *p)
{
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static void wr32(uint8_t *p, uint32_t v)
{
    for (int i = 0; i < 4; i++)
        p[i] = (uint8_t)(v >> (8 * i));
}

int hgt_tensor_load(HgtTensor *t, const char *path, char *err, size_t err_len)
{
    uint8_t h[HGT_FILE_HEADER];
    FILE *f = fopen(path, "rb");
    memset(t, 0, sizeof(*t));
    if (!f) {
        snprintf(err, err_len, "%s: %s", path, strerror(errno));
        return -1;
    }
    if (fread(h, 1, sizeof(h), f) != sizeof(h) || memcmp(h, HGT_FILE_MAGIC, 4)) {
        snprintf(err, err_len, "%s: not an .hgt file", path);
        fclose(f);
        return -1;
    }
    t->dtype = (HgtDtype)rd32(h + 4);
    t->ndim = (int)rd32(h + 8);
    if (!hgt_dtype_size(t->dtype) || t->ndim < 1 || t->ndim > HGT_MAX_DIMS) {
        snprintf(err, err_len, "%s: bad dtype/ndim", path);
        fclose(f);
        return -1;
    }
    for (int i = 0; i < t->ndim; i++)
        t->dims[i] = (int64_t)(rd32(h + 16 + 8 * i) | (uint64_t)rd32(h + 20 + 8 * i) << 32);
    t->bytes = (size_t)hgt_tensor_elems(t) * hgt_dtype_size(t->dtype);
    t->data = malloc(t->bytes ? t->bytes : 1);
    if (!t->data || fread(t->data, 1, t->bytes, f) != t->bytes) {
        snprintf(err, err_len, "%s: truncated data (expected %zu bytes)", path, t->bytes);
        free(t->data);
        t->data = NULL;
        fclose(f);
        return -1;
    }
    fclose(f);
    const char *base = strrchr(path, '/');
    base = base ? base + 1 : path;
    snprintf(t->name, sizeof(t->name), "%.*s", (int)(strcspn(base, ".")), base);
    return 0;
}

int hgt_tensor_save(const HgtTensor *t, const char *path)
{
    uint8_t h[HGT_FILE_HEADER] = { 0 };
    memcpy(h, HGT_FILE_MAGIC, 4);
    wr32(h + 4, t->dtype);
    wr32(h + 8, (uint32_t)t->ndim);
    for (int i = 0; i < t->ndim; i++) {
        wr32(h + 16 + 8 * i, (uint32_t)t->dims[i]);
        wr32(h + 20 + 8 * i, (uint32_t)((uint64_t)t->dims[i] >> 32));
    }
    FILE *f = fopen(path, "wb");
    if (!f)
        return -1;
    int ok = fwrite(h, 1, sizeof(h), f) == sizeof(h) && fwrite(t->data, 1, t->bytes, f) == t->bytes;
    return fclose(f) == 0 && ok ? 0 : -1;
}

static int has_suffix(const char *s, const char *suffix)
{
    size_t n = strlen(s), m = strlen(suffix);
    return n >= m && !strcmp(s + n - m, suffix);
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static void trim(char *s)
{
    size_t n = strlen(s);
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r' || s[n - 1] == ' '))
        s[--n] = '\0';
}

int hgt_case_load(HgtCase *c, const char *dir, char *err, size_t err_len)
{
    char path[1024];
    memset(c, 0, sizeof(*c));
    const char *base = strrchr(dir, '/');
    snprintf(c->id, sizeof(c->id), "%s", base && base[1] ? base + 1 : dir);

    DIR *d = opendir(dir);
    if (!d) {
        snprintf(err, err_len, "%s: %s", dir, strerror(errno));
        return -1;
    }
    char *names[HGT_MAX_TENSORS];
    int n = 0;
    struct dirent *e;
    while ((e = readdir(d)) && n < HGT_MAX_TENSORS)
        if (has_suffix(e->d_name, ".hgt"))
            names[n++] = strdup(e->d_name);
    closedir(d);
    qsort(names, n, sizeof(names[0]), cmp_str);
    int rc = 0;
    for (int i = 0; i < n; i++) {
        snprintf(path, sizeof(path), "%s/%s", dir, names[i]);
        if (!rc && hgt_tensor_load(&c->inputs.t[c->inputs.count], path, err, err_len) == 0)
            c->inputs.count++;
        else
            rc = -1;
        free(names[i]);
    }
    if (rc < 0) {
        hgt_case_free(c);
        return -1;
    }

    snprintf(path, sizeof(path), "%s/params.txt", dir);
    FILE *f = fopen(path, "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof(line), f) && c->n_params < HGT_MAX_PARAMS) {
            trim(line);
            char *eq = strchr(line, '=');
            if (!eq || line[0] == '#')
                continue;
            *eq = '\0';
            snprintf(c->keys[c->n_params], HGT_NAME_LEN, "%s", line);
            snprintf(c->values[c->n_params], sizeof(c->values[0]), "%s", eq + 1);
            c->n_params++;
        }
        fclose(f);
    }
    return 0;
}

void hgt_case_free(HgtCase *c)
{
    hgt_tensor_list_free(&c->inputs);
}

int hgt_case_list(const char *dir, char ***paths, int *count)
{
    DIR *d = opendir(dir);
    if (!d)
        return -1;
    char **v = NULL;
    int n = 0, cap = 0, direct = 0;
    struct dirent *e;
    while ((e = readdir(d))) {
        if (has_suffix(e->d_name, ".hgt"))
            direct = 1;
        if (strncmp(e->d_name, "case_", 5))
            continue;
        if (n == cap) {
            cap = cap ? cap * 2 : 16;
            v = realloc(v, sizeof(*v) * cap);
        }
        size_t len = strlen(dir) + strlen(e->d_name) + 2;
        v[n] = malloc(len);
        snprintf(v[n], len, "%s/%s", dir, e->d_name);
        n++;
    }
    closedir(d);
    if (direct) {
        for (int i = 0; i < n; i++)
            free(v[i]);
        v = realloc(v, sizeof(*v));
        v[0] = strdup(dir);
        n = 1;
    }
    qsort(v, n, sizeof(*v), cmp_str);
    *paths = v;
    *count = n;
    return 0;
}

const HgtTensor *hgt_input(const HgtCase *c, const char *name)
{
    for (int i = 0; i < c->inputs.count; i++)
        if (!strcmp(c->inputs.t[i].name, name))
            return &c->inputs.t[i];
    return NULL;
}

static const char *param(const HgtCase *c, const char *key)
{
    for (int i = 0; i < c->n_params; i++)
        if (!strcmp(c->keys[i], key))
            return c->values[i];
    return NULL;
}

int hgt_param_has(const HgtCase *c, const char *key)
{
    return param(c, key) != NULL;
}

long hgt_param_int(const HgtCase *c, const char *key, long def)
{
    const char *v = param(c, key);
    return v ? strtol(v, NULL, 0) : def;
}

double hgt_param_double(const HgtCase *c, const char *key, double def)
{
    const char *v = param(c, key);
    return v ? strtod(v, NULL) : def;
}

const char *hgt_param_str(const HgtCase *c, const char *key, const char *def)
{
    const char *v = param(c, key);
    return v ? v : def;
}

double hgt_now_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

void hgt_prof_add(HgtProfile *p, const char *name, double ms)
{
    if (!p)
        return;
    for (int i = 0; i < p->count; i++)
        if (!strcmp(p->name[i], name)) {
            p->ms[i] += ms;
            return;
        }
    if (p->count >= HGT_MAX_STAGES)
        return;
    snprintf(p->name[p->count], sizeof(p->name[0]), "%s", name);
    p->ms[p->count++] = ms;
}
