#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>

#include "internal.h"

/* Persistent workers, so per-iteration timings do not include thread creation. */
struct HgtCpu {
    int threads;
    pthread_t *th;
    pthread_mutex_t m;
    pthread_cond_t start, done;
    unsigned generation;
    int pending, stop;
    void (*fn)(void *, int64_t, int64_t);
    void *ctx;
    int64_t n;
};

typedef struct Worker {
    HgtCpu *cpu;
    int index;
} Worker;

static void run_chunk(HgtCpu *c, int index)
{
    int64_t b = c->n * index / c->threads, e = c->n * (index + 1) / c->threads;
    if (e > b)
        c->fn(c->ctx, b, e);
}

static void *worker_main(void *arg)
{
    Worker *w = arg;
    HgtCpu *c = w->cpu;
    unsigned seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->m);
        while (!c->stop && c->generation == seen)
            pthread_cond_wait(&c->start, &c->m);
        if (c->stop) {
            pthread_mutex_unlock(&c->m);
            break;
        }
        seen = c->generation;
        pthread_mutex_unlock(&c->m);

        run_chunk(c, w->index);

        pthread_mutex_lock(&c->m);
        if (--c->pending == 0)
            pthread_cond_signal(&c->done);
        pthread_mutex_unlock(&c->m);
    }
    free(w);
    return NULL;
}

int hgt_cpu_online(void)
{
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? (int)n : 1;
}

HgtCpu *hgt_cpu_create(int threads)
{
    HgtCpu *c = calloc(1, sizeof(*c));
    if (!c)
        return NULL;
    c->threads = threads > 0 ? threads : hgt_cpu_online();
    pthread_mutex_init(&c->m, NULL);
    pthread_cond_init(&c->start, NULL);
    pthread_cond_init(&c->done, NULL);
    c->th = calloc(c->threads, sizeof(*c->th));
    for (int i = 1; i < c->threads; i++) {
        Worker *w = malloc(sizeof(*w));
        w->cpu = c;
        w->index = i;
        pthread_create(&c->th[i], NULL, worker_main, w);
    }
    return c;
}

void hgt_cpu_destroy(HgtCpu *c)
{
    if (!c)
        return;
    pthread_mutex_lock(&c->m);
    c->stop = 1;
    pthread_cond_broadcast(&c->start);
    pthread_mutex_unlock(&c->m);
    for (int i = 1; i < c->threads; i++)
        pthread_join(c->th[i], NULL);
    pthread_mutex_destroy(&c->m);
    pthread_cond_destroy(&c->start);
    pthread_cond_destroy(&c->done);
    free(c->th);
    free(c);
}

int hgt_cpu_threads(const HgtCpu *c)
{
    return c->threads;
}

void hgt_parallel_for(HgtCpu *c, int64_t n, void (*fn)(void *ctx, int64_t begin, int64_t end), void *ctx)
{
    if (n <= 0)
        return;
    if (c->threads == 1 || n == 1) {
        fn(ctx, 0, n);
        return;
    }
    pthread_mutex_lock(&c->m);
    c->fn = fn;
    c->ctx = ctx;
    c->n = n;
    c->pending = c->threads - 1;
    c->generation++;
    pthread_cond_broadcast(&c->start);
    pthread_mutex_unlock(&c->m);

    run_chunk(c, 0);

    pthread_mutex_lock(&c->m);
    while (c->pending)
        pthread_cond_wait(&c->done, &c->m);
    pthread_mutex_unlock(&c->m);
}
