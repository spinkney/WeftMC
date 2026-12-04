/* Batch the public BridgeStan 2 C ABI without changing the model or its RNG. */
#include <stdbool.h>
#include <stddef.h>
#include <math.h>
#include <stdio.h>

typedef int (*density_fn)(const void *, bool, bool, const double *, double *, char **);
typedef int (*score_fn)(const void *, bool, bool, const double *, double *, double *, char **);
typedef int (*constrain_fn)(const void *, bool, bool, const double *, double *, void *, char **);
typedef int (*unconstrain_fn)(const void *, const double *, double *, char **);
typedef void (*free_fn)(char *);

static void copy_error(char *out, size_t size, char *err, free_fn release) {
    snprintf(out, size, "%s", err ? err : "nonfinite model evaluation");
    if (err) release(err);
}

int batch_logp(const void *model, density_fn density, score_fn score, free_fn release,
               int n, int dim, const double *x, double *lp, double *grad,
               bool strict, char *error, size_t size) {
    for (int i = 0; i < n; ++i) {
        char *err = NULL;
        const double *row = x + (size_t)i * dim;
        int rc = grad ? score(model, false, true, row, lp+i, grad+(size_t)i*dim, &err)
                      : density(model, false, true, row, lp+i, &err);
        if (!rc && grad) {
            for (int j = 0; j < dim; ++j)
                if (!isfinite(grad[(size_t)i*dim+j])) { rc = -1; break; }
        }
        if (rc || isnan(lp[i]) || lp[i] == INFINITY) {
            copy_error(error, size, err, release);
            if (strict) return i+1;
            lp[i] = NAN;
            if (grad) for (int j = 0; j < dim; ++j) grad[(size_t)i*dim+j] = NAN;
        }
    }
    return 0;
}

int batch_transform(const void *model, constrain_fn constrain, unconstrain_fn unconstrain,
                    free_fn release, bool inverse, bool tp, bool gq, void *rng,
                    int n, int from, int to, const double *x, double *out,
                    char *error, size_t size) {
    for (int i = 0; i < n; ++i) {
        char *err = NULL;
        const double *row = x + (size_t)i * from;
        double *dest = out + (size_t)i * to;
        int rc = inverse ? unconstrain(model, row, dest, &err)
                         : constrain(model, tp, gq, row, dest, rng, &err);
        if (rc) { copy_error(error, size, err, release); return i+1; }
    }
    return 0;
}

static double logadd(double a, double b) {
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    return fmax(a,b) + log1p(exp(-fabs(a-b)));
}

/* -1 indexes the initial state. The other trials are shared by forward and
   reverse pools, so their total weight appears in both acceptance sums. */
void select_path(int n, double current, const double *chosen, const double *others,
                 const double *log_uniform, int *indices) {
    int index = -1;
    for (int i = 0; i < n; ++i) {
        if (isfinite(chosen[i]) && log_uniform[i] <
                logadd(chosen[i], others[i]) - logadd(current, others[i])) {
            current = chosen[i];
            index = i;
        }
        indices[i] = index;
    }
}

int write_draws_csv(const char *path, const char *header, int n, int d, const double *draws) {
    FILE *out = fopen(path, "w");
    if (!out) return -1;
    fputs(header, out);
    fputc('\n', out);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < d; ++j) {
            if (j) fputc(',', out);
            fprintf(out, "%.15g", draws[(size_t)i*d+j]);
        }
        fputc('\n', out);
    }
    int failed = ferror(out);
    return fclose(out) == 0 && !failed ? 0 : -1;
}
