/* hslcount: counts the MA57 numerical factorizations (ma57bd_ calls) that Ipopt makes through its hsllib option.
 *
 * The library defines exactly one HSL routine, ma57bd_: it forwards every call to the ma57bd_ of the real HSL library
 * and counts the call by its return code INFO(1). It is linked against the real libhsl.so (DT_NEEDED, with an rpath),
 * so dlsym(<this library>, name) finds this ma57bd_ first and every other HSL routine in libhsl.so, exactly as before.
 * The integers are 32-bit (libhsl.so, not its _64 variant), as in Ipopt_jll's ma57int.
 *
 * Accessors (no HSL names): hslcount_reset(), hslcount_total() = calls since the reset, hslcount_code(c) = calls that
 * returned INFO(1) = c for |c| <= HSLCOUNT_MAXCODE (-1 outside that range), hslcount_other() = calls outside it.
 *
 * Build: benchmarks/hslcount/build.sh (sets HSLCOUNT_REAL to the real libhsl.so).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>

#ifndef HSLCOUNT_REAL
#error "compile with -DHSLCOUNT_REAL='\"<path of the real libhsl.so>\"'"
#endif
#define HSLCOUNT_MAXCODE 64
#define EXPORT __attribute__((visibility("default")))

typedef void (*ma57bd_fn)(void *n, void *ne, void *a, void *fact, void *lfact, void *ifact, void *lifact,
                          void *lkeep, void *keep, void *iwork, void *icntl, void *cntl, int *info, void *rinfo);

static ma57bd_fn real_ma57bd = NULL;
static long total = 0, other = 0, codes[2 * HSLCOUNT_MAXCODE + 1];

/* the real ma57bd_, from the already loaded libhsl.so (no recursion through this library's own definition) */
static void resolve(void)
{
    void *h = dlopen(HSLCOUNT_REAL, RTLD_NOW | RTLD_NOLOAD);
    if (h == NULL)
        h = dlopen(HSLCOUNT_REAL, RTLD_NOW);
    if (h != NULL)
        real_ma57bd = (ma57bd_fn)dlsym(h, "ma57bd_");
    if (real_ma57bd == NULL || (void *)real_ma57bd == (void *)resolve) {
        fprintf(stderr, "hslcount: cannot resolve ma57bd_ in %s\n", HSLCOUNT_REAL);
        abort();
    }
}

EXPORT void ma57bd_(void *n, void *ne, void *a, void *fact, void *lfact, void *ifact, void *lifact, void *lkeep,
                    void *keep, void *iwork, void *icntl, void *cntl, int *info, void *rinfo)
{
    if (real_ma57bd == NULL)
        resolve();
    real_ma57bd(n, ne, a, fact, lfact, ifact, lifact, lkeep, keep, iwork, icntl, cntl, info, rinfo);
    total++;
    if (info[0] >= -HSLCOUNT_MAXCODE && info[0] <= HSLCOUNT_MAXCODE)
        codes[info[0] + HSLCOUNT_MAXCODE]++;
    else
        other++;
}

EXPORT void hslcount_reset(void)
{
    total = 0;
    other = 0;
    for (int i = 0; i <= 2 * HSLCOUNT_MAXCODE; i++)
        codes[i] = 0;
}

EXPORT long hslcount_total(void) { return total; }

EXPORT long hslcount_code(int c)
{
    return (c >= -HSLCOUNT_MAXCODE && c <= HSLCOUNT_MAXCODE) ? codes[c + HSLCOUNT_MAXCODE] : -1;
}

EXPORT long hslcount_other(void) { return other; }
