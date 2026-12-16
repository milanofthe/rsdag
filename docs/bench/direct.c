#include <casadi/casadi_c.h>
#include <stdint.h>
#include <time.h>
#include "joint.h"

uint64_t time_calls(int sx, const double *x, double *out, int ni, int no, int count, int repeats) {
    casadi_int na, nr, niw, nw;
    if ((sx ? casadi_c_work : joint_work)(&na, &nr, &niw, &nw)) return 0;
    const double *args[na];
    double *results[nr], work[nw + 1];
    casadi_int iw[niw + 1];
    int mem = sx ? casadi_c_checkout() : joint_checkout();
    if (mem < 0) return 0;
    struct timespec start, stop;
    int error = 0;
    clock_gettime(CLOCK_MONOTONIC, &start);
    for (int r = 0; r < repeats; ++r) {
        for (int i = 0; i < count; ++i) {
            args[0] = x + i * ni;
            results[0] = out + i * no;
            error |= (sx ? casadi_c_eval : joint)(args, results, iw, work, mem);
        }
    }
    clock_gettime(CLOCK_MONOTONIC, &stop);
    (sx ? casadi_c_release : joint_release)(mem);
    if (error) return 0;
    return (stop.tv_sec - start.tv_sec) * UINT64_C(1000000000) + stop.tv_nsec - start.tv_nsec;
}
