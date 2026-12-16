#include <osdi_0_4.h>
#include <stdlib.h>
#include <string.h>

extern uint32_t OSDI_VERSION_MAJOR, OSDI_VERSION_MINOR;
extern OsdiDescriptor OSDI_DESCRIPTORS[];

static void *model;
static char *inst;
static uint32_t *slot;
static char *empty[] = {NULL};
static double value;
static OsdiSimInfo info = {
    .paras = {empty, &value, empty, empty},
    .flags = ANALYSIS_DC | CALC_RESIST_RESIDUAL | CALC_RESIST_JACOBIAN,
};

int setup(uint32_t n) {
    OsdiDescriptor *d = OSDI_DESCRIPTORS;
    if (OSDI_VERSION_MAJOR != 0 || OSDI_VERSION_MINOR != 4 ||
        d->num_nodes != n || d->num_terminals != n || d->num_states ||
        d->num_jacobian_entries != 3*n - 2)
        return 1;
    model = calloc(1, d->model_size + 1);
    inst = calloc(1, d->instance_size);
    slot = calloc(d->num_jacobian_entries, sizeof(*slot));
    if (!model || !inst || !slot) return 1;
    OsdiInitInfo init = {0};
    d->setup_model(NULL, model, &info.paras, &init);
    if (init.flags || init.num_errors) return 1;
    d->setup_instance(NULL, inst, model, 300.15, n, &info.paras, &init);
    if (init.flags || init.num_errors) return 1;
    uint32_t *map = (uint32_t *)(inst + d->node_mapping_offset);
    for (uint32_t i = 0; i < n; ++i) map[i] = i;
    for (uint32_t k = 0; k < d->num_jacobian_entries; ++k) {
        OsdiNodePair p = d->jacobian_entries[k].nodes;
        if (p.node_1 >= n || p.node_2 >= n) return 1;
        for (uint32_t j = 0; j < d->num_jacobian_entries; ++j) {
            OsdiNodePair q = d->jacobian_entries[j].nodes;
            if (j != k && p.node_1 == q.node_1 && p.node_2 == q.node_2) return 1;
            slot[k] += q.node_1 < p.node_1 || (q.node_1 == p.node_1 && q.node_2 < p.node_2);
        }
    }
    return 0;
}

__attribute__((destructor)) static void cleanup(void) {
    free(slot);
    free(inst);
    free(model);
}

int evaluate(size_t batch, double *x, double *out) {
    OsdiDescriptor *d = OSDI_DESCRIPTORS;
    size_t n = d->num_nodes, width = n + d->num_jacobian_entries;
    double **jac = (double **)(inst + d->jacobian_ptr_resist_offset);
    for (uint32_t k = 0; k < d->num_jacobian_entries; ++k) {
        jac[k] = out + n + slot[k];
    }
    for (size_t b = 0; b < batch; ++b) {
        info.prev_solve = x + b*n;
        uint32_t flags = d->eval(NULL, inst, model, &info);
        if (flags) return flags;
        memset(out + b*width, 0, width * sizeof(double));
        d->load_residual_resist(inst, model, out + b*width);
        d->load_jacobian_with_offset_resist(inst, model, b*width);
    }
    return 0;
}
