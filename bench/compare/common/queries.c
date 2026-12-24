#include "internal.h"

/* The box grid has spacing 2/4/2. Bound candidates geometrically, then test
   actual shapes. Vertical casts reduce to a horizontal distance and a slab. */
static void candidate(const BodyDesc *d, const Query *q, unsigned dim, QueryKind kind, Expected *e) {
    const ShapeDesc *g = d->shapes;
    double squared = 0;
    for (unsigned k = 0; k < dim; k++) {
        if (k == 1 && kind != BoxOverlapExact)
            continue;
        double gap = fabs((double)q->origin[k] - d->pose.position[k]);
        if (g->kind == Box)
            gap -= g->half[k];
        if (kind == BoxOverlapExact)
            gap -= q->half[k];
        if (gap > 0)
            squared += gap * gap;
    }
    if (kind == BoxOverlapExact) {
        double radius = g->kind == Sphere ? g->half[0] : 0;
        if (squared <= radius * radius) {
            if (e->count < sizeof e->ids / sizeof *e->ids)
                e->ids[e->count] = d->id;
            e->count++;
        }
        return;
    }
    double radius = kind == CapsuleSweep ? q->half[0] : 0;
    if (squared > radius * radius)
        return;
    double t = (double)q->origin[1] - d->pose.position[1] - g->half[1] - sqrt(radius * radius - squared);
    if (kind == CapsuleSweep)
        t -= q->half[1];
    if (t >= 0 && t <= q->length && (e->distance < 0 || t < e->distance))
        e->distance = t;
}
/* Intersect both indexed triangles via barycentric coordinates in XZ. */
static double ray_mesh(const Scene *s, const Query *q) {
    double x = q->origin[0], z = q->origin[2];
    if (x < 0 || x >= 256 || z < 0 || z >= 256)
        return -1;
    for (unsigned j = 0; j < 2; j++) {
        const uint32_t *t = s->indices[2 * ((unsigned)z * 256 + (unsigned)x) + j];
        const float *a = s->vertices[t[0]], *b = s->vertices[t[1]], *c = s->vertices[t[2]];
        double bx = b[0] - a[0], bz = b[2] - a[2], cx = c[0] - a[0], cz = c[2] - a[2];
        double det = bx * cz - bz * cx, u = ((x - a[0]) * cz - (z - a[2]) * cx) / det,
               v = ((z - a[2]) * bx - (x - a[0]) * bz) / det;
        if (u >= 0 && v >= 0 && u + v <= 1) {
            double d = q->origin[1] - ((1 - u - v) * a[1] + u * b[1] + v * c[1]);
            return d >= 0 && d <= q->length ? d : -1;
        }
    }
    return -1;
}
void query_oracle(const Scene *s, Expected *out) {
    const Fixture *f = &s->fixture;
    int three = f->dimension == 3, width = three ? 125 : 100;
    for (unsigned i = 0; i < f->queries.count; i++) {
        const Query *q = s->queries + i;
        Expected *e = out + i;
        *e = (Expected){.distance = -1};
        if (s->work == TerrainRay) {
            e->distance = ray_mesh(s, q);
            continue;
        }
        int x = (int)(q->origin[0] / 2), y = (int)(q->origin[1] / 4), z = (int)(q->origin[2] / 2);
        for (int l = y - 2; l <= y + 1; l++)
            for (int r = z - 1; r <= z + 1; r++)
                for (int c = x - 1; c <= x + 1; c++) {
                    if (l < 0 || l >= (three ? 4 : 100) || c < 0 || c >= width || r < 0 ||
                        r >= (three ? 100 : 1))
                        continue;
                    candidate(s->bodies + l * (three ? 12500 : 100) + r * width + c, q, f->dimension,
                              f->queries.kind, e);
                }
    }
}
static int order(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}
int check_hit(const Expected *e, Hit *h, QueryKind kind, double *max_error) {
    if (kind == BoxOverlapExact) {
        if (h->count != e->count || h->count > h->capacity || e->count > sizeof e->ids / sizeof *e->ids)
            return 0;
        qsort(h->ids, h->count, sizeof(uint32_t), order);
        return !memcmp(e->ids, h->ids, e->count * sizeof(uint32_t));
    }
    if (!isfinite(h->distance))
        return 0;
    if (e->distance < 0)
        return h->distance == -1;
    if (h->distance < 0)
        return 0;
    double error = fabs(e->distance - h->distance) * 1000;
    *max_error = fmax(*max_error, error);
    return error <= (kind == CapsuleSweep ? 10 : 1);
}
int audit(const Scene *s, const Adapter *a, void *world, Quality *q) {
    /* Rain has one proxy per body. Enumerate the entire arena and check the
       post-command generation set, not just the live handle table. */
    Query bounds = {.half = {256, 256, 256}};
    QueryBatch batch = {BoxOverlapExact, 1, &bounds};
    uint32_t ids[4096];
    Hit hit = {.capacity = 4096, .ids = ids};
    if (!a->query(world, &batch, &hit))
        return 0;
    if (hit.count != s->fixture.body_count) {
        q->stale++;
        return 1;
    }
    qsort(ids, hit.count, sizeof *ids, order);
    for (unsigned i = 0; i < hit.count; i++)
        if (!bsearch(&s->bodies[i].id, ids, hit.count, sizeof *ids, order))
            q->stale++;
    return 1;
}
