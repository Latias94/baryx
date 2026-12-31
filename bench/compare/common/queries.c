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
/* Slab intersection in box-local coordinates, with a closed finite ray interval. */
double ray_box(const double origin[3], const double dir[3], const double half[3], double length) {
    double lo = 0, hi = length;
    for (int k = 0; k < 3; k++) {
        if (!dir[k]) {
            if (fabs(origin[k]) > half[k])
                return -1;
            continue;
        }
        double a = (-half[k] - origin[k]) / dir[k], b = (half[k] - origin[k]) / dir[k];
        lo = fmax(lo, fmin(a, b));
        hi = fmin(hi, fmax(a, b));
        if (hi < lo)
            return -1;
    }
    return lo;
}
static void cross3(const double a[3], const double b[3], double v[3]) {
    for (int i = 0; i < 3; i++)
        v[i] = a[(i + 1) % 3] * b[(i + 2) % 3] - a[(i + 2) % 3] * b[(i + 1) % 3];
}
static double dot3(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
static double triangle(const Scene *s, const Query *q, unsigned index) {
    const uint32_t *t = s->indices[index];
    double a[3], b[3], p[3], v[3], r[3], d[3];
    for (int i = 0; i < 3; i++) {
        double base = s->vertices[t[0]][i];
        a[i] = s->vertices[t[1]][i] - base;
        b[i] = s->vertices[t[2]][i] - base;
        p[i] = q->origin[i] - base;
        d[i] = q->direction[i];
    }
    cross3(d, b, v);
    double det = dot3(a, v);
    if (det == 0)
        return -1;
    double u = dot3(p, v) / det;
    cross3(p, a, r);
    double w = dot3(d, r) / det;
    double distance = dot3(b, r) / det;
    return u >= 0 && w >= 0 && u + w <= 1 && distance >= 0 && distance <= q->length ? distance : -1;
}
/* Traverse the infinite lattice over [0,length], skipping out-of-bounds cells.
   Mesh cells have no Y boundaries. Each candidate is wholly inside its cell. */
static double trace_grid(const Scene *s, const Query *q) {
    int mesh = s->work == MeshDiagonal;
    double next[3], delta[3];
    int cell[3], step[3];
    for (int k = 0; k < 3; k++) {
        double width = mesh ? 1 : k == 1 ? 4 : 2;
        double p = q->origin[k] / width + (mesh ? 0 : .5);
        double v = mesh && k == 1 ? 0 : q->direction[k] / width;
        cell[k] = (int)floor(p);
        step[k] = v < 0 ? -1 : 1;
        next[k] = v ? (cell[k] + (v > 0) - p) / v : INFINITY;
        delta[k] = v ? 1 / fabs(v) : INFINITY;
    }
    for (;;) {
        int x = cell[0], y = cell[1], z = cell[2];
        if (mesh && x >= 0 && x < 256 && z >= 0 && z < 256) {
            unsigned index = 2 * (z * 256 + x);
            double a = triangle(s, q, index), b = triangle(s, q, index + 1);
            if (a >= 0 || b >= 0)
                return a < 0 ? b : b < 0 ? a : fmin(a, b);
        } else if (!mesh && x >= 0 && x < 125 && y >= 0 && y < 4 && z >= 0 && z < 100) {
            const BodyDesc *body = s->bodies + y * 12500 + z * 125 + x;
            double origin[3], dir[3], half[3];
            for (int k = 0; k < 3; k++) {
                origin[k] = (double)q->origin[k] - body->pose.position[k];
                dir[k] = q->direction[k];
                half[k] = body->shapes->half[k];
            }
            double t = ray_box(origin, dir, half, q->length);
            if (t >= 0)
                return t;
        }
        int k = next[0] < next[1] ? 0 : 1;
        if (next[2] < next[k])
            k = 2;
        if (next[k] > q->length)
            return -1;
        cell[k] += step[k];
        next[k] += delta[k];
    }
}
void query_oracle(const Scene *s, Expected *out) {
    const Fixture *f = &s->fixture;
    int three = f->dimension == 3, width = three ? 125 : 100;
    for (unsigned i = 0; i < f->queries.count; i++) {
        const Query *q = s->queries + i;
        Expected *e = out + i;
        *e = (Expected){.distance = -1};
        if (s->work == Diagonal || s->work == MeshDiagonal) {
            e->distance = trace_grid(s, q);
            continue;
        }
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
/* Probe both the current center and the gap to its next neighbor. The 0.75 m
   lane spacing leaves at least 0.125 m between the gap center and any sphere. */
int audit_flow(const Scene *s, const Adapter *a, void *world, Quality *q, unsigned tick) {
    for (unsigned i = 0; i < 128; i++) {
        const BodyDesc *d = s->bodies + (i * 7919 + 337 * tick) % s->fixture.body_count;
        Query box = {.half = {.05f, .05f, .05f}};
        for (int k = 0; k < 3; k++)
            box.origin[k] = (float)(d->pose.position[k] + (double)tick * DT * d->linear[k]);
        QueryBatch batch = {BoxOverlapExact, 1, &box};
        for (unsigned gap = 0; gap < 2; gap++) {
            uint32_t id = 0;
            Hit h = {.count = UINT32_MAX, .capacity = 1, .ids = &id};
            if (!a->query(world, &batch, &h))
                return 0;
            if (h.count != 1 - gap || (!gap && id != d->id))
                q->stale++;
            box.origin[0] += .375f;
        }
    }
    return 1;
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
