#include "internal.h"
#include <float.h>
typedef struct {
    double center[3], half[3], axis[3][3], min[3], max[3];
} OrientedBox;

static double dot(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static double radius(const OrientedBox *box, const double axis[3]) {
    return box->half[0] * fabs(dot(box->axis[0], axis)) + box->half[1] * fabs(dot(box->axis[1], axis)) +
           box->half[2] * fabs(dot(box->axis[2], axis));
}

static OrientedBox oriented_box(const ShapeDesc *box, const State *state, uint32_t dimensions) {
    OrientedBox ob;
    const double x = state->pose.rotation[0], y = state->pose.rotation[1];
    const double z = state->pose.rotation[2], w = state->pose.rotation[3];
    if (dimensions == 2) {
        const double inv = 1.0 / sqrt(x * x + y * y);
        const double columns[3][3] = {{x * inv, y * inv, 0}, {-y * inv, x * inv, 0}, {0, 0, 1}};
        memcpy(ob.axis, columns, sizeof columns);
    } else {
        const double scale = 2.0 / (x * x + y * y + z * z + w * w);
        const double columns[3][3] = {
            {1 - scale * (y * y + z * z), scale * (x * y + z * w), scale * (x * z - y * w)},
            {scale * (x * y - z * w), 1 - scale * (x * x + z * z), scale * (y * z + x * w)},
            {scale * (x * z + y * w), scale * (y * z - x * w), 1 - scale * (x * x + y * y)},
        };
        memcpy(ob.axis, columns, sizeof columns);
    }
    for (int i = 0; i < 3; ++i) {
        ob.center[i] = state->pose.position[i];
        ob.half[i] = box->half[i];
    }
    for (int i = 0; i < 3; ++i) {
        double extent = 0;
        for (int j = 0; j < 3; ++j)
            extent += ob.half[j] * fabs(ob.axis[j][i]);
        ob.min[i] = ob.center[i] - extent;
        ob.max[i] = ob.center[i] + extent;
    }
    return ob;
}

static double overlap(const OrientedBox *a, const OrientedBox *b, const double delta[3],
                      const double axis[3]) {
    return radius(a, axis) + radius(b, axis) - fabs(dot(delta, axis));
}

static double penetration(const OrientedBox *a, const OrientedBox *b, uint32_t dimensions) {
    const double delta[3] = {b->center[0] - a->center[0], b->center[1] - a->center[1],
                             b->center[2] - a->center[2]};
    double depth = DBL_MAX;
    for (uint32_t i = 0; i < dimensions; ++i) {
        depth = fmin(depth, overlap(a, b, delta, a->axis[i]));
        depth = fmin(depth, overlap(a, b, delta, b->axis[i]));
        if (depth <= 0)
            return 0;
    }
    if (dimensions == 3) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const double *u = a->axis[i], *v = b->axis[j];
                double axis[3] = {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2],
                                  u[0] * v[1] - u[1] * v[0]};
                double length_sq = dot(axis, axis);
                if (length_sq <= 1e-16)
                    continue;
                depth = fmin(depth, overlap(a, b, delta, axis) / sqrt(length_sq));
                if (depth <= 0)
                    return 0;
            }
        }
    }
    return depth;
}

static int compare_x(const void *left, const void *right) {
    double a = ((const OrientedBox *)left)->min[0], b = ((const OrientedBox *)right)->min[0];
    return (a > b) - (a < b);
}

static double max_penetration(OrientedBox *ob, size_t count, uint32_t dimensions) {
    qsort(ob, count, sizeof *ob, compare_x);
    double peak = 0;
    for (size_t i = 0; i < count; ++i) {
        const OrientedBox *a = &ob[i];
        for (size_t j = i + 1; j < count && ob[j].min[0] < a->max[0]; ++j) {
            const OrientedBox *b = &ob[j];
            if (a->min[1] >= b->max[1] || b->min[1] >= a->max[1] || a->min[2] >= b->max[2] ||
                b->min[2] >= a->max[2])
                continue;
            peak = fmax(peak, penetration(a, b, dimensions));
        }
    }
    return peak;
}

/* Convex cores with a circular skin. Polygons and boxes have zero skin,
   circles have a single core point, and capsules a two-point segment. */
typedef struct {
    double p[8][2], radius, lo[2], hi[2];
    unsigned count;
    int fixed;
} Polygon;
static Polygon polygon(const BodyDesc *d, const OrientedBox *b) {
    const ShapeDesc *g = d->shapes;
    Polygon a = {.lo = {DBL_MAX, DBL_MAX}, .hi = {-DBL_MAX, -DBL_MAX}, .fixed = d->body_type == Static};
    a.count = g->kind == Box ? 4 : g->kind == ConvexHull ? g->vertex_count : g->kind == Capsule ? 2 : 1;
    if (a.count <= 2)
        a.radius = g->half[0];
    for (unsigned i = 0; i < a.count; i++) {
        double x = 0, y = 0;
        if (g->kind == Box) {
            x = i == 1 || i == 2 ? b->half[0] : -b->half[0];
            y = i >= 2 ? b->half[1] : -b->half[1];
        } else if (g->kind == ConvexHull) {
            x = g->vertices[i][0];
            y = g->vertices[i][1];
        } else if (g->kind == Capsule)
            y = i ? b->half[1] : -b->half[1];
        for (int k = 0; k < 2; k++) {
            double v = b->center[k] + x * b->axis[0][k] + y * b->axis[1][k];
            a.p[i][k] = v;
            a.lo[k] = fmin(a.lo[k], v - a.radius);
            a.hi[k] = fmax(a.hi[k], v + a.radius);
        }
    }
    return a;
}
static double axis_depth(const Polygon *a, const Polygon *b, double x, double y) {
    double norm = sqrt(x * x + y * y);
    if (norm < 1e-12)
        return DBL_MAX;
    double lo[2] = {DBL_MAX, DBL_MAX}, hi[2] = {-DBL_MAX, -DBL_MAX};
    for (int k = 0; k < 2; k++) {
        const Polygon *g = k ? b : a;
        for (unsigned i = 0; i < g->count; i++) {
            double v = g->p[i][0] * x + g->p[i][1] * y;
            lo[k] = fmin(lo[k], v);
            hi[k] = fmax(hi[k], v);
        }
    }
    return fmin(hi[0] - lo[1], hi[1] - lo[0]) / norm + a->radius + b->radius;
}
static double sat_2d(const Polygon *a, const Polygon *b) {
    double depth = DBL_MAX;
    for (int k = 0; k < 2; k++) {
        const Polygon *g = k ? b : a;
        for (unsigned i = 0, j = g->count - 1; i < g->count; j = i++) {
            depth = fmin(depth, axis_depth(a, b, g->p[j][1] - g->p[i][1], g->p[i][0] - g->p[j][0]));
            if (depth <= 0)
                return 0;
        }
    }
    /* A rounded corner can separate along the vector between two vertices. */
    if (a->radius + b->radius > 0) {
        depth = fmin(depth, axis_depth(a, b, 1, 0));
        for (unsigned i = 0; i < a->count; i++)
            for (unsigned j = 0; j < b->count; j++)
                depth = fmin(depth, axis_depth(a, b, a->p[i][0] - b->p[j][0], a->p[i][1] - b->p[j][1]));
    }
    return fmax(0, depth);
}
static int polygon_order(const void *a, const void *b) {
    double d = ((const Polygon *)a)->lo[0] - ((const Polygon *)b)->lo[0];
    return (d > 0) - (d < 0);
}
static double polygon_peak(const Scene *s, const OrientedBox *ob, Polygon *p) {
    unsigned n = s->fixture.body_count;
    for (unsigned i = 0; i < n; i++)
        p[i] = polygon(s->bodies + i, ob + i);
    qsort(p, n, sizeof *p, polygon_order);
    double peak = 0;
    for (unsigned i = 0; i < n; i++)
        for (unsigned j = i + 1; j < n && p[j].lo[0] < p[i].hi[0]; j++) {
            if ((p[i].fixed && p[j].fixed) || p[j].lo[1] >= p[i].hi[1] || p[j].hi[1] <= p[i].lo[1])
                continue;
            peak = fmax(peak, sat_2d(p + i, p + j));
        }
    return peak * 1000;
}

struct Oracle {
    Polygon *polygons;
    OrientedBox *ob;
    double (*local)[3];
    double *travel, *world_travel;
    double (*previous)[3];
    unsigned *still;
    unsigned warmup;
    int settled;
};
Oracle *oracle_create_timed(const Scene *s, unsigned warmup) {
    size_t n = s->fixture.body_count;
    Oracle *o = calloc(1, sizeof *o);
    if (o) {
        o->warmup = warmup;
        if (s->work == SmallScene || s->work == ConvexPolyPile) {
            o->polygons = calloc(n, sizeof *o->polygons);
            if (!o->polygons) {
                oracle_free(o);
                return NULL;
            }
        }
        o->ob = calloc(n, sizeof *o->ob);
        o->local = calloc(n, sizeof *o->local);
        o->travel = calloc(n, sizeof(double));
        o->world_travel = calloc(n, sizeof(double));
        o->previous = calloc(n, sizeof *o->previous);
        o->still = calloc(n, sizeof(unsigned));
        if (!o->ob || !o->local || !o->travel || !o->world_travel || !o->previous || !o->still) {
            oracle_free(o);
            return NULL;
        }
    }
    return o;
}
Oracle *oracle_create(const Scene *s) {
    return oracle_create_timed(s, 0);
}
void oracle_free(Oracle *o) {
    if (o) {
        free(o->polygons);
        free(o->ob);
        free(o->local);
        free(o->travel);
        free(o->world_travel);
        free(o->previous);
        free(o->still);
        free(o);
    }
}
static double anchor(const OrientedBox *a, const float r[3], int k) {
    return a->center[k] + a->axis[0][k] * r[0] + a->axis[1][k] * r[1] + a->axis[2][k] * r[2];
}
static double sq(double x) {
    return x * x;
}
static void joints(const Scene *s, const OrientedBox *ob, Quality *q) {
    double sum = 0;
    for (unsigned i = 0; i < s->fixture.joint_count; i++) {
        const JointDesc *j = s->joints + i;
        double d = 0;
        for (int k = 0; k < 3; k++)
            d += sq(anchor(ob + j->a, j->anchor_a, k) - anchor(ob + j->b, j->anchor_b, k));
        sum += d;
        q->anchor_mm = fmax(q->anchor_mm, 1000 * sqrt(d));
    }
    q->rms_mm = fmax(q->rms_mm, 1000 * sqrt(sum / s->fixture.joint_count));
    if (s->work == Ragdolls) {
        if (q->rms_mm > 15 || q->anchor_mm > 60)
            q->failure = "anchor RMS > 15 mm or maximum > 60 mm";
    } else if (q->rms_mm > 10 || q->anchor_mm > 50)
        q->failure = "anchor RMS > 10 mm or maximum > 50 mm";
}
/* Terrain is a quantized ridge extruded along Z. Each column's triangles
   project to one line segment. Clip the projected convex hull to each strip;
   an extremum is a vertex or an edge crossing a strip boundary. */
static double round_depth(double x, double y, double r, double left, double h, double m) {
    if (x + r < left || x - r > left + 1)
        return -DBL_MAX;
    double u = fmin(left + 1, fmax(left, x + r * m / sqrt(1 + m * m)));
    return h + (u - left) * m - y + sqrt(fmax(0, r * r - sq(u - x)));
}
static double capsule_sample(const OrientedBox *o, double t, double r, double left, double h, double m) {
    return round_depth(o->center[0] + t * o->axis[1][0], o->center[1] + t * o->axis[1][1], r, left, h, m);
}
double terrain_depth(const Scene *s, const State *state, const ShapeDesc *g) {
    OrientedBox o = oriented_box(g, state, 3);
    double x[8], y[8], best = -DBL_MAX;
    unsigned count = g->kind == Box ? 8 : g->vertex_count;
    for (unsigned i = 0; i < count; i++) {
        float v[3];
        for (int k = 0; k < 3; k++)
            v[k] = g->kind == Box ? ((i >> k) & 1 ? 1 : -1) * g->half[k] : g->vertices[i][k];
        x[i] = anchor(&o, v, 0);
        y[i] = anchor(&o, v, 1);
    }
    int c = (int)o.center[0];
    for (int j = c - 1; j <= c + 1; j++) {
        if (j < 0 || j >= 128)
            continue;
        double h = s->vertices[j][1], m = s->vertices[j + 1][1] - h;
        if (!count) {
            double r = g->half[0], lo = -g->half[1], hi = g->half[1];
            if (g->kind == Capsule) {
                /* Restrict to the segment interval within a radius of this strip,
                   then maximize the concave circular support function. */
                double dx = o.axis[1][0];
                if (fabs(dx) > 1e-12) {
                    double a = (j - r - o.center[0]) / dx, b = (j + 1 + r - o.center[0]) / dx;
                    lo = fmax(lo, fmin(a, b));
                    hi = fmin(hi, fmax(a, b));
                }
                if (lo > hi)
                    continue;
                for (int t = 0; t < 32; t++) {
                    double a = (lo * 2 + hi) / 3, b = (lo + hi * 2) / 3;
                    if (capsule_sample(&o, a, r, j, h, m) < capsule_sample(&o, b, r, j, h, m))
                        lo = a;
                    else
                        hi = b;
                }
            }
            best = fmax(best, capsule_sample(&o, (lo + hi) / 2, r, j, h, m));
        }
        for (unsigned a = 0; a < count; a++) {
            if (x[a] >= j && x[a] <= j + 1)
                best = fmax(best, h + m * (x[a] - j) - y[a]);
            for (unsigned b = 0; b < a; b++)
                for (int k = 0; k <= 1; k++) {
                    double u = j + k;
                    if ((x[a] - u) * (x[b] - u) < 0)
                        best = fmax(best, h + m * k - y[a] - (y[b] - y[a]) * (u - x[a]) / (x[b] - x[a]));
                }
        }
    }
    return best;
}
static void container(Oracle *o, const Scene *s, Quality *q, unsigned tick, int last) {
    const OrientedBox *wall = o->ob;
    unsigned rel = tick > o->warmup ? tick - o->warmup : 0;
    int grade = rel && (rel % 720 == 0 || last);
    unsigned moving = 0, n = s->fixture.body_count - 1;
    double a = tick * 3.141592653589793 / 360;
    if (wall->axis[0][0] * cos(a) + wall->axis[0][1] * sin(a) < cos(.5 * 3.141592653589793 / 180) ||
        dot(wall->center, wall->center) > 1e-6)
        q->failure = "kinematic target missed";
    for (unsigned i = 1; i <= n; i++) {
        const OrientedBox *b = o->ob + i;
        unsigned kind = s->bodies[i].kind;
        double d = 0, world_distance = 0;
        for (unsigned k = 0; k < s->fixture.dimension; k++) {
            const double *axis = wall->axis[k];
            double p = dot(b->center, axis) - dot(wall->center, axis);
            double r = kind == Box
                           ? radius(b, axis)
                           : b->half[0] + (kind == Capsule ? b->half[1] * fabs(dot(b->axis[1], axis)) : 0);
            q->peak_mm = fmax(q->peak_mm, 1000 * (fabs(p) + r - 6));
            if (fabs(p) > 6)
                q->escapes++;
            d += sq(p - (tick == 1 ? s->bodies[i].pose.position[k] : o->local[i][k]));
            o->local[i][k] = p;
            world_distance +=
                sq(b->center[k] - (tick == 1 ? s->bodies[i].pose.position[k] : o->previous[i][k]));
            o->previous[i][k] = b->center[k];
        }
        /* Keep both pose baselines current through the final warmup tick. */
        if (!rel) {
            o->travel[i] = o->world_travel[i] = 0;
            continue;
        }
        /* A frozen body moves in the wall frame. A body welded to the wall moves
           in the world frame. Require motion in both frames. */
        o->travel[i] += sqrt(d);
        o->world_travel[i] += sqrt(world_distance);
        if (grade) {
            if (fmin(o->travel[i], o->world_travel[i]) > .5 * fmin(1, ((rel - 1) % 720 + 1) / 60.0))
                moving++;
            o->travel[i] = o->world_travel[i] = 0;
        }
    }
    if (grade) {
        q->moving = fmin(q->moving, (double)moving / n);
        if (q->moving < .8)
            q->failure = "moving fraction < 80%";
    }
    if (q->peak_mm > 25 || q->escapes)
        q->failure = "wall penetration > 25 mm or escape";
}
/* Replay a one-box world-space trace through the same oracle as the driver. */
int compare_tumbler_window(unsigned warmup, unsigned ticks, const float *x) {
    Scene s;
    Scenario scenario = {"window", Tumbler, 2, 2, 1};
    Oracle *o = generate(&s, &scenario) ? oracle_create_timed(&s, warmup) : NULL;
    Quality q = {.moving = 1};
    if (o) {
        State states[2] = {{.id = 1}, {.id = 2, .pose.rotation = {1}}};
        for (unsigned tick = 1; tick <= ticks; tick++) {
            commands(&s, tick);
            states[0].pose = s.commands[0].target;
            states[1].pose.position[0] = x[tick - 1];
            observe(o, &s, states, &q, tick, 0, tick == ticks);
        }
    }
    int passed = o ? !q.failure : -1;
    oracle_free(o);
    dispose(&s);
    return passed;
}
/* Cull by distance to the infinite line, then transform each finite ray into
   the normalized post-step OBB frame. Static walls and floor participate too. */
void check_churn(const Oracle *o, const Scene *s, Hit *hits, Quality *q) {
    for (unsigned j = 0; j < s->fixture.queries.count; j++) {
        const Query *ray = s->queries + j;
        double dir[3] = {ray->direction[0], ray->direction[1], ray->direction[2]};
        double norm = dot(dir, dir);
        Expected e = {.distance = -1};
        for (unsigned i = 0; i < s->fixture.body_count; i++) {
            const OrientedBox *b = o->ob + i;
            double p[3], origin[3], local[3];
            for (int k = 0; k < 3; k++)
                p[k] = ray->origin[k] - b->center[k];
            if ((dot(p, p) - dot(b->half, b->half)) * norm > sq(dot(p, dir)) + 1e-10)
                continue;
            for (int k = 0; k < 3; k++) {
                origin[k] = dot(p, b->axis[k]);
                local[k] = dot(dir, b->axis[k]);
            }
            double t = ray_box(origin, local, b->half, ray->length);
            if (t >= 0 && (e.distance < 0 || t < e.distance))
                e.distance = t;
        }
        if (!check_hit(&e, hits + j, Raycast, &q->error_mm))
            q->mismatches++;
    }
    if (q->mismatches)
        q->failure = "post-step ray parity or distance mismatch";
}
static void check_chains(Oracle *o, const Scene *s, const State *states, Quality *q, int last) {
    unsigned swinging = 0;
    for (unsigned root = 0; root < s->fixture.body_count; root += 11) {
        double gain = 0, available = 0;
        for (unsigned i = root + 1; i <= root + 10; i++) {
            const OrientedBox *b = o->ob + i;
            const State *v = states + i;
            const BodyDesc *d = s->bodies + i;
            double omega[] = {v->angular[0], v->angular[1], v->angular[2]};
            double drop = d->pose.position[1] - b->center[1];
            gain += d->mass * s->fixture.gravity * drop;
            for (int k = 0; k < 3; k++) {
                double inertia = d->mass * (sq(b->half[(k + 1) % 3]) + sq(b->half[(k + 2) % 3])) / 3;
                gain += .5 * (d->mass * sq(v->linear[k]) + inertia * sq(dot(omega, b->axis[k])));
            }
            available -= s->fixture.gravity * d->mass * (d->pose.position[0] - s->bodies[root].pose.position[0]
                                                         - s->joints[root / 11 * 10].anchor_a[0]);
            if (i == root + 10)
                o->travel[root] = fmax(o->travel[root], drop);
        }
        swinging += o->travel[root] > 1;
        q->energy_gain = fmax(q->energy_gain, gain);
        if (gain > .05 * available)
            q->failure = "passive chain gained > 5% of available gravitational energy";
    }
    q->moving = swinging / 100.;
    if (last && swinging != 100)
        q->failure = "chain tip failed to swing down by 1 m";
}
void observe(Oracle *o, const Scene *s, const State *states, Quality *q, uint32_t tick, int tail, int last) {
    const Fixture *f = &s->fixture;
    unsigned n = f->body_count;
    unsigned displaced = 0;
    unsigned dyn_count = 0;
    double y_drop_sum = 0;
    double min_dyn_y = 1e9;
    double chain_mom[1000];
    double root_vy_sum = 0, tail_vy_sum = 0;
    if (s->work == WakeStorm)
        memset(chain_mom, 0, sizeof chain_mom);
    q->awake = 0;
    q->momentum_y = 0;
    for (unsigned i = 0; i < n; i++) {
        const State *v = states + i;
        const BodyDesc *d = s->bodies + i;
        const float *p = v->pose.position;
        double norm = 0;
        for (unsigned k = 0; k < (f->dimension == 2 ? 2u : 4u); k++)
            norm += sq(v->pose.rotation[k]);
        if (v->id != d->id || !(fabs(norm - 1) < .002)) {
            q->failure = "missing body, stale generation or invalid rotation";
            return;
        }
        double speed = 0, drift = 0;
        for (int k = 0; k < 3; k++) {
            if (!isfinite(p[k]) || fabs(p[k]) > 10000 || !isfinite(v->linear[k]) ||
                !isfinite(v->angular[k])) {
                q->failure = "non-finite or escaped body";
                return;
            }
            speed += sq(v->linear[k]);
            drift += sq((double)p[k] - d->pose.position[k]);
        }
        o->ob[i] = oriented_box(d->shapes, v, f->dimension);
        if (d->body_type == Static && drift > 1e-8)
            q->failure = "static body moved";
        if (d->body_type != Dynamic)
            continue;
        q->awake += !!v->awake;
        dyn_count++;
        y_drop_sum += (double)d->pose.position[1] - p[1];
        if (p[1] < min_dyn_y)
            min_dyn_y = p[1];
        if (s->work == WakeStorm) {
            double py = (double)d->mass * v->linear[1];
            q->momentum_y += py;
            chain_mom[i % 1000] += py;
            if (i < 1000)
                root_vy_sum += v->linear[1];
            else if (i >= 19000)
                tail_vy_sum += v->linear[1];
        }
        if (s->work == BroadphaseChurn) {
            for (int k = 0; k < 3; k++) {
                double expected = d->pose.position[k] + (double)tick * DT * d->linear[k];
                q->error_mm = fmax(q->error_mm, 1000 * fabs(p[k] - expected));
                if (q->error_mm > 1 || fabs((double)v->linear[k] - d->linear[k]) > .001)
                    q->failure = "free flight error > 1 mm or 1 mm/s";
            }
        }
        if (s->work == SmallScene || s->work == ConvexPolyPile) {
            if (p[1] < 0 || p[1] > 20 || fabs(p[0]) > (s->work == SmallScene ? 35 : 64)) {
                q->escapes++;
                q->failure = "2D container escape";
            }
            if (!v->awake)
                q->failure = "unexpected sleep";
            if (tick == 1 && p[1] >= d->pose.position[1])
                q->failure = s->work == SmallScene ? "small scene body did not fall"
                                                   : "polygon did not fall";
        }
        if (s->work == Sleeping && !!v->awake == !!d->start_asleep)
            q->failure = "wrong sleeping partition";
        if (s->work == HullPile || s->work == CompoundPile || s->work == Ragdolls) {
            if (p[1] < 0 || p[1] > 12 || fabs(p[0]) > 25 || fabs(p[2]) > 25) {
                q->escapes++;
                q->failure = "pile escape or floor fall-through";
            }
            if (s->work == HullPile && last) {
                q->final_height = fmax(q->final_height, p[1]);
                q->final_speed = fmax(q->final_speed, sqrt(speed));
                if (tick >= 180 && (q->final_height > 5 || q->final_speed > 2) && !q->escapes)
                    q->failure = "hull outside resting bounds (height > 5 m or speed > 2 m/s)";
            }
        }
        if (s->work == DynamicWall) {
            if (p[1] < 0) {
                q->escapes++;
                q->failure = "floor escape";
            }
            if (p[2] > s->bodies[1].pose.position[2] + s->bodies[1].shapes->half[2]) {
                q->tunnels++;
                q->failure = "tunnel past rear wall";
            }
            /* Ignore gravitational settling when counting momentum transfer. */
            if (!d->is_bullet && sq((double)p[0] - d->pose.position[0]) +
                                     sq((double)p[2] - d->pose.position[2]) > .01)
                displaced++;
        }
        if (s->work == Wall) {
            if (p[0] > -.009)
                q->tunnels++;
            if (p[0] >= -.09 && p[0] <= -.009)
                q->impacts++;
            q->speed = fmax(q->speed, fabs(v->linear[0]));
            if (speed > sq(d->linear[0]) * 1.001)
                q->failure = "impact energy increased";
        }
        if (s->work == Rain) {
            if (o->ob[i].min[1] < 0)
                q->peak_mm = fmax(q->peak_mm, -o->ob[i].min[1] * 1000.0);
            if (o->ob[i].min[1] < -.025 || p[1] > 21)
                q->failure = "rain body crossed floor or escaped";
            if (tick % 10 == 0 && i >= s->commands[1].first &&
                i < s->commands[1].first + s->commands[1].count && p[1] >= 20)
                q->failure = "spawn did not advance";
        }
        if (s->work == IrregularTerrain) {
            if (p[0] < 0 || p[0] >= 128 || p[2] < 0 || p[2] >= 128 || p[1] > 3) {
                q->escapes++;
                q->failure = "irregular terrain escape";
            } else {
                int tunnel;
                double mm = 1000 * irregular_depth(s, d->shapes, v,
                                                   (const double (*)[3])o->ob[i].axis, &tunnel);
                q->peak_mm = fmax(q->peak_mm, mm);
                if (tail)
                    q->tail_mm = fmax(q->tail_mm, mm);
                if (tunnel) {
                    q->tunnels++;
                    q->failure = "center passed below terrain";
                } else if (mm > 50 || (tail && mm > 20))
                    q->failure = "terrain penetration > 50 mm peak or 20 mm tail";
                if ((tick == 1 && p[1] >= d->pose.position[1]) || (last && mm < -50))
                    q->failure = "terrain payload did not land";
            }
        }
        if (s->work == Mixed || s->work == DropMesh) {
            if (tick == 1 && p[1] >= d->pose.position[1])
                q->failure = "mesh payload did not fall";
            if (p[0] < 0 || p[0] >= 128 || p[2] < 0 || p[2] >= 128 || p[1] < 0 || p[1] > 15) {
                q->escapes++;
                q->failure = "terrain escape";
            } else {
                double depth = terrain_depth(s, v, d->shapes);
                if (depth > .25 || p[1] < s->vertices[(unsigned)p[0]][1] - .0625) {
                    q->escapes++;
                    q->failure = "terrain fall-through";
                }
                if (tail) {
                    q->tail_mm = fmax(q->tail_mm, 1000 * depth);
                    if (s->work == DropMesh && depth < -.03 && speed < 1e-4) {
                        if (++o->still[i] >= 60)
                            q->failure = "unsupported stationary body";
                    } else
                        o->still[i] = 0;
                }
            }
        }
        if (s->work == Pyramid || s->work == Stacks || s->work == Heavy || s->work == Sleeping) {
            if (s->work == Stacks && tick == 60)
                for (int k = 0; k < 3; k++)
                    o->previous[i][k] = p[k];
            if (tail) {
                double distance = sqrt(drift);
                if (s->work == Stacks && (o->settled || tick == 60)) {
                    /* As in arena::top_drift, discount initial compression only.
                       Test lateral travel from both spawn and the settled pose. */
                    const double *base = o->previous[i];
                    double initial = hypot(p[0] - d->pose.position[0], p[2] - d->pose.position[2]);
                    double lateral = hypot(p[0] - base[0], p[2] - base[2]);
                    distance = fmax(initial, lateral) + fabs(p[1] - base[1]);
                }
                q->drift = fmax(q->drift, distance);
            }
            q->drop = fmax(q->drop, (double)d->pose.position[1] - p[1]);
        }
    }
    if (s->work == WakeStorm) {
        if (!tick && (q->awake || q->momentum_y != 0))
            q->failure = "wake storm did not start asleep at rest";
        if (tick == 2 && q->awake != n)
            q->failure = "not all bodies awake by tick two";
        if (tick && fabs(q->momentum_y - 2000) > 20)
            q->failure = "Y momentum outside 1% of 2000 kg m/s";
        if (tick) {
            for (unsigned c = 0; c < 1000; c++) {
                if (fabs(chain_mom[c] - 2.0) > 0.1) {
                    q->failure = "per-chain Y momentum outside 5% of 2 kg m/s";
                    break;
                }
            }
            if (tick == 1 && root_vy_sum / 1000.0 <= tail_vy_sum / 1000.0 + 0.01)
                q->failure = "wake storm impulse did not accelerate chain roots";
        }
    }
    if (s->work == JointChain || s->work == ArticulationChain)
        check_chains(o, s, states, q, last);
    if (s->work == SmallScene || s->work == ConvexPolyPile) {
        double mean_drop = dyn_count ? y_drop_sum / dyn_count : 0;
        if (last) {
            if (s->work == SmallScene && mean_drop < 0.05)
                q->failure = "small scene did not settle onto floor";
            if (s->work == ConvexPolyPile && (mean_drop < 0.15 || min_dyn_y > 0.32))
                q->failure = "polygon pile did not land and settle";
        }
        double mm = polygon_peak(s, o->ob, o->polygons);
        q->peak_mm = fmax(q->peak_mm, mm);
        if (tail)
            q->tail_mm = fmax(q->tail_mm, mm);
        if (s->work == SmallScene && q->peak_mm > 10)
            q->failure = "small scene penetration > 10 mm";
        if (s->work == ConvexPolyPile && (q->peak_mm > 100 || q->tail_mm > 50))
            q->failure = "polygon penetration > 100 mm peak or 50 mm tail";
    }
    if (s->work == Stacks && tick == 60)
        o->settled = 1;
    if (s->work == DynamicWall) {
        if (displaced > q->impacts)
            q->impacts = displaced;
        if (last && q->impacts < 20)
            q->failure = "fewer than 20 bricks displaced over 0.1 m";
    }
    if (f->joint_count && (tail || s->work == Ragdolls || s->work == JointChain ||
                           s->work == ArticulationChain))
        joints(s, o->ob, q);
    if (s->work == Tumbler)
        container(o, s, q, tick, last);
    if (s->work == Wall && (q->tunnels || q->impacts != 10000 || q->speed > .1))
        q->failure = "tunnel, missed impact or normal speed > 0.1 m/s";
    if ((s->work == Mixed || s->work == DropMesh) && q->tail_mm > (s->work == Mixed ? 20 : 10))
        q->failure = "terrain penetration limit exceeded";
    if (s->work == Pyramid || s->work == Stacks || s->work == Heavy || s->work == Sleeping) {
        if (s->work == Heavy || tail) {
            double mm = 1000 * max_penetration(o->ob, n, f->dimension);
            q->peak_mm = fmax(q->peak_mm, mm);
            if (tail)
                q->tail_mm = fmax(q->tail_mm, mm);
        }
        if (q->tail_mm > 10)
            q->failure = "tail penetration > 10 mm";
        if (q->drift > .1)
            q->failure = "drift > 0.1 m";
        if (s->work == Heavy && (q->peak_mm > 25 || q->drop > .05))
            q->failure = "heavy stack peak > 25 mm or drop > 50 mm";
    }
}
