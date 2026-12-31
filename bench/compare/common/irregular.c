#include "internal.h"
#include <float.h>

/* Independent double-precision geometry for the nonuniform triangulation. */
typedef struct {
    double x, y, z;
} Point;
typedef struct {
    Point p[3], normal;
} Triangle;
static Point point(const float *p) {
    return (Point){p[0], p[1], p[2]};
}
static Point sub(Point a, Point b) {
    return (Point){a.x - b.x, a.y - b.y, a.z - b.z};
}
static Point along(Point a, Point v, double t) {
    return (Point){a.x + t * v.x, a.y + t * v.y, a.z + t * v.z};
}
static double dot(Point a, Point b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
static double norm2(Point a) {
    return dot(a, a);
}
static Point cross(Point a, Point b) {
    return (Point){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static Triangle triangle(Point a, Point b, Point c) {
    return (Triangle){{a, b, c}, cross(sub(b, a), sub(c, a))};
}
static double clamp(double t) {
    return fmax(0, fmin(t, 1));
}
static double point_edge(Point p, Point a, Point b) {
    Point e = sub(b, a), r = sub(p, a);
    return norm2(along(r, e, -clamp(dot(r, e) / norm2(e))));
}
/* Squared distance. Endpoint minima also cover parallel edges. */
static double edges(Point a, Point b, Point c, Point d) {
    Point u = sub(b, a), v = sub(d, c), w = sub(c, a), n = cross(u, v);
    double det = norm2(n);
    if (det > 1e-24) {
        double t = dot(cross(w, v), n) / det, s = dot(cross(w, u), n) / det;
        if (t >= 0 && t <= 1 && s >= 0 && s <= 1)
            return norm2(sub(along(a, u, t), along(c, v, s)));
    }
    return fmin(fmin(point_edge(a, c, d), point_edge(b, c, d)),
                fmin(point_edge(c, a, b), point_edge(d, a, b)));
}
static int inside(Point p, Triangle t) {
    for (int i = 0; i < 3; i++) {
        Point a = t.p[i], e = sub(t.p[(i + 1) % 3], a);
        if (dot(cross(e, sub(p, a)), t.normal) < -1e-14)
            return 0;
    }
    return 1;
}
static double point_triangle(Point p, Triangle t) {
    if (inside(p, t)) {
        double d = dot(sub(p, t.p[0]), t.normal);
        return d * d / norm2(t.normal);
    }
    double best = DBL_MAX;
    for (int i = 0; i < 3; i++)
        best = fmin(best, point_edge(p, t.p[i], t.p[(i + 1) % 3]));
    return best;
}
static double segment_triangle(Point a, Point b, Triangle t) {
    double da = dot(sub(a, t.p[0]), t.normal), db = dot(sub(b, t.p[0]), t.normal);
    if (da * db <= 0 && da != db && inside(along(a, sub(b, a), da / (da - db)), t))
        return 0;
    double best = fmin(point_triangle(a, t), point_triangle(b, t));
    for (int i = 0; i < 3; i++)
        best = fmin(best, edges(a, b, t.p[i], t.p[(i + 1) % 3]));
    return best;
}
static double projection(const Point *p, unsigned n, Triangle t, Point axis) {
    double len = norm2(axis);
    if (len < 1e-24)
        return DBL_MAX;
    double a = DBL_MAX, b = -DBL_MAX, c = DBL_MAX, d = -DBL_MAX;
    for (unsigned i = 0; i < n; i++) {
        double x = dot(p[i], axis);
        a = fmin(a, x);
        b = fmax(b, x);
    }
    for (int i = 0; i < 3; i++) {
        double x = dot(t.p[i], axis);
        c = fmin(c, x);
        d = fmax(d, x);
    }
    return fmin(b - c, d - a) / sqrt(len);
}
/* Ring edges plus both fans enumerate the complete bipyramid boundary.
   SAT gives the minimum translation for an intersection. For disjoint sets
   the closest pair is vertex/face or edge/edge. */
static double hull_triangle(const Point *p, unsigned n, Triangle t) {
    unsigned ring = n - 2;
    double depth = projection(p, n, t, t.normal), distance2 = DBL_MAX;
    for (unsigned i = 0; i < ring; i++) {
        Point a = p[i], b = p[(i + 1) % ring];
        for (unsigned k = 0; k < 2; k++) {
            Triangle face = triangle(a, b, p[ring + k]);
            depth = fmin(depth, projection(p, n, t, face.normal));
            for (int j = 0; j < 3; j++)
                distance2 = fmin(distance2, point_triangle(t.p[j], face));
        }
        Point end[] = {b, p[ring], p[ring + 1]};
        for (int k = 0; k < 3; k++)
            for (int j = 0; j < 3; j++) {
                Point c = t.p[j], d = t.p[(j + 1) % 3];
                depth = fmin(depth, projection(p, n, t, cross(sub(end[k], a), sub(d, c))));
                distance2 = fmin(distance2, edges(a, end[k], c, d));
            }
    }
    if (depth >= 0)
        return depth;
    for (unsigned i = 0; i < n; i++)
        distance2 = fmin(distance2, point_triangle(p[i], t));
    return -sqrt(distance2);
}
static unsigned cell(const Scene *s, double x, unsigned axis) {
    unsigned lo = 0, hi = 128, stride = axis == 0 ? 1 : 129;
    while (lo + 1 < hi) {
        unsigned mid = (lo + hi) / 2;
        if (s->vertices[mid * stride][axis] <= x)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}
static Triangle mesh_triangle(const Scene *s, unsigned x, unsigned z, unsigned side) {
    const uint32_t *idx = s->indices[2 * (128 * z + x) + side];
    return triangle(point(s->vertices[idx[0]]), point(s->vertices[idx[1]]), point(s->vertices[idx[2]]));
}
double irregular_depth(const Scene *s, const ShapeDesc *g, const State *v, const double axes[3][3],
                       int *tunnel) {
    Point c = point(v->pose.position), y = {axes[1][0], axes[1][1], axes[1][2]};
    unsigned x = cell(s, c.x, 0), z = cell(s, c.z, 2);
    *tunnel = 0;
    for (unsigned side = 0; side < 2; side++) {
        Triangle t = mesh_triangle(s, x, z, side);
        double h = dot(sub(c, t.p[0]), t.normal) / t.normal.y;
        if (inside((Point){c.x, c.y - h, c.z}, t) && h < 0)
            *tunnel = 1;
    }
    Point p[12], a = along(c, y, -g->half[1]), b = along(c, y, g->half[1]);
    double extent = (double)g->half[0] + g->half[1];
    for (unsigned i = 0; i < g->vertex_count; i++) {
        p[i] = c;
        for (int k = 0; k < 3; k++) {
            Point axis = {axes[k][0], axes[k][1], axes[k][2]};
            p[i] = along(p[i], axis, g->vertices[i][k]);
        }
        extent = fmax(extent, sqrt(norm2(point(g->vertices[i]))));
    }
    double best = -DBL_MAX;
    unsigned xmax = cell(s, c.x + extent, 0), zmax = cell(s, c.z + extent, 2);
    for (unsigned j = cell(s, c.z - extent, 2); j <= zmax; j++)
        for (unsigned i = cell(s, c.x - extent, 0); i <= xmax; i++)
            for (unsigned k = 0; k < 2; k++) {
                Triangle t = mesh_triangle(s, i, j, k);
                if (g->kind == ConvexHull)
                    best = fmax(best, hull_triangle(p, g->vertex_count, t));
                else {
                    double d = g->kind == Sphere ? point_triangle(c, t) : segment_triangle(a, b, t);
                    best = fmax(best, g->half[0] - sqrt(d));
                }
            }
    return best;
}
