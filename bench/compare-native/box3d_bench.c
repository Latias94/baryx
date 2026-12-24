#include "protocol.h"
#include <box3d/box3d.h>
#include <box3d/collision.h>
#include <stdlib.h>
#include <string.h>
#define DIM 3
#define API(x) b3##x
#define JOINT b3SphericalJointDef
#define DEFAULT_JOINT b3DefaultSphericalJointDef
#define CREATE_JOINT b3CreateSphericalJoint
#define MATERIAL baseMaterial
#define LABEL "box3d"
typedef b3Vec3 Vector;
static Vector vec(const float *v) {
    return (Vector){v[0], v[1], v[2]};
}
static b3Quat rotation(const float *v) {
    return (b3Quat){vec(v), v[3]};
}
typedef b3MeshData *MeshStorage;
static void release_mesh(MeshStorage mesh) {
    if (mesh)
        b3DestroyMesh(mesh);
}
static b3ShapeId primitive(b3BodyId id, const b3ShapeDef *def, const ShapeDesc *g, MeshStorage *storage) {
    const float *h = g->half;
    Vector center = vec(g->offset);
    if (g->kind == Box) {
        b3BoxHull box = b3MakeOffsetBoxHull(h[0], h[1], h[2], center);
        return b3CreateHullShape(id, def, &box.base);
    }
    if (g->kind == Sphere) {
        b3Sphere sphere = {center, h[0]};
        return b3CreateSphereShape(id, def, &sphere);
    }
    if (g->kind == Capsule) {
        b3Capsule c = {center, center, h[0]};
        c.center1.y -= h[1];
        c.center2.y += h[1];
        return b3CreateCapsuleShape(id, def, &c);
    }
    b3ShapeId result = b3_nullShapeId;
    Vector *points = malloc(g->vertex_count * sizeof *points);
    if (!points)
        return result;
    for (unsigned i = 0; i < g->vertex_count; i++)
        points[i] = vec(g->vertices[i]);
    if (g->kind == ConvexHull) {
        b3HullData *hull = b3CreateHull(points, (int)g->vertex_count, (int)g->vertex_count);
        if (hull) {
            result = b3CreateHullShape(id, def, hull);
            b3DestroyHull(hull);
        }
    }
    if (g->kind == TriMesh) {
        b3MeshDef m = {.vertices = points,
                       .vertexCount = (int)g->vertex_count,
                       .triangleCount = (int)g->triangle_count,
                       .identifyEdges = true};
        size_t size = g->triangle_count * sizeof *g->indices;
        m.indices = malloc(size);
        if (m.indices) {
            memcpy(m.indices, g->indices, size);
            b3MeshData *mesh = b3CreateMesh(&m, NULL, 0);
            if (mesh) {
                result = b3CreateMeshShape(id, def, mesh, b3Vec3_one);
                *storage = mesh;
            }
            free(m.indices);
        }
    }
    free(points);
    return result;
}
#include "box_driver.h"
