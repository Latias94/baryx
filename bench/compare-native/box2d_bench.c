#include "protocol.h"
#include <box2d/box2d.h>
#define DIM 2
#define API(x) b2##x
#define JOINT b2RevoluteJointDef
#define DEFAULT_JOINT b2DefaultRevoluteJointDef
#define CREATE_JOINT b2CreateRevoluteJoint
#define MATERIAL material
#define LABEL "box2d"
typedef b2Vec2 Vector;
static Vector vec(const float *v) {
    return (Vector){v[0], v[1]};
}
static b2Rot rotation(const float *v) {
    return (b2Rot){v[0], v[1]};
}
typedef void *MeshStorage;
static void release_mesh(MeshStorage mesh) {
    (void)mesh;
}
static b2ShapeId primitive(b2BodyId id, const b2ShapeDef *def, const ShapeDesc *g, MeshStorage *storage) {
    (void)storage;
    const float *h = g->half;
    Vector center = vec(g->offset);
    if (g->kind == Box) {
        b2Polygon p = b2MakeOffsetBox(h[0], h[1], center, (b2Rot){1, 0});
        return b2CreatePolygonShape(id, def, &p);
    }
    if (g->kind == Sphere) {
        b2Circle c = {center, h[0]};
        return b2CreateCircleShape(id, def, &c);
    }
    if (g->kind == Capsule) {
        b2Capsule c = {center, center, h[0]};
        c.center1.y -= h[1];
        c.center2.y += h[1];
        return b2CreateCapsuleShape(id, def, &c);
    }
    return b2_nullShapeId;
}
#include "box_driver.h"
