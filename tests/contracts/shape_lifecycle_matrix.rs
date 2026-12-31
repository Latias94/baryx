//! Each row supplies a known point on the upper surface (or a probe through a void).
//! Keep the expected geometry independent of the world's bounds and query implementations.

use crate::DT;
use baryx::d2::{BodyId, DigestMode, PhysicsError, ShapeId};

struct Row<G, V> {
    name: &'static str,
    geometry: G,
    top: V,
    solid: bool,
    dynamic_error: Option<PhysicsError>,
}

impl<G, V> Row<G, V> {
    fn new(name: &'static str, geometry: G, top: V) -> Self {
        Self {
            name,
            geometry,
            top,
            solid: true,
            dynamic_error: None,
        }
    }

    fn static_only(mut self, error: PhysicsError) -> Self {
        self.dynamic_error = Some(error);
        self
    }
}

// Check the published world immediately, before another operation can repair stale state.
macro_rules! checked {
    ($world:ident, $operation:expr) => {{
        let result = $operation;
        $world.validate_invariants().unwrap();
        result.unwrap()
    }};
}

macro_rules! roundtrip {
    ($world:ident, $ty:ty) => {{
        let mut bytes = Vec::new();
        $world.encode_binary_state(&mut bytes).unwrap();
        let mut decoded = <$ty>::new();
        checked!(decoded, decoded.decode_binary_state(&bytes));
        let mut second = Vec::new();
        decoded.encode_binary_state(&mut second).unwrap();
        assert_eq!(second, bytes);
        assert_eq!(
            decoded.state_digest(DigestMode::ExactInternal).unwrap(),
            $world.state_digest(DigestMode::ExactInternal).unwrap()
        );
        decoded
    }};
}

// Both dimensions expose the same hit fields and use the same displacement fractions.
macro_rules! spatial_queries {
    () => {
        fn queries(w: &mut World, body: BodyId, id: ShapeId, top: V, solid: bool) {
            w.sync_queries().unwrap();
            w.validate_invariants().unwrap();
            let origin = top + V::Y * 2.0;
            let ray = w
                .cast_ray(
                    Ray {
                        origin,
                        dir: -V::Y,
                        max_t: 4.0,
                    },
                    Filter::ALL,
                )
                .unwrap();
            let probe = ball(0.125);
            let cast = w
                .cast_shape(&probe, pose(origin), -V::Y * 4.0, Filter::ALL)
                .unwrap();
            let projection = w.project_point(origin, 4.0, Filter::ALL).unwrap();
            let mut hits = Vec::new();
            let expected = if solid { vec![id] } else { vec![] };
            w.overlap_shape(&probe, pose(top + V::Y * 0.0625), Filter::ALL, &mut hits)
                .unwrap();
            assert_eq!(hits, expected, "overlap_shape");
            let extent = V::splat(0.125);
            w.query_aabb(
                Bounds::new(top - extent, top + extent),
                Filter::ALL,
                &mut hits,
            )
            .unwrap();
            assert_eq!(hits, expected, "query_aabb");
            if !solid {
                assert!(ray.is_none(), "cast_ray: {ray:?}");
                assert!(cast.is_none(), "cast_shape: {cast:?}");
                assert!(projection.is_none(), "project_point: {projection:?}");
                return;
            }

            let ray = ray.expect("cast_ray");
            assert_eq!((ray.body_id, ray.shape_id), (body, id));
            assert!(
                !ray.started_inside && (ray.t - 2.0).abs() < 0.001,
                "{ray:?}"
            );
            assert!(
                (ray.point - top).length() < 0.001 && ray.normal.is_finite() && ray.normal.y > 0.99,
                "{ray:?}"
            );

            let cast = cast.expect("cast_shape");
            assert_eq!((cast.body, cast.shape), (body, id));
            assert!((cast.fraction * 4.0 - 1.875).abs() < 0.005, "{cast:?}");
            assert!(
                cast.witness_query.is_finite()
                    && cast.witness_target.is_finite()
                    && cast.separation.is_finite()
                    && cast.contact_normal.is_finite()
                    && cast.contact_normal.y > 0.99
                    && cast.surface_normal.is_finite(),
                "{cast:?}"
            );

            let p = projection.expect("project_point");
            assert_eq!((p.body, p.shape), (body, id));
            assert!(!p.inside && (p.distance - 2.0).abs() < 0.001, "{p:?}");
            assert!(
                (p.point - top).length() < 0.001 && p.normal.is_finite() && p.normal.y > 0.99,
                "{p:?}"
            );
        }
    };
}

macro_rules! lifecycle {
    () => {
        fn replay(w: &mut World) {
            let mut snapshot = Snapshot::default();
            let before = w.state_digest(DigestMode::ExactInternal).unwrap();
            w.capture_snapshot(&mut snapshot);
            w.validate_invariants().unwrap();
            let tick = |w: &mut World| {
                checked!(w, w.step(DT));
                w.state_digest(DigestMode::ExactInternal).unwrap()
            };
            let branch: [_; 3] = std::array::from_fn(|_| tick(w));
            checked!(w, w.restore_snapshot(&snapshot));
            assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
            for expected in branch {
                assert_eq!(tick(w), expected);
            }
        }

        fn teardown(w: &mut World, body: BodyId, mounted: Mounted) {
            let id = mounted.id;
            detach(w, mounted);
            assert_eq!(w.shape_owner(id), None);
            checked!(w, w.destroy_body(body));
            checked!(w, w.step(DT));
            assert_eq!(w.body_count(), 0);
        }

        fn exercise(case: &Case, dynamic: bool) {
            eprintln!("{} dynamic={dynamic}", case.name);
            let mut w = World::new();
            let desc = if dynamic {
                Body::dynamic_at(V::ZERO)
            } else {
                Body::static_at(V::ZERO)
            };
            let body = checked!(w, w.create_body(desc));
            if dynamic && let Some(error) = case.dynamic_error {
                let before = w.state_digest(DigestMode::ExactInternal).unwrap();
                let result = attach(&mut w, body, &case.geometry);
                w.validate_invariants().unwrap();
                assert_eq!(result.err(), Some(error));
                assert_eq!(w.state_digest(DigestMode::ExactInternal).unwrap(), before);
                checked!(w, w.destroy_body(body));
                checked!(w, w.step(DT));
                assert_eq!(w.body_count(), 0);
                return;
            }
            let mounted = checked!(w, attach(&mut w, body, &case.geometry));
            let id = mounted.id;
            assert_eq!(w.shape_owner(id), Some(body));
            queries(&mut w, body, id, case.top, case.solid);
            let moved = V::X * 4.0 + V::Y * 2.0;
            checked!(w, move_body(&mut w, body, moved));
            assert_eq!(w.body_transform(body).unwrap().p, moved);
            edit(&mut w, &mounted, case);
            queries(&mut w, body, id, moved + case.top, case.solid);
            checked!(w, w.set_body_enabled(body, false));
            checked!(w, w.step(DT));
            assert_eq!(w.is_body_enabled(body), Some(false));
            queries(&mut w, body, id, moved + case.top, false);
            checked!(w, w.set_body_enabled(body, true));
            checked!(w, w.step(DT));
            assert_eq!(w.is_body_enabled(body), Some(true));
            if dynamic {
                checked!(w, w.set_body_sleeping(body, true));
                assert_eq!(w.is_body_awake(body), Some(false));
                checked!(w, w.wake_body(body));
                assert_eq!(w.is_body_awake(body), Some(true));
            }
            let pos = w.body_transform(body).unwrap().p;
            queries(&mut w, body, id, pos + case.top, case.solid);
            replay(&mut w);
            let mut restored = roundtrip!(w, World);
            let shift = V::X * 16.0;
            let old = restored.body_transform(body).unwrap().p;
            checked!(restored, restored.shift_origin(shift));
            assert_eq!(restored.body_transform(body).unwrap().p, old - shift);
            checked!(restored, restored.step(DT));
            let pos = restored.body_transform(body).unwrap().p;
            queries(&mut restored, body, id, pos + case.top, case.solid);
            teardown(&mut restored, body, mounted);
        }

        #[test]
        fn static_lifecycle() {
            for case in cases() {
                exercise(&case, false);
            }
        }

        #[test]
        fn dynamic_lifecycle_and_atomic_rejection() {
            for case in cases() {
                exercise(&case, true);
            }
        }
    };
}

macro_rules! impact {
    () => {
        #[test]
        fn bullet_against_static_geometry() {
            for case in cases() {
                eprintln!("{} CCD", case.name);
                let mut w = World::new();
                let body = checked!(w, w.create_body(Body::static_at(V::ZERO)));
                let mounted = checked!(w, attach(&mut w, body, &case.geometry));
                // Free travel is 5 m per tick, through the entire finite target.
                let mut desc = Body::dynamic_at(case.top + V::Y * 1.5);
                desc.is_bullet = true;
                desc.linear_velocity = -V::Y * 300.0;
                let bullet = checked!(w, w.create_body(desc));
                let projectile = checked!(w, w.attach_shape(bullet, ShapeDesc::new(ball(0.125))));
                for tick in 1..=3 {
                    checked!(w, w.step(DT));
                    let p = w.body_transform(bullet).unwrap().p;
                    assert!(p.is_finite());
                    let height = p.y - case.top.y;
                    if case.solid {
                        assert!(
                            (0.1225..=0.15).contains(&height),
                            "tick {tick}, height {height}"
                        );
                    } else {
                        assert!(height < -3.0, "unexpected impact on tick {tick}: {p:?}");
                    }
                }
                checked!(w, w.detach_shape(projectile));
                checked!(w, w.destroy_body(bullet));
                teardown(&mut w, body, mounted);
            }
        }
    };
}

#[cfg(feature = "f64-world")]
macro_rules! large_world {
    () => {
        #[test]
        fn large_coordinates() {
            let base = Wide::X * 50_000.000_25;
            for case in cases() {
                for dynamic in [false, true] {
                    if dynamic && case.dynamic_error.is_some() {
                        continue;
                    }
                    eprintln!("{} f64 dynamic={dynamic}", case.name);
                    let mut w = LargeWorld::new();
                    let desc = if dynamic {
                        Body::dynamic_at(base)
                    } else {
                        Body::static_at(base)
                    };
                    let body = checked!(w, w.create_body(desc));
                    let mounted = checked!(w, attach(&mut w, body, &case.geometry));
                    let check_ray = |w: &mut LargeWorld| {
                        w.sync_queries().unwrap();
                        w.validate_invariants().unwrap();
                        let p = w.body_transform(body).unwrap().p;
                        assert_eq!(p.x, base.x);
                        let top = p.offset(case.top);
                        let hit = w
                            .cast_ray_f64(top + Wide::Y * 2.0, -V::Y, 4.0, Filter::ALL)
                            .unwrap();
                        if case.solid {
                            let hit = hit.expect("large-world ray");
                            assert_eq!((hit.body_id, hit.shape_id), (body, mounted.id));
                            assert!((hit.t - 2.0).abs() < 0.001 && hit.normal.is_finite());
                            assert!(hit.point.sub_to_f32(top).length() < 0.001);
                        } else {
                            assert!(hit.is_none());
                        }
                    };
                    check_ray(&mut w);
                    checked!(w, w.step(DT));
                    let mut restored = roundtrip!(w, LargeWorld);
                    check_ray(&mut restored);
                    detach(&mut restored, mounted);
                    checked!(restored, restored.destroy_body(body));
                    checked!(restored, restored.step(DT));
                    assert_eq!(restored.body_count(), 0);
                }
            }
        }
    };
}

// Exercise both persistence formats while the edited geometry is still live.
macro_rules! fixture_edits {
    () => {
        fn persist_edit(w: &mut World, check: impl Fn(&mut World)) {
            let mut snapshot = Snapshot::default();
            w.capture_snapshot(&mut snapshot);
            let digest = w.state_digest(DigestMode::ExactInternal).unwrap();
            let mut decoded = roundtrip!(w, World);
            check(&mut decoded);
            let mut restored = World::new();
            checked!(restored, restored.restore_snapshot(&snapshot));
            assert_eq!(
                restored.state_digest(DigestMode::ExactInternal).unwrap(),
                digest
            );
            check(&mut restored);
        }

        fn replace(w: &mut World, id: ShapeId, original: &Shape) {
            let body = w.shape_owner(id).unwrap();
            let p = w.body_transform(body).unwrap().p;
            checked!(w, w.replace_shape(id, ball(0.375)));
            queries(w, body, id, p + V::Y * 0.375, true);
            persist_edit(w, |peer| queries(peer, body, id, p + V::Y * 0.375, true));
            checked!(w, w.replace_shape(id, original.clone()));
        }

        fn edit_compound(w: &mut World, id: ShapeId, handle: CompoundHandle) {
            let mut child = ShapeDesc::new(ball(0.25));
            child.local_transform.p = V::X * 2.0;
            let added = checked!(w, w.add_compound_child(handle, child));
            let second = w.compound_child_shape_id(handle, added).unwrap();
            assert_ne!(second, id);
            assert_eq!(w.shape_owner(second), w.shape_owner(id));
            persist_edit(w, |peer| {
                assert_eq!(peer.compound_child_shape_id(handle, added).unwrap(), second);
                assert_eq!(peer.shape_owner(second), peer.shape_owner(id));
            });
            checked!(w, w.remove_compound_child(handle, added));
            assert!(w.compound_child_shape_id(handle, added).is_err());
            assert_eq!(w.shape_owner(second), None);
        }
    };
}

mod planar {
    use super::*;
    use baryx::d2::{
        Aabb2 as Bounds, BodyDesc2d as Body, Box2d, Capsule2d, ChainDesc2d, ChainHandle2d,
        ChainMaterial2d, Circle2d, CompoundHandle2d as CompoundHandle, ConvexPolygon2d,
        MutableCompoundShape2d, QueryFilter2d as Filter, Ray2d as Ray, Rot2, ScaledShape2d,
        Segment2d, Shape2d as Shape, ShapeDesc2d as ShapeDesc, Transform2, Vec2 as V,
        World2d as World, World2dCore, World2dSnapshot as Snapshot, WorldPos2,
    };
    #[cfg(feature = "f64-world")]
    use baryx::d2::{DVec2 as Wide, World2dF64 as LargeWorld};

    enum Geometry {
        Single(Shape),
        Compound,
        Chain,
    }
    type Case = Row<Geometry, V>;

    fn ball(r: f32) -> Shape {
        Shape::Circle(Circle2d::try_new(r).unwrap())
    }

    fn cases() -> Vec<Case> {
        use Geometry::*;
        let block = Shape::Box(Box2d::try_new(V::splat(0.5)).unwrap());
        let polygon = Shape::Polygon(
            ConvexPolygon2d::try_from_points(
                &[
                    V::new(-0.75, -0.5),
                    V::new(0.75, -0.5),
                    V::new(0.5, 0.5),
                    V::new(-0.25, 0.5),
                ],
                0.0,
            )
            .unwrap(),
        );
        let scaled = |x| {
            Shape::Scaled(
                ScaledShape2d::try_new(polygon.clone(), V::new(x, 1.5))
                    .unwrap()
                    .into(),
            )
        };
        let top = V::Y * 0.5;
        vec![
            Case::new("Circle", Single(ball(0.5)), top),
            Case::new(
                "Capsule",
                Single(Shape::Capsule(Capsule2d::try_vertical(0.25, 0.25).unwrap())),
                top,
            ),
            Case::new("Box", Single(block), top),
            Case::new("Polygon", Single(polygon.clone()), top),
            Case::new("Scaled", Single(scaled(2.0)), V::Y * 0.75),
            Case::new("Scaled mirror", Single(scaled(-2.0)), V::Y * 0.75),
            Case::new("MutableCompound", Compound, top),
            Case::new(
                "Segment",
                Single(Shape::Segment(Segment2d::try_new(-V::X, V::X).unwrap())),
                V::ZERO,
            )
            .static_only(PhysicsError::DegenerateShape),
            Case::new("ChainSegment", Chain, V::ZERO).static_only(PhysicsError::DegenerateShape),
        ]
    }

    enum Binding {
        Single,
        Compound(CompoundHandle),
        Chain(ChainHandle2d),
    }
    struct Mounted {
        id: ShapeId,
        binding: Binding,
    }

    fn attach<P: WorldPos2>(
        w: &mut World2dCore<P>,
        body: BodyId,
        geometry: &Geometry,
    ) -> Result<Mounted, PhysicsError> {
        Ok(match geometry {
            Geometry::Single(s) => Mounted {
                id: w.attach_shape(body, ShapeDesc::new(s.clone()))?,
                binding: Binding::Single,
            },
            Geometry::Compound => {
                let mut compound = MutableCompoundShape2d::new();
                let child = compound.add_child(ball(0.5), Transform2::IDENTITY, 1.0)?;
                let handle = w.attach_mutable_compound(body, &compound)?;
                w.validate_invariants().unwrap();
                Mounted {
                    id: w.compound_child_shape_id(handle, child)?,
                    binding: Binding::Compound(handle),
                }
            }
            Geometry::Chain => {
                let chain = ChainDesc2d::open([-V::X * 3.0, -V::X, V::X, V::X * 3.0]);
                let handle = w.attach_chain(body, &chain)?;
                w.validate_invariants().unwrap();
                assert_eq!(handle.segment_count(), 3);
                Mounted {
                    id: handle.shape_at(1).unwrap(),
                    binding: Binding::Chain(handle),
                }
            }
        })
    }

    fn pose(p: V) -> Transform2 {
        Transform2 {
            p,
            q: Rot2::IDENTITY,
        }
    }
    fn move_body(w: &mut World, body: BodyId, p: V) -> Result<(), PhysicsError> {
        w.set_body_transform(body, pose(p))
    }

    fn edit(w: &mut World, mounted: &Mounted, case: &Case) {
        match &mounted.binding {
            Binding::Compound(h) => edit_compound(w, mounted.id, *h),
            Binding::Chain(h) => {
                let mat = ChainMaterial2d {
                    material: 17,
                    ..Default::default()
                };
                checked!(w, w.set_chain_segment_material(h, 1, mat));
                assert_eq!(w.shape(mounted.id).unwrap().material_id, 17);
            }
            Binding::Single => {
                let Geometry::Single(s) = &case.geometry else {
                    panic!("expected single fixture")
                };
                replace(w, mounted.id, s);
            }
        }
    }

    fn detach<P: WorldPos2>(w: &mut World2dCore<P>, mounted: Mounted) {
        if let Binding::Chain(chain) = mounted.binding {
            checked!(w, w.detach_chain(&chain));
            for &id in chain.shapes() {
                assert_eq!(w.shape_owner(id), None);
            }
        } else {
            checked!(w, w.detach_shape(mounted.id));
        }
    }

    fixture_edits!();
    spatial_queries!();
    lifecycle!();
    impact!();
    #[cfg(feature = "f64-world")]
    large_world!();
}

mod spatial {
    use super::*;
    use baryx::d3::{
        Aabb3 as Bounds, BodyDesc3d as Body, Box3d, Capsule3d, CompoundHandle3d as CompoundHandle,
        ConvexHull3d, Cylinder3d, EmptyShape3d, HalfSpace3d, HeightField3d, MutableCompoundShape3d,
        OffsetCenterOfMassShape3d, Quat, QueryFilter3d as Filter, Ray3d as Ray, ScaledShape3d,
        Shape3d as Shape, ShapeDesc3d as ShapeDesc, Sphere3d, TaperedCapsule3d, TaperedCylinder3d,
        Transform3, TriMesh3d, Vec3 as V, VoxelBoundaryHalo3d, VoxelGrid3d, World3d as World,
        World3dCore, World3dSnapshot as Snapshot, WorldPos3,
    };
    #[cfg(feature = "f64-world")]
    use baryx::d3::{DVec3 as Wide, World3dF64 as LargeWorld};

    enum Geometry {
        Single(Shape),
        Compound,
    }
    type Case = Row<Geometry, V>;

    fn ball(r: f32) -> Shape {
        Shape::Sphere(Sphere3d::try_new(r).unwrap())
    }

    fn voxel(name: &'static str, occupied: u8, sealed: bool) -> Case {
        let halo = sealed.then(|| {
            VoxelBoundaryHalo3d::try_from_faces([2; 3], std::array::from_fn(|_| vec![0x0f]))
                .unwrap()
        });
        let grid =
            VoxelGrid3d::try_new_with_boundary_halo([2; 3], V::ONE, vec![occupied], None, halo)
                .unwrap();
        let solid = occupied != 0 && !sealed;
        assert_eq!(grid.is_empty(), occupied == 0);
        assert_eq!(grid.has_exposed_surface(), solid);
        Row {
            name,
            geometry: Geometry::Single(Shape::Voxels(grid.into())),
            top: V::new(0.375, 2.0, 0.625),
            solid,
            dynamic_error: Some(PhysicsError::ConcaveDynamicBody),
        }
    }

    fn cases() -> Vec<Case> {
        use Geometry::*;
        let top = V::Y * 0.5;
        let block = Shape::Box(Box3d::try_new(V::splat(0.5)).unwrap());
        let scaled = |x| {
            Shape::Scaled(
                ScaledShape3d::try_new(block.clone(), V::new(x, 1.5, 0.75))
                    .unwrap()
                    .into(),
            )
        };
        let offset =
            OffsetCenterOfMassShape3d::try_new(block.clone().into(), -V::Y * 0.125).unwrap();
        let hull = ConvexHull3d::try_from_points(
            &[
                V::new(-1.0, -0.5, -1.0),
                V::new(1.0, -0.5, -1.0),
                V::new(0.0, -0.5, 1.0),
                V::new(-1.0, 0.5, -1.0),
                V::new(1.0, 0.5, -1.0),
                V::new(0.0, 0.5, 1.0),
            ],
            0.0,
        )
        .unwrap();
        let mesh =
            TriMesh3d::try_new(vec![V::ZERO, V::Z * 2.0, V::X * 2.0], vec![[0, 1, 2]]).unwrap();
        let field = HeightField3d::try_new(3, 3, V::ONE, vec![0.0; 9], None, None).unwrap();
        let terrain = V::new(0.375, 0.0, 0.625);
        vec![
            Case::new("Sphere", Single(ball(0.5)), top),
            Case::new(
                "Capsule",
                Single(Shape::Capsule(Capsule3d::try_vertical(0.25, 0.25).unwrap())),
                top,
            ),
            Case::new("Box", Single(block.clone()), top),
            Case::new(
                "Cylinder",
                Single(Shape::Cylinder(Cylinder3d::try_new(0.5, 0.5).unwrap())),
                top,
            ),
            Case::new(
                "TaperedCapsule",
                Single(Shape::TaperedCapsule(
                    TaperedCapsule3d::try_vertical(0.25, 0.375, 0.25).unwrap(),
                )),
                top,
            ),
            Case::new(
                "TaperedCylinder",
                Single(Shape::TaperedCylinder(
                    TaperedCylinder3d::try_new(0.5, 0.375, 0.5, 0.0).unwrap(),
                )),
                top,
            ),
            Case::new("ConvexHull", Single(Shape::ConvexHull(hull.into())), top),
            Case::new("MutableCompound", Compound, top),
            Case::new("Scaled", Single(scaled(2.0)), V::Y * 0.75),
            Case::new("Scaled mirror", Single(scaled(-2.0)), V::Y * 0.75),
            Case::new(
                "OffsetCenterOfMass",
                Single(Shape::OffsetCenterOfMass(offset.into())),
                top,
            ),
            Row {
                name: "Empty",
                geometry: Single(Shape::Empty(EmptyShape3d::default())),
                top: V::ZERO,
                solid: false,
                dynamic_error: None,
            },
            Case::new("TriMesh", Single(Shape::TriMesh(mesh.into())), terrain)
                .static_only(PhysicsError::ConcaveDynamicBody),
            Case::new(
                "HeightField",
                Single(Shape::HeightField(field.into())),
                terrain,
            )
            .static_only(PhysicsError::ConcaveDynamicBody),
            voxel("Voxels occupied", 0xff, false),
            voxel("Voxels all air", 0, false),
            voxel("Voxels halo sealed", 0xff, true),
            Case::new(
                "HalfSpace",
                Single(Shape::HalfSpace(HalfSpace3d::try_new(V::Y, 0.0).unwrap())),
                V::ZERO,
            )
            .static_only(PhysicsError::InvalidParameter),
        ]
    }

    struct Mounted {
        id: ShapeId,
        compound: Option<CompoundHandle>,
    }

    fn attach<P: WorldPos3>(
        w: &mut World3dCore<P>,
        body: BodyId,
        geometry: &Geometry,
    ) -> Result<Mounted, PhysicsError> {
        Ok(match geometry {
            Geometry::Single(s) => Mounted {
                id: w.attach_shape(body, ShapeDesc::new(s.clone()))?,
                compound: None,
            },
            Geometry::Compound => {
                let mut compound = MutableCompoundShape3d::new();
                let child = compound.add_child(ball(0.5), Transform3::IDENTITY, 1.0)?;
                let handle = w.attach_mutable_compound(body, &compound)?;
                w.validate_invariants().unwrap();
                Mounted {
                    id: w.compound_child_shape_id(handle, child)?,
                    compound: Some(handle),
                }
            }
        })
    }

    fn pose(p: V) -> Transform3 {
        Transform3 {
            p,
            q: Quat::IDENTITY,
        }
    }
    fn move_body(w: &mut World, body: BodyId, p: V) -> Result<(), PhysicsError> {
        w.set_body_transform(body, p, Quat::IDENTITY)
    }

    fn edit(w: &mut World, mounted: &Mounted, case: &Case) {
        let id = mounted.id;
        let Geometry::Single(s) = &case.geometry else {
            return edit_compound(w, id, mounted.compound.unwrap());
        };
        replace(w, id, s);
        match s {
            Shape::Voxels(grid) => {
                let original = grid.is_solid(0, 1, 0);
                for value in [!original, original] {
                    checked!(w, w.modify_voxel_cells(id, &[([0, 1, 0], value)]));
                    let check = |w: &mut World| {
                        let Shape::Voxels(updated) = &w.shape(id).unwrap().shape else {
                            panic!("lost voxel grid")
                        };
                        assert_eq!(updated.is_solid(0, 1, 0), value);
                    };
                    check(w);
                    if value != original {
                        persist_edit(w, check);
                    }
                }
            }
            Shape::HeightField(_) => {
                for value in [0.25, 0.0] {
                    checked!(w, w.modify_heightfield_samples(id, 0, 0, 1, 1, &[value]));
                    let check = |w: &mut World| {
                        let Shape::HeightField(updated) = &w.shape(id).unwrap().shape else {
                            panic!("lost height field")
                        };
                        assert_eq!(updated.samples()[0], value);
                    };
                    check(w);
                    if value != 0.0 {
                        persist_edit(w, check);
                    }
                }
            }
            _ => {}
        }
    }

    fn detach<P: WorldPos3>(w: &mut World3dCore<P>, mounted: Mounted) {
        checked!(w, w.detach_shape(mounted.id));
    }

    fixture_edits!();
    spatial_queries!();
    lifecycle!();
    impact!();
    #[cfg(feature = "f64-world")]
    large_world!();
}
