//! Canonical deterministic digest encoding for 3D shape descriptors and geometry variants.

use super::*;

pub(in crate::world) fn hash_descriptor(h: &mut CanonicalHasher, d: &ShapeDesc3d) -> Res {
    h.push_vec3(d.local_transform.p)?;
    h.push_quat(d.local_transform.q)?;
    for v in [
        d.friction,
        d.restitution,
        d.rolling_resistance,
        d.twist_resistance,
        d.tangent_speed,
        d.density,
    ] {
        h.push_f32(v)?;
    }
    h.push_u32(d.filter.memberships);
    h.push_u32(d.filter.filters);
    h.push_u32(d.is_sensor as u32);
    h.push_u32(d.enable_hit_events as u32 | (u32::from(d.material_id) << 8));
    h.push_u64(d.user_data);
    hash_shape(h, &d.shape)?;
    if d.friction_combine_rule != CoefficientCombineRule::DEFAULT_FRICTION
        || d.restitution_combine_rule != CoefficientCombineRule::DEFAULT_RESTITUTION
    {
        h.push_u32(u32::from_le_bytes(*b"CMBR"));
        h.push_u32(d.friction_combine_rule as u32);
        h.push_u32(d.restitution_combine_rule as u32);
    }
    Ok(())
}

pub(in crate::world) fn hash_shape(h: &mut CanonicalHasher, shape: &Shape3d) -> Res {
    match shape {
        Shape3d::HalfSpace(p) => {
            h.push_u32(9);
            h.push_vec3(p.normal)?;
            h.push_f32(p.offset)?
        }
        Shape3d::TaperedCapsule(c) => {
            h.push_u32(10);
            h.push_vec3(c.a)?;
            h.push_vec3(c.b)?;
            h.push_f32(c.radius_a)?;
            h.push_f32(c.radius_b)?
        }
        Shape3d::TaperedCylinder(c) => {
            h.push_u32(11);
            h.push_f32(c.half_height)?;
            h.push_f32(c.top_radius)?;
            h.push_f32(c.bottom_radius)?;
            h.push_f32(c.convex_radius)?
        }
        Shape3d::OffsetCenterOfMass(o) => {
            h.push_u32(12);
            h.push_vec3(o.offset())?;
            hash_shape(h, o.inner())?
        }
        Shape3d::Empty(e) => {
            h.push_u32(13);
            h.push_vec3(e.center_of_mass)?
        }
        Shape3d::Sphere(v) => {
            h.push_u32(0);
            h.push_vec3(v.center)?;
            h.push_f32(v.radius)?
        }
        Shape3d::Box(v) => {
            h.push_u32(1);
            h.push_vec3(v.half_extents)?
        }
        Shape3d::Cylinder(v) => {
            h.push_u32(2);
            h.push_f32(v.radius)?;
            h.push_f32(v.half_height)?
        }
        Shape3d::Capsule(v) => {
            h.push_u32(3);
            h.push_vec3(v.a)?;
            h.push_vec3(v.b)?;
            h.push_f32(v.radius)?
        }
        Shape3d::ConvexHull(v) => {
            h.push_u32(4);
            h.push_f32(v.radius())?;
            h.push_u64(v.vertices().len() as u64);
            for p in v.vertices() {
                h.push_vec3(*p)?;
            }
        }
        Shape3d::Scaled(v) => {
            h.push_u32(7);
            h.push_vec3(v.scale())?;
            hash_shape(h, v.shape())?;
        }
        Shape3d::Voxels(v) => {
            h.push_u32(8);
            h.push_u32(u32::from(
                v.back_face_mode() == geom::BackFaceMode::CollideWithBackFaces,
            ));
            for n in v.dims() {
                h.push_u32(n);
            }
            h.push_vec3(v.voxel_size())?;
            for &byte in v.occupied() {
                h.push_u32(byte.into());
            }
            let [nx, ny, nz] = v.dims();
            for z in 0..nz {
                for y in 0..ny {
                    for x in 0..nx {
                        h.push_u32(v.cell_material(x, y, z).into());
                    }
                }
            }
        }
        Shape3d::HeightField(v) => {
            h.push_u32(6);
            h.push_u32(u32::from(
                v.back_face_mode() == geom::BackFaceMode::CollideWithBackFaces,
            ));
            h.push_u32(v.rows());
            h.push_u32(v.cols());
            h.push_vec3(v.scale())?;
            for &x in v.samples() {
                h.push_f32(x)?;
            }
            for z in 0..v.rows() - 1 {
                for x in 0..v.cols() - 1 {
                    h.push_u32(v.cell_material(x, z) as u32 | ((v.is_hole(x, z) as u32) << 16));
                }
            }
        }
        Shape3d::TriMesh(v) => {
            h.push_u32(5);
            h.push_u32(u32::from(
                v.back_face_mode() == geom::BackFaceMode::CollideWithBackFaces,
            ));
            h.push_u64(v.ghost_halo().len() as u64);
            for &p in v.ghost_halo().iter().flatten() {
                h.push_vec3(p)?;
            }
            h.push_u64(v.indices().len() as u64);
            for i in 0..v.indices().len() {
                h.push_u32(v.original_subshape_id(i as u32).ok_or(BAD)?);
            }
            h.push_u64(v.vertices().len() as u64);
            for p in v.vertices() {
                h.push_vec3(*p)?;
            }
            h.push_u64(v.indices().len() as u64);
            for i in v.indices().iter().flatten() {
                h.push_u32(*i);
            }
            if !v.triangle_materials().is_empty() {
                h.push_u32(u32::from_le_bytes(*b"MATI"));
                h.push_u64(v.triangle_materials().len() as u64);
                // Dropped degenerate triangles can change the mapping without
                // changing the compact geometry or the material array.
                for index in 0..v.indices().len() {
                    h.push_u32(v.original_subshape_id(index as u32).ok_or(BAD)?);
                }
                for &material in v.triangle_materials() {
                    h.push_u32(u32::from(material));
                }
            }
        }
    }
    Ok(())
}
