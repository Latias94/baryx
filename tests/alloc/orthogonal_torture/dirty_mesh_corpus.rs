//! Pathological buildings, terrain, machines, and optional real-world triangle soups.

use std::{fs, path::PathBuf, sync::Arc};

use baryx::character::{CharacterSettings3d, CharacterVirtual3d, UpdateSettings};
use baryx::core::solver_sets::SolverConfig;
use baryx::d3::{
    BackFaceMode, BodyDesc3d, BodyPose3d, Box3d, Capsule3d, CommandBuffer3d, ConvexHull3d,
    CookedMeshBlob, Cylinder3d, DigestMode, Quat, QueryFilter3d, Ray3d, Shape3d, ShapeDesc3d,
    Sphere3d, TriMesh3d, Vec3, World3d, WorldPos3,
};
use baryx::foundation::simd::SimdMode;
use baryx::math::{DVec3, max_f64, sqrt_f64};

use super::{DT, GRAVITY_3D, SplitMix64};

type Soup = (Vec<Vec3>, Vec<[u32; 3]>);

fn point(mut words: std::str::SplitWhitespace<'_>) -> Option<Vec3> {
    let mut coord = || words.next()?.parse().ok();
    let p = Vec3::new(coord()?, coord()?, coord()?);
    p.is_finite().then_some(p)
}

fn obj_index(token: &str, slots: &[Option<u32>]) -> Option<u32> {
    let mut fields = token.split('/');
    let index = fields.next()?.parse::<i64>().ok()?;
    // Texture and normal indices have their own namespaces. Only positions enter the soup.
    let valid = |s: &str| s.parse::<i64>().is_ok_and(|i| i != 0);
    match (fields.next(), fields.next(), fields.next()) {
        (None, None, None) => {}
        (Some(t), None, None) if valid(t) => {}
        (Some(t), Some(n), None) if (t.is_empty() || valid(t)) && valid(n) => {}
        _ => return None,
    }
    let i = if index < 0 {
        i64::try_from(slots.len()).ok()?.checked_add(index)?
    } else {
        index - 1
    };
    *slots.get(usize::try_from(i).ok()?)?
}

fn parse_obj(bytes: &[u8]) -> Soup {
    let mut soup = Soup::default();
    // Retain the ordinal of a malformed vertex so subsequent faces cannot silently shift.
    let mut slots = Vec::new();
    for line in String::from_utf8_lossy(bytes).lines() {
        let mut words = line
            .split_once('#')
            .map_or(line, |(s, _)| s)
            .split_whitespace();
        match words.next() {
            Some("v") => slots.push(point(words).and_then(|p| {
                let id = u32::try_from(soup.0.len()).ok()?;
                soup.0.push(p);
                Some(id)
            })),
            Some("f") => {
                // Validate the entire polygon before emitting even its first triangle.
                let face: Option<Vec<_>> = words.map(|s| obj_index(s, &slots)).collect();
                if let Some(face) = face
                    && let Some((&a, rest)) = face.split_first()
                {
                    soup.1
                        .extend(rest.windows(2).map(|pair| [a, pair[0], pair[1]]));
                }
            }
            _ => {}
        }
    }
    soup
}

fn triangle(soup: &mut Soup, points: [Vec3; 3]) {
    if let Ok(i) = u32::try_from(soup.0.len())
        && i <= u32::MAX - 2
        && points.iter().all(|p| p.is_finite())
    {
        soup.0.extend(points);
        soup.1.push([i, i + 1, i + 2]);
    }
}

fn parse_stl(bytes: &[u8]) -> Soup {
    let mut soup = Soup::default();
    // Even a binary header may begin with "solid". Never allocate from an untrusted count.
    if let Some((header, records)) = bytes.split_at_checked(84)
        && let Ok(count) = header[80..].try_into()
        && (u32::from_le_bytes(count) as usize).checked_mul(50) == Some(records.len())
    {
        for record in records.as_chunks::<50>().0 {
            let coord =
                |i| f32::from_le_bytes([record[i], record[i + 1], record[i + 2], record[i + 3]]);
            triangle(
                &mut soup,
                [12, 24, 36].map(|i| Vec3::new(coord(i), coord(i + 4), coord(i + 8))),
            );
        }
    } else {
        let mut in_facet = false;
        let mut facet = Vec::with_capacity(4);
        for line in String::from_utf8_lossy(bytes).lines() {
            let mut words = line.split_whitespace();
            match words.next() {
                Some("facet") => {
                    in_facet = true;
                    facet.clear();
                }
                Some("vertex") if in_facet => {
                    facet.push(point(words));
                }
                Some("endfacet") => {
                    if in_facet && let [Some(a), Some(b), Some(c)] = facet[..] {
                        triangle(&mut soup, [a, b, c]);
                    }
                    in_facet = false;
                    facet.clear();
                }
                Some("solid" | "endsolid") => {
                    in_facet = false;
                    facet.clear();
                }
                _ => {}
            }
        }
    }
    soup
}

fn compact_referenced(soup: &mut Soup) {
    let mut remap = vec![u32::MAX; soup.0.len()];
    let mut vertices = Vec::new();
    let mut faces = Vec::with_capacity(soup.1.len());
    for &[a, b, c] in &soup.1 {
        if ![a, b, c].into_iter().all(|i| (i as usize) < soup.0.len()) {
            continue;
        }
        let mut tri = [0u32; 3];
        for (dst, idx) in tri.iter_mut().zip([a, b, c]) {
            let slot = &mut remap[idx as usize];
            if *slot == u32::MAX {
                *slot = vertices.len() as u32;
                vertices.push(soup.0[idx as usize]);
            }
            *dst = *slot;
        }
        faces.push(tri);
    }
    soup.0 = vertices;
    soup.1 = faces;
}

#[test]
fn dirty_mesh_formats_preserve_indices_and_reject_partial_faces() {
    let _guard = crate::MEASURE.lock().unwrap();
    let obj = b"# split corners
v 0 0 0
v 1 0 0
v NaN 1 0
v 1 1 0
v 0 1 0
v -1 0 0

f 1 2/1 4//1 -2/1/1 -1 # fan
f 1 2 4 5
f 1 2 4 7
f 0 2 4
f 1 3 4
f 1 2 4//x
f -9223372036854775808 1 2";
    let (v, f) = parse_obj(obj);
    assert_eq!(v.len(), 5);
    assert_eq!(f, [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 1, 2], [0, 2, 3]]);
    for scale in [f32::MIN_POSITIVE, f32::MAX] {
        let mut points = [-Vec3::X * scale, Vec3::X * scale, Vec3::Y * scale];
        normalize(&mut points);
        assert_eq!(
            points,
            [
                Vec3::new(-2.0, -1.0, 0.0),
                Vec3::new(2.0, -1.0, 0.0),
                Vec3::Y
            ]
        );
    }
    let ascii = b"solid a
facet normal 0 0 1
outer loop
vertex nan 0 0
vertex 0 1 0
endloop
endfacet
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
vertex 1 1 0
endloop
endfacet
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
facet normal 0 0 1
outer loop
vertex 2 0 0
vertex 3 0 0
vertex 2 1 0
endsolid";
    let expected = (vec![Vec3::ZERO, Vec3::X, Vec3::Y], vec![[0, 1, 2]]);
    assert_eq!(parse_stl(ascii), expected);
    // Unreferenced extreme vertices must not collapse valid referenced geometry.
    let mut with_outlier = parse_obj(
        b"v 1e30 0 0
v 0 0 0
v 1 0 0
v 0 1 0
f 2 3 4",
    );
    compact_referenced(&mut with_outlier);
    normalize(&mut with_outlier.0);
    assert_eq!(with_outlier.0.len(), 3);
    assert!(TriMesh3d::try_new(with_outlier.0, with_outlier.1).is_ok());
    // SplitMix64::range must be 32/64-bit platform-independent.
    let mut rng = SplitMix64(0xdec0_de01);
    assert_eq!(
        [rng.range(768), rng.range(768), rng.range(768)],
        [446, 334, 545]
    );
    let mut binary = [0; 134];
    binary[..5].copy_from_slice(b"solid");
    binary[80] = 1;
    binary[108..112].copy_from_slice(&1f32.to_le_bytes());
    binary[124..128].copy_from_slice(&1f32.to_le_bytes());
    assert_eq!(parse_stl(&binary), expected);
    for n in 0..binary.len() {
        assert!(parse_stl(&binary[..n]).1.is_empty());
    }
    binary[80..84].fill(255);
    assert!(parse_stl(&binary).1.is_empty());
}

// Each panel owns its corners, including exact duplicates at UV seams.
fn panel(soup: &mut Soup, corners: [Vec3; 4]) {
    let i = soup.0.len() as u32;
    soup.0.extend(corners);
    soup.1.extend([[i, i + 1, i + 2], [i, i + 2, i + 3]]);
}

fn rect(soup: &mut Soup, p: Vec3, u: Vec3, v: Vec3) {
    panel(soup, [p, p + u, p + u + v, p + v]);
}

fn stairwell() -> Soup {
    let mut soup = Soup::default();
    // Two revolutions around an open square shaft, eight risers per flight.
    for flight in 0..8 {
        let run = [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z][flight % 4];
        let inward = run.cross(Vec3::Y);
        let start = run * -1.5 - inward * 2.5 + Vec3::Y * flight as f32;
        let tread = run * 0.375;
        let rise = Vec3::Y * 0.125;
        for i in 0..8 {
            let p = start + (tread + rise) * i as f32;
            rect(&mut soup, p, inward, rise);
            if i % 3 == 1 {
                rect(&mut soup, p + rise, tread, inward);
            } else {
                rect(&mut soup, p + rise, inward, tread);
            }
            rect(&mut soup, p + inward, tread, rise);
            for gap in [0.0, 0.006] {
                rect(&mut soup, p - inward * gap, tread, Vec3::Y * 1.5);
            }
            triangle(
                &mut soup,
                [p, p + tread, p + tread * 0.6 + inward * 0.00003],
            );
        }
        // Four landing edges terminate partway along the undivided final tread.
        let landing = start + run * 3.0 + Vec3::Y;
        for j in 0..4 {
            rect(
                &mut soup,
                landing + inward * (0.25 * j as f32),
                inward * 0.25,
                run,
            );
        }
    }
    soup
}

fn ridge() -> Soup {
    let mut soup = Soup::default();
    // Two fractured slopes separated by a slot, joined only by hairline bridges.
    let mut rng = SplitMix64(0x51de_5a17);
    for sign in [-1.0, 1.0] {
        let mut prev = Vec::new();
        for row in 0..=9 {
            let z = sign * (0.125 + row as f32 * 0.25);
            let line: Vec<_> = (-12..=12)
                .map(|col| {
                    let x = col as f32 * 0.25;
                    let y = 1.5 - x.abs() * 0.6 + rng.f32_range(-0.11, 0.11);
                    Vec3::new(x, y, z)
                })
                .collect();
            for (a, b) in prev.windows(2).zip(line.windows(2)) {
                panel(&mut soup, [a[0], b[0], b[1], a[1]]);
            }
            prev = line;
        }
    }
    for i in -6..=6 {
        let x = i as f32 * 0.375;
        let p = Vec3::new(x, 1.5 - x.abs() * 0.6, -1.0);
        rect(&mut soup, p, Vec3::Z * 2.0, Vec3::X * 0.00004);
        triangle(&mut soup, [p, p + Vec3::Z, p + Vec3::Z * 2.0]);
    }
    soup
}

fn cage() -> Soup {
    let mut soup = Soup::default();
    for radius in [1.0, 1.5, 2.0] {
        for side in [Vec3::X, Vec3::Z, -Vec3::X, -Vec3::Z] {
            let along = side.cross(Vec3::Y);
            let corner = (side - along) * radius;
            // Slotted nested shells with open tops and recessed channels at their feet.
            for i in 0..8 {
                let p = corner + along * (i as f32 * radius * 0.25);
                let lip = along * (radius * 0.15);
                rect(&mut soup, p, lip, Vec3::Y * 2.0);
                rect(&mut soup, p, lip, -side * 0.3);
                rect(&mut soup, p - side * 0.3, lip, Vec3::Y * 0.4);
            }
            for y in [0.5, 1.5] {
                rect(
                    &mut soup,
                    corner + Vec3::Y * y,
                    along * (2.0 * radius),
                    Vec3::Y * 0.12,
                );
            }
        }
    }
    // All four fins on each cross-rib share the same indexed central edge.
    for x in [-0.5, 0.0, 0.5] {
        let p = Vec3::new(x, 0.7, -1.0);
        let i = soup.0.len() as u32;
        soup.0.extend([p, p + Vec3::Z * 2.0]);
        for fin in [Vec3::X, -Vec3::X, Vec3::Y, -Vec3::Y] {
            let j = soup.0.len() as u32;
            let q = p + fin * 0.24;
            soup.0.extend([q, q + Vec3::Z * 2.0]);
            soup.1.extend([[i, i + 1, j], [j, i + 1, j + 1]]);
        }
    }
    soup
}

#[cfg(feature = "vhacd")]
fn check_decomposition((vertices, indices): &Soup, builtin: bool) {
    use FillMode::{FloodFill, RaycastParity, SurfaceOnly};
    use baryx::vhacd::{CookedCompoundBlob, FillMode, VhacdParams, decompose_mesh};
    let modes: &[_] = if builtin {
        &[FloodFill, SurfaceOnly, RaycastParity]
    } else {
        &[FloodFill]
    };
    for &fill_mode in modes {
        let params = VhacdParams {
            resolution: 20,
            max_voxels: 8192,
            max_convex_hulls: 6,
            max_recursion_depth: 4,
            fill_mode,
            ..Default::default()
        };
        let result = decompose_mesh(vertices, indices, &params);
        if !builtin && let Err(err) = result {
            eprintln!("VHACD rejected external geometry: {err:?}");
            continue;
        }
        let output = result.unwrap_or_else(|e| panic!("{fill_mode:?}: {e:?}"));
        assert!((1..=6).contains(&output.hulls.len()));
        for hull in &output.hulls {
            assert!(hull.vertices().len() >= 4 && hull.faces().len() >= 4);
            assert!(hull.vertices().iter().all(|v| v.is_finite()));
            assert!(
                hull.planes()
                    .iter()
                    .all(|p| p.normal.is_finite() && p.offset.is_finite())
            );
        }
        let blob = CookedCompoundBlob::encode(&output).unwrap();
        let decoded = blob.decode().unwrap();
        assert_eq!(decoded.hulls.len(), output.hulls.len());
        assert_eq!(CookedCompoundBlob::encode(&decoded).unwrap(), blob);
    }
}

fn cook(soup: Soup, builtin: bool) -> Arc<TriMesh3d> {
    if builtin {
        assert!((300..=1500).contains(&soup.1.len()));
    }
    #[cfg(feature = "vhacd")]
    if builtin || soup.1.len() <= 15_000 {
        check_decomposition(&soup, builtin);
    }
    let mesh = TriMesh3d::try_new(soup.0, soup.1).unwrap();
    let blob = CookedMeshBlob::cook(&mesh);
    let loaded = CookedMeshBlob::load_bytes(blob.to_bytes()).unwrap();
    assert_eq!(loaded.vertices(), mesh.vertices());
    assert_eq!(loaded.indices(), mesh.indices());
    assert_eq!(loaded.back_face_mode(), BackFaceMode::CollideWithBackFaces);
    for tri in 0..mesh.indices().len() {
        let tri = u32::try_from(tri).unwrap();
        assert_eq!(
            loaded.original_subshape_id(tri),
            mesh.original_subshape_id(tri),
            "CookedMeshBlob roundtrip lost original_subshape_id at triangle {tri}"
        );
    }
    if builtin {
        for mode in [
            BackFaceMode::CollideWithBackFaces,
            BackFaceMode::IgnoreBackFaces,
        ] {
            let original = mesh.with_back_face_mode(mode);
            let other = blob.load_with_back_face_mode(mode).unwrap();
            assert_eq!(original.back_face_mode(), mode);
            assert_eq!(other.back_face_mode(), mode);
            assert_eq!(other.vertices(), original.vertices());
            assert_eq!(other.indices(), original.indices());
        }
    }
    Arc::new(loaded)
}

fn corners(mesh: &TriMesh3d, face: [u32; 3]) -> [DVec3; 3] {
    face.map(|i| mesh.vertices()[i as usize].to_dvec3())
}

// Signed Möller–Trumbore, independent of the BVH's sheared coordinate test.
fn ray_face(origin: DVec3, dir: DVec3, [a, b, c]: [DVec3; 3], cull: bool) -> Option<f64> {
    let (ab, ac, offset) = (b - a, c - a, origin - a);
    let p = dir.cross(ac);
    let det = ab.dot(p);
    if det == 0.0 || (cull && det < 0.0) {
        return None;
    }
    let q = offset.cross(ab);
    let u = offset.dot(p) / det;
    let v = dir.dot(q) / det;
    let t = ac.dot(q) / det;
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && t >= 0.0).then_some(t)
}

fn vec_bits(v: Vec3) -> [u32; 3] {
    [v.x, v.y, v.z].map(f32::to_bits)
}

fn check_rays(mesh: &TriMesh3d, scalar: &World3d, wide: &World3d, builtin: bool) {
    let mut rng = SplitMix64(0xdec0_de01);
    let mut hits = 0;
    let bounds = mesh.local_bounds();
    let center = (bounds.min + bounds.max) * 0.5;
    let span = (bounds.max - bounds.min).length();
    for i in 0..128 {
        // Aim through triangle interiors as well as empty space, even on sparse sheets.
        let [a, b, c] = corners(mesh, mesh.indices()[rng.range(mesh.indices().len())]);
        let target = if i % 4 == 0 {
            let mut jitter = || rng.f32_range(-0.65, 0.65) * span;
            center + Vec3::new(jitter(), jitter(), jitter())
        } else {
            Vec3::from_dvec3((a + b + c) * (1.0 / 3.0))
        };
        let mut component = || rng.f32_range(-1.0, 1.0);
        let dir = Vec3::new(component(), component(), component()).normalize_or_zero();
        let ray = Ray3d {
            origin: target - dir * span,
            dir,
            max_t: 2.0 * span,
        };
        let cull = builtin && i % 3 == 0;
        let mut filter = QueryFilter3d::ALL;
        if cull {
            filter.back_face_mode = BackFaceMode::IgnoreBackFaces;
        }
        let cast = |world: &World3d| {
            world.cast_ray(ray, filter).unwrap().map(|h| {
                assert!(h.point.is_finite() && h.normal.is_finite() && !(cull && h.back_face));
                (
                    h.t.to_bits(),
                    vec_bits(h.point),
                    vec_bits(h.normal),
                    h.subshape_id,
                    h.back_face,
                    h.started_inside,
                    h.body_id,
                    h.shape_id,
                    h.material,
                    h.user_data,
                )
            })
        };
        let hit = cast(scalar);
        assert_eq!(hit, cast(wide), "ray {i}: {ray:?}");
        let origin = ray.origin.to_dvec3();
        let dir = dir.to_dvec3();
        let mut best: Option<(f64, usize)> = None;
        let mut second_t = f64::INFINITY;
        for (tri_idx, &face) in mesh.indices().iter().enumerate() {
            if let Some(t) = ray_face(origin, dir, corners(mesh, face), cull)
                && t <= ray.max_t as f64
            {
                match best {
                    None => best = Some((t, tri_idx)),
                    Some((bt, _)) if t < bt => {
                        second_t = bt;
                        best = Some((t, tri_idx));
                    }
                    Some(_) if t < second_t => second_t = t,
                    _ => {}
                }
            }
        }
        let expected = best.map(|(t, _)| t);
        let actual = hit.map(|h| f64::from_bits(h.0));
        assert_eq!(
            actual.is_some(),
            expected.is_some(),
            "ray {i}: {ray:?}, BVH {actual:?}, oracle {expected:?}"
        );
        if let (Some(h), Some((reference, tri_idx))) = (hit, best) {
            let t = f64::from_bits(h.0);
            assert!(
                (t - reference).abs() <= 1e-4,
                "ray {i}: {ray:?}, BVH {t}, oracle {reference}"
            );
            if second_t - reference > 1e-3 {
                assert_eq!(
                    Some(h.3),
                    mesh.original_subshape_id(u32::try_from(tri_idx).unwrap()),
                    "ray {i}: subshape_id mismatch on unique nearest triangle {tri_idx}"
                );
            }
            hits += 1;
        }
    }
    assert!(
        hits > 0 && hits < 128,
        "expected both hits and misses, got {hits} hits"
    );
}

// First entry of a ray into a ball, also used in the plane normal to an edge.
fn ball_entry(p: DVec3, d: DVec3, radius: f64) -> Option<f64> {
    let a = d.dot(d);
    let b = p.dot(d);
    let disc = b * b - a * (p.dot(p) - radius * radius);
    if a == 0.0 || disc < 0.0 {
        return None;
    }
    Some((-b - sqrt_f64(disc)) / a)
}

// For downward axial travel starting above the entire mesh, the lower spherical cap
// arrives first. Ray-test each radius-offset face, finite edge cylinder and vertex ball.
fn downward_toi(mesh: &TriMesh3d, origin: DVec3, d: DVec3, radius: f64) -> Option<f64> {
    let mut best = f64::INFINITY;
    let mut record = |t: f64| {
        if (0.0..=1.0).contains(&t) && t < best {
            best = t;
        }
    };
    for &face in mesh.indices() {
        let tri @ [a, b, c] = corners(mesh, face);
        let n = (b - a).cross(c - a);
        if n.y != 0.0 {
            let offset = n * (radius * n.y.signum() / sqrt_f64(n.dot(n)));
            if let Some(t) = ray_face(origin - offset, d, tri, false) {
                record(t);
            }
        }
        for (start, end) in [(a, b), (b, c), (c, a)] {
            let p = origin - start;
            if let Some(t) = ball_entry(p, d, radius) {
                record(t);
            }
            let edge = end - start;
            let project = |v: DVec3| v - edge * (v.dot(edge) / edge.dot(edge));
            if let Some(t) = ball_entry(project(p), project(d), radius)
                && (0.0..=edge.dot(edge)).contains(&(p + d * t).dot(edge))
            {
                record(t);
            }
        }
    }
    best.is_finite().then_some(best)
}

fn check_sweeps(mesh: &TriMesh3d, scalar: &World3d, wide: &World3d, builtin: bool) {
    let half = 0.25;
    let radius = 0.125;
    let capsule = Shape3d::Capsule(Capsule3d::try_vertical(half, radius).unwrap());
    let mut rng = SplitMix64(0xf17e_1e55);
    let bounds = mesh.local_bounds();
    let disp = Vec3::Y * (bounds.min.y - bounds.max.y - 2.0);
    let mut hits = 0;
    // Keep a guaranteed miss beyond each side even on a continuous ridge.
    for i in 0..34 {
        let mut start = Vec3::new(
            rng.f32_range(bounds.min.x - 0.25, bounds.max.x + 0.25),
            bounds.max.y + 1.0,
            rng.f32_range(bounds.min.z - 0.25, bounds.max.z + 0.25),
        );
        if i == 32 {
            start.x = bounds.min.x - radius - 0.01;
        } else if i == 33 {
            start.x = bounds.max.x + radius + 0.01;
        }
        let pose = BodyPose3d::new(start, Quat::IDENTITY);
        let cast = |world: &World3d| {
            world
                .cast_shape(&capsule, pose, disp, QueryFilter3d::ALL)
                .unwrap()
                .map(|h| {
                    (
                        h.fraction.to_bits(),
                        h.precise_fraction.to_bits(),
                        h.separation.to_bits(),
                        [
                            h.witness_query,
                            h.witness_target,
                            h.contact_normal,
                            h.surface_normal,
                        ]
                        .map(vec_bits),
                        h.subshape,
                        h.feature,
                        h.status,
                        h.back_face,
                        h.body,
                        h.shape,
                        h.material,
                    )
                })
        };
        let hit = cast(scalar);
        assert_eq!(hit, cast(wide), "sweep {i} at {start:?}");
        if i >= 32 {
            assert!(hit.is_none(), "impact outside the mesh bounds");
        }
        // Arbitrary external soups may be sparse or open. Keep bit parity on
        // every cast and use the independent TOI oracle on the built-in terrain.
        if !builtin {
            continue;
        }
        let expected = downward_toi(
            mesh,
            (start - Vec3::Y * half).to_dvec3(),
            disp.to_dvec3(),
            radius as f64,
        );
        let actual = hit.map(|h| f32::from_bits(h.0) as f64);
        assert_eq!(
            actual.is_some(),
            expected.is_some(),
            "sweep {i} at {start:?}, BVH {actual:?}, oracle {expected:?}"
        );
        if let (Some(t), Some(reference)) = (actual, expected) {
            assert!(
                (t - reference).abs() <= 1e-4,
                "sweep {i} at {start:?}, BVH {t}, oracle {reference}"
            );
            hits += 1;
        }
    }
    if builtin {
        assert!(
            hits > 0 && hits <= 32,
            "expected both hits and misses, got {hits} hits"
        );
    }
}

fn mount(mesh: &Arc<TriMesh3d>, simd_mode: SimdMode) -> (World3d, baryx::d3::BodyId) {
    let mut world = World3d::try_with_config(
        GRAVITY_3D,
        SolverConfig {
            simd_mode,
            enable_sleeping: false,
            ..Default::default()
        },
    )
    .unwrap();
    let id = world
        .create_body(BodyDesc3d::static_at(Vec3::ZERO))
        .unwrap();
    world
        .attach_shape(id, ShapeDesc3d::new(Shape3d::TriMesh(mesh.clone())))
        .unwrap();
    world.sync_queries().unwrap();
    (world, id)
}

fn simulate(
    mut world: World3d,
    mesh_body: baryx::d3::BodyId,
    mesh: &TriMesh3d,
    walk: Option<(Vec3, Vec3)>,
) -> Vec<([u8; 32], [u32; 3])> {
    let hull = ConvexHull3d::try_from_points(
        &[
            Vec3::new(-0.16, -0.1, -0.12),
            Vec3::new(0.16, -0.1, -0.12),
            Vec3::new(0.0, -0.1, 0.16),
            Vec3::Y * 0.2,
        ],
        0.0,
    )
    .unwrap();
    let shapes = [
        Shape3d::Sphere(Sphere3d::try_new(0.14).unwrap()),
        Shape3d::Box(Box3d::try_new(Vec3::splat(0.12)).unwrap()),
        Shape3d::Capsule(Capsule3d::try_vertical(0.1, 0.09).unwrap()),
        Shape3d::Cylinder(Cylinder3d::try_new(0.14, 0.12).unwrap()),
        Shape3d::ConvexHull(Arc::new(hull)),
    ];
    let bounds = mesh.local_bounds();
    let mut bodies = Vec::new();
    // Probe only the static mesh before spawning, so a short drop reaches local relief.
    let starts: [Vec3; 8] = std::array::from_fn(|i| {
        // An external asset may be much narrower than the grid or almost vertical.
        // Aim probe 0 straight down onto a guaranteed surface ray hit on the mesh.
        if i == 0 && walk.is_none() {
            let best_face = mesh
                .indices()
                .iter()
                .map(|&tri| {
                    let [a, b, c] = tri.map(|j| mesh.vertices()[j as usize]);
                    let center = (a + b + c) * (1.0 / 3.0);
                    let area_y = (b - a).cross(c - a).y.abs();
                    (center, area_y)
                })
                .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.y.total_cmp(&b.0.y)))
                .unwrap()
                .0;
            let origin = Vec3::new(best_face.x, bounds.max.y + 1.0, best_face.z);
            let ray = Ray3d {
                origin,
                dir: -Vec3::Y,
                max_t: origin.y - bounds.min.y + 2.0,
            };
            let target = world
                .cast_ray(ray, QueryFilter3d::ALL)
                .unwrap()
                .map_or(best_face, |h| h.point);
            return target + Vec3::Y * 0.24;
        }
        let x = (i % 4) as f32 - 1.5;
        let z = if i < 4 { -0.88 } else { 0.88 };
        let origin = Vec3::new(x, bounds.max.y + 1.0, z);
        let ray = Ray3d {
            origin,
            dir: -Vec3::Y,
            max_t: origin.y - bounds.min.y + 1.0,
        };
        let y = world
            .cast_ray(ray, QueryFilter3d::ALL)
            .unwrap()
            .map_or(bounds.max.y, |h| h.point.y);
        Vec3::new(x, y + 0.42, z)
    });
    for (idx, (p, shape)) in starts.into_iter().zip(shapes.iter().cycle()).enumerate() {
        let mut desc = BodyDesc3d::dynamic_at(p);
        desc.linear_velocity = if idx == 0 && walk.is_none() {
            Vec3::new(0.0, -2.5, 0.0)
        } else {
            Vec3::new(0.18, -1.0, 0.07)
        };
        desc.angular_velocity = Vec3::new(0.3, 0.1, 0.5);
        let body = world.create_body(desc).unwrap();
        world
            .attach_shape(body, ShapeDesc3d::new(shape.clone()))
            .unwrap();
        bodies.push(body);
    }
    let mut player = walk.map(|(start, v)| {
        (
            CharacterVirtual3d::new(CharacterSettings3d::default(), start).unwrap(),
            v,
        )
    });
    let mut commands = CommandBuffer3d::default();
    let mut trace = Vec::new();
    let mut mesh_contact = false;
    world.sync_queries().unwrap();
    let ticks = if walk.is_some() { 36 } else { 20 };
    for tick in 0..ticks {
        let mut position = Vec3::ZERO;
        if let Some((character, velocity)) = &mut player {
            commands.clear(tick);
            character.set_relative_velocity(*velocity).unwrap();
            character
                .extended_update(
                    DT,
                    GRAVITY_3D,
                    UpdateSettings::default(),
                    &world.query_view().unwrap(),
                    &mut commands,
                )
                .unwrap();
            world
                .apply_batch_ordered(std::slice::from_mut(&mut commands))
                .unwrap();
            position = character.position();
            assert!(position.is_finite() && character.linear_velocity().is_finite());
        }
        world.step(DT).unwrap();
        world.validate_invariants().unwrap();
        assert!(
            world.events().quarantined.is_empty(),
            "quarantine at tick {tick}"
        );
        for &id in &bodies {
            let pose = world.body_transform(id).unwrap();
            let (v, w) = world.body_velocity(id).unwrap();
            assert!(
                pose.p.is_finite() && pose.q.is_finite() && v.is_finite() && w.is_finite(),
                "{id:?} at tick {tick}"
            );
        }
        mesh_contact |= world
            .events()
            .contacts
            .iter()
            .any(|event| event.body_a == mesh_body || event.body_b == mesh_body);
        trace.push((
            world.state_digest(DigestMode::ExactInternal).unwrap(),
            vec_bits(position),
        ));
    }
    assert!(mesh_contact, "probes never contacted the static mesh body");
    if let (Some((start, velocity)), Some((character, _))) = (walk, player) {
        assert!(
            (character.position() - start).dot(velocity) > 0.01,
            "character made no progress"
        );
    }
    trace
}

fn exercise(soup: Soup, walk: Option<(Vec3, Vec3)>) {
    let mesh = cook(soup, walk.is_some());
    let (scalar, mesh_body_scalar) = mount(&mesh, SimdMode::Scalar4);
    let (wide, mesh_body_wide) = mount(&mesh, SimdMode::Wide4);
    check_rays(&mesh, &scalar, &wide, walk.is_some());
    check_sweeps(&mesh, &scalar, &wide, walk.is_some());
    #[cfg(target_arch = "x86_64")]
    let avx = {
        let pair = mount(&mesh, SimdMode::Avx2);
        check_rays(&mesh, &scalar, &pair.0, walk.is_some());
        check_sweeps(&mesh, &scalar, &pair.0, walk.is_some());
        pair
    };
    let reference = simulate(scalar, mesh_body_scalar, &mesh, walk);
    let check_trace = |mode, (world, body)| {
        let trace = simulate(world, body, &mesh, walk);
        assert_eq!(trace.len(), reference.len());
        for (tick, (observed, expected)) in trace.iter().zip(&reference).enumerate() {
            assert_eq!(observed, expected, "Scalar4 vs {mode:?} at tick {tick}");
        }
    };
    check_trace(SimdMode::Wide4, (wide, mesh_body_wide));
    #[cfg(target_arch = "x86_64")]
    if walk.is_some() {
        check_trace(SimdMode::Avx2, avx);
    }
}

#[test]
fn builtin_pathological_mesh_corpus_cooking_vhacd_sim_and_oracle() {
    let _guard = crate::MEASURE.lock().unwrap();
    for (name, soup, start, velocity) in [
        (
            "stairwell",
            stairwell(),
            Vec3::new(-2.0, 8.0, 1.25),
            -Vec3::Z,
        ),
        ("ridge", ridge(), Vec3::new(-0.25, 2.32, 1.25), Vec3::X),
        ("cage", cage(), Vec3::new(0.0, 1.8, -0.45), Vec3::Z),
    ] {
        eprintln!("{name}: {} triangles", soup.1.len());
        exercise(soup, Some((start, velocity)));
    }
}

// Center and scale once in f64 to avoid overflow on huge bounds or underflow on tiny ones.
fn normalize(vertices: &mut [Vec3]) {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for p in vertices.iter() {
        lo = lo.min(p.to_dvec3());
        hi = hi.max(p.to_dvec3());
    }
    let size = hi - lo;
    let extent = max_f64(size.x, max_f64(size.y, size.z));
    if extent > 0.0 {
        let center = (lo + hi) * 0.5;
        for v in vertices {
            *v = Vec3::from_dvec3((v.to_dvec3() - center) * (4.0 / extent));
        }
    }
}

#[test]
fn external_dirty_mesh_corpus_from_env() {
    let _guard = crate::MEASURE.lock().unwrap();
    let Ok(dir) = std::env::var("BARYX_DIRTY_MESH_CORPUS_DIR") else {
        return;
    };
    let root = PathBuf::from(dir);
    if root.as_os_str().is_empty() || !root.is_dir() {
        return;
    }
    let mut dirs = vec![PathBuf::new()];
    let mut files = Vec::new();
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(root.join(&dir)).unwrap() {
            let entry = entry.unwrap();
            let kind = entry.file_type().unwrap();
            let path = dir.join(entry.file_name());
            if kind.is_dir() {
                dirs.push(path);
            } else if kind.is_file()
                && let Some(ext) = path.extension()
            {
                if ext.eq_ignore_ascii_case("obj") {
                    files.push((path, true));
                } else if ext.eq_ignore_ascii_case("stl") {
                    files.push((path, false));
                }
            }
        }
    }
    files.sort();
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for (path, obj) in files {
        let bytes = fs::read(root.join(&path)).unwrap();
        let mut soup = if obj {
            parse_obj(&bytes)
        } else {
            parse_stl(&bytes)
        };
        compact_referenced(&mut soup);
        eprintln!("{}: {} triangles", path.display(), soup.1.len());
        if soup.1.is_empty() {
            rejected += 1;
            continue;
        }
        normalize(&mut soup.0);
        if let Err(err) = TriMesh3d::try_new(soup.0.clone(), soup.1.clone()) {
            assert_eq!(
                err,
                baryx::d3::PhysicsError::DegenerateShape,
                "{}: unexpected rejection {err:?}",
                path.display()
            );
            rejected += 1;
            continue;
        }
        exercise(soup, None);
        accepted += 1;
    }
    assert!(
        accepted > 0,
        "external dirty mesh corpus had zero valid meshes (rejected={rejected})"
    );
}
