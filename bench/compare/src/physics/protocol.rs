//! Borrowed C17 descriptors. The driver owns the input arrays until destroy.
use std::ffi::{CString, c_char, c_void};
use std::{ptr, slice};
pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub type Result<T = ()> = std::result::Result<T, Error>;
pub const MATCHED: u32 = 1;
pub const REVOLUTE: u32 = 1;
pub const BOX: u32 = 0;
pub const SPHERE: u32 = 1;
pub const CAPSULE: u32 = 2;
pub const HULL: u32 = 3;
pub const MESH: u32 = 4;
pub const STATIC: u32 = 0;
pub const KINEMATIC: u32 = 2;
pub const TARGET: u32 = 0;
pub const DESTROY: u32 = 1;
pub const CREATE: u32 = 2;
pub const APPLY_IMPULSE: u32 = 3;
pub const RIGID: u32 = 0;
pub const REDUCED: u32 = 1;
pub const RAY: u32 = 1;
pub const SWEEP: u32 = 2;
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Pose {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
}
#[repr(C)]
pub struct Geometry {
    pub kind: u32,
    pub half: [f32; 3],
    pub offset: [f32; 3],
    vertices: *const [f32; 3],
    indices: *const [u32; 3],
    vertex_count: u32,
    triangle_count: u32,
}
#[repr(C)]
pub struct Body {
    pub pose: Pose,
    pub linear: [f32; 3],
    pub angular: [f32; 3],
    pub mass: f32,
    pub density: f32,
    pub friction: f32,
    pub restitution: f32,
    pub body_type: u32,
    pub start_asleep: u32,
    pub is_bullet: u32,
    pub group: u32,
    pub mask: u32,
    pub id: u32,
    pub kind: u32,
    shape_count: u32,
    shapes: *const Geometry,
}
#[repr(C)]
pub struct Joint {
    pub kind: u32,
    pub a: u32,
    pub b: u32,
    pub collide: u32,
    pub anchor_a: [f32; 3],
    pub anchor_b: [f32; 3],
    pub axis: [f32; 3],
    pub lower_limit: f32,
    pub upper_limit: f32,
    pub enable_limit: u32,
}
#[repr(C)]
pub struct Command {
    pub kind: u32,
    pub first: u32,
    pub count: u32,
    pub target: Pose,
    bodies: *const Body,
    pub impulse: [f32; 3],
}
#[repr(C)]
pub struct Query {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub length: f32,
    pub half: [f32; 3],
}
#[repr(C)]
pub struct Batch {
    pub kind: u32,
    count: u32,
    items: *const Query,
}
#[repr(C)]
pub struct Fixture {
    pub dimension: u32,
    pub body_count: u32,
    joint_count: u32,
    pub sleeping: u32,
    pub bullets: u32,
    pub gravity: f32,
    bodies: *const Body,
    joints: *const Joint,
    pub queries: Batch,
    pub preset: u32,
    pub joint_model: u32,
}
#[repr(C)]
pub struct State {
    pub pose: Pose,
    pub linear: [f32; 3],
    pub angular: [f32; 3],
    pub id: u32,
    pub awake: u32,
}
#[repr(C)]
pub struct Hit {
    pub distance: f32,
    count: u32,
    capacity: u32,
    ids: *mut u32,
}
macro_rules! array {
    ($ty:ty,$name:ident,$n:ident,$item:ty) => {
        impl $ty {
            pub fn $name(&self) -> &[$item] {
                if self.$name.is_null() {
                    return &[];
                }
                // SAFETY: C owns the contiguous array for the lifetime of this descriptor.
                unsafe { slice::from_raw_parts(self.$name, self.$n as usize) }
            }
        }
    };
}
array!(Fixture, bodies, body_count, Body);
array!(Fixture, joints, joint_count, Joint);
array!(Body, shapes, shape_count, Geometry);
array!(Command, bodies, count, Body);
array!(Batch, items, count, Query);
array!(Geometry, vertices, vertex_count, [f32; 3]);
array!(Geometry, indices, triangle_count, [u32; 3]);
impl Hit {
    pub fn collect(&mut self, ids: impl Iterator<Item = u32>) {
        self.count = 0;
        for id in ids {
            if self.count < self.capacity {
                // SAFETY: each output owns capacity writable ID slots, disjoint from the other outputs.
                unsafe { self.ids.add(self.count as usize).write(id) };
            }
            self.count += 1;
        }
    }
}
pub trait Engine {
    fn step(&mut self, dt: f32) -> Result;
    fn read(&mut self, out: &mut [State]) -> Result;
    fn command(&mut self, c: &Command) -> Result;
    fn query(&mut self, b: &Batch, hits: &mut [Hit]) -> Result;
}
type Context = *mut c_void;
#[repr(C)]
pub struct Adapter {
    name: *const c_char,
    dimension: u32,
    create: extern "C" fn(&Fixture, u32, *mut u8) -> Context,
    destroy: extern "C" fn(Context),
    command: extern "C" fn(Context, &Command) -> i32,
    step: extern "C" fn(Context, f32) -> i32,
    read: extern "C" fn(Context, *mut State, u32) -> i32,
    query: extern "C" fn(Context, &Batch, *mut Hit) -> i32,
}
unsafe extern "C" {
    fn benchmark_main(
        argc: i32,
        argv: *const *const c_char,
        adapters: *const Adapter,
        n: usize,
    ) -> i32;
}
pub fn run(adapters: &[Adapter]) -> i32 {
    let args: Vec<_> = std::env::args().map(|s| CString::new(s).unwrap()).collect();
    let ptrs: Vec<_> = args.iter().map(|s| s.as_ptr()).collect();
    // SAFETY: the synchronous runner borrows these arrays and never retains them.
    unsafe {
        benchmark_main(
            args.len() as i32,
            ptrs.as_ptr(),
            adapters.as_ptr(),
            adapters.len(),
        )
    }
}
pub fn create(result: Result<Box<dyn Engine>>, reason: *mut u8) -> Context {
    match result {
        Ok(world) => Box::into_raw(Box::new(world)).cast(),
        Err(error) => {
            let msg = error.to_string();
            let n = msg.len().min(255);
            // SAFETY: create receives a writable REASON_SIZE byte buffer from C.
            unsafe {
                ptr::copy_nonoverlapping(msg.as_ptr(), reason, n);
                *reason.add(n) = 0;
            }
            ptr::null_mut()
        }
    }
}
// SAFETY: all callbacks are synchronous, serialized by benchmark_main and use
// the unique double-boxed context returned by create, until the single destroy.
extern "C" fn destroy(p: Context) {
    unsafe { drop(Box::from_raw(p.cast::<Box<dyn Engine>>())) }
}
fn invoke(p: Context, call: impl FnOnce(&mut dyn Engine) -> Result) -> i32 {
    let world = unsafe { &mut *p.cast::<Box<dyn Engine>>() };
    match call(world.as_mut()) {
        Ok(()) => 1,
        Err(e) => {
            eprintln!("{e}");
            0
        }
    }
}
extern "C" fn command(p: Context, c: &Command) -> i32 {
    invoke(p, |w| w.command(c))
}
extern "C" fn step(p: Context, dt: f32) -> i32 {
    invoke(p, |w| w.step(dt))
}
extern "C" fn read(p: Context, s: *mut State, n: u32) -> i32 {
    invoke(p, |w| {
        w.read(unsafe { slice::from_raw_parts_mut(s, n as usize) })
    })
}
extern "C" fn query(p: Context, b: &Batch, h: *mut Hit) -> i32 {
    invoke(p, |w| {
        w.query(b, unsafe { slice::from_raw_parts_mut(h, b.count as usize) })
    })
}
pub fn make(
    name: &'static std::ffi::CStr,
    dimension: u32,
    create: extern "C" fn(&Fixture, u32, *mut u8) -> Context,
) -> Adapter {
    Adapter {
        name: name.as_ptr(),
        dimension,
        create,
        destroy,
        command,
        step,
        read,
        query,
    }
}
macro_rules! adapter {
    ($name:expr,$dim:expr,$build:path) => {{
        extern "C" fn init(f: &protocol::Fixture, t: u32, r: *mut u8) -> *mut std::ffi::c_void {
            protocol::create($build(f, t), r)
        }
        protocol::make($name, $dim, init)
    }};
}
pub(crate) use adapter;
#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::offset_of;
    unsafe extern "C" {
        fn compare_layout(sizes: *const usize, count: usize) -> i32;
        fn compare_fixtures() -> i32;
        fn compare_queries() -> i32;
        fn compare_quality() -> i32;
        fn compare_tumbler_window(warmup: u32, ticks: u32, x: *const f32) -> i32;
    }
    #[test]
    fn tumbler_grades_one_rotation_after_sixty_warmup_ticks() {
        let grade = |warmup, x: &[f32]| {
            // SAFETY: C reads exactly one coordinate per tick synchronously.
            unsafe { compare_tumbler_window(warmup, x.len() as u32, x.as_ptr()) }
        };
        let mut x = [0.; 60 + 720];
        // A single timed metre counts even if the last 60 ticks are still.
        x[60..].fill(1.);
        assert_eq!(grade(60, &x), 1);
        // The same motion one tick earlier is entirely warmup.
        x[59] = 1.;
        assert_eq!(grade(60, &x), 0);
        x[0] = 7.;
        x[120] = 0.;
        assert_eq!(grade(60, &x), 0, "warmup escape");

        let mut quick = [0.; 2 + 12];
        quick[2..].fill(0.11);
        assert_eq!(grade(2, &quick), 1);
        let mut soak = [0.; 300 + 1800];
        soak[300..1020].fill(1.);
        assert_eq!(grade(300, &soak), 0, "still final half-rotation");
        soak[1740..].fill(1.);
        assert_eq!(grade(300, &soak), 1);
    }
    #[test]
    fn c_layout_matches_rust() {
        let layout = [
            size_of::<Pose>(),
            size_of::<Geometry>(),
            size_of::<Body>(),
            size_of::<Joint>(),
            size_of::<Command>(),
            size_of::<Query>(),
            size_of::<Batch>(),
            size_of::<Fixture>(),
            size_of::<State>(),
            size_of::<Hit>(),
            size_of::<Adapter>(),
            offset_of!(Geometry, vertices),
            offset_of!(Body, shapes),
            offset_of!(Fixture, queries),
            offset_of!(Fixture, preset),
            offset_of!(Joint, axis),
            offset_of!(Joint, enable_limit),
            MATCHED as usize,
            REVOLUTE as usize,
            offset_of!(Adapter, query),
            BOX as usize,
            SPHERE as usize,
            CAPSULE as usize,
            HULL as usize,
            MESH as usize,
            STATIC as usize,
            KINEMATIC as usize,
            TARGET as usize,
            DESTROY as usize,
            CREATE as usize,
            APPLY_IMPULSE as usize,
            offset_of!(Command, impulse),
            offset_of!(Fixture, joint_model),
            RIGID as usize,
            REDUCED as usize,
            RAY as usize,
            SWEEP as usize,
        ];
        // SAFETY: the slice remains live until the layout comparison returns.
        assert_eq!(unsafe { compare_layout(layout.as_ptr(), layout.len()) }, 0);
    }
    #[test]
    fn fixture_counts_topologies_and_generations() {
        assert_eq!(unsafe { compare_fixtures() }, 0, "common/tests.c line");
    }
    #[test]
    fn query_tolerances_duplicates_and_overflow() {
        assert_eq!(unsafe { compare_queries() }, 0, "common/tests.c line");
    }
    #[test]
    fn reject_bad_physical_states() {
        assert_eq!(unsafe { compare_quality() }, 0, "common/tests.c line");
    }
}
