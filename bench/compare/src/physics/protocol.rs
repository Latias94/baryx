use std::ffi::{CStr, c_char, c_int, c_void};
use std::slice;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub const GRAVITY: f32 = -9.81;
pub const FRICTION: f32 = 0.6;

// Mirrors common/protocol.h. The C driver owns the fixtures, timer and quality checks.
#[repr(C)]
pub struct Scene {
    name: *const c_char,
    pub dimensions: u32,
    box_count: u32,
    pub sleeping: u32,
    pub ray_count: u32,
    pub max_threads: u32,
}

impl Scene {
    pub fn all() -> &'static [Self] {
        let mut count = 0;
        // SAFETY: C returns its immutable, process-lifetime array and sets its length.
        unsafe { slice::from_raw_parts(bench_scenes(&mut count), count) }
    }

    pub fn name(&self) -> &str {
        // SAFETY: Every Scene comes from the C table of NUL-terminated names.
        unsafe { CStr::from_ptr(self.name) }
            .to_str()
            .expect("ASCII scene name")
    }

    pub fn boxes(&self) -> Vec<BoxSpec> {
        let mut boxes = vec![BoxSpec::default(); self.box_count as usize];
        // SAFETY: The destination contains exactly box_count writable entries.
        unsafe { bench_boxes(self, boxes.as_mut_ptr()) };
        boxes
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BoxSpec {
    pub position: [f32; 3],
    pub half: [f32; 3],
    flags: u32,
}

impl BoxSpec {
    pub fn fixed(self) -> bool {
        self.flags & 1 != 0
    }
    pub fn cold(self) -> bool {
        self.flags & 2 != 0
    }
}

#[repr(C)]
pub struct Ray {
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub length: f32,
    expected_distance: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct State {
    pub position: [f32; 3],
    pub rotation: [f32; 4],
    pub alive_finite: u32,
    pub awake: u32,
}

#[repr(C)]
struct Operations {
    step: extern "C" fn(*mut c_void, f32) -> c_int,
    read: extern "C" fn(*mut c_void, *mut State, usize),
    cast: extern "C" fn(*mut c_void, *const Ray, *mut f32, usize) -> c_int,
}

#[repr(C)]
#[derive(Default)]
struct ResultRow {
    p50_ms: f64,
    p99_ms: f64,
    mean_ms: f64,
    total_ms: f64,
    ns_per_ray: f64,
    top_y: f32,
    tail_drift_m: f32,
    max_top_drop_m: f32,
    max_penetration_mm: f32,
    alive_finite: u32,
    min_awake: u32,
    max_awake: u32,
    hit_count: u32,
    ray_mismatches: u32,
    passed: u32,
}

#[link(name = "compare_protocol", kind = "static")]
unsafe extern "C" {
    fn bench_scenes(count: *mut usize) -> *const Scene;
    fn bench_boxes(scene: *const Scene, boxes: *mut BoxSpec);
    fn bench_measure(
        scene: *const Scene,
        boxes: *const BoxSpec,
        soak: c_int,
        world: *mut c_void,
        ops: Operations,
        result: *mut ResultRow,
    ) -> c_int;
    fn bench_output_begin(json: c_int, soak: c_int);
    fn bench_output_row(
        json: c_int,
        first: c_int,
        scene: *const Scene,
        engine: *const c_char,
        threads: u32,
        result: *const ResultRow,
    );
    fn bench_output_end(json: c_int);
}

pub trait Engine {
    fn step(&mut self, dt: f32) -> Result<(), Error>;
    fn read(&mut self, state: &mut [State]);
    fn cast(&mut self, rays: &[Ray], distances: &mut [f32]) -> Result<(), Error>;
}

struct Run<'a> {
    engine: &'a mut dyn Engine,
    error: Option<Error>,
}

extern "C" fn step(ctx: *mut c_void, dt: f32) -> c_int {
    // SAFETY: bench_measure calls synchronously and passes the only pointer to Run.
    let run = unsafe { &mut *ctx.cast::<Run<'_>>() };
    run.error = run.engine.step(dt).err();
    i32::from(run.error.is_none())
}

extern "C" fn read(ctx: *mut c_void, states: *mut State, count: usize) {
    // SAFETY: The C driver lends its destination (allocated for count states) and Run.
    let run = unsafe { &mut *ctx.cast::<Run<'_>>() };
    // Initialize the C buffer before forming a Rust reference to it.
    unsafe { states.write_bytes(0, count) };
    run.engine
        .read(unsafe { slice::from_raw_parts_mut(states, count) });
}

extern "C" fn cast(ctx: *mut c_void, rays: *const Ray, distances: *mut f32, count: usize) -> c_int {
    // SAFETY: The C driver lends disjoint buffers of count entries and a unique Run.
    let run = unsafe { &mut *ctx.cast::<Run<'_>>() };
    run.error = run
        .engine
        .cast(unsafe { slice::from_raw_parts(rays, count) }, unsafe {
            slice::from_raw_parts_mut(distances, count)
        })
        .err();
    i32::from(run.error.is_none())
}

pub struct Output {
    json: c_int,
    soak: c_int,
    first: bool,
}

impl Output {
    pub fn new(json: bool, soak: bool) -> Self {
        let out = Self {
            json: json.into(),
            soak: soak.into(),
            first: true,
        };
        // SAFETY: No pointers. Measurements write to the stream sequentially.
        unsafe { bench_output_begin(out.json, out.soak) };
        out
    }

    pub fn measure(
        &mut self,
        scene: &Scene,
        boxes: &[BoxSpec],
        label: &CStr,
        threads: u32,
        engine: &mut dyn Engine,
    ) -> Result<bool, Error> {
        assert_eq!(boxes.len(), scene.box_count as usize);
        let mut run = Run {
            engine,
            error: None,
        };
        let mut row = ResultRow::default();
        // SAFETY: The scene and full box slice are valid throughout the synchronous call.
        // C invokes the callbacks serially and does not retain the Run or row pointers.
        let measured = unsafe {
            bench_measure(
                scene,
                boxes.as_ptr(),
                self.soak,
                (&mut run as *mut Run<'_>).cast(),
                Operations { step, read, cast },
                &mut row,
            )
        };
        if measured == 0 {
            return Err(run
                .error
                .unwrap_or_else(|| "could not allocate measurement workspace".into()));
        }
        // SAFETY: All three pointers remain valid during output, including the NUL-terminated label.
        unsafe {
            bench_output_row(
                self.json,
                self.first.into(),
                scene,
                label.as_ptr(),
                threads,
                &row,
            )
        };
        self.first = false;
        Ok(row.passed != 0)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        // SAFETY: No pointers. See Output::new for the stream contract.
        unsafe { bench_output_end(self.json) };
    }
}
