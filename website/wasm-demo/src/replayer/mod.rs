//! Dual-peer `BARYXREC` v1 & `BARYXSTR` v1 offline recording loader, seeker, 1-ULP diff inspector, and renderer.

mod demo;
mod diff;
mod render;
mod state;
#[cfg(test)]
mod tests;
mod track;

use baryx::foundation::binary::WorldKind;
use demo::{build_demo_2d_desync, build_demo_3d};
use state::ReplayerState;
use std::cell::RefCell;
use track::LoadedTrack;

const MAX_UPLOAD_BYTES: usize = 64 << 20;

thread_local! {
    static REPLAYER: RefCell<ReplayerState> = RefCell::new(ReplayerState::default());
}

fn with_replayer<T: Default>(f: impl FnOnce(&mut ReplayerState) -> T) -> T {
    REPLAYER.with_borrow_mut(f)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_staging_ptr(len: u32) -> *mut u8 {
    let n = len as usize;
    if n == 0 || n > MAX_UPLOAD_BYTES {
        return core::ptr::null_mut();
    }
    with_replayer(|r| {
        r.staging.resize(n, 0);
        r.staging.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_commit_a() -> u32 {
    with_replayer(|r| {
        let bytes = core::mem::take(&mut r.staging);
        let track = match LoadedTrack::from_bytes(bytes) {
            Ok(t) => t,
            Err(msg) => {
                r.set_error(msg);
                return 0;
            }
        };
        let prev_a = r.peer_a.replace(track);
        let prev_b = if r
            .peer_b
            .as_ref()
            .is_some_and(|b| b.kind != r.peer_a.as_ref().unwrap().kind)
        {
            r.peer_b.take()
        } else {
            None
        };
        let prev_idx = r.current_index;
        r.recompute_divergence();
        if !r.seek(0) {
            // Roll back completely on error.
            r.peer_a = prev_a;
            if prev_b.is_some() {
                r.peer_b = prev_b;
            }
            r.current_index = prev_idx;
            r.recompute_divergence();
            r.rebuild_summary();
            return 0;
        }
        r.compute_camera_framing();
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_commit_b() -> u32 {
    with_replayer(|r| {
        let bytes = core::mem::take(&mut r.staging);
        let track = match LoadedTrack::from_bytes(bytes) {
            Ok(t) => t,
            Err(msg) => {
                r.set_error(msg);
                return 0;
            }
        };
        if r.peer_a.as_ref().is_some_and(|a| a.kind != track.kind) {
            r.set_error("Peer B WorldKind does not match Peer A");
            return 0;
        }
        if r.peer_a.is_none() {
            r.peer_a = Some(track);
            r.recompute_divergence();
            if !r.seek(0) {
                r.peer_a = None;
                return 0;
            }
            r.compute_camera_framing();
            return 1;
        }
        let prev_b = r.peer_b.replace(track);
        let prev_idx = r.current_index;
        r.recompute_divergence();
        let target = if r.first_diff_index >= 0 {
            (r.first_diff_index as usize).min(r.total_frame_count().saturating_sub(1))
        } else {
            r.current_index.min(r.total_frame_count().saturating_sub(1))
        };
        if !r.seek(target) {
            r.peer_b = prev_b;
            r.current_index = prev_idx;
            r.recompute_divergence();
            r.rebuild_summary();
            return 0;
        }
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_clear_b() -> u32 {
    with_replayer(|r| {
        r.peer_b = None;
        r.recompute_divergence();
        let clamped = r.current_index.min(r.total_frame_count().saturating_sub(1));
        if r.peer_a.is_some() {
            let _ = r.seek(clamped);
        } else {
            r.rebuild_summary();
        }
        1
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_load_demo(preset: u32) -> u32 {
    let pair = match preset {
        0 => build_demo_3d(true),
        1 => build_demo_3d(false),
        2 => build_demo_2d_desync(),
        _ => return 0,
    };
    let Some((bytes_a, bytes_b)) = pair else {
        return 0;
    };
    with_replayer(|r| {
        let (Ok(ta), Ok(tb)) = (
            LoadedTrack::from_bytes(bytes_a),
            LoadedTrack::from_bytes(bytes_b),
        ) else {
            r.set_error("Failed to initialize built-in demo archive");
            return 0;
        };
        r.peer_a = Some(ta);
        r.peer_b = Some(tb);
        r.recompute_divergence();
        let start_idx = if r.first_diff_index >= 0 {
            r.first_diff_index as usize
        } else {
            0
        };
        let ok = r.seek(start_idx);
        r.compute_camera_framing();
        u32::from(ok)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_seek(index: u32) -> u32 {
    with_replayer(|r| u32::from(r.seek(index as usize)))
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_render(flags: u32, peer_mode: u32) {
    with_replayer(|r| r.render(flags, peer_mode));
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_frame_count() -> u32 {
    with_replayer(|r| r.total_frame_count() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_is_2d() -> u32 {
    with_replayer(|r| {
        u32::from(
            r.peer_a
                .as_ref()
                .or(r.peer_b.as_ref())
                .is_some_and(|a| a.kind == WorldKind::World2d),
        )
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_first_diff_index() -> i32 {
    with_replayer(|r| r.first_diff_index)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_camera_height() -> f32 {
    with_replayer(|r| r.cam_height)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_camera_distance() -> f32 {
    with_replayer(|r| r.cam_distance)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_summary_ptr() -> *const u8 {
    with_replayer(|r| r.summary_json.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_summary_len() -> u32 {
    with_replayer(|r| r.summary_json.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_last_error_ptr() -> *const u8 {
    with_replayer(|r| r.last_error.as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_last_error_len() -> u32 {
    with_replayer(|r| r.last_error.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_a_ptr() -> *const u8 {
    with_replayer(|r| {
        r.peer_a
            .as_ref()
            .map_or(core::ptr::null(), |a| a.recording.bytes().as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_a_len() -> u32 {
    with_replayer(|r| {
        r.peer_a
            .as_ref()
            .map_or(0, |a| a.recording.bytes().len() as u32)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_b_ptr() -> *const u8 {
    with_replayer(|r| {
        r.peer_b
            .as_ref()
            .map_or(core::ptr::null(), |b| b.recording.bytes().as_ptr())
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_export_b_len() -> u32 {
    with_replayer(|r| {
        r.peer_b
            .as_ref()
            .map_or(0, |b| b.recording.bytes().len() as u32)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_line_buf_ptr() -> *const u32 {
    with_replayer(|r| r.geometry.lines.as_ptr().cast())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_line_count() -> u32 {
    with_replayer(|r| r.geometry.lines.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_point_buf_ptr() -> *const u32 {
    with_replayer(|r| r.geometry.points.as_ptr().cast())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_point_count() -> u32 {
    with_replayer(|r| r.geometry.points.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_tri_buf_ptr() -> *const u32 {
    with_replayer(|r| r.geometry.tris.as_ptr().cast())
}

#[unsafe(no_mangle)]
pub extern "C" fn replayer_tri_count() -> u32 {
    with_replayer(|r| r.geometry.tris.len() as u32)
}
