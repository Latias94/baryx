//! Zero-import WASM bridge exposing the authoritative Rust `LiveInspectorSession`
//! (`BARYXLI1` + BLAKE3-authenticated `BARYXDLT`) and `LiveInspectorCommand` binary encoder.

use baryx::foundation::binary::BinaryLimits;
use baryx::live_inspector::{LiveInspectorCommand, LiveInspectorSession};
use std::cell::RefCell;

const MAX_LIVE_MESSAGE_BYTES: usize = 4 * 1024 * 1024;
const MAX_LIVE_BODIES: usize = 8192;
const MAX_LIVE_OVERLAYS: usize = 65536;

#[derive(Default)]
struct LiveBridge {
    session: LiveInspectorSession,
    in_buf: Vec<u8>,
    out_text: String,
    out_bytes: Vec<u8>,
    err_text: String,
}

thread_local! {
    static LIVE: RefCell<LiveBridge> = RefCell::new(LiveBridge::default());
}

fn live_limits() -> BinaryLimits {
    BinaryLimits {
        max_total_bytes: MAX_LIVE_MESSAGE_BYTES,
        max_bodies: MAX_LIVE_BODIES,
        max_shapes: MAX_LIVE_OVERLAYS,
        ..BinaryLimits::default()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_reset() {
    LIVE.with_borrow_mut(|b| {
        b.session.reset();
        b.out_text.clear();
        b.out_bytes.clear();
        b.err_text.clear();
    });
}

/// Reserve `len` bytes in the reusable input staging buffer and return its pointer,
/// or `0` if `len` exceeds the defensive 4 MiB wire cap.
#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_in_ptr(len: u32) -> u32 {
    let len = len as usize;
    if len > MAX_LIVE_MESSAGE_BYTES {
        return 0;
    }
    LIVE.with_borrow_mut(|b| {
        b.in_buf.resize(len, 0);
        b.in_buf.as_mut_ptr() as u32
    })
}

/// Decode and commit `len` staged bytes (`BARYXLI1` keyframe or `BARYXDLT` delta)
/// through the authoritative Rust session. Returns `1` on success (canonical full JSON
/// readable via `live_inspector_out_{ptr,len}`) or `0` on failure (`live_inspector_err_*`).
#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_ingest_binary(len: u32) -> u32 {
    let len = len as usize;
    LIVE.with_borrow_mut(|b| {
        b.out_text.clear();
        b.err_text.clear();
        if len > b.in_buf.len() {
            b.err_text.push_str("Input slice exceeds staged buffer");
            return 0;
        }
        match b
            .session
            .ingest_binary_with_limits(&b.in_buf[..len], live_limits())
        {
            Ok(frame) => {
                frame.write_full_json(&mut b.out_text);
                1
            }
            Err(err) => {
                use std::fmt::Write as _;
                let _ = write!(b.err_text, "{err:?}");
                0
            }
        }
    })
}

/// Parse a UTF-8 JSON `LiveInspectorCommand` staged in `in_buf[..len]` and encode its
/// canonical binary wire representation into `out_bytes` (`live_inspector_bin_{ptr,len}`).
#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_encode_command(len: u32) -> u32 {
    let len = len as usize;
    LIVE.with_borrow_mut(|b| {
        b.out_bytes.clear();
        b.err_text.clear();
        if len > b.in_buf.len() {
            b.err_text.push_str("Input slice exceeds staged buffer");
            return 0;
        }
        let Ok(text) = core::str::from_utf8(&b.in_buf[..len]) else {
            b.err_text.push_str("Invalid UTF-8 command JSON");
            return 0;
        };
        let cmd = match LiveInspectorCommand::from_json(text) {
            Ok(cmd) => cmd,
            Err(err) => {
                use std::fmt::Write as _;
                let _ = write!(b.err_text, "{err:?}");
                return 0;
            }
        };
        match cmd.write_binary(&mut b.out_bytes) {
            Ok(()) => 1,
            Err(err) => {
                use std::fmt::Write as _;
                let _ = write!(b.err_text, "{err:?}");
                0
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_out_ptr() -> u32 {
    LIVE.with_borrow(|b| b.out_text.as_ptr() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_out_len() -> u32 {
    LIVE.with_borrow(|b| b.out_text.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_bin_ptr() -> u32 {
    LIVE.with_borrow(|b| b.out_bytes.as_ptr() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_bin_len() -> u32 {
    LIVE.with_borrow(|b| b.out_bytes.len() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_err_ptr() -> u32 {
    LIVE.with_borrow(|b| b.err_text.as_ptr() as u32)
}

#[unsafe(no_mangle)]
pub extern "C" fn live_inspector_err_len() -> u32 {
    LIVE.with_borrow(|b| b.err_text.len() as u32)
}
