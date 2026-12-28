use super::{LiveInspectorCommand, LiveInspectorFrame};
use alloc::{collections::VecDeque, string::String, vec::Vec};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

const MAX_COMMANDS: usize = 256;
type Commands = VecDeque<(u64, LiveInspectorCommand)>;
const WS_GUID: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
const MAX_HANDSHAKE_BYTES: usize = 4096;
const MAX_READ_BUF_BYTES: usize = 16_384;
const MAX_POLL_READ_BYTES: usize = 65_536;
const MAX_OUTBOUND_QUEUE_BYTES: usize = 2 << 20;
const MIN_OUTBOUND_QUEUE_BYTES: usize = 512;
const DEFAULT_MAX_CLIENTS: usize = 16;
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);
const CLOSING_TIMEOUT: Duration = Duration::from_secs(2);

/// Pure safe Rust SHA-1 (FIPS 180-4) used exclusively for RFC 6455 `Sec-WebSocket-Accept`.
fn accept_digest(input: &[u8]) -> [u8; 20] {
    let mut h: [u32; 5] = [
        0x6745_2301,
        0xEFCD_AB89,
        0x98BA_DCFE,
        0x1032_5476,
        0xC3D2_E1F0,
    ];

    let len = input.len() + WS_GUID.len();
    let padded = (len + 9).next_multiple_of(64);
    let mut bytes = input
        .iter()
        .copied()
        .chain(WS_GUID.bytes())
        .chain([0x80])
        .chain(core::iter::repeat_n(0, padded - len - 9))
        .chain(((len as u64) * 8).to_be_bytes());
    for _ in 0..padded / 64 {
        let chunk: [u8; 64] = core::array::from_fn(|_| bytes.next().unwrap_or_default());
        let mut w = [0u32; 80];
        for (i, slot) in w.iter_mut().enumerate().take(16) {
            let off = i * 4;
            *slot =
                u32::from_be_bytes([chunk[off], chunk[off + 1], chunk[off + 2], chunk[off + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
    }

    let mut out = [0u8; 20];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn accept_bytes(client_key: &str) -> [u8; 28] {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut padded = [0u8; 21];
    padded[..20].copy_from_slice(&accept_digest(client_key.as_bytes()));
    let mut out = [b'='; 28];
    for (dst, src) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(padded.as_chunks::<3>().0)
    {
        let n = u32::from_be_bytes([0, src[0], src[1], src[2]]);
        dst.copy_from_slice(&[18, 12, 6, 0].map(|shift| TABLE[((n >> shift) & 63u32) as usize]));
    }
    out[27] = b'=';
    out
}

/// Compute the RFC 6455 accept value as an owned string.
pub fn compute_websocket_accept(client_key: &str) -> String {
    String::from(core::str::from_utf8(&accept_bytes(client_key)).unwrap_or_default())
}

/// Encodes a single unmasked server-to-client RFC 6455 WebSocket frame.
pub fn encode_ws_frame(opcode: u8, payload: &[u8], out: &mut Vec<u8>) {
    out.push(0x80 | (opcode & 0x0F));
    let len = payload.len();
    if len <= 125 {
        out.push(len as u8);
    } else if len <= u16::MAX as usize {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClientState {
    Handshaking,
    Open,
    Closing,
}

struct ClientConn<S = TcpStream> {
    stream: S,
    state: ClientState,
    connected_at: Instant,
    closing_since: Option<Instant>,
    read_buf: Vec<u8>,
    write_buf: Vec<u8>,
    write_pos: usize,
    max_outbound_bytes: usize,
    fragment_opcode: Option<u8>,
    message: Vec<u8>,
    commands: Commands,
    policy_violated: bool,
}

impl<S: Read + Write> ClientConn<S> {
    fn new(stream: S, max_outbound_bytes: usize) -> Self {
        Self {
            stream,
            state: ClientState::Handshaking,
            connected_at: Instant::now(),
            closing_since: None,
            read_buf: Vec::new(),
            write_buf: Vec::new(),
            write_pos: 0,
            max_outbound_bytes,
            fragment_opcode: None,
            message: Vec::new(),
            commands: Commands::new(),
            policy_violated: false,
        }
    }

    fn has_pending_write(&self) -> bool {
        self.write_pos < self.write_buf.len()
    }

    fn enter_closing(&mut self) {
        self.state = ClientState::Closing;
        if self.closing_since.is_none() {
            self.closing_since = Some(Instant::now());
        }
    }

    fn close_with_code(&mut self, code: u16) -> bool {
        let [hi, lo] = code.to_be_bytes();
        let close = [0x88, 2, hi, lo];
        if !self.enqueue(&close) || !self.flush_nonblocking() {
            return false;
        }
        self.enter_closing();
        true
    }

    fn enqueue(&mut self, data: &[u8]) -> bool {
        let pending = self.write_buf.len().saturating_sub(self.write_pos);
        if pending.saturating_add(data.len()) > self.max_outbound_bytes {
            return false;
        }
        if self.write_pos > 0 && self.write_pos == self.write_buf.len() {
            self.write_buf.clear();
            self.write_pos = 0;
        }
        self.write_buf.extend_from_slice(data);
        true
    }

    fn flush_nonblocking(&mut self) -> bool {
        while self.write_pos < self.write_buf.len() {
            match self.stream.write(&self.write_buf[self.write_pos..]) {
                Ok(0) => return false,
                Ok(n) => self.write_pos += n,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        if self.write_pos > 0 && self.write_pos == self.write_buf.len() {
            self.write_buf.clear();
            self.write_pos = 0;
        } else if self.write_pos >= 8192 {
            self.write_buf.drain(..self.write_pos);
            self.write_pos = 0;
        }
        true
    }

    fn poll_lifecycle(&mut self, next_seq: &mut u64) -> bool {
        match self.state {
            ClientState::Handshaking => {
                if self.connected_at.elapsed() >= HANDSHAKE_TIMEOUT {
                    return false;
                }
                if !self.poll_read(next_seq) || !self.flush_nonblocking() {
                    return false;
                }
                if self.state == ClientState::Closing {
                    return self.has_pending_write();
                }
                true
            }
            ClientState::Open => {
                if !self.poll_read(next_seq) || !self.flush_nonblocking() {
                    return false;
                }
                if self.state == ClientState::Closing {
                    return self.has_pending_write();
                }
                true
            }
            ClientState::Closing => {
                if self
                    .closing_since
                    .is_some_and(|t| t.elapsed() >= CLOSING_TIMEOUT)
                {
                    return false;
                }
                if !self.flush_nonblocking() {
                    return false;
                }
                self.has_pending_write()
            }
        }
    }

    fn poll_read(&mut self, next_seq: &mut u64) -> bool {
        if self.state == ClientState::Closing {
            return true;
        }
        let mut tmp = [0u8; 2048];
        let mut total_read = 0usize;
        while total_read < MAX_POLL_READ_BYTES {
            let space = MAX_READ_BUF_BYTES.saturating_sub(self.read_buf.len());
            if space == 0 {
                return false;
            }
            let want = tmp.len().min(space).min(MAX_POLL_READ_BYTES - total_read);
            match self.stream.read(&mut tmp[..want]) {
                Ok(0) => return false,
                Ok(n) => {
                    total_read += n;
                    self.read_buf.extend_from_slice(&tmp[..n]);
                    let ok = match self.state {
                        ClientState::Handshaking => self.try_complete_handshake(next_seq),
                        ClientState::Open => self.process_incoming_frames(next_seq),
                        ClientState::Closing => return true,
                    };
                    if !ok {
                        return false;
                    }
                    if self.state == ClientState::Closing {
                        return true;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return false,
            }
        }
        true
    }

    fn try_complete_handshake(&mut self, next_seq: &mut u64) -> bool {
        let Some(header_end) = self
            .read_buf
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .map(|i| i + 4)
        else {
            return self.read_buf.len() <= MAX_HANDSHAKE_BYTES;
        };
        if header_end > MAX_HANDSHAKE_BYTES {
            return false;
        }
        let Ok(req) = core::str::from_utf8(&self.read_buf[..header_end]) else {
            return false;
        };
        let Some(accept) = parse_ws_upgrade_request(req) else {
            let _ = self.enqueue(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n");
            let _ = self.flush_nonblocking();
            self.enter_closing();
            return true;
        };

        self.read_buf.drain(..header_end);
        self.state = ClientState::Open;
        const UPGRADE: &[u8] = b"HTTP/1.1 101 Switching Protocols\r\n\
            Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: ";
        if !self.enqueue(UPGRADE) || !self.enqueue(&accept) || !self.enqueue(b"\r\n\r\n") {
            return false;
        }
        if !self.flush_nonblocking() {
            return false;
        }
        // Process any WebSocket frames piggybacked immediately after the HTTP upgrade.
        self.process_incoming_frames(next_seq)
    }

    fn process_incoming_frames(&mut self, next_seq: &mut u64) -> bool {
        loop {
            if self.read_buf.len() < 2 {
                return true;
            }
            let b0 = self.read_buf[0];
            let b1 = self.read_buf[1];
            let fin = (b0 & 0x80) != 0;
            let rsv = b0 & 0x70;
            let opcode = b0 & 0x0F;
            let masked = (b1 & 0x80) != 0;
            // RFC 6455 §5.1 (client masking), §5.2 (RSV1-3 must be zero), §5.5 (control frames).
            if !masked || rsv != 0 {
                return self.close_with_code(1002);
            }
            let valid_opcode = matches!(opcode, 0x0 | 0x1 | 0x2 | 0x8 | 0x9 | 0xA);
            if !valid_opcode {
                return self.close_with_code(1002);
            }
            let is_control = opcode >= 0x8;
            let raw_len = b1 & 0x7F;
            if is_control && (!fin || raw_len > 125) {
                return self.close_with_code(1002);
            }
            let mut offset = 2usize;
            let payload_len: usize = match raw_len {
                n @ 0..=125 => n as usize,
                126 => {
                    if self.read_buf.len() < offset + 2 {
                        return true;
                    }
                    let len = u16::from_be_bytes([self.read_buf[offset], self.read_buf[offset + 1]])
                        as usize;
                    if len < 126 {
                        return self.close_with_code(1002);
                    }
                    offset += 2;
                    len
                }
                127 => {
                    if self.read_buf.len() < offset + 8 {
                        return true;
                    }
                    let len = u64::from_be_bytes([
                        self.read_buf[offset],
                        self.read_buf[offset + 1],
                        self.read_buf[offset + 2],
                        self.read_buf[offset + 3],
                        self.read_buf[offset + 4],
                        self.read_buf[offset + 5],
                        self.read_buf[offset + 6],
                        self.read_buf[offset + 7],
                    ]);
                    offset += 8;
                    // RFC 6455 §5.2: the most significant bit of a 64-bit length MUST be 0.
                    if len <= u16::MAX as u64 || (len >> 63) != 0 {
                        return self.close_with_code(1002);
                    }
                    let Ok(len) = usize::try_from(len) else {
                        return self.close_with_code(1009);
                    };
                    len
                }
                _ => return self.close_with_code(1002),
            };
            let Some(frame_end) = offset
                .checked_add(4)
                .and_then(|n| n.checked_add(payload_len))
            else {
                return self.close_with_code(1009);
            };
            if frame_end > MAX_READ_BUF_BYTES {
                return self.close_with_code(1009);
            }
            if self.read_buf.len() < frame_end {
                return true;
            }
            let mask = [
                self.read_buf[offset],
                self.read_buf[offset + 1],
                self.read_buf[offset + 2],
                self.read_buf[offset + 3],
            ];
            let payload_start = offset + 4;
            let payload = &mut self.read_buf[payload_start..frame_end];
            for (i, byte) in payload.iter_mut().enumerate() {
                *byte ^= mask[i & 3];
            }

            match opcode {
                // Close (RFC 6455 §5.5.1 & §7.4.1)
                0x8 => {
                    if payload.len() == 1 {
                        return self.close_with_code(1002);
                    }
                    let reply_code: u16 = if payload.len() >= 2 {
                        let code = u16::from_be_bytes([payload[0], payload[1]]);
                        if !matches!(code, 1000..=1003 | 1007..=1011 | 3000..=4999) {
                            return self.close_with_code(1002);
                        }
                        if core::str::from_utf8(&payload[2..]).is_err() {
                            return self.close_with_code(1007);
                        }
                        code
                    } else {
                        1000
                    };
                    return self.close_with_code(reply_code);
                }
                0x9 => {
                    let mut pong = [0u8; 127];
                    pong[0] = 0x8a;
                    pong[1] = payload.len() as u8;
                    pong[2..2 + payload_len].copy_from_slice(payload);
                    if !self.enqueue(&pong[..2 + payload_len]) || !self.flush_nonblocking() {
                        return false;
                    }
                }
                0..=2 => {
                    let kind = match (opcode, self.fragment_opcode) {
                        (0, Some(kind)) => kind,
                        (1 | 2, None) => opcode,
                        _ => return self.close_with_code(1002),
                    };
                    if self.message.len() + payload.len() > MAX_READ_BUF_BYTES {
                        return self.close_with_code(1009);
                    }
                    self.message.extend_from_slice(payload);
                    self.fragment_opcode = (!fin).then_some(kind);
                    if fin {
                        // A UTF-8 code point can straddle continuation frames.
                        let command = if kind == 1 {
                            let Ok(text) = core::str::from_utf8(&self.message) else {
                                return self.close_with_code(1007);
                            };
                            LiveInspectorCommand::from_json(text)
                        } else {
                            LiveInspectorCommand::from_binary(&self.message)
                        };
                        self.message.clear();
                        if let Ok(cmd) = command {
                            if self.commands.len() >= MAX_COMMANDS {
                                self.policy_violated = true;
                                self.commands.clear();
                                return self.close_with_code(1008);
                            }
                            let seq = *next_seq;
                            *next_seq = next_seq.wrapping_add(1);
                            self.commands.push_back((seq, cmd));
                        }
                    }
                }
                0xA => {}
                _ => return self.close_with_code(1002),
            }
            self.read_buf.drain(..frame_end);
        }
    }
}

fn parse_ws_upgrade_request(req: &str) -> Option<[u8; 28]> {
    let mut lines = req.split("\r\n");
    let request_line = lines.next()?;
    let mut req_parts = request_line.split(' ');
    let method = req_parts.next()?;
    let target = req_parts.next()?;
    let version = req_parts.next()?;
    if method != "GET" || target.is_empty() || version != "HTTP/1.1" || req_parts.next().is_some() {
        return None;
    }
    let mut has_upgrade = false;
    let mut has_connection_upgrade = false;
    let mut has_version_13 = false;
    let mut key: Option<&str> = None;

    for line in lines {
        if line.is_empty() {
            break;
        }
        let (name, value) = line.split_once(':')?;
        let name = name.trim();
        let value = value.trim();
        if name.eq_ignore_ascii_case("upgrade")
            && value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("websocket"))
        {
            has_upgrade = true;
        } else if name.eq_ignore_ascii_case("connection")
            && value
                .split(',')
                .any(|tok| tok.trim().eq_ignore_ascii_case("upgrade"))
        {
            has_connection_upgrade = true;
        } else if name.eq_ignore_ascii_case("sec-websocket-version") && value == "13" {
            has_version_13 = true;
        } else if name.eq_ignore_ascii_case("sec-websocket-key")
            && !value.is_empty()
            && value.len() <= 128
        {
            key = Some(value);
        }
    }

    if has_upgrade && has_connection_upgrade && has_version_13 {
        key.map(accept_bytes)
    } else {
        None
    }
}

/// Non-blocking RFC 6455 server for binary messages, commands and [`LiveInspectorFrame`] JSON payloads.
///
/// Commands are unauthenticated host requests. Bind on a trusted interface and
/// validate permissions, handles, and step budgets before acting on requests.
/// Designed to be polled directly on the simulation thread (`accept_pending` / `broadcast_frame`)
/// without ever blocking physics stepping or allocating unbounded per-client buffers.
pub struct LiveInspectorServer {
    listener: TcpListener,
    text_buf: String,
    wire_buf: Vec<u8>,
    orphaned_commands: Commands,
    next_cmd_seq: u64,
    clients: Vec<ClientConn>,
    max_clients: usize,
    max_outbound_bytes: usize,
}

impl LiveInspectorServer {
    /// Binds a non-blocking TCP listener at `addr` (use `"127.0.0.1:0"` for an ephemeral port).
    ///
    /// # Errors
    ///
    /// Propagates [`std::io::Error`] if binding the socket or enabling non-blocking mode fails.
    pub fn bind(addr: impl ToSocketAddrs) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        Ok(Self {
            listener,
            text_buf: String::new(),
            wire_buf: Vec::new(),
            orphaned_commands: Commands::new(),
            next_cmd_seq: 0,
            clients: Vec::new(),
            max_clients: DEFAULT_MAX_CLIENTS,
            max_outbound_bytes: MAX_OUTBOUND_QUEUE_BYTES,
        })
    }

    fn retain_orphaned(orphaned: &mut Commands, removed: ClientConn) {
        if removed.policy_violated || removed.commands.is_empty() {
            return;
        }
        let mut merged =
            Commands::with_capacity((orphaned.len() + removed.commands.len()).min(MAX_COMMANDS));
        let mut left = core::mem::take(orphaned).into_iter().peekable();
        let mut right = removed.commands.into_iter().peekable();
        while merged.len() < MAX_COMMANDS {
            let next = match (left.peek(), right.peek()) {
                (Some(&(ls, _)), Some(&(rs, _))) => {
                    if ls <= rs {
                        left.next()
                    } else {
                        right.next()
                    }
                }
                (Some(_), None) => left.next(),
                (None, Some(_)) => right.next(),
                (None, None) => break,
            };
            if let Some(item) = next {
                merged.push_back(item);
            }
        }
        *orphaned = merged;
    }

    /// Caps the maximum simultaneous client connections accepted by this server (default `16`).
    pub fn with_max_clients(mut self, max_clients: usize) -> Self {
        self.max_clients = max_clients.max(1);
        self
    }

    /// Caps the per-client outbound write queue in bytes (default `2 MiB`, floored safely at
    /// `512` bytes so RFC 6455 upgrade responses and control frames always fit).
    ///
    /// Slow or stalled clients whose queued outbound bytes would exceed this cap are
    /// disconnected immediately to keep physics stepping bounded.
    pub fn with_max_outbound_bytes(mut self, max_bytes: usize) -> Self {
        self.max_outbound_bytes = max_bytes.max(MIN_OUTBOUND_QUEUE_BYTES);
        self
    }

    /// Configured per-client outbound queue ceiling in bytes.
    pub fn max_outbound_bytes(&self) -> usize {
        self.max_outbound_bytes
    }

    /// Returns the bound local socket address.
    ///
    /// # Errors
    ///
    /// Propagates [`std::io::Error`] if querying the bound listener address fails.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Number of open, handshaked WebSocket clients currently connected.
    pub fn client_count(&self) -> usize {
        self.clients
            .iter()
            .filter(|c| c.state == ClientState::Open)
            .count()
    }

    /// Number of TCP clients still completing the HTTP WebSocket upgrade handshake.
    pub fn pending_count(&self) -> usize {
        self.clients
            .iter()
            .filter(|c| c.state == ClientState::Handshaking)
            .count()
    }

    /// Prunes timed-out/dead/closing clients, accepts bounded queued TCP connections, drives
    /// non-blocking RFC 6455 handshakes, responds to Ping/Close control frames, and flushes
    /// queued writes.
    ///
    /// Returns the current number of open WebSocket clients.
    pub fn accept_pending(&mut self) -> usize {
        // 1. Prune timed-out Slowloris handshakes, dead sockets, and finished Closing clients
        //    BEFORE enforcing `self.max_clients` so freed slots are immediately reusable.
        let mut idx = 0;
        while idx < self.clients.len() {
            if self.clients[idx].poll_lifecycle(&mut self.next_cmd_seq) {
                idx += 1;
            } else {
                let removed = self.clients.swap_remove(idx);
                Self::retain_orphaned(&mut self.orphaned_commands, removed);
            }
        }

        // 2. Cap accept() iterations per poll so connection floods cannot stall physics.
        let prev_len = self.clients.len();
        let max_accepts = self.max_clients.saturating_mul(2).max(16);
        for _ in 0..max_accepts {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    if self.clients.len() >= self.max_clients {
                        drop(stream);
                        continue;
                    }
                    if stream.set_nonblocking(true).is_ok() {
                        let _ = stream.set_nodelay(true);
                        self.clients
                            .push(ClientConn::new(stream, self.max_outbound_bytes));
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }

        // 3. Immediately poll newly accepted sockets so ready HTTP upgrades complete on the
        //    same tick without re-polling pre-existing clients.
        if self.clients.len() > prev_len {
            let mut i = prev_len;
            while i < self.clients.len() {
                if self.clients[i].poll_lifecycle(&mut self.next_cmd_seq) {
                    i += 1;
                } else {
                    let removed = self.clients.swap_remove(i);
                    Self::retain_orphaned(&mut self.orphaned_commands, removed);
                }
            }
        }

        self.client_count()
    }

    /// Serializes `frame` to canonical JSON and broadcasts it as an RFC 6455 text frame to
    /// all open WebSocket clients without blocking.
    ///
    /// Polls pending connections first and returns `0` immediately before serializing JSON
    /// whenever no open browser client is connected.
    pub fn broadcast_frame(&mut self, frame: &LiveInspectorFrame) -> usize {
        self.broadcast_lazy(|out| frame.write_json(out))
    }

    fn broadcast_lazy(&mut self, build: impl FnOnce(&mut String)) -> usize {
        if self.accept_pending() == 0 {
            return 0;
        }
        self.text_buf.clear();
        build(&mut self.text_buf);
        self.wire_buf.clear();
        encode_ws_frame(1, self.text_buf.as_bytes(), &mut self.wire_buf);
        self.deliver()
    }

    /// Send an arbitrary text message, reusing the server's wire buffer.
    pub fn broadcast_text(&mut self, text: &str) -> usize {
        self.broadcast(1, text.as_bytes())
    }

    /// Send a binary message to all open clients using opcode 2.
    pub fn broadcast_binary(&mut self, payload: &[u8]) -> usize {
        self.broadcast(2, payload)
    }

    /// Pop the oldest command collected by `accept_pending` or a broadcast.
    /// Invalid commands are ignored. Each client has an isolated 256-entry FIFO;
    /// overflowing a client's quota closes only that client with `1008` and drops
    /// its unpolled flood without evicting other clients' commands. Commands from
    /// cleanly disconnected clients remain ordered by global receive sequence.
    pub fn poll_command(&mut self) -> Option<LiveInspectorCommand> {
        let mut best: Option<(u64, Option<usize>)> =
            self.orphaned_commands.front().map(|&(seq, _)| (seq, None));
        for (idx, client) in self.clients.iter().enumerate() {
            if let Some(&(seq, _)) = client.commands.front()
                && best.is_none_or(|(bseq, _)| seq < bseq)
            {
                best = Some((seq, Some(idx)));
            }
        }
        match best {
            Some((_, None)) => self.orphaned_commands.pop_front().map(|(_, cmd)| cmd),
            Some((_, Some(idx))) => self.clients[idx].commands.pop_front().map(|(_, cmd)| cmd),
            None => None,
        }
    }

    /// Append all collected commands in receive order, retaining queue capacity.
    pub fn drain_commands(&mut self, out: &mut Vec<LiveInspectorCommand>) {
        while let Some(cmd) = self.poll_command() {
            out.push(cmd);
        }
    }

    fn broadcast(&mut self, opcode: u8, payload: &[u8]) -> usize {
        if self.accept_pending() == 0 {
            return 0;
        }
        self.wire_buf.clear();
        encode_ws_frame(opcode, payload, &mut self.wire_buf);
        self.deliver()
    }

    fn deliver(&mut self) -> usize {
        let mut delivered = 0usize;
        let mut idx = 0;
        while idx < self.clients.len() {
            let keep = {
                let c = &mut self.clients[idx];
                if c.state != ClientState::Open {
                    c.state == ClientState::Handshaking
                        || (c.state == ClientState::Closing && c.has_pending_write())
                } else if !c.enqueue(&self.wire_buf) || !c.flush_nonblocking() {
                    false
                } else {
                    delivered += 1;
                    true
                }
            };
            if keep {
                idx += 1;
            } else {
                let removed = self.clients.swap_remove(idx);
                Self::retain_orphaned(&mut self.orphaned_commands, removed);
            }
        }
        delivered
    }

    #[cfg(test)]
    pub(super) fn backdate_handshakes_for_test(&mut self, age: Duration) {
        for c in &mut self.clients {
            if c.state == ClientState::Handshaking {
                c.connected_at -= age;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::format;
    #[cfg(feature = "std")]
    #[test]
    fn rfc6455_websocket_accept_matches_standard_vector() {
        assert_eq!(
            compute_websocket_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="
        );
    }

    #[cfg(feature = "std")]
    fn connect_nonblocking(addr: std::net::SocketAddr) -> std::net::TcpStream {
        let s = std::net::TcpStream::connect(addr).unwrap();
        s.set_nodelay(true).unwrap();
        s.set_nonblocking(true).unwrap();
        s
    }

    #[cfg(feature = "std")]
    fn poll_until(
        server: &mut LiveInspectorServer,
        desc: &str,
        mut pred: impl FnMut(&LiveInspectorServer) -> bool,
    ) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            server.accept_pending();
            if pred(server) {
                return;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for server condition: {desc} (clients={}, pending={})",
                server.client_count(),
                server.pending_count()
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[cfg(feature = "std")]
    fn write_all_polling(
        server: &mut LiveInspectorServer,
        stream: &mut std::net::TcpStream,
        mut data: &[u8],
    ) {
        use std::io::Write;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !data.is_empty() {
            server.accept_pending();
            match stream.write(data) {
                Ok(0) => panic!("unexpected zero-byte write"),
                Ok(n) => data = &data[n..],
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted =>
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out writing test bytes"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => panic!("unexpected write error: {e:?}"),
            }
        }
    }

    #[cfg(feature = "std")]
    fn read_http_headers_polling(
        server: &mut LiveInspectorServer,
        stream: &mut std::net::TcpStream,
    ) -> String {
        use std::io::Read;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut resp = Vec::new();
        let mut b = [0u8; 1];
        while !resp.ends_with(b"\r\n\r\n") {
            server.accept_pending();
            match stream.read(&mut b) {
                Ok(0) => panic!("unexpected EOF reading HTTP response"),
                Ok(_) => {
                    resp.push(b[0]);
                    assert!(resp.len() < 2048);
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::Interrupted =>
                {
                    assert!(
                        std::time::Instant::now() < deadline,
                        "timed out reading HTTP response headers"
                    );
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err(e) => panic!("unexpected read error: {e:?}"),
            }
        }
        String::from_utf8(resp).unwrap()
    }

    #[cfg(feature = "std")]
    #[test]
    fn slowloris_handshake_timeout_evicts_stalled_client() {
        use std::time::Duration;

        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let mut stalled = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut stalled, b"GET /inspector HTTP/1.1\r\n");

        poll_until(&mut server, "slowloris pending", |s| s.pending_count() == 1);
        assert_eq!(server.client_count(), 0);

        // Backdate handshake timestamp past the 5-second Slowloris cutoff -> evicted cleanly.
        server.backdate_handshakes_for_test(Duration::from_secs(6));
        server.accept_pending();
        assert_eq!(server.pending_count(), 0);
        assert_eq!(server.client_count(), 0);
    }

    #[cfg(feature = "std")]
    #[test]
    fn prune_before_cap_frees_timed_out_slot_for_incoming_client_on_same_poll() {
        use std::time::Duration;

        let mut server = LiveInspectorServer::bind("127.0.0.1:0")
            .unwrap()
            .with_max_clients(1);
        let addr = server.local_addr().unwrap();

        // Fill the single slot with a stalled Slowloris connection.
        let mut stalled = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut stalled, b"GET /inspector HTTP/1.1\r\n");
        poll_until(&mut server, "stalled slot filled", |s| {
            s.pending_count() == 1
        });

        // Expire the stalled slot and immediately queue a valid client BEFORE polling.
        server.backdate_handshakes_for_test(Duration::from_secs(6));
        let mut fresh = connect_nonblocking(addr);
        let req = format!(
            "GET /inspector HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        write_all_polling(&mut server, &mut fresh, req.as_bytes());
        poll_until(&mut server, "fresh client promoted", |s| {
            s.client_count() == 1
        });
        assert_eq!(server.pending_count(), 0);

        let resp = read_http_headers_polling(&mut server, &mut fresh);
        assert!(resp.starts_with("HTTP/1.1 101 Switching Protocols\r\n"));
    }

    #[cfg(feature = "std")]
    #[test]
    fn broadcast_zero_client_fast_path_skips_json_serialization() {
        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();

        // 0 clients connected: builder closure must NOT be invoked.
        let mut serialized = false;
        assert_eq!(
            server.broadcast_lazy(|out| {
                serialized = true;
                out.push_str("{}")
            }),
            0
        );
        assert!(!serialized);

        // Even with a pending (non-open) handshake client, builder closure must NOT be invoked.
        let mut pending = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut pending, b"GET /inspector HTTP/1.1\r\n");
        poll_until(&mut server, "pending handshake", |s| s.pending_count() == 1);
        assert_eq!(server.client_count(), 0);

        assert_eq!(
            server.broadcast_lazy(|out| {
                serialized = true;
                out.push_str("{}")
            }),
            0
        );
        assert!(!serialized);

        // Complete the handshake -> now the closure IS invoked and delivered.
        let rest = format!(
            "Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        write_all_polling(&mut server, &mut pending, rest.as_bytes());
        poll_until(&mut server, "pending upgraded", |s| s.client_count() == 1);

        let delivered = server.broadcast_lazy(|out| {
            serialized = true;
            out.push_str("{\"ok\":true}")
        });
        assert_eq!(delivered, 1);
        assert!(serialized);
    }

    #[cfg(feature = "std")]
    #[test]
    fn with_max_outbound_bytes_floors_safely_and_evicts_oversized_broadcast() {
        let mut server = LiveInspectorServer::bind("127.0.0.1:0")
            .unwrap()
            .with_max_outbound_bytes(1);
        // Safely floored so HTTP 101 upgrade response always fits.
        assert_eq!(server.max_outbound_bytes(), 512);

        let addr = server.local_addr().unwrap();
        let mut cli = connect_nonblocking(addr);
        let req = format!(
            "GET /inspector HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        write_all_polling(&mut server, &mut cli, req.as_bytes());
        poll_until(&mut server, "outbound cap client open", |s| {
            s.client_count() == 1
        });

        // Broadcast a payload exceeding the 512-byte outbound cap -> client is dropped cleanly.
        let big = "x".repeat(600);
        assert_eq!(server.broadcast_text(&big), 0);
        assert_eq!(server.client_count(), 0);
    }

    fn masked(first: u8, bytes: &[u8]) -> Vec<u8> {
        let mask = [1, 2, 3, 4];
        let mut frame = alloc::vec![first, 0x80 | bytes.len() as u8];
        frame.extend(mask);
        frame.extend(bytes.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
        frame
    }
    fn memory_client() -> ClientConn<io::Cursor<Vec<u8>>> {
        let mut c = ClientConn::new(io::Cursor::new(Vec::new()), 512);
        c.state = ClientState::Open;
        c
    }
    #[test]
    fn fragmented_commands_and_interleaved_ping() {
        let mut c = memory_client();
        let mut seq = 0u64;
        let frames = [
            masked(1, br#"{"cmd":"pa"#),
            masked(0x89, b"x"),
            masked(0x80, br#"use"}"#),
            masked(2, &[2, 3]),
            masked(0x80, &[0; 3]),
            masked(1, &[0xe2]),
            masked(0x80, &[0x82, 0xac]),
        ];
        for b in frames.into_iter().flatten() {
            c.read_buf.push(b);
            assert!(c.process_incoming_frames(&mut seq));
        }
        let received: Vec<_> = c.commands.iter().map(|&(_, cmd)| cmd).collect();
        assert_eq!(
            received,
            [
                LiveInspectorCommand::Pause,
                LiveInspectorCommand::Step { count: 3 }
            ]
        );
        assert_eq!(c.stream.get_ref(), &[0x8a, 1, b'x']);
        assert!(c.state == ClientState::Open);
    }
    #[test]
    fn invalid_text_closes_1007_but_binary_is_opaque() {
        for fragmented in [false, true] {
            let mut c = memory_client();
            let mut seq = 0u64;
            c.read_buf.extend(masked(0x82, &[0xff]));
            if fragmented {
                c.read_buf.extend(masked(1, &[0xc2]));
                c.read_buf.extend(masked(0x80, b"a"));
            } else {
                c.read_buf.extend(masked(0x81, &[0xff]));
            }
            assert!(c.process_incoming_frames(&mut seq));
            assert!(c.commands.is_empty());
            assert_eq!(c.stream.get_ref(), &[0x88, 2, 3, 239]);
            assert!(c.state == ClientState::Closing);
        }
    }
    #[test]
    fn bounded_queue_and_fragment_budget() {
        let mut c = memory_client();
        let mut seq = 0u64;
        for _ in 0..=MAX_COMMANDS {
            c.read_buf.extend(masked(0x82, &[0]));
        }
        assert!(c.process_incoming_frames(&mut seq));
        assert!(c.policy_violated);
        assert!(c.commands.is_empty());
        assert_eq!(c.stream.get_ref(), &[0x88, 2, 3, 240]);
        let mut c = memory_client();
        c.fragment_opcode = Some(1);
        c.message.resize(MAX_READ_BUF_BYTES, 0);
        c.read_buf.extend(masked(0x80, b"x"));
        assert!(c.process_incoming_frames(&mut seq));
        assert_eq!(c.stream.get_ref(), &[0x88, 2, 3, 241]);
    }

    #[test]
    fn upgrade_and_piggybacked_command_without_socket() {
        let mut c = ClientConn::new(io::Cursor::new(Vec::new()), 512);
        let mut seq = 0u64;
        c.read_buf.extend_from_slice(
            b"GET / HTTP/1.1\r\nHost: localhost\r\n\
            Upgrade: websocket\r\nConnection: Upgrade\r\n\
            Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
        );
        c.read_buf.extend(masked(0x81, br#"{"cmd":"resume"}"#));
        assert!(c.try_complete_handshake(&mut seq));
        let received: Vec<_> = c.commands.iter().map(|&(_, cmd)| cmd).collect();
        assert_eq!(received, [LiveInspectorCommand::Resume]);
        assert_eq!(
            c.stream.get_ref(),
            b"HTTP/1.1 101 Switching Protocols\r\n\
            Upgrade: websocket\r\nConnection: Upgrade\r\n\
            Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n\r\n"
        );
    }

    #[cfg(feature = "std")]
    #[test]
    fn noisy_client_command_flood_does_not_disconnect_innocent_client() {
        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let req = format!(
            "GET / HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        let mut noisy = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut noisy, req.as_bytes());
        poll_until(&mut server, "noisy connected", |s| s.client_count() == 1);

        let mut innocent = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut innocent, req.as_bytes());
        poll_until(&mut server, "innocent connected", |s| s.client_count() == 2);

        let mut flood = Vec::new();
        for _ in 0..MAX_COMMANDS {
            flood.extend(masked(0x82, &[0]));
        }
        write_all_polling(&mut server, &mut noisy, &flood);

        let resume = masked(0x82, &[1]);
        write_all_polling(&mut server, &mut innocent, &resume);
        poll_until(&mut server, "innocent command buffered", |s| {
            s.clients.iter().any(|c| {
                c.commands
                    .iter()
                    .any(|&(_, cmd)| cmd == LiveInspectorCommand::Resume)
            })
        });
        assert_eq!(server.client_count(), 2);

        let overflow = masked(0x82, &[0]);
        write_all_polling(&mut server, &mut noisy, &overflow);
        poll_until(&mut server, "noisy closed", |s| s.client_count() == 1);

        let mut drained = Vec::new();
        server.drain_commands(&mut drained);
        assert_eq!(drained, [LiveInspectorCommand::Resume]);
    }

    #[cfg(feature = "std")]
    #[test]
    fn out_of_order_disconnect_preserves_fifo_and_flood_does_not_evict_honest_orphans() {
        let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
        let addr = server.local_addr().unwrap();
        let req = format!(
            "GET / HTTP/1.1\r\n\
             Host: {addr}\r\n\
             Upgrade: websocket\r\n\
             Connection: Upgrade\r\n\
             Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\
             Sec-WebSocket-Version: 13\r\n\r\n"
        );
        let mut client_a = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut client_a, req.as_bytes());
        poll_until(&mut server, "client_a open", |s| s.client_count() == 1);

        let mut client_b = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut client_b, req.as_bytes());
        poll_until(&mut server, "client_b open", |s| s.client_count() == 2);

        let mut flooder = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut flooder, req.as_bytes());
        poll_until(&mut server, "flooder open", |s| s.client_count() == 3);

        // Client A sends seq 0 (Step 1), then Client B sends seq 1 (Step 2).
        let mut step1 = Vec::new();
        LiveInspectorCommand::Step { count: 1 }
            .write_binary(&mut step1)
            .unwrap();
        write_all_polling(&mut server, &mut client_a, &masked(0x82, &step1));
        poll_until(&mut server, "client_a queued", |s| {
            s.clients
                .iter()
                .any(|c| c.commands.iter().any(|&(seq, _)| seq == 0))
        });

        let mut step2 = Vec::new();
        LiveInspectorCommand::Step { count: 2 }
            .write_binary(&mut step2)
            .unwrap();
        write_all_polling(&mut server, &mut client_b, &masked(0x82, &step2));
        poll_until(&mut server, "client_b queued", |s| {
            s.clients
                .iter()
                .any(|c| c.commands.iter().any(|&(seq, _)| seq == 1))
        });

        // Client B disconnects BEFORE Client A, then Client A disconnects.
        drop(client_b);
        poll_until(&mut server, "client_b disconnected", |s| {
            s.client_count() == 2
        });
        drop(client_a);
        poll_until(&mut server, "client_a disconnected", |s| {
            s.client_count() == 1
        });

        // Flooder overflows its 256-entry quota and is closed with 1008.
        let mut flood = Vec::new();
        for _ in 0..=MAX_COMMANDS {
            flood.extend(masked(0x82, &[0]));
        }
        write_all_polling(&mut server, &mut flooder, &flood);
        poll_until(&mut server, "flooder evicted", |s| s.client_count() == 0);

        let mut drained = Vec::new();
        server.drain_commands(&mut drained);
        assert_eq!(
            drained,
            [
                LiveInspectorCommand::Step { count: 1 },
                LiveInspectorCommand::Step { count: 2 },
            ]
        );

        // Cleanly disconnecting client sending exactly MAX_COMMANDS must not evict older orphans.
        let mut honest = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut honest, req.as_bytes());
        poll_until(&mut server, "honest open", |s| s.client_count() == 1);
        let mut exact_cap = connect_nonblocking(addr);
        write_all_polling(&mut server, &mut exact_cap, req.as_bytes());
        poll_until(&mut server, "exact_cap open", |s| s.client_count() == 2);

        write_all_polling(&mut server, &mut honest, &masked(0x82, &step1));
        poll_until(&mut server, "honest queued", |s| {
            s.clients.iter().any(|c| !c.commands.is_empty())
        });
        drop(honest);
        poll_until(&mut server, "honest disconnected", |s| {
            s.client_count() == 1
        });

        let mut cap_burst = Vec::new();
        for _ in 0..MAX_COMMANDS {
            cap_burst.extend(masked(0x82, &[0]));
        }
        write_all_polling(&mut server, &mut exact_cap, &cap_burst);
        poll_until(&mut server, "exact_cap queued all", |s| {
            s.clients
                .first()
                .is_some_and(|c| c.commands.len() == MAX_COMMANDS)
        });
        drop(exact_cap);
        poll_until(&mut server, "exact_cap closed cleanly", |s| {
            s.client_count() == 0
        });

        drained.clear();
        server.drain_commands(&mut drained);
        assert_eq!(drained.len(), MAX_COMMANDS);
        assert_eq!(drained[0], LiveInspectorCommand::Step { count: 1 });
    }
}
