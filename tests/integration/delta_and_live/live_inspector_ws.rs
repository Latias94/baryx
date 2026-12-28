//! End-to-end command delivery over a real masked RFC 6455 connection.
use baryx::foundation::id::BodyId;
use baryx::live_inspector::{LiveInspectorCommand::*, LiveInspectorServer};
use std::{
    io::{Read, Write},
    net::TcpStream,
    time::{Duration, Instant},
};

fn masked(opcode: u8, payload: &[u8], out: &mut Vec<u8>) {
    assert!(payload.len() <= 125);
    let mask = [0x12, 0x34, 0x56, 0x78];
    out.extend([0x80 | opcode, 0x80 | payload.len() as u8]);
    out.extend(mask);
    out.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
}
fn drive(server: &mut LiveInspectorServer, mut done: impl FnMut(&mut LiveInspectorServer) -> bool) {
    let start = Instant::now();
    loop {
        server.accept_pending();
        if done(server) {
            break;
        }
        assert!(start.elapsed() < Duration::from_secs(5));
        std::thread::yield_now();
    }
}
fn connect(server: &mut LiveInspectorServer) -> TcpStream {
    let mut client = TcpStream::connect(server.local_addr().unwrap()).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    client.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n").unwrap();
    drive(server, |s| s.client_count() == 1);
    let mut headers = Vec::new();
    let mut b = [0];
    while !headers.ends_with(b"\r\n\r\n") {
        client.read_exact(&mut b).unwrap();
        headers.push(b[0]);
    }
    assert!(headers.starts_with(b"HTTP/1.1 101"));
    client
}
#[test]
fn localhost_json_binary_commands_and_broadcast() {
    let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
    let mut client = connect(&mut server);
    let id = BodyId::from_raw(17, 2);
    let commands = [
        Pause,
        Resume,
        Step { count: 3 },
        Scrub { tick: 42 },
        Select { body_id: Some(id) },
        Select { body_id: None },
        PickDrag {
            body_id: id,
            target: [1., 2., 3.],
            active: true,
        },
    ];
    let mut frames = Vec::new();
    for cmd in commands {
        let mut text = String::new();
        cmd.write_json(&mut text).unwrap();
        masked(1, text.as_bytes(), &mut frames);
        let mut binary = Vec::new();
        cmd.write_binary(&mut binary).unwrap();
        masked(2, &binary, &mut frames);
    }
    client.write_all(&frames).unwrap();
    let mut received = Vec::new();
    drive(&mut server, |s| {
        if received.is_empty() {
            received.extend(s.poll_command());
        }
        s.drain_commands(&mut received);
        received.len() == 2 * commands.len()
    });
    assert!(
        received
            .into_iter()
            .eq(commands.into_iter().flat_map(|cmd| [cmd; 2]))
    );
    assert_eq!(server.broadcast_binary(b"BARYXLI1"), 1);
    let mut response = [0; 10];
    client.read_exact(&mut response).unwrap();
    assert_eq!(&response, b"\x82\x08BARYXLI1");
}
#[test]
fn localhost_invalid_utf8_closes_1007() {
    let mut server = LiveInspectorServer::bind("127.0.0.1:0").unwrap();
    let mut client = connect(&mut server);
    let mut frame = Vec::new();
    masked(1, &[0xff], &mut frame);
    client.write_all(&frame).unwrap();
    drive(&mut server, |s| s.client_count() == 0);
    let mut close = [0; 4];
    client.read_exact(&mut close).unwrap();
    assert_eq!(close, [0x88, 2, 3, 239]);
    assert!(server.poll_command().is_none());
}
