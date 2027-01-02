//! Integration tests for the `terrasculpt-mcp` JSON-RPC 2.0 server.

use terrasculpt_mcp::json::{JsonValue, encode_base64, parse_json};
use terrasculpt_mcp::mcp::{MCP_PROTOCOL_VERSION, McpServer};
use terrasculpt_mcp::renderer::encode_png_rgb;

#[test]
fn json_roundtrip_and_base64() {
    let raw = r#"{"id":1,"method":"tools/call","params":{"name":"sculpt","arguments":{"op":"raise","x":12.5,"flag":true,"tags":["a","b"],"none":null}}}"#;
    let parsed = parse_json(raw).expect("valid JSON");
    assert_eq!(
        parsed.get("method").and_then(JsonValue::as_str),
        Some("tools/call")
    );
    let reserialized = parsed.to_json_string();
    let reparsed = parse_json(&reserialized).expect("reserialized JSON");
    assert_eq!(parsed, reparsed);

    assert_eq!(encode_base64(b"hello"), "aGVsbG8=");
    assert_eq!(encode_base64(b""), "");
}

#[test]
fn png_encoder_produces_valid_signature_and_chunks() {
    let rgb = vec![128u8; 4 * 4 * 3];
    let png = encode_png_rgb(4, 4, &rgb);
    assert!(png.starts_with(&[137, 80, 78, 71, 13, 10, 26, 10]));
    assert_eq!(&png[12..16], b"IHDR");
    assert!(png.windows(4).any(|w| w == b"IDAT"));
    assert!(png.windows(4).any(|w| w == b"IEND"));
}

#[test]
fn mcp_handshake_and_tools_list() {
    let mut server = McpServer::new();

    let init_resp = server
        .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}"#)
        .expect("initialize response");
    let init_json = parse_json(&init_resp).expect("valid JSON");
    assert_eq!(
        init_json
            .get("result")
            .and_then(|r| r.get("protocolVersion"))
            .and_then(JsonValue::as_str),
        Some(MCP_PROTOCOL_VERSION)
    );

    // Notification should produce no response.
    assert!(
        server
            .handle_line(r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#)
            .is_none()
    );

    let list_resp = server
        .handle_line(r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
        .expect("tools/list response");
    let list_json = parse_json(&list_resp).expect("valid JSON");
    let tools = list_json
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(JsonValue::as_array)
        .expect("tools array");
    assert_eq!(tools.len(), 6);
}

#[test]
fn mcp_scene_sculpt_and_render_tools() {
    let mut server = McpServer::new();

    // Load flat scene.
    let load_resp = server
        .handle_line(
            r#"{"jsonrpc":"2.0","id":10,"method":"tools/call","params":{"name":"load_scene","arguments":{"preset":"flat"}}}"#,
        )
        .expect("load_scene response");
    assert!(load_resp.contains("Loaded scene 'flat'"));

    // Apply sculpt operation.
    let sculpt_resp = server
        .handle_line(
            r#"{"jsonrpc":"2.0","id":11,"method":"tools/call","params":{"name":"sculpt","arguments":{"op":"raise","x":16,"y":12,"z":16,"radius":5,"strength":4,"material":"stone"}}}"#,
        )
        .expect("sculpt response");
    assert!(sculpt_resp.contains("Applied 'raise'"));

    // Render single view.
    let view_resp = server
        .handle_line(
            r#"{"jsonrpc":"2.0","id":12,"method":"tools/call","params":{"name":"render_view","arguments":{"preset":"overview","width":96,"height":64,"mode":"shaded"}}}"#,
        )
        .expect("render_view response");
    let view_json = parse_json(&view_resp).expect("valid JSON");
    let content = view_json
        .get("result")
        .and_then(|r| r.get("content"))
        .and_then(JsonValue::as_array)
        .expect("content array");
    assert_eq!(content.len(), 2);
    assert_eq!(
        content[0].get("mimeType").and_then(JsonValue::as_str),
        Some("image/png")
    );
    let b64 = content[0]
        .get("data")
        .and_then(JsonValue::as_str)
        .expect("base64 data");
    // Base64 of PNG magic bytes `\x89PNG\r\n\x1a\n` starts with "iVBORw0KGgo".
    assert!(b64.starts_with("iVBORw0KGgo"));

    // Render 6-angle turnaround.
    let turn_resp = server
        .handle_line(
            r#"{"jsonrpc":"2.0","id":13,"method":"tools/call","params":{"name":"render_turnaround","arguments":{"tile_width":64,"tile_height":64,"mode":"wireframe"}}}"#,
        )
        .expect("render_turnaround response");
    assert!(turn_resp.contains("6-angle turnaround"));
    assert!(turn_resp.contains("iVBORw0KGgo"));

    // Render 3-panel diagnostic strip.
    let diag_resp = server
        .handle_line(
            r#"{"jsonrpc":"2.0","id":14,"method":"tools/call","params":{"name":"render_diagnostic","arguments":{"preset":"front","tile_width":64,"tile_height":64}}}"#,
        )
        .expect("render_diagnostic response");
    assert!(diag_resp.contains("3-panel diagnostic"));
    assert!(diag_resp.contains("iVBORw0KGgo"));
}

#[test]
fn mcp_error_handling() {
    let mut server = McpServer::new();

    let bad_json = server.handle_line("{not valid").expect("parse error");
    assert!(bad_json.contains("-32700"));

    let bad_method = server
        .handle_line(r#"{"jsonrpc":"2.0","id":1,"method":"unknown/method"}"#)
        .expect("method error");
    assert!(bad_method.contains("-32601"));

    let bad_op = server
        .handle_line(
            r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"sculpt","arguments":{"op":"explode"}}}"#,
        )
        .expect("tool error");
    assert!(bad_op.contains(r#""isError":true"#));
}
