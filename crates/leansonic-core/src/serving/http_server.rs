//! Zero-dependency OpenAI-compatible HTTP/1.1 + SSE Server (`leansonic serve`, split in Issue #458).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use super::*;

// ============================================================================
// Zero-Dependency OpenAI-Compatible HTTP/1.1 + SSE Server (`leansonic serve`)
// ============================================================================

fn unix_timestamp_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_json_response(stream: &mut TcpStream, status_line: &str, json_body: &str) {
    let header = format!(
        "HTTP/1.1 {status_line}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        json_body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(json_body.as_bytes());
    let _ = stream.flush();
}

const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(10);
const HTTP_MAX_HEADER_BYTES: usize = 16 * 1024;

fn read_bounded_http_line(
    reader: &mut BufReader<impl Read>,
    line: &mut String,
    remaining_budget: &mut usize,
) -> Result<usize, bool> {
    // Returns `Ok(n_bytes)` when within `remaining_budget`, `Ok(0)` on EOF/I/O error,
    // or `Err(true)` if the header budget (`16 KiB`) was exceeded.
    line.clear();
    loop {
        let available = match reader.fill_buf() {
            Ok([]) => return Ok(line.len()),
            Ok(buf) => buf,
            Err(_) => return Ok(0),
        };
        let nl_pos = available.iter().position(|&b| b == b'\n');
        let take_len = nl_pos.map_or(available.len(), |p| p + 1);
        if take_len > *remaining_budget {
            reader.consume(take_len);
            return Err(true);
        }
        *remaining_budget -= take_len;
        line.push_str(&String::from_utf8_lossy(&available[..take_len]));
        let done = nl_pos.is_some();
        reader.consume(take_len);
        if done {
            return Ok(line.len());
        }
    }
}

fn parse_reserve_mib(body: &str) -> Result<usize, &'static str> {
    let key = "\"reserve_mib\"";
    let Some(pos) = body.find(key) else {
        return Err("missing `reserve_mib` integer field");
    };
    let rest = body[pos + key.len()..].trim_start();
    let Some(rest) = rest.strip_prefix(':') else {
        return Err("malformed JSON around `reserve_mib`");
    };
    let rest = rest.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.is_empty() {
        return Err("`reserve_mib` must be a non-negative integer");
    }
    digits
        .parse::<usize>()
        .map_err(|_| "`reserve_mib` integer overflow")
}

fn handle_http_connection(
    mut stream: TcpStream,
    leases: &SlotLeaseManager,
    vram_ctrl: &crate::elastic_slot_pool::BPauseController,
    default_model: &str,
    backend: &dyn ServingBackend,
) {
    let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let mut header_budget = HTTP_MAX_HEADER_BYTES;
    let mut request_line = String::new();
    match read_bounded_http_line(&mut reader, &mut request_line, &mut header_budget) {
        Ok(0) => return,
        Ok(_) => {}
        Err(_) => {
            write_json_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                "{\"error\":{\"message\":\"HTTP request headers exceed 16 KiB limit\"}}",
            );
            return;
        }
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        write_json_response(
            &mut stream,
            "400 Bad Request",
            "{\"error\":{\"message\":\"malformed HTTP request line\"}}",
        );
        return;
    }
    let method = parts[0];
    let path = parts[1].split('?').next().unwrap_or(parts[1]);

    let mut content_length = 0usize;
    let mut line = String::new();
    loop {
        match read_bounded_http_line(&mut reader, &mut line, &mut header_budget) {
            Ok(0) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {}
            Err(_) => {
                write_json_response(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "{\"error\":{\"message\":\"HTTP request headers exceed 16 KiB limit\"}}",
                );
                return;
            }
        }
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                match v.trim().parse::<usize>() {
                    Ok(len) => content_length = len,
                    Err(_) => {
                        write_json_response(
                            &mut stream,
                            "400 Bad Request",
                            "{\"error\":{\"message\":\"invalid Content-Length header\"}}",
                        );
                        return;
                    }
                }
            }
        }
    }

    if content_length > SERVE_MAX_HTTP_BODY_BYTES {
        write_json_response(
            &mut stream,
            "413 Payload Too Large",
            "{\"error\":{\"message\":\"HTTP payload exceeds SERVE_MAX_HTTP_BODY_BYTES\"}}",
        );
        return;
    }

    if method.eq_ignore_ascii_case("OPTIONS") {
        write_json_response(&mut stream, "204 No Content", "");
        return;
    }

    // Fail-closed loopback guard for privileged `POST /v1/vram` control route BEFORE reading
    // the request body (Issue #421): trusts only TCP `peer_addr()`, never spoofable headers.
    if method == "POST" && path == "/v1/vram" {
        let peer_ip = stream.peer_addr().ok().map(|a| a.ip());
        if !authorize_admin_vram_peer(peer_ip, false) {
            write_json_response(
                &mut stream,
                "403 Forbidden",
                "{\"error\":{\"message\":\"POST /v1/vram is restricted to loopback callers\"}}",
            );
            return;
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 && reader.read_exact(&mut body_bytes).is_err() {
        write_json_response(
            &mut stream,
            "400 Bad Request",
            "{\"error\":{\"message\":\"incomplete HTTP request body\"}}",
        );
        return;
    }
    let body = String::from_utf8_lossy(&body_bytes);

    match (method, path) {
        ("GET", "/health") => {
            let active = leases.active_count();
            let backend_lbl = json_escape(&backend.backend_label());
            let payload = format!(
                "{{\"status\":\"ok\",\"engine\":\"LeanSonic\",\"backend\":\"{backend_lbl}\",\"active_slots\":{active},\"max_slots\":{SERVE_MAX_HTTP_STREAMS}}}"
            );
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("GET", "/v1/models") => {
            let created = unix_timestamp_secs();
            let models: Vec<String> = backend
                .model_ids()
                .into_iter()
                .map(|id| {
                    format!(
                        "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{created},\"owned_by\":\"leansonic\"}}",
                        json_escape(&id)
                    )
                })
                .collect();
            let payload = format!("{{\"object\":\"list\",\"data\":[{}]}}", models.join(","));
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let is_chat = path == "/v1/chat/completions";
            let req = match parse_openai_generation_request(&body, default_model) {
                Ok(r) => r,
                Err(msg) => {
                    let err = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                        json_escape(msg)
                    );
                    write_json_response(&mut stream, "400 Bad Request", &err);
                    return;
                }
            };

            let Some(lease) = leases.try_acquire() else {
                write_json_response(
                    &mut stream,
                    "429 Too Many Requests",
                    "{\"error\":{\"message\":\"all 64 Blackwell serving slots are busy\"}}",
                );
                return;
            };

            let created = unix_timestamp_secs();
            let req_id = format!("chatcmpl-leansonic-s{}", lease.slot_id);

            if req.stream {
                // OpenAI SSE (`text/event-stream`) guarded by `SseProtocolGuard`!
                let sse_headers = "HTTP/1.1 200 OK\r\n\
                    Content-Type: text/event-stream; charset=utf-8\r\n\
                    Cache-Control: no-cache\r\n\
                    Access-Control-Allow-Origin: *\r\n\
                    Connection: close\r\n\r\n";
                if stream.write_all(sse_headers.as_bytes()).is_err() {
                    return;
                }

                let mut guard = SseProtocolGuard::new();
                guard
                    .transition(SseFrameKind::RoleHeader)
                    .expect("valid initial SSE role frame");
                let (model_name, _) = resolve_program(&req.model);

                if is_chat {
                    let role_frame = format!(
                        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
                    );
                    if stream.write_all(role_frame.as_bytes()).is_err() {
                        return;
                    }
                }
                let _ = stream.flush();

                let mut write_failed = false;
                let prompt_tokens_est = tokenize_prompt(&req.prompt).len();
                let mut streamed_chunks = 0usize;
                let gen_res = backend.generate(&req, lease.slot_id, &mut |piece| {
                    if write_failed || piece.is_empty() {
                        return;
                    }
                    guard
                        .transition(SseFrameKind::ContentDelta)
                        .expect("valid SSE content delta transition");
                    streamed_chunks += 1;
                    let escaped = json_escape(piece);
                    let cont_usage = if req.continuous_usage_stats {
                        let tot = prompt_tokens_est + streamed_chunks;
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{prompt_tokens_est},\"completion_tokens\":{streamed_chunks},\"total_tokens\":{tot}}}"
                        )
                    } else {
                        String::new()
                    };
                    let chunk = if is_chat {
                        format!(
                            "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{escaped}\"}},\"finish_reason\":null}}]{cont_usage}}}\n\n"
                        )
                    } else {
                        format!(
                            "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"text\":\"{escaped}\",\"finish_reason\":null}}]{cont_usage}}}\n\n"
                        )
                    };
                    if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                        write_failed = true;
                    }
                });

                match gen_res {
                    Ok(out) if !write_failed => {
                        guard
                            .transition(SseFrameKind::FinishChunk(out.finish_reason))
                            .expect("valid SSE finish chunk transition");
                        let fin_str = out.finish_reason.as_openai_str();
                        let finish_frame = if is_chat {
                            format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{fin_str}\"}}]}}\n\n",
                                out.model
                            )
                        } else {
                            format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{fin_str}\"}}]}}\n\n",
                                out.model
                            )
                        };
                        let _ = stream.write_all(finish_frame.as_bytes());

                        if req.include_usage {
                            guard
                                .transition(SseFrameKind::UsageChunk)
                                .expect("valid SSE usage chunk transition");
                            let obj = if is_chat {
                                "chat.completion.chunk"
                            } else {
                                "text_completion"
                            };
                            let usage_frame = format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"{obj}\",\"created\":{created},\"model\":\"{}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}\n\n",
                                out.model,
                                out.usage.prompt_tokens,
                                out.usage.completion_tokens,
                                out.usage.total_tokens
                            );
                            let _ = stream.write_all(usage_frame.as_bytes());
                        }

                        guard
                            .transition(SseFrameKind::DoneSentinel)
                            .expect("valid SSE [DONE] sentinel transition");
                        debug_assert!(guard.is_terminated());
                        let _ = stream.write_all(b"data: [DONE]\n\n");
                        let _ = stream.flush();
                    }
                    Err(err_msg) if !write_failed => {
                        let err_frame = format!(
                            "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                            json_escape(&err_msg)
                        );
                        let _ = stream.write_all(err_frame.as_bytes());
                        let _ = stream.flush();
                    }
                    _ => {}
                }
            } else {
                let out = match backend.generate(&req, lease.slot_id, &mut |_| {}) {
                    Ok(o) => o,
                    Err(err_msg) => {
                        let status = if err_msg.contains("exceed") || err_msg.contains("empty") {
                            "400 Bad Request"
                        } else {
                            "500 Internal Server Error"
                        };
                        let err = format!(
                            "{{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}",
                            json_escape(&err_msg)
                        );
                        write_json_response(&mut stream, status, &err);
                        return;
                    }
                };
                let escaped_text = json_escape(&out.text);
                let reasoning_kv = if out.reasoning_content.is_empty() {
                    String::new()
                } else {
                    format!(
                        ",\"reasoning_content\":\"{}\"",
                        json_escape(&out.reasoning_content)
                    )
                };
                let fin_str = out.finish_reason.as_openai_str();
                let resp = if is_chat {
                    format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{}\",\
                         \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{escaped_text}\"{reasoning_kv}}},\"finish_reason\":\"{fin_str}\"}}],\
                         \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                        out.model,
                        out.usage.prompt_tokens,
                        out.usage.completion_tokens,
                        out.usage.total_tokens
                    )
                } else {
                    format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\
                         \"choices\":[{{\"index\":0,\"text\":\"{escaped_text}\",\"finish_reason\":\"{fin_str}\"}}],\
                         \"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                        out.model,
                        out.usage.prompt_tokens,
                        out.usage.completion_tokens,
                        out.usage.total_tokens
                    )
                };
                write_json_response(&mut stream, "200 OK", &resp);
            }
        }
        ("GET", "/v1/vram") => {
            let (st, reserved_mib, expert_cache_mib, resize_count) = vram_ctrl.status();
            let state_str = match st {
                crate::elastic_slot_pool::BPauseState::Running => "running",
                crate::elastic_slot_pool::BPauseState::Pausing => "pausing",
                crate::elastic_slot_pool::BPauseState::Resizing => "resizing",
            };
            let payload = format!(
                "{{\"state\":\"{state_str}\",\"reserved_mib\":{reserved_mib},\"expert_cache_mib\":{expert_cache_mib},\"resize_count\":{resize_count}}}"
            );
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("POST", "/v1/vram") => match parse_reserve_mib(&body) {
            Ok(reserve_mib) => match vram_ctrl.request_reserve_mib(reserve_mib) {
                Ok(r) => {
                    let payload = format!(
                        "{{\"status\":\"ok\",\"reserved_mib\":{},\"expert_cache_mib\":{},\"pause_latency_us\":{},\"resize_count\":{}}}",
                        r.reserved_mib, r.expert_cache_mib, r.pause_latency_us, r.resize_count
                    );
                    write_json_response(&mut stream, "200 OK", &payload);
                }
                Err(msg) => {
                    let err = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"vram_floor_exceeded\"}}}}",
                        json_escape(&msg)
                    );
                    write_json_response(&mut stream, "409 Conflict", &err);
                }
            },
            Err(msg) => {
                let err = format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
                    json_escape(msg)
                );
                write_json_response(&mut stream, "400 Bad Request", &err);
            }
        },
        _ => {
            write_json_response(
                &mut stream,
                "404 Not Found",
                "{\"error\":{\"message\":\"unknown endpoint; supported: GET /health, GET /v1/models, GET/POST /v1/vram, POST /v1/chat/completions, POST /v1/completions\"}}",
            );
        }
    }
}

/// Bind and run the OpenAI-compatible HTTP/SSE server with a custom `ServingBackend` until `shutdown` is set.
pub fn serve_openai_http_with_listener_and_backend(
    listener: TcpListener,
    default_model: String,
    backend: Arc<dyn ServingBackend>,
    shutdown: Arc<AtomicBool>,
) -> std::io::Result<()> {
    let leases = Arc::new(SlotLeaseManager::new());
    let mib = 1024 * 1024;
    let default_pool = crate::elastic_slot_pool::ElasticSlotPool::new(
        16 * 1024 * mib,
        10 * 1024 * mib,
        512 * mib,
        2 * 1024 * mib,
        64 * mib,
        12,
    )
    .expect("default elastic slot pool invariants");
    let vram_ctrl = Arc::new(crate::elastic_slot_pool::BPauseController::new(
        default_pool,
    ));
    for incoming in listener.incoming() {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        if let Ok(stream) = incoming {
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            let leases_ref = Arc::clone(&leases);
            let vram_ref = Arc::clone(&vram_ctrl);
            let model_ref = default_model.clone();
            let backend_ref = Arc::clone(&backend);
            thread::spawn(move || {
                handle_http_connection(
                    stream,
                    &leases_ref,
                    &vram_ref,
                    &model_ref,
                    backend_ref.as_ref(),
                );
            });
        }
    }
    Ok(())
}

/// Bind and run the OpenAI-compatible HTTP/SSE server until `shutdown` is set.
pub fn serve_openai_http_with_listener(
    listener: TcpListener,
    default_model: String,
    shutdown: Arc<AtomicBool>,
) -> std::io::Result<()> {
    serve_openai_http_with_listener_and_backend(
        listener,
        default_model,
        Arc::new(SyntheticServingBackend),
        shutdown,
    )
}

pub fn serve_openai_http_with_backend(
    host: &str,
    port: u16,
    default_model: &str,
    backend: Arc<dyn ServingBackend>,
) -> std::io::Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    println!("=== LeanSonic OpenAI-Compatible Server Listening on http://{addr} ===");
    println!("  Default Model      : {default_model}");
    println!("  Execution Backend  : {}", backend.backend_label());
    println!(
        "  Max Concurrent Slots: {SERVE_MAX_HTTP_STREAMS} (Lean 4 DisjointSlotStateBands verified)"
    );
    println!("  Prefill Chunk Size : {PREFILL_CHUNK_TOKENS} tokens (0-ULP -p == serve parity)");
    println!("  Endpoints          : GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions");
    serve_openai_http_with_listener_and_backend(
        listener,
        default_model.to_string(),
        backend,
        Arc::new(AtomicBool::new(false)),
    )
}

pub fn serve_openai_http(host: &str, port: u16, default_model: &str) -> std::io::Result<()> {
    serve_openai_http_with_backend(host, port, default_model, Arc::new(SyntheticServingBackend))
}

/// Lean-verified (`authorizeAdminVramRoute`, Issue #421) fail-closed authorization check for
/// privileged `POST /v1/vram` control routes. Trusts only TCP `peer_addr().ip().is_loopback()`.
pub(crate) fn authorize_admin_vram_peer(peer_ip: Option<std::net::IpAddr>, has_auth: bool) -> bool {
    peer_ip.is_some_and(|ip| ip.is_loopback()) || has_auth
}
