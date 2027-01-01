//! Zero-dependency OpenAI-compatible HTTP/1.1 + SSE Server (`leansonic serve`, split in Issue #458).

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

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

/// Non-consuming OS half-close / hangup / error probe invoked ONLY when `MSG_PEEK` observes
/// unread bytes (`rc > 0`) in the socket receive buffer (`#1171`).
///
/// - Linux: `poll(fd, POLLRDHUP, timeout=0)` reports `POLLRDHUP | POLLHUP | POLLERR` behind
///   unread/pipelined bytes without consuming any byte.
/// - macOS: `kqueue` `EVFILT_READ` (`EV_EOF`) reports peer FIN behind unread bytes, paired
///   with `poll(0)` for `POLLHUP | POLLERR`, without consuming any byte.
#[cfg(unix)]
fn probe_peer_hangup_non_consuming_1171(fd: core::ffi::c_int) -> (bool, bool, bool) {
    #[repr(C)]
    struct PollFd {
        fd: core::ffi::c_int,
        events: i16,
        revents: i16,
    }
    const POLLERR: i16 = crate::generated_spec::POSIX_POLLERR_1581_SSOT;
    const POLLHUP: i16 = crate::generated_spec::POSIX_POLLHUP_1581_SSOT;
    #[cfg(target_os = "linux")]
    const POLLRDHUP: i16 = crate::generated_spec::POSIX_POLLRDHUP_1581_SSOT;
    extern "C" {
        fn poll(
            fds: *mut PollFd,
            nfds: core::ffi::c_ulong,
            timeout: core::ffi::c_int,
        ) -> core::ffi::c_int;
    }

    #[cfg(target_os = "linux")]
    let (poll_rdhup, poll_hup, poll_err) = {
        let mut pfd = PollFd {
            fd,
            events: POLLRDHUP,
            revents: 0,
        };
        let prc = unsafe { poll(&mut pfd, 1, 0) };
        if prc > 0 {
            (
                (pfd.revents & POLLRDHUP) != 0,
                (pfd.revents & POLLHUP) != 0,
                (pfd.revents & POLLERR) != 0,
            )
        } else {
            (false, false, false)
        }
    };

    #[cfg(target_os = "macos")]
    let (poll_rdhup, poll_hup, poll_err) = {
        let mut pfd = PollFd {
            fd,
            events: 0,
            revents: 0,
        };
        let prc = unsafe { poll(&mut pfd, 1, 0) };
        let (hup, err) = if prc > 0 {
            ((pfd.revents & POLLHUP) != 0, (pfd.revents & POLLERR) != 0)
        } else {
            (false, false)
        };
        // macOS does not define `POLLRDHUP`; `kqueue` `EVFILT_READ` sets `EV_EOF` (0x8000)
        // on peer TCP FIN even when unread bytes remain in the receive buffer.
        #[repr(C)]
        struct Kevent {
            ident: usize,
            filter: i16,
            flags: u16,
            fflags: u32,
            data: isize,
            udata: *mut core::ffi::c_void,
        }
        #[repr(C)]
        struct Timespec {
            tv_sec: i64,
            tv_nsec: i64,
        }
        const EVFILT_READ: i16 = crate::generated_spec::KQUEUE_EVFILT_READ_1581_SSOT;
        const EV_ADD: u16 = crate::generated_spec::KQUEUE_EV_ADD_1581_SSOT;
        const EV_ONESHOT: u16 = crate::generated_spec::KQUEUE_EV_ONESHOT_1581_SSOT;
        const EV_EOF: u16 = crate::generated_spec::KQUEUE_EV_EOF_1581_SSOT;
        extern "C" {
            fn kqueue() -> core::ffi::c_int;
            fn kevent(
                kq: core::ffi::c_int,
                changelist: *const Kevent,
                nchanges: core::ffi::c_int,
                eventlist: *mut Kevent,
                nevents: core::ffi::c_int,
                timeout: *const Timespec,
            ) -> core::ffi::c_int;
            fn close(fd: core::ffi::c_int) -> core::ffi::c_int;
        }
        let mut ev_eof = false;
        let kq = unsafe { kqueue() };
        if kq >= 0 {
            let change = Kevent {
                ident: fd as usize,
                filter: EVFILT_READ,
                flags: EV_ADD | EV_ONESHOT,
                fflags: 0,
                data: 0,
                udata: core::ptr::null_mut(),
            };
            let mut out = Kevent {
                ident: 0,
                filter: 0,
                flags: 0,
                fflags: 0,
                data: 0,
                udata: core::ptr::null_mut(),
            };
            let zero = Timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            let n = unsafe { kevent(kq, &change, 1, &mut out, 1, &zero) };
            if n > 0 && (out.flags & EV_EOF) != 0 {
                ev_eof = true;
            }
            unsafe {
                let _ = close(kq);
            }
        }
        (ev_eof, hup, err)
    };

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let (poll_rdhup, poll_hup, poll_err) = {
        let mut pfd = PollFd {
            fd,
            events: 0,
            revents: 0,
        };
        let prc = unsafe { poll(&mut pfd, 1, 0) };
        if prc > 0 {
            (
                false,
                (pfd.revents & POLLHUP) != 0,
                (pfd.revents & POLLERR) != 0,
            )
        } else {
            (false, false, false)
        }
    };

    (poll_rdhup, poll_hup, poll_err)
}

/// Non-mutating peer disconnect probe (`Issue #809`, `#1171`): uses `MSG_PEEK | MSG_DONTWAIT`
/// on Unix so `O_NONBLOCK` on the underlying `TcpStream` is NEVER mutated while the HTTP handler
/// thread writes SSE chunks. When unread/pipelined bytes cause `recv == 1`, additionally probes
/// `POLLRDHUP | POLLHUP | POLLERR` (Linux) / `EVFILT_READ EV_EOF` (macOS) via Lean 4 SSOT
/// `is_peer_disconnected_probe_1171_ir` without consuming a single unread byte.
#[cfg(unix)]
fn is_tcp_peer_disconnected(stream: &TcpStream) -> bool {
    use std::os::unix::io::AsRawFd;
    const MSG_PEEK: i32 = crate::generated_spec::POSIX_MSG_PEEK_1581_SSOT;
    #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd"))]
    const MSG_DONTWAIT: i32 = crate::generated_spec::POSIX_MSG_DONTWAIT_BSD_1581_SSOT;
    #[cfg(not(any(target_os = "macos", target_os = "freebsd", target_os = "openbsd")))]
    const MSG_DONTWAIT: i32 = crate::generated_spec::POSIX_MSG_DONTWAIT_LINUX_1581_SSOT;

    extern "C" {
        fn recv(
            sockfd: core::ffi::c_int,
            buf: *mut core::ffi::c_void,
            len: usize,
            flags: core::ffi::c_int,
        ) -> isize;
    }

    let fd = stream.as_raw_fd();
    let mut byte = 0u8;
    let rc = unsafe {
        recv(
            fd,
            (&mut byte as *mut u8).cast(),
            1,
            MSG_PEEK | MSG_DONTWAIT,
        )
    };
    let recv_eof = rc == 0;
    let recv_fatal_err = if rc < 0 {
        let kind = std::io::Error::last_os_error().kind();
        !matches!(
            kind,
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
        )
    } else {
        false
    };
    let recv_has_unread = rc > 0;
    let (poll_rdhup, poll_hup, poll_err) = if recv_has_unread {
        probe_peer_hangup_non_consuming_1171(fd)
    } else {
        (false, false, false)
    };
    crate::generated_low_ir::is_peer_disconnected_probe_1171_ir(
        recv_eof,
        recv_fatal_err,
        recv_has_unread,
        poll_rdhup,
        poll_hup,
        poll_err,
    )
}

#[cfg(not(unix))]
fn is_tcp_peer_disconnected(_stream: &TcpStream) -> bool {
    false
}

/// RAII background disconnect watcher (`Issue #809`): polls `is_tcp_peer_disconnected` every
/// `100 ms` on a cloned socket handle during both `stream: true` (early Prefill) and
/// `stream: false` generation, setting `cancel = true` immediately on client disconnect while
/// keeping zero syscalls on the GPU scheduler thread.
struct DisconnectMonitor {
    done: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl DisconnectMonitor {
    fn start(stream: &TcpStream, cancel: Arc<AtomicBool>) -> Self {
        let done = Arc::new(AtomicBool::new(false));
        let handle = stream.try_clone().ok().map(|cloned| {
            let done_bg = Arc::clone(&done);
            thread::spawn(move || {
                while !done_bg.load(Ordering::Relaxed) && !cancel.load(Ordering::Relaxed) {
                    if is_tcp_peer_disconnected(&cloned) {
                        cancel.store(true, Ordering::Relaxed);
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            })
        });
        Self { done, handle }
    }
}

impl Drop for DisconnectMonitor {
    fn drop(&mut self) {
        self.done.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Issue `#1389`: Reconcile HTTP `finish_reason` against the actually formatted OpenAI `tool_calls`
/// payload via Lean 4 SSOT `http_reconcile_finish_reason_1389_ir` so `"finish_reason":"tool_calls"`
/// is structurally impossible when `tool_calls` is empty.
#[inline]
pub(crate) fn reconcile_http_finish_reason(
    raw: FinishReason,
    valid_tool_calls_count: usize,
    hit_max_tokens: bool,
) -> FinishReason {
    let raw_code = match raw {
        FinishReason::Stop => 0u64,
        FinishReason::Length => 1u64,
        FinishReason::ToolCalls => 2u64,
    };
    match crate::generated_low_ir::http_reconcile_finish_reason_1389_ir(
        raw_code,
        valid_tool_calls_count as u64,
        hit_max_tokens,
    ) {
        2 => FinishReason::ToolCalls,
        1 => FinishReason::Length,
        _ => FinishReason::Stop,
    }
}

/// Coalesces the terminal SSE frames (`FinishChunk` + optional `UsageChunk` + `data: [DONE]\n\n`)
/// into a single contiguous buffer (`#654`) so the server emits 1 `write_all` + `flush` instead of
/// 2–3 small writes while preserving the exact `SseProtocolGuard` transition sequence.
#[cfg(test)]
pub(crate) fn build_terminal_sse_burst(
    guard: &mut SseProtocolGuard,
    is_chat: bool,
    req_id: &str,
    created: u64,
    out: &GenerationOutput,
    include_usage: bool,
) -> String {
    build_terminal_sse_burst_with_finish(
        guard,
        is_chat,
        req_id,
        created,
        out,
        out.finish_reason,
        include_usage,
    )
}

pub(crate) fn build_terminal_sse_burst_with_finish(
    guard: &mut SseProtocolGuard,
    is_chat: bool,
    req_id: &str,
    created: u64,
    out: &GenerationOutput,
    finish_reason: FinishReason,
    include_usage: bool,
) -> String {
    guard
        .transition(SseFrameKind::FinishChunk(finish_reason))
        .expect("valid SSE finish chunk transition");
    let fin_str = finish_reason.as_openai_str();
    let mut burst = String::with_capacity(if include_usage { 512 } else { 256 });
    if is_chat {
        burst.push_str(&format!(
            "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{fin_str}\"}}]}}\n\n",
            out.model
        ));
    } else {
        burst.push_str(&format!(
            "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":\"{fin_str}\"}}]}}\n\n",
            out.model
        ));
    }

    if include_usage {
        guard
            .transition(SseFrameKind::UsageChunk)
            .expect("valid SSE usage chunk transition");
        let obj = if is_chat {
            "chat.completion.chunk"
        } else {
            "text_completion"
        };
        let usage_json = out.usage.to_json_object();
        burst.push_str(&format!(
            "data: {{\"id\":\"{req_id}\",\"object\":\"{obj}\",\"created\":{created},\"model\":\"{}\",\"choices\":[],\"usage\":{usage_json}}}\n\n",
            out.model
        ));
    }

    guard
        .transition(SseFrameKind::DoneSentinel)
        .expect("valid SSE [DONE] sentinel transition");
    burst.push_str("data: [DONE]\n\n");
    burst
}

fn write_json_response(stream: &mut TcpStream, status_line: &str, json_body: &str) {
    write_json_response_with_extra_headers(stream, status_line, "", json_body);
}

fn write_json_response_with_extra_headers(
    stream: &mut TcpStream,
    status_line: &str,
    extra_headers: &str,
    json_body: &str,
) {
    let header = format!(
        "HTTP/1.1 {status_line}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, X-Session-Id\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         {extra_headers}\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n",
        json_body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(json_body.as_bytes());
    let _ = stream.flush();
}

const HTTP_READ_TIMEOUT: Duration =
    Duration::from_secs(crate::generated_spec::HTTP_READ_TIMEOUT_SECS_SSOT);
const HTTP_MAX_HEADER_BYTES: usize = crate::generated_spec::HTTP_MAX_HEADER_BYTES_SSOT;
const HTTP_MAX_HEADER_DURATION_MS: u64 = crate::generated_spec::HTTP_MAX_HEADER_DURATION_MS_SSOT;
const HTTP_MIN_BODY_RATE_BPS: u64 = crate::generated_spec::HTTP_MIN_BODY_RATE_BPS_SSOT;
const HTTP_BODY_RATE_GRACE_MS: u64 = crate::generated_spec::HTTP_BODY_RATE_GRACE_MS_SSOT;
const HTTP_MAX_BODY_DURATION_MS: u64 = crate::generated_spec::HTTP_MAX_BODY_DURATION_MS_SSOT;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct HttpIngressLimits1171 {
    max_header_ms: u64,
    max_body_ms: u64,
    body_grace_ms: u64,
    min_body_rate_bps: u64,
}

impl Default for HttpIngressLimits1171 {
    fn default() -> Self {
        Self {
            max_header_ms: HTTP_MAX_HEADER_DURATION_MS,
            max_body_ms: HTTP_MAX_BODY_DURATION_MS,
            body_grace_ms: HTTP_BODY_RATE_GRACE_MS,
            min_body_rate_bps: HTTP_MIN_BODY_RATE_BPS,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpLineReadErr1171 {
    TooLarge,
    TimedOut,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HttpBodyReadErr1171 {
    Incomplete,
    TimedOut,
}

fn read_bounded_http_line_with_deadline(
    reader: &mut BufReader<TcpStream>,
    line: &mut String,
    remaining_budget: &mut usize,
    header_start: Instant,
    max_header_ms: u64,
) -> Result<usize, HttpLineReadErr1171> {
    // Returns `Ok(n_bytes)` when within `remaining_budget` and cumulative `max_header_ms`,
    // `Ok(0)` on clean EOF / non-timeout I/O error, `Err(TooLarge)` on > 16 KiB header,
    // or `Err(TimedOut)` when cumulative Slowloris header deadline is exceeded (`#1171`).
    line.clear();
    loop {
        let elapsed_ms = header_start.elapsed().as_millis() as u64;
        if crate::generated_low_ir::http_header_deadline_exceeded_1171_ir(elapsed_ms, max_header_ms)
        {
            return Err(HttpLineReadErr1171::TimedOut);
        }
        let rem_ms = max_header_ms.saturating_sub(elapsed_ms).max(1);
        let _ = reader
            .get_ref()
            .set_read_timeout(Some(Duration::from_millis(rem_ms).min(HTTP_READ_TIMEOUT)));
        let available = match reader.fill_buf() {
            Ok([]) => return Ok(line.len()),
            Ok(buf) => buf,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(HttpLineReadErr1171::TimedOut);
            }
            Err(_) => return Ok(0),
        };
        let nl_pos = available.iter().position(|&b| b == b'\n');
        let take_len = nl_pos.map_or(available.len(), |p| p + 1);
        if take_len > *remaining_budget {
            reader.consume(take_len);
            return Err(HttpLineReadErr1171::TooLarge);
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

/// Reads an HTTP body of exact `content_length` bytes while enforcing Lean 4 SSOT
/// `http_ingress_budget_exceeded_1171_ir` (cumulative ceiling + post-grace min bytes/sec)
/// so Slowloris trickle connections are rejected promptly with `408 Request Timeout` (`#1171`).
fn read_http_body_bounded_1171(
    reader: &mut BufReader<TcpStream>,
    content_length: usize,
    limits: HttpIngressLimits1171,
) -> Result<Vec<u8>, HttpBodyReadErr1171> {
    let mut body_bytes = vec![0u8; content_length];
    if content_length == 0 {
        return Ok(body_bytes);
    }
    let body_start = Instant::now();
    let mut total_read = 0usize;
    while total_read < content_length {
        let elapsed_ms = body_start.elapsed().as_millis() as u64;
        if crate::generated_low_ir::http_ingress_budget_exceeded_1171_ir(
            elapsed_ms,
            total_read as u64,
            limits.max_body_ms,
            limits.body_grace_ms,
            limits.min_body_rate_bps,
        ) {
            return Err(HttpBodyReadErr1171::TimedOut);
        }
        let rem_cap_ms = limits.max_body_ms.saturating_sub(elapsed_ms).max(1);
        let slice_ms =
            rem_cap_ms
                .min(HTTP_READ_TIMEOUT.as_millis() as u64)
                .min(if limits.body_grace_ms > 0 {
                    limits.body_grace_ms.max(50)
                } else {
                    500
                });
        let _ = reader
            .get_ref()
            .set_read_timeout(Some(Duration::from_millis(slice_ms.max(1))));
        match reader.read(&mut body_bytes[total_read..]) {
            Ok(0) => return Err(HttpBodyReadErr1171::Incomplete),
            Ok(n) => {
                total_read += n;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                let after_ms = body_start.elapsed().as_millis() as u64;
                if crate::generated_low_ir::http_ingress_budget_exceeded_1171_ir(
                    after_ms,
                    total_read as u64,
                    limits.max_body_ms,
                    limits.body_grace_ms,
                    limits.min_body_rate_bps,
                ) || after_ms >= HTTP_READ_TIMEOUT.as_millis() as u64
                {
                    return Err(HttpBodyReadErr1171::TimedOut);
                }
            }
            Err(_) => return Err(HttpBodyReadErr1171::Incomplete),
        }
    }
    Ok(body_bytes)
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

/// Parses Qwen4 `<tool_call>` blocks from `out.text` (with fail-closed recovery from trailing
/// `out.reasoning_content` when `</think>` was omitted, `#1172`) or Inkling-2-Mini JSON tool call
/// blocks from `out.tool_calls_json`, records any non-canonical parameter spellings into
/// `WrittenToolCallCache` under `{req_id}-tc{idx}`, and formats OpenAI JSON `"tool_calls"` (`#946`).
#[cfg(test)]
fn record_and_format_openai_tool_calls(
    written_calls: &std::sync::Mutex<WrittenToolCallCache>,
    req_id: &str,
    out: &GenerationOutput,
    include_index: bool,
) -> String {
    record_and_format_openai_tool_calls_for_tools(written_calls, req_id, out, include_index, None)
}

/// Format OpenAI JSON `"tool_calls"` while rejecting any tool call whose function name is not
/// declared in `allowed_tools` (`#1483`, governed by `serving_tool_call_name_allowed_1483_ir`).
fn record_and_format_openai_tool_calls_for_tools(
    written_calls: &std::sync::Mutex<WrittenToolCallCache>,
    req_id: &str,
    out: &GenerationOutput,
    include_index: bool,
    allowed_tools: Option<&[OpenAiToolDef]>,
) -> String {
    let parsed_qwen = if out.text.contains("<tool_call>") {
        parse_qwen4_xml_tool_calls(&out.text)
    } else {
        Vec::new()
    };
    let parsed_qwen = if !parsed_qwen.is_empty() {
        parsed_qwen
    } else {
        super::recover_qwen4_reasoning_tool_calls_1172(&out.text, &out.reasoning_content)
    };
    let parsed_qwen: Vec<_> = match allowed_tools {
        Some(tools) => {
            let tools_active = !tools.is_empty();
            parsed_qwen
                .into_iter()
                .filter(|call| {
                    crate::generated_low_ir::serving_tool_call_name_allowed_1483_ir(
                        tools_active,
                        super::is_declared_openai_tool_name(&call.name, tools),
                    )
                })
                .collect()
        }
        None => parsed_qwen,
    };
    if !parsed_qwen.is_empty() {
        let mut items = Vec::with_capacity(parsed_qwen.len());
        let mut wc_guard = written_calls.lock().ok();
        for (idx, call) in parsed_qwen.into_iter().enumerate() {
            let cid = format!("{req_id}-tc{idx}");
            let name_esc = json_escape(&call.name);
            let matched_tool =
                allowed_tools.and_then(|tools| tools.iter().find(|t| t.name == call.name));
            let openai_args =
                super::format_openai_tool_call_json_args_with_tool(&call.raw_params, matched_tool);
            let args_esc = json_escape(&openai_args);
            if include_index {
                items.push(format!(
                    "{{\"index\":{idx},\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{name_esc}\",\"arguments\":\"{args_esc}\"}}}}"
                ));
            } else {
                items.push(format!(
                    "{{\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{name_esc}\",\"arguments\":\"{args_esc}\"}}}}"
                ));
            }
            if let Some(ref mut wc) = wc_guard {
                wc.record(
                    &cid,
                    &call.name,
                    &call.canonical_args,
                    call.non_canonical_params,
                );
            }
        }
        return items.join(",");
    }

    if out.tool_calls_json.is_empty() {
        return String::new();
    }
    let parsed_inkling = match allowed_tools {
        Some(tools) => super::parse_inkling_json_tool_calls_filtered(&out.tool_calls_json, tools),
        None => super::parse_inkling_json_tool_calls(&out.tool_calls_json),
    };
    if parsed_inkling.is_empty() {
        return String::new();
    }
    let mut items = Vec::with_capacity(parsed_inkling.len());
    for (idx, call) in parsed_inkling.into_iter().enumerate() {
        let cid = format!("{req_id}-tc{idx}");
        let name_esc = json_escape(&call.name);
        let args_esc = json_escape(&call.arguments_json);
        if include_index {
            items.push(format!(
                "{{\"index\":{idx},\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{name_esc}\",\"arguments\":\"{args_esc}\"}}}}"
            ));
        } else {
            items.push(format!(
                "{{\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"{name_esc}\",\"arguments\":\"{args_esc}\"}}}}"
            ));
        }
    }
    items.join(",")
}

#[allow(clippy::too_many_arguments)]
fn handle_http_connection(
    stream: TcpStream,
    leases: &SlotLeaseManager,
    vram_ctrl: &crate::elastic_slot_pool::BPauseController,
    salt: &SaltAdmissionController,
    written_calls: &std::sync::Mutex<WrittenToolCallCache>,
    reasoning_cache: &std::sync::Mutex<ReasoningHistoryCache>,
    req_seq: &AtomicU64,
    default_model: &str,
    backend: &dyn ServingBackend,
) {
    handle_http_connection_with_limits(
        stream,
        leases,
        vram_ctrl,
        salt,
        written_calls,
        reasoning_cache,
        req_seq,
        default_model,
        backend,
        HttpIngressLimits1171::default(),
    );
}

#[allow(clippy::too_many_arguments)]
fn handle_http_connection_with_limits(
    mut stream: TcpStream,
    leases: &SlotLeaseManager,
    vram_ctrl: &crate::elastic_slot_pool::BPauseController,
    salt: &SaltAdmissionController,
    written_calls: &std::sync::Mutex<WrittenToolCallCache>,
    reasoning_cache: &std::sync::Mutex<ReasoningHistoryCache>,
    req_seq: &AtomicU64,
    default_model: &str,
    backend: &dyn ServingBackend,
    ingress_limits: HttpIngressLimits1171,
) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });

    let header_start = Instant::now();
    let mut header_budget = HTTP_MAX_HEADER_BYTES;
    let mut request_line = String::new();
    match read_bounded_http_line_with_deadline(
        &mut reader,
        &mut request_line,
        &mut header_budget,
        header_start,
        ingress_limits.max_header_ms,
    ) {
        Ok(0) => return,
        Ok(_) => {}
        Err(HttpLineReadErr1171::TooLarge) => {
            write_json_response(
                &mut stream,
                "431 Request Header Fields Too Large",
                "{\"error\":{\"message\":\"HTTP request headers exceed 16 KiB limit\"}}",
            );
            return;
        }
        Err(HttpLineReadErr1171::TimedOut) => {
            write_json_response(
                &mut stream,
                "408 Request Timeout",
                "{\"error\":{\"message\":\"HTTP request header ingress deadline exceeded\"}}",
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
    let mut header_session_id: Option<String> = None;
    let mut line = String::new();
    loop {
        match read_bounded_http_line_with_deadline(
            &mut reader,
            &mut line,
            &mut header_budget,
            header_start,
            ingress_limits.max_header_ms,
        ) {
            Ok(0) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {}
            Err(HttpLineReadErr1171::TooLarge) => {
                write_json_response(
                    &mut stream,
                    "431 Request Header Fields Too Large",
                    "{\"error\":{\"message\":\"HTTP request headers exceed 16 KiB limit\"}}",
                );
                return;
            }
            Err(HttpLineReadErr1171::TimedOut) => {
                write_json_response(
                    &mut stream,
                    "408 Request Timeout",
                    "{\"error\":{\"message\":\"HTTP request header ingress deadline exceeded\"}}",
                );
                return;
            }
        }
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim();
            if key.eq_ignore_ascii_case("content-length") {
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
            } else if key.eq_ignore_ascii_case("x-session-id") {
                let sid = v.trim();
                if !sid.is_empty() {
                    header_session_id = Some(sid.chars().take(128).collect());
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

    let body_bytes = match read_http_body_bounded_1171(&mut reader, content_length, ingress_limits)
    {
        Ok(b) => b,
        Err(HttpBodyReadErr1171::TimedOut) => {
            write_json_response(
                &mut stream,
                "408 Request Timeout",
                "{\"error\":{\"message\":\"HTTP request body ingress deadline or minimum transfer rate exceeded\"}}",
            );
            return;
        }
        Err(HttpBodyReadErr1171::Incomplete) => {
            write_json_response(
                &mut stream,
                "400 Bad Request",
                "{\"error\":{\"message\":\"incomplete HTTP request body\"}}",
            );
            return;
        }
    };
    let body = String::from_utf8_lossy(&body_bytes);

    match (method, path) {
        ("GET", "/health") => {
            let active = leases.active_count();
            let backend_lbl = json_escape(&backend.backend_label());
            let st = salt.stats();
            let payload = format!(
                "{{\"status\":\"ok\",\"engine\":\"LeanSonic\",\"backend\":\"{backend_lbl}\",\"active_slots\":{active},\"max_slots\":{SERVE_MAX_HTTP_STREAMS},\"admission_policy\":\"{}\",\"salt_active_sessions\":{},\"salt_used_budget_tokens\":{},\"salt_capacity_tokens\":{},\"salt_rejected_429\":{}}}",
                st.policy.as_str(),
                st.active_sessions,
                st.used_budget_tokens,
                st.capacity_tokens,
                st.rejected_429
            );
            write_json_response(&mut stream, "200 OK", &payload);
        }
        ("POST", "/v1/sessions/complete") => {
            let sid = header_session_id.or_else(|| extract_json_session_id(&body));
            if let Some(sid) = sid {
                salt.complete_session(&sid, None);
                write_json_response(&mut stream, "200 OK", "{\"status\":\"completed\"}");
            } else {
                write_json_response(
                    &mut stream,
                    "400 Bad Request",
                    "{\"error\":{\"message\":\"missing X-Session-Id header or session_id field\"}}",
                );
            }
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
            let mut req = match parse_openai_generation_request(&body, default_model) {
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
            if is_chat && !req.message_tool_calls.is_empty() {
                if let Ok(mut wc) = written_calls.lock() {
                    wc.apply_to_request(&mut req);
                }
            }
            if is_chat && !req.messages.is_empty() {
                let opt_out = parse_reasoning_opt_out_flags(&body);
                if let Ok(mut rc) = reasoning_cache.lock() {
                    let _ = apply_reasoning_history_and_opt_out(&mut req, &opt_out, &mut rc);
                } else {
                    let _ = strip_historical_reasoning_on_opt_out(&mut req, &opt_out);
                }
            }
            let turn_prev_msg_sig = if is_chat {
                request_history_sig(&req)
            } else {
                None
            };

            let session_id = header_session_id.or_else(|| extract_json_session_id(&body));
            let is_named_session = session_id.as_deref().is_some_and(|s| !s.is_empty());
            let prompt_tokens_est = tokenize_prompt(&req.prompt).len().max(1);
            let salt_reserved_ephemeral = match salt
                .try_admit(session_id.as_deref(), prompt_tokens_est)
            {
                SaltAdmissionOutcome::Admitted {
                    reserved_budget_tokens,
                    ..
                } => {
                    if !is_named_session {
                        reserved_budget_tokens
                    } else {
                        0
                    }
                }
                SaltAdmissionOutcome::Rejected429 {
                    retry_after_secs,
                    active_sessions,
                    used_budget_tokens,
                    capacity_tokens,
                } => {
                    let extra = format!("Retry-After: {retry_after_secs}\r\n");
                    let payload = format!(
                        "{{\"error\":{{\"message\":\"SALT fail-fast session admission limit reached (active_sessions={active_sessions}, used_budget_tokens={used_budget_tokens}, capacity_tokens={capacity_tokens})\",\"type\":\"rate_limit_error\",\"retry_after\":{retry_after_secs}}}}}"
                    );
                    write_json_response_with_extra_headers(
                        &mut stream,
                        "429 Too Many Requests",
                        &extra,
                        &payload,
                    );
                    return;
                }
            };
            // Issue `#1093`: RAII scope guard backed by Lean 4 `salt_ephemeral_should_release_1093_ir`
            // guarantees every early return, generation error, or client disconnect releases an
            // unnamed request's reservation exactly once without interfering with named sessions.
            let mut salt_ephemeral_guard =
                SaltEphemeralReservationGuard::new(salt, is_named_session, salt_reserved_ephemeral);

            // Issue `#1352`: Lean 4 fail-closed `response_format` gate — reject with HTTP 400
            // BEFORE slot admission or SSE headers whenever a backend does not enforce
            // `CompiledGrammar` (never silently return unconstrained HTTP 200 text).
            if !crate::generated_low_ir::serving_response_format_admit_1352_ir(
                req.response_format.is_some(),
                backend.supports_response_format_grammar(),
            ) {
                salt_ephemeral_guard.release_with_outcome(SaltEphemeralOutcome::Failure, 0);
                let pre_err = PreStreamError::unsupported_response_format(&backend.backend_label());
                let payload = format!(
                    "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":\"{}\"}}}}",
                    json_escape(&pre_err.message),
                    json_escape(pre_err.error_type),
                    json_escape(pre_err.code),
                );
                write_json_response(&mut stream, "400 Bad Request", &payload);
                return;
            }

            // Pre-stream request validation & single-pass BPE preparation (#654, #752): reject
            // `context_length_exceeded` and invalid inputs with HTTP 400 + OpenAI error JSON
            // BEFORE acquiring a slot or sending any `HTTP/1.1 200 OK` SSE header byte, and retain
            // request-scoped `prepared_prompt_ids` to move directly into generation (dropped
            // automatically on 429 lease rejection or client disconnect).
            let prepared_prompt_ids = match backend.prepare_request(&req) {
                Ok(ids) => ids,
                Err(pre_err) => {
                    salt_ephemeral_guard.release_with_outcome(SaltEphemeralOutcome::Failure, 0);
                    let payload = format!(
                        "{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":\"{}\"}}}}",
                        json_escape(&pre_err.message),
                        json_escape(pre_err.error_type),
                        json_escape(pre_err.code),
                    );
                    write_json_response(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            };

            let Some(lease) = leases.try_acquire() else {
                salt_ephemeral_guard.release_with_outcome(SaltEphemeralOutcome::Cancel, 0);
                write_json_response_with_extra_headers(
                    &mut stream,
                    "429 Too Many Requests",
                    "Retry-After: 1\r\n",
                    "{\"error\":{\"message\":\"all 64 Blackwell serving slots are busy\"}}",
                );
                return;
            };

            let created = unix_timestamp_secs();
            let seq = req_seq.fetch_add(1, Ordering::Relaxed);
            let req_id = format!("chatcmpl-leansonic-s{}-r{seq}", lease.slot_id);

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
                let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let _disconnect_watch =
                    DisconnectMonitor::start(&stream, std::sync::Arc::clone(&cancel));
                let cancel_cb = std::sync::Arc::clone(&cancel);
                let prompt_tokens_est = prepared_prompt_ids
                    .as_ref()
                    .map_or_else(|| tokenize_prompt(&req.prompt).len(), Vec::len);
                let mut streamed_chunks = 0usize;
                let mut opened_tool_calls = 0usize;
                let gen_res = backend.generate_prepared_stream_cancellable(
                    &req,
                    lease.slot_id,
                    cancel,
                    prepared_prompt_ids,
                    &mut |ev| {
                        if write_failed {
                            return;
                        }
                        let chunk = match ev {
                            StreamDelta::Visible(piece) => {
                                if piece.is_empty() {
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
                                if is_chat {
                                    format!(
                                        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{escaped}\"}},\"finish_reason\":null}}]{cont_usage}}}\n\n"
                                    )
                                } else {
                                    format!(
                                        "data: {{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"text\":\"{escaped}\",\"finish_reason\":null}}]{cont_usage}}}\n\n"
                                    )
                                }
                            }
                            StreamDelta::Reasoning(piece) => {
                                if piece.is_empty() {
                                    return;
                                }
                                if is_chat {
                                    guard
                                        .transition(SseFrameKind::ReasoningDelta)
                                        .expect("valid SSE reasoning delta transition");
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
                                    format!(
                                        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{escaped}\"}},\"finish_reason\":null}}]{cont_usage}}}\n\n"
                                    )
                                } else {
                                    guard
                                        .validate_keepalive()
                                        .expect("valid SSE keepalive state");
                                    ": keepalive\n\n".to_string()
                                }
                            }
                            StreamDelta::ToolCallStart { index, name } => {
                                if !is_chat || name.is_empty() {
                                    return;
                                }
                                if !crate::generated_low_ir::tool_stream_start_allowed_1583_ir(
                                    index as u64,
                                    opened_tool_calls as u64,
                                ) {
                                    return;
                                }
                                guard
                                    .transition(SseFrameKind::ToolCallDelta)
                                    .expect("valid SSE tool_calls start transition");
                                opened_tool_calls += 1;
                                streamed_chunks += 1;
                                let esc_name = json_escape(name);
                                format!(
                                    "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":\"{req_id}-tc{index}\",\"type\":\"function\",\"function\":{{\"name\":\"{esc_name}\",\"arguments\":\"\"}}}}]}},\"finish_reason\":null}}]}}\n\n"
                                )
                            }
                            StreamDelta::ToolCallArgs {
                                index,
                                arguments_delta,
                            } => {
                                if !is_chat || arguments_delta.is_empty() {
                                    return;
                                }
                                if !crate::generated_low_ir::tool_stream_args_allowed_1583_ir(
                                    index as u64,
                                    opened_tool_calls as u64,
                                ) {
                                    return;
                                }
                                guard
                                    .transition(SseFrameKind::ToolCallDelta)
                                    .expect("valid SSE tool_calls args transition");
                                streamed_chunks += 1;
                                let esc_args = json_escape(arguments_delta);
                                format!(
                                    "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_name}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"function\":{{\"arguments\":\"{esc_args}\"}}}}]}},\"finish_reason\":null}}]}}\n\n"
                                )
                            }
                            StreamDelta::Keepalive => {
                                guard
                                    .validate_keepalive()
                                    .expect("valid SSE keepalive state");
                                ": keepalive\n\n".to_string()
                            }
                        };
                        if stream.write_all(chunk.as_bytes()).is_err() || stream.flush().is_err() {
                            write_failed = true;
                            cancel_cb.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    },
                );

                match gen_res {
                    Ok(out) if !write_failed => {
                        let mut valid_tc_count = 0usize;
                        if is_chat {
                            if let Some(prev_sig) = turn_prev_msg_sig.as_deref() {
                                if let Ok(mut rc) = reasoning_cache.lock() {
                                    rc.record_from_generation_output(prev_sig, &out, true);
                                }
                            }
                            let tc_json = record_and_format_openai_tool_calls_for_tools(
                                written_calls,
                                &req_id,
                                &out,
                                true,
                                Some(&req.tools),
                            );
                            if !tc_json.is_empty() {
                                valid_tc_count = 1;
                                if crate::generated_low_ir::tool_stream_emit_trailing_batch_1583_ir(
                                    opened_tool_calls as u64,
                                    valid_tc_count as u64,
                                ) {
                                    guard
                                        .transition(SseFrameKind::ToolCallDelta)
                                        .expect("valid SSE tool_calls delta transition");
                                    let tc_chunk = format!(
                                        "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{tc_json}]}},\"finish_reason\":null}}]}}\n\n",
                                        out.model
                                    );
                                    let _ = stream.write_all(tc_chunk.as_bytes());
                                }
                            }
                        }
                        let hit_max_tokens =
                            req.max_tokens > 0 && out.usage.completion_tokens >= req.max_tokens;
                        let eff_valid_tc =
                            if crate::generated_low_ir::tool_stream_finish_is_tool_calls_1583_ir(
                                valid_tc_count as u64,
                            ) {
                                valid_tc_count
                            } else {
                                0
                            };
                        let eff_finish = reconcile_http_finish_reason(
                            out.finish_reason,
                            eff_valid_tc,
                            hit_max_tokens,
                        );
                        let terminal_burst = build_terminal_sse_burst_with_finish(
                            &mut guard,
                            is_chat,
                            &req_id,
                            created,
                            &out,
                            eff_finish,
                            req.include_usage,
                        );
                        debug_assert!(guard.is_terminated());
                        let _ = stream.write_all(terminal_burst.as_bytes());
                        let _ = stream.flush();
                        if is_named_session {
                            if let Some(sid) = session_id.as_deref() {
                                salt.record_turn_kv(sid, out.usage.total_tokens);
                            }
                        } else {
                            salt_ephemeral_guard.release_with_outcome(
                                SaltEphemeralOutcome::Success,
                                out.usage.total_tokens,
                            );
                        }
                    }
                    Err(err_msg) if !write_failed => {
                        salt_ephemeral_guard.release_with_outcome(SaltEphemeralOutcome::Failure, 0);
                        let err_frame = format!(
                            "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\ndata: [DONE]\n\n",
                            json_escape(&err_msg)
                        );
                        let _ = stream.write_all(err_frame.as_bytes());
                        let _ = stream.flush();
                    }
                    _ => {
                        salt_ephemeral_guard.release_with_outcome(SaltEphemeralOutcome::Cancel, 0);
                    }
                }
            } else {
                let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                let _disconnect_watch =
                    DisconnectMonitor::start(&stream, std::sync::Arc::clone(&cancel));
                let out = match backend.generate_prepared_stream_cancellable(
                    &req,
                    lease.slot_id,
                    std::sync::Arc::clone(&cancel),
                    prepared_prompt_ids,
                    &mut |_| {},
                ) {
                    Ok(o) => {
                        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                            salt_ephemeral_guard
                                .release_with_outcome(SaltEphemeralOutcome::Cancel, 0);
                            return;
                        }
                        o
                    }
                    Err(err_msg) => {
                        if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                            salt_ephemeral_guard
                                .release_with_outcome(SaltEphemeralOutcome::Cancel, 0);
                            return;
                        }
                        salt_ephemeral_guard.release_with_outcome(SaltEphemeralOutcome::Failure, 0);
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
                if is_chat {
                    if let Some(prev_sig) = turn_prev_msg_sig.as_deref() {
                        if let Ok(mut rc) = reasoning_cache.lock() {
                            rc.record_from_generation_output(prev_sig, &out, true);
                        }
                    }
                }
                let (tool_calls_kv, valid_tc_count) = if is_chat {
                    let tc_json = record_and_format_openai_tool_calls_for_tools(
                        written_calls,
                        &req_id,
                        &out,
                        false,
                        Some(&req.tools),
                    );
                    if tc_json.is_empty() {
                        (String::new(), 0usize)
                    } else {
                        (format!(",\"tool_calls\":[{tc_json}]"), 1usize)
                    }
                } else {
                    (String::new(), 0usize)
                };
                let reasoning_kv = if out.reasoning_content.is_empty() {
                    String::new()
                } else {
                    format!(
                        ",\"reasoning_content\":\"{}\"",
                        json_escape(&out.reasoning_content)
                    )
                };
                let hit_max_tokens =
                    req.max_tokens > 0 && out.usage.completion_tokens >= req.max_tokens;
                let eff_finish =
                    reconcile_http_finish_reason(out.finish_reason, valid_tc_count, hit_max_tokens);
                let fin_str = eff_finish.as_openai_str();
                let usage_json = out.usage.to_json_object();
                let resp = if is_chat {
                    format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{}\",\
                         \"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{escaped_text}\"{reasoning_kv}{tool_calls_kv}}},\"finish_reason\":\"{fin_str}\"}}],\
                         \"usage\":{usage_json}}}",
                        out.model
                    )
                } else {
                    format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"text_completion\",\"created\":{created},\"model\":\"{}\",\
                         \"choices\":[{{\"index\":0,\"text\":\"{escaped_text}\",\"finish_reason\":\"{fin_str}\"}}],\
                         \"usage\":{usage_json}}}",
                        out.model
                    )
                };
                write_json_response(&mut stream, "200 OK", &resp);
                if is_named_session {
                    if let Some(sid) = session_id.as_deref() {
                        salt.record_turn_kv(sid, out.usage.total_tokens);
                    }
                } else {
                    salt_ephemeral_guard.release_with_outcome(
                        SaltEphemeralOutcome::Success,
                        out.usage.total_tokens,
                    );
                }
            }
            drop(salt_ephemeral_guard);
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

/// Bind and run the OpenAI-compatible HTTP/SSE server with custom backend and SALT admission controller.
pub fn serve_openai_http_with_listener_backend_and_admission(
    listener: TcpListener,
    default_model: String,
    backend: Arc<dyn ServingBackend>,
    salt: Arc<SaltAdmissionController>,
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
    let written_calls = Arc::new(std::sync::Mutex::new(WrittenToolCallCache::default()));
    let reasoning_cache = Arc::new(std::sync::Mutex::new(ReasoningHistoryCache::default()));
    let req_seq = Arc::new(AtomicU64::new(0));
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
            let salt_ref = Arc::clone(&salt);
            let written_ref = Arc::clone(&written_calls);
            let reasoning_ref = Arc::clone(&reasoning_cache);
            let req_seq_ref = Arc::clone(&req_seq);
            let model_ref = default_model.clone();
            let backend_ref = Arc::clone(&backend);
            thread::spawn(move || {
                handle_http_connection(
                    stream,
                    &leases_ref,
                    &vram_ref,
                    &salt_ref,
                    &written_ref,
                    &reasoning_ref,
                    &req_seq_ref,
                    &model_ref,
                    backend_ref.as_ref(),
                );
            });
        }
    }
    Ok(())
}

/// Bind and run the OpenAI-compatible HTTP/SSE server with a custom `ServingBackend` until `shutdown` is set.
pub fn serve_openai_http_with_listener_and_backend(
    listener: TcpListener,
    default_model: String,
    backend: Arc<dyn ServingBackend>,
    shutdown: Arc<AtomicBool>,
) -> std::io::Result<()> {
    let salt = Arc::new(SaltAdmissionController::new(AdmissionPolicy::Off, 65_536));
    serve_openai_http_with_listener_backend_and_admission(
        listener,
        default_model,
        backend,
        salt,
        shutdown,
    )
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

pub fn serve_openai_http_with_backend_and_admission(
    host: &str,
    port: u16,
    default_model: &str,
    backend: Arc<dyn ServingBackend>,
    policy: AdmissionPolicy,
    capacity_tokens: usize,
) -> std::io::Result<()> {
    let addr = format!("{host}:{port}");
    let listener = TcpListener::bind(&addr)?;
    let salt = Arc::new(SaltAdmissionController::new(policy, capacity_tokens));
    println!("=== LeanSonic OpenAI-Compatible Server Listening on http://{addr} ===");
    println!("  Default Model      : {default_model}");
    println!("  Execution Backend  : {}", backend.backend_label());
    println!(
        "  Max Concurrent Slots: {SERVE_MAX_HTTP_STREAMS} (Lean 4 DisjointSlotStateBands verified)"
    );
    println!(
        "  Admission Policy   : {} (capacity={} tokens)",
        policy.as_str(),
        capacity_tokens
    );
    println!("  Prefill Chunk Size : {PREFILL_CHUNK_TOKENS} tokens (0-ULP -p == serve parity)");
    println!("  Endpoints          : GET /health | GET /v1/models | POST /v1/chat/completions | POST /v1/completions | POST /v1/sessions/complete");
    serve_openai_http_with_listener_backend_and_admission(
        listener,
        default_model.to_string(),
        backend,
        salt,
        Arc::new(AtomicBool::new(false)),
    )
}

pub fn serve_openai_http_with_backend(
    host: &str,
    port: u16,
    default_model: &str,
    backend: Arc<dyn ServingBackend>,
) -> std::io::Result<()> {
    serve_openai_http_with_backend_and_admission(
        host,
        port,
        default_model,
        backend,
        AdmissionPolicy::Off,
        65_536,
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

#[cfg(test)]
#[path = "http_server_tests.rs"]
mod http_server_tests_host;
