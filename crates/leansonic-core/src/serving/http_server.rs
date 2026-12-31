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
mod salt_http_tests {
    use super::*;

    fn send_http(addr: std::net::SocketAddr, req: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect test server");
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        let _ = s.read_to_string(&mut out);
        out
    }

    #[test]
    fn http_salt_fail_fast_429_retry_after_and_admitted_session_continuity() {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        // Capacity = 20 tokens; Life Table prior = 20/16 = 1 token;
        // each prompt tokenizes to 10 tokens -> max 2 concurrent sessions fit.
        let salt = Arc::new(SaltAdmissionController::new(AdmissionPolicy::Salt, 20));
        let salt_srv = Arc::clone(&salt);
        let sh_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener_backend_and_admission(
                listener,
                "inkling-2-mini".to_string(),
                Arc::new(SyntheticServingBackend),
                salt_srv,
                sh_srv,
            );
        });

        let body = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"one two three four five six seven eight\"}],\"max_tokens\":4,\"stream\":false}";
        let mk_post = |sid: &str| {
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Session-Id: {sid}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
        };

        // Sessions s1 and s2 are admitted (8 + 8 = 16 <= 16).
        let r1 = send_http(addr, &mk_post("s1"));
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "s1 failed: {r1}");
        let r2 = send_http(addr, &mk_post("s2"));
        assert!(r2.starts_with("HTTP/1.1 200 OK"), "s2 failed: {r2}");

        // Session s3 MUST fail fast with HTTP 429 + Retry-After header.
        let r3 = send_http(addr, &mk_post("s3"));
        assert!(
            r3.starts_with("HTTP/1.1 429 Too Many Requests"),
            "s3 should be 429: {r3}"
        );
        assert!(
            r3.contains("Retry-After: "),
            "429 must include Retry-After header: {r3}"
        );

        // Already-admitted s1 follow-up turn MUST still succeed with 200 OK!
        let r1_t2 = send_http(addr, &mk_post("s1"));
        assert!(
            r1_t2.starts_with("HTTP/1.1 200 OK"),
            "s1 follow-up must not be rejected: {r1_t2}"
        );

        // Complete s2 -> budget freed -> s3 now admitted with 200 OK!
        let comp = "POST /v1/sessions/complete HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Session-Id: s2\r\nContent-Length: 0\r\n\r\n";
        let rc = send_http(addr, comp);
        assert!(rc.starts_with("HTTP/1.1 200 OK"), "complete failed: {rc}");

        let r3_retry = send_http(addr, &mk_post("s3"));
        assert!(
            r3_retry.starts_with("HTTP/1.1 200 OK"),
            "s3 retry after s2 completion failed: {r3_retry}"
        );

        // Clean shutdown.
        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    /// Issue `#1093`: Unnamed non-streaming request that passes pre-validation and fails during
    /// `generate` must release its SALT ephemeral reservation cleanly (`500 -> 500`, `used = 0`
    /// after each response, never triggering a false HTTP `429`), while preserving any concurrent
    /// named session's reservation untouched.
    #[test]
    fn red_green_1093_http_salt_ephemeral_release_after_generate_failure() {
        struct FailingGenerateBackend;
        impl ServingBackend for FailingGenerateBackend {
            fn backend_label(&self) -> String {
                "failing-generate-1093".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["inkling-2-mini".to_string()]
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                Err("synthetic generate failure 1093".to_string())
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let salt = Arc::new(SaltAdmissionController::new(AdmissionPolicy::Salt, 8));
        let salt_srv = Arc::clone(&salt);
        let sh_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener_backend_and_admission(
                listener,
                "inkling-2-mini".to_string(),
                Arc::new(FailingGenerateBackend),
                salt_srv,
                sh_srv,
            );
        });

        let body = "{\"model\":\"inkling-2-mini\",\"messages\":[{\"role\":\"user\",\"content\":\"one two three four five six seven eight\"}],\"max_tokens\":4,\"stream\":false}";
        let req_unnamed = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );

        let r1 = send_http(addr, &req_unnamed);
        assert!(
            r1.starts_with("HTTP/1.1 500 Internal Server Error"),
            "first failing request must return 500: {r1}"
        );
        let st1 = salt.stats();
        assert_eq!(
            st1.used_budget_tokens, 0,
            "reservation leaked after 1st 500"
        );
        assert_eq!(st1.active_sessions, 0);
        assert_eq!(
            st1.completed_sessions, 0,
            "failure must not count as completed"
        );

        let r2 = send_http(addr, &req_unnamed);
        assert!(
            r2.starts_with("HTTP/1.1 500 Internal Server Error"),
            "second failing request must return 500 (not false 429): {r2}"
        );
        let st2 = salt.stats();
        assert_eq!(
            st2.used_budget_tokens, 0,
            "reservation leaked after 2nd 500"
        );
        assert_eq!(st2.active_sessions, 0);
        assert_eq!(st2.rejected_429, 0);

        // Named session non-interference: a named session failing in generate keeps its named
        // reservation until explicitly completed or TTL-expired (never released by ephemeral guard).
        let req_named = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Session-Id: keep-named\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        let r_named = send_http(addr, &req_named);
        assert!(
            r_named.starts_with("HTTP/1.1 500 Internal Server Error"),
            "named failing request must return 500: {r_named}"
        );
        let st_named = salt.stats();
        assert_eq!(st_named.active_sessions, 1);
        assert_eq!(st_named.used_budget_tokens, 8);

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn http_completions_sse_frames_valid_json_738() {
        use crate::config::{parse_json, JsonVal};

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener(listener, "inkling-2-mini".to_string(), sh_srv);
        });

        fn obj_field<'a>(pairs: &'a [(String, JsonVal)], key: &str) -> Option<&'a JsonVal> {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }

        for cont_usage in [false, true] {
            let body = format!(
                "{{\"model\":\"inkling-2-mini\",\"prompt\":\"hello world\",\"max_tokens\":4,\"stream\":true,\"stream_options\":{{\"include_usage\":true,\"continuous_usage_stats\":{cont_usage}}}}}"
            );
            let req = format!(
                "POST /v1/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let resp = send_http(addr, &req);
            assert!(
                resp.starts_with("HTTP/1.1 200 OK"),
                "expected 200 OK (cont_usage={cont_usage}): {resp}"
            );

            let mut delta_frames = 0usize;
            let mut saw_done = false;
            let mut saw_finish = false;
            for line in resp.lines() {
                let Some(payload) = line.strip_prefix("data: ") else {
                    continue;
                };
                if payload == "[DONE]" {
                    saw_done = true;
                    continue;
                }
                let parsed = parse_json(payload).unwrap_or_else(|e| {
                    panic!(
                        "invalid JSON in /v1/completions SSE frame (cont_usage={cont_usage}): {e}\npayload={payload}"
                    )
                });
                let JsonVal::Object(ref root) = parsed else {
                    panic!("SSE frame root must be JSON object: {payload}");
                };
                assert!(
                    matches!(obj_field(root, "object"), Some(JsonVal::Str(s)) if s == "text_completion"),
                    "expected object=text_completion in {payload}"
                );
                let Some(JsonVal::Array(choices)) = obj_field(root, "choices") else {
                    panic!("missing choices array in {payload}");
                };
                if choices.is_empty() {
                    // Terminal usage-only chunk (`include_usage: true`).
                    assert!(
                        matches!(obj_field(root, "usage"), Some(JsonVal::Object(_))),
                        "empty-choices frame must include usage: {payload}"
                    );
                    continue;
                }
                let JsonVal::Object(ref c0) = choices[0] else {
                    panic!("choices[0] must be an object: {payload}");
                };
                assert!(
                    matches!(obj_field(c0, "text"), Some(JsonVal::Str(_))),
                    "choices[0].text missing or non-string in {payload}"
                );
                match obj_field(c0, "finish_reason") {
                    Some(JsonVal::Null) => {
                        delta_frames += 1;
                        if cont_usage {
                            assert!(
                                matches!(obj_field(root, "usage"), Some(JsonVal::Object(_))),
                                "continuous_usage_stats=true delta must include usage: {payload}"
                            );
                        }
                    }
                    Some(JsonVal::Str(_)) => {
                        saw_finish = true;
                    }
                    other => panic!("unexpected choices[0].finish_reason={other:?} in {payload}"),
                }
            }
            assert!(
                delta_frames >= 1,
                "expected >= 1 content delta frame (cont_usage={cont_usage}), got 0"
            );
            assert!(
                saw_finish,
                "missing terminal finish frame (cont_usage={cont_usage})"
            );
            assert!(
                saw_done,
                "missing [DONE] sentinel (cont_usage={cont_usage})"
            );
        }

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn http_chat_sse_thinking_phase_streams_reasoning_and_matches_nonstream_747() {
        use crate::config::{parse_json, JsonVal};

        struct ThinkingMockBackend;
        impl ServingBackend for ThinkingMockBackend {
            fn backend_label(&self) -> String {
                "thinking-mock-747".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                slot_id: usize,
                on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                self.generate_stream_cancellable(
                    req,
                    slot_id,
                    Arc::new(AtomicBool::new(false)),
                    &mut |ev| {
                        if let StreamDelta::Visible(s) = ev {
                            on_delta(s);
                        }
                    },
                )
            }
            fn generate_stream_cancellable(
                &self,
                req: &GenerationRequest,
                _slot_id: usize,
                _cancel: Arc<AtomicBool>,
                on_event: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                let mut reasoning = String::new();
                if !req.thinking_disabled() {
                    on_event(StreamDelta::Keepalive);
                    for piece in ["step 1: ", "analyze\n", "step 2: solve"] {
                        reasoning.push_str(piece);
                        on_event(StreamDelta::Reasoning(piece));
                    }
                }
                let mut visible = String::new();
                for piece in ["Final ", "answer: 42"] {
                    visible.push_str(piece);
                    on_event(StreamDelta::Visible(piece));
                }
                Ok(GenerationOutput {
                    model: "qwen4-35b-a3b".to_string(),
                    text: visible,
                    reasoning_content: reasoning,
                    tool_calls_json: Vec::new(),
                    token_ids: vec![1, 2, 3, 4, 5],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Stop,
                    usage: OpenAiUsage::new(8, 5),
                    elapsed_ms: 1.0,
                })
            }
        }

        fn obj_field<'a>(pairs: &'a [(String, JsonVal)], key: &str) -> Option<&'a JsonVal> {
            pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                Arc::new(ThinkingMockBackend),
                sh_srv,
            );
        });

        // 1. Streaming chat with reasoning_effort=high must stream keepalive + delta.reasoning_content
        //    + delta.content and match non-streaming JSON byte-for-byte.
        let body_stream = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"solve\"}],\"max_tokens\":16,\"reasoning_effort\":\"high\",\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
        let req_stream = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_stream}",
            body_stream.len()
        );
        let resp_stream = send_http(addr, &req_stream);
        assert!(resp_stream.starts_with("HTTP/1.1 200 OK"), "{resp_stream}");
        assert!(
            resp_stream.contains(": keepalive"),
            "expected SSE keepalive comment in stream: {resp_stream}"
        );

        let mut acc_reasoning = String::new();
        let mut acc_content = String::new();
        let mut reasoning_frames = 0usize;
        let mut content_frames = 0usize;
        let mut saw_done = false;
        for line in resp_stream.lines() {
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            if payload == "[DONE]" {
                saw_done = true;
                continue;
            }
            let parsed = parse_json(payload)
                .unwrap_or_else(|e| panic!("invalid SSE JSON: {e}\npayload={payload}"));
            let JsonVal::Object(ref root) = parsed else {
                panic!("root not object");
            };
            let Some(JsonVal::Array(choices)) = obj_field(root, "choices") else {
                continue;
            };
            if choices.is_empty() {
                continue;
            }
            let JsonVal::Object(ref c0) = choices[0] else {
                continue;
            };
            if let Some(JsonVal::Object(delta)) = obj_field(c0, "delta") {
                if let Some(JsonVal::Str(r)) = obj_field(delta, "reasoning_content") {
                    acc_reasoning.push_str(r);
                    reasoning_frames += 1;
                }
                if let Some(JsonVal::Str(c)) = obj_field(delta, "content") {
                    acc_content.push_str(c);
                    content_frames += 1;
                }
            }
        }
        assert!(saw_done, "missing [DONE]");
        assert_eq!(
            reasoning_frames, 3,
            "expected 3 reasoning_content SSE chunks"
        );
        assert_eq!(content_frames, 2, "expected 2 visible content SSE chunks");

        // Compare against non-streaming response for exact byte parity.
        let body_nonstream = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"solve\"}],\"max_tokens\":16,\"reasoning_effort\":\"high\",\"stream\":false}";
        let req_nonstream = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_nonstream}",
            body_nonstream.len()
        );
        let resp_nonstream = send_http(addr, &req_nonstream);
        let json_body = resp_nonstream
            .split_once("\r\n\r\n")
            .map(|(_, b)| b)
            .expect("HTTP body separator");
        let parsed_ns = parse_json(json_body).expect("valid non-streaming JSON");
        let JsonVal::Object(ref root_ns) = parsed_ns else {
            panic!("non-streaming root not object");
        };
        let Some(JsonVal::Array(choices_ns)) = obj_field(root_ns, "choices") else {
            panic!("missing choices");
        };
        let JsonVal::Object(ref c0_ns) = choices_ns[0] else {
            panic!("choices[0] not object");
        };
        let Some(JsonVal::Object(msg_ns)) = obj_field(c0_ns, "message") else {
            panic!("missing message");
        };
        let Some(JsonVal::Str(ns_content)) = obj_field(msg_ns, "content") else {
            panic!("missing content");
        };
        let Some(JsonVal::Str(ns_reasoning)) = obj_field(msg_ns, "reasoning_content") else {
            panic!("missing reasoning_content");
        };
        assert_eq!(
            acc_reasoning, *ns_reasoning,
            "stream vs non-stream reasoning parity"
        );
        assert_eq!(
            acc_content, *ns_content,
            "stream vs non-stream content parity"
        );

        // 2. enable_thinking: false must emit zero reasoning_content SSE chunks.
        let body_off = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"solve\"}],\"max_tokens\":16,\"enable_thinking\":false,\"stream\":true}";
        let req_off = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_off}",
            body_off.len()
        );
        let resp_off = send_http(addr, &req_off);
        assert!(resp_off.starts_with("HTTP/1.1 200 OK"), "{resp_off}");
        assert!(
            !resp_off.contains("reasoning_content"),
            "enable_thinking=false must not emit reasoning_content: {resp_off}"
        );
        assert!(resp_off.contains("Final "));

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn http_chat_sse_client_disconnect_cancels_during_thinking_phase_747() {
        struct SlowThinkingBackend {
            cancelled_before_visible: Arc<AtomicBool>,
            reached_visible: Arc<AtomicBool>,
            finished: Arc<AtomicBool>,
        }
        impl ServingBackend for SlowThinkingBackend {
            fn backend_label(&self) -> String {
                "slow-thinking-747".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                unreachable!("streaming path must call generate_stream_cancellable")
            }
            fn generate_stream_cancellable(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                cancel: Arc<AtomicBool>,
                on_event: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                // Emit repeated thinking chunks; client closes socket after the first chunk.
                // Kernel write buffer may absorb a couple small writes before RST/EPIPE surfaces,
                // so emit a 4 KiB thinking chunk per tick and break as soon as `cancel` flips!
                let pad = "t".repeat(4096);
                for _ in 0..200 {
                    if cancel.load(Ordering::Relaxed) {
                        self.cancelled_before_visible.store(true, Ordering::Release);
                        self.finished.store(true, Ordering::Release);
                        return Ok(GenerationOutput {
                            model: "qwen4-35b-a3b".to_string(),
                            text: String::new(),
                            reasoning_content: String::new(),
                            tool_calls_json: Vec::new(),
                            token_ids: Vec::new(),
                            step_logit_bits: Vec::new(),
                            prefill_chunks_executed: 1,
                            finish_reason: FinishReason::Length,
                            usage: OpenAiUsage::new(4, 0),
                            elapsed_ms: 1.0,
                        });
                    }
                    on_event(StreamDelta::Reasoning(&pad));
                    thread::sleep(Duration::from_millis(5));
                }
                self.reached_visible.store(true, Ordering::Release);
                on_event(StreamDelta::Visible("late visible"));
                self.finished.store(true, Ordering::Release);
                Ok(GenerationOutput {
                    model: "qwen4-35b-a3b".to_string(),
                    text: "late visible".to_string(),
                    reasoning_content: String::new(),
                    tool_calls_json: Vec::new(),
                    token_ids: vec![1],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Stop,
                    usage: OpenAiUsage::new(4, 1),
                    elapsed_ms: 1.0,
                })
            }
        }

        let cancelled_before_visible = Arc::new(AtomicBool::new(false));
        let reached_visible = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(SlowThinkingBackend {
            cancelled_before_visible: Arc::clone(&cancelled_before_visible),
            reached_visible: Arc::clone(&reached_visible),
            finished: Arc::clone(&finished),
        });

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                backend,
                sh_srv,
            );
        });

        let body = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"think hard\"}],\"max_tokens\":64,\"reasoning_effort\":\"high\",\"stream\":true}";
        let req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        {
            let mut s = TcpStream::connect(addr).expect("connect");
            s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
            s.write_all(req.as_bytes()).unwrap();
            s.flush().unwrap();
            let mut buf = [0u8; 512];
            let n = s
                .read(&mut buf)
                .expect("read initial SSE headers/thinking chunk");
            assert!(n > 0, "expected initial SSE bytes during thinking");
            // Drop socket immediately mid-thinking!
        }

        for _ in 0..200 {
            if finished.load(Ordering::Acquire) {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            cancelled_before_visible.load(Ordering::Acquire),
            "backend cancel flag MUST fire during thinking phase upon client disconnect (#747)"
        );
        assert!(
            !reached_visible.load(Ordering::Acquire),
            "backend must abort before reaching visible output after thinking-phase disconnect"
        );

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn http_prepared_prompt_ids_single_encode_stream_and_nonstream_752() {
        use std::sync::atomic::AtomicUsize;

        struct SingleEncodeProbeBackend {
            max_ctx: usize,
            encode_calls: Arc<AtomicUsize>,
            generate_calls: Arc<AtomicUsize>,
            reused_prepared_calls: Arc<AtomicUsize>,
        }

        impl SingleEncodeProbeBackend {
            fn encode_mock(&self, req: &GenerationRequest) -> Vec<u32> {
                self.encode_calls.fetch_add(1, Ordering::Relaxed);
                let effort_tag: u32 = match req.reasoning_effort.as_deref() {
                    Some("high") => 9001,
                    Some("off") => 9000,
                    _ => 9002,
                };
                let mut ids = vec![effort_tag];
                for word in req.prompt.split_whitespace() {
                    let h = word
                        .bytes()
                        .fold(17u32, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u32));
                    ids.push(h);
                }
                ids
            }
        }

        impl ServingBackend for SingleEncodeProbeBackend {
            fn backend_label(&self) -> String {
                "single-encode-probe-752".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn prepare_request(
                &self,
                req: &GenerationRequest,
            ) -> Result<Option<Vec<u32>>, PreStreamError> {
                let ids = self.encode_mock(req);
                let max_new = req.max_tokens.clamp(1, 32768);
                if ids.len() + max_new > self.max_ctx {
                    return Err(PreStreamError::context_length_exceeded(
                        ids.len(),
                        max_new,
                        self.max_ctx,
                    ));
                }
                Ok(Some(ids))
            }
            fn validate_request(&self, req: &GenerationRequest) -> Result<(), PreStreamError> {
                self.prepare_request(req).map(|_| ())
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                slot_id: usize,
                on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                self.generate_prepared_stream_cancellable(
                    req,
                    slot_id,
                    Arc::new(AtomicBool::new(false)),
                    None,
                    &mut |ev| {
                        if let StreamDelta::Visible(s) = ev {
                            on_delta(s);
                        }
                    },
                )
            }
            fn generate_prepared_stream_cancellable(
                &self,
                req: &GenerationRequest,
                _slot_id: usize,
                _cancel: Arc<AtomicBool>,
                prepared_prompt_ids: Option<Vec<u32>>,
                on_event: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                self.generate_calls.fetch_add(1, Ordering::Relaxed);
                let prompt_ids = match prepared_prompt_ids {
                    Some(ids) => {
                        self.reused_prepared_calls.fetch_add(1, Ordering::Relaxed);
                        ids
                    }
                    None => self.encode_mock(req),
                };
                let prompt_len = prompt_ids.len();
                let tag = format!("tag={}:len={prompt_len}", prompt_ids[0]);
                on_event(StreamDelta::Visible(&tag));
                Ok(GenerationOutput {
                    model: "qwen4-35b-a3b".to_string(),
                    text: tag,
                    reasoning_content: String::new(),
                    tool_calls_json: Vec::new(),
                    token_ids: vec![42],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Stop,
                    usage: OpenAiUsage::new(prompt_len, 1),
                    elapsed_ms: 0.5,
                })
            }
        }

        let encode_calls = Arc::new(AtomicUsize::new(0));
        let generate_calls = Arc::new(AtomicUsize::new(0));
        let reused_prepared_calls = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(SingleEncodeProbeBackend {
            max_ctx: 8,
            encode_calls: Arc::clone(&encode_calls),
            generate_calls: Arc::clone(&generate_calls),
            reused_prepared_calls: Arc::clone(&reused_prepared_calls),
        });

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                backend,
                sh_srv,
            );
        });

        // 1. Accepted stream=true request at exact max_ctx (4 prompt tokens + 4 max_tokens == 8):
        //    MUST run BPE encode strictly ONCE and reuse prepared prompt_ids!
        let b1 = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"alpha beta gamma\"}],\"max_tokens\":4,\"reasoning_effort\":\"high\",\"stream\":true}";
        let r1 = send_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b1}",
                b1.len()
            ),
        );
        assert!(r1.starts_with("HTTP/1.1 200 OK"), "{r1}");
        assert!(r1.contains("tag=9001:len=4"), "{r1}");
        assert_eq!(
            encode_calls.load(Ordering::Relaxed),
            1,
            "stream=true must encode once"
        );
        assert_eq!(reused_prepared_calls.load(Ordering::Relaxed), 1);

        // 2. Accepted stream=false request with different effort: MUST also encode strictly ONCE!
        let b2 = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"one two\"}],\"max_tokens\":4,\"reasoning_effort\":\"off\",\"stream\":false}";
        let r2 = send_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b2}",
                b2.len()
            ),
        );
        assert!(r2.starts_with("HTTP/1.1 200 OK"), "{r2}");
        assert!(r2.contains("tag=9000:len=3"), "{r2}");
        assert_eq!(
            encode_calls.load(Ordering::Relaxed),
            2,
            "stream=false must encode once"
        );
        assert_eq!(reused_prepared_calls.load(Ordering::Relaxed), 2);
        assert_eq!(generate_calls.load(Ordering::Relaxed), 2);

        // 3. Overflow request (max_ctx + 1 = 9 > 8) with stream=true: MUST return HTTP 400
        //    BEFORE SSE headers and NEVER invoke generate!
        let b3 = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"a b c d\"}],\"max_tokens\":4,\"stream\":true}";
        let r3 = send_http(
            addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b3}",
                b3.len()
            ),
        );
        assert!(r3.starts_with("HTTP/1.1 400 Bad Request"), "{r3}");
        assert!(r3.contains("context_length_exceeded"), "{r3}");
        assert_eq!(encode_calls.load(Ordering::Relaxed), 3);
        assert_eq!(
            generate_calls.load(Ordering::Relaxed),
            2,
            "rejected request must not generate"
        );

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn http_disconnect_monitor_cancels_stream_and_nonstream_early_809() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;
        use std::time::{Duration, Instant};

        struct SlowCancelBackend {
            cancelled_seen: Arc<AtomicUsize>,
        }
        impl ServingBackend for SlowCancelBackend {
            fn backend_label(&self) -> String {
                "slow-cancel-809".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                unreachable!()
            }
            fn generate_prepared_stream_cancellable(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                cancel: Arc<AtomicBool>,
                _prepared_prompt_ids: Option<Vec<u32>>,
                _on_event: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                let t0 = Instant::now();
                while t0.elapsed() < Duration::from_secs(5) {
                    if cancel.load(Ordering::Relaxed) {
                        self.cancelled_seen.fetch_add(1, Ordering::Relaxed);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                }
                Ok(GenerationOutput {
                    model: "qwen4-35b-a3b".to_string(),
                    text: "ok".to_string(),
                    reasoning_content: String::new(),
                    tool_calls_json: Vec::new(),
                    token_ids: vec![1],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Length,
                    usage: OpenAiUsage::new(1, 1),
                    elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
                })
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap();
        let cancelled_seen = Arc::new(AtomicUsize::new(0));
        let backend = Arc::new(SlowCancelBackend {
            cancelled_seen: Arc::clone(&cancelled_seen),
        });
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                backend,
                sh_srv,
            );
        });

        // 1. `stream: true` early disconnect during prefill MUST set `cancel` well before 10s keepalive!
        // 2. `stream: false` client disconnect MUST also set `cancel` promptly!
        for (idx, stream_flag) in [true, false].into_iter().enumerate() {
            let body = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"long prompt\"}}],\"max_tokens\":8,\"stream\":{stream_flag}}}"
            );
            let req = format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            );
            let mut client = TcpStream::connect(addr).expect("connect");
            client.write_all(req.as_bytes()).expect("write req");
            client.flush().expect("flush");
            std::thread::sleep(Duration::from_millis(80));
            drop(client); // Simulate abrupt client disconnect!

            let wait_t0 = Instant::now();
            while cancelled_seen.load(Ordering::Relaxed) < idx + 1
                && wait_t0.elapsed() < Duration::from_secs(2)
            {
                std::thread::sleep(Duration::from_millis(25));
            }
            assert_eq!(
                cancelled_seen.load(Ordering::Relaxed),
                idx + 1,
                "disconnect monitor failed to cancel stream={stream_flag} within 2s (#809)"
            );
        }

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn red_green_946_http_written_tool_call_cache_turn1_to_turn2_sse_and_nonstream() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::{Arc, Mutex};

        const TURN1_XML: &str = "<tool_call>\n<function=search_docs>\n<parameter=verbose>True</parameter>\n<parameter=limit>+420</parameter>\n<parameter=score>1.50</parameter>\n</function>\n</tool_call>";

        type ResolvedParamsLog = Arc<Mutex<Vec<Vec<(String, String)>>>>;
        struct ToolCallRoundtripBackend {
            seen_resolved: ResolvedParamsLog,
        }
        impl ServingBackend for ToolCallRoundtripBackend {
            fn backend_label(&self) -> String {
                "tool-call-946".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                unreachable!()
            }
            fn generate_prepared_stream_cancellable(
                &self,
                req: &GenerationRequest,
                _slot_id: usize,
                _cancel: Arc<AtomicBool>,
                _prepared_prompt_ids: Option<Vec<u32>>,
                on_event: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                let has_assistant_tc = req.message_tool_calls.iter().any(|v| !v.is_empty());
                if has_assistant_tc {
                    let mut resolved = Vec::new();
                    for calls in &req.message_tool_calls {
                        for tc in calls {
                            for (k, v) in &tc.parsed_params {
                                resolved
                                    .push((k.clone(), tc.resolved_param_text(k, v).to_string()));
                            }
                        }
                    }
                    self.seen_resolved.lock().unwrap().push(resolved);
                    on_event(StreamDelta::Visible("done"));
                    return Ok(GenerationOutput {
                        model: "qwen4-35b-a3b".to_string(),
                        text: "done".to_string(),
                        reasoning_content: String::new(),
                        tool_calls_json: Vec::new(),
                        token_ids: vec![1],
                        step_logit_bits: Vec::new(),
                        prefill_chunks_executed: 1,
                        finish_reason: FinishReason::Stop,
                        usage: OpenAiUsage::new(10, 1),
                        elapsed_ms: 1.0,
                    });
                }
                on_event(StreamDelta::Visible(TURN1_XML));
                Ok(GenerationOutput {
                    model: "qwen4-35b-a3b".to_string(),
                    text: TURN1_XML.to_string(),
                    reasoning_content: String::new(),
                    tool_calls_json: Vec::new(),
                    token_ids: vec![1, 2, 3],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Stop,
                    usage: OpenAiUsage::new(8, 3),
                    elapsed_ms: 1.0,
                })
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap();
        let seen_resolved = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(ToolCallRoundtripBackend {
            seen_resolved: Arc::clone(&seen_resolved),
        });
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                backend,
                sh_srv,
            );
        });

        let post_chat = |body: &str| -> String {
            send_http(
                addr,
                &format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };

        let mut emitted_ids = Vec::new();
        for stream_flag in [false, true] {
            // Turn 1: server emits Qwen4 `<tool_call>` XML with non-canonical spellings (`True`, `+420`, `1.50`)
            let t1_body = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"search\"}}],\"tools\":[{{\"type\":\"function\",\"function\":{{\"name\":\"search_docs\",\"parameters\":{{\"type\":\"object\"}}}}}}],\"max_tokens\":64,\"stream\":{stream_flag}}}"
            );
            let t1_resp = post_chat(&t1_body);
            assert!(t1_resp.starts_with("HTTP/1.1 200 OK"), "{t1_resp}");
            let tc_pos = t1_resp.find("\"tool_calls\":[").unwrap_or_else(|| {
                panic!("Turn 1 (stream={stream_flag}) HTTP response MUST emit `tool_calls` with recorded call_id (#946): {t1_resp}")
            });
            let tc_slice = &t1_resp[tc_pos..];
            let cid = extract_json_string(tc_slice, "id").unwrap_or_else(|| {
                panic!("Turn 1 (stream={stream_flag}) `tool_calls[0]` MUST carry `id` (#946): {tc_slice}")
            });
            assert!(
                tc_slice.contains("\"name\":\"search_docs\""),
                "Turn 1 tool_calls must include function name: {tc_slice}"
            );
            let emitted_args = extract_json_string(tc_slice, "arguments").unwrap_or_else(|| {
                panic!("Turn 1 (stream={stream_flag}) `tool_calls[0].function` MUST carry `arguments` (#946): {tc_slice}")
            });
            assert_eq!(
                emitted_args, "{\"verbose\":true,\"limit\":420,\"score\":1.5}",
                "Turn 1 HTTP tool_calls arguments must be valid typed OpenAI JSON preserving parameter order"
            );
            emitted_ids.push(cid.clone());

            // Turn 2a: OpenAI client echoes exact `cid` + verbatim Turn 1 `arguments` -> bit-exact order & spellings!
            let escaped_args = json_escape(&emitted_args);
            let t2_verbatim = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[\
                 {{\"role\":\"user\",\"content\":\"search\"}},\
                 {{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"search_docs\",\"arguments\":\"{escaped_args}\"}}}}]}},\
                 {{\"role\":\"tool\",\"tool_call_id\":\"{cid}\",\"content\":\"ok\"}}\
                 ],\"max_tokens\":16,\"stream\":false}}"
            );
            let t2_v_resp = post_chat(&t2_verbatim);
            assert!(t2_v_resp.starts_with("HTTP/1.1 200 OK"), "{t2_v_resp}");
            let got_v = seen_resolved.lock().unwrap().last().cloned().unwrap();
            assert_eq!(
                got_v,
                vec![
                    ("verbose".to_string(), "True".to_string()),
                    ("limit".to_string(), "+420".to_string()),
                    ("score".to_string(), "1.50".to_string()),
                ],
                "Turn 2 verbatim echo (from stream={stream_flag} Turn 1) MUST restore exact order & non-canonical spellings (#946)"
            );

            // Turn 2b: OpenAI client with `sort_keys=True` re-ordered JSON -> ALSO hits WrittenToolCallCache!
            let t2_body = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[\
                 {{\"role\":\"user\",\"content\":\"search\"}},\
                 {{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":\"{cid}\",\"type\":\"function\",\"function\":{{\"name\":\"search_docs\",\"arguments\":\"{{\\\"limit\\\":420,\\\"score\\\":1.5,\\\"verbose\\\":true}}\"}}}}]}},\
                 {{\"role\":\"tool\",\"tool_call_id\":\"{cid}\",\"content\":\"ok\"}}\
                 ],\"max_tokens\":16,\"stream\":false}}"
            );
            let t2_resp = post_chat(&t2_body);
            assert!(t2_resp.starts_with("HTTP/1.1 200 OK"), "{t2_resp}");
            let got = seen_resolved.lock().unwrap().last().cloned().unwrap();
            assert_eq!(
                got,
                vec![
                    ("limit".to_string(), "+420".to_string()),
                    ("score".to_string(), "1.50".to_string()),
                    ("verbose".to_string(), "True".to_string()),
                ],
                "Turn 2 sorted-keys echo (from stream={stream_flag} Turn 1) MUST hit WrittenToolCallCache (#946)"
            );
        }

        // Sequential requests on slot 0 MUST receive distinct call_ids (no slot-0 collision!).
        assert_ne!(
            emitted_ids[0], emitted_ids[1],
            "sequential requests on slot 0 must emit distinct call_ids"
        );

        // Client-edited argument (`limit: 421`) under the exact Turn 1 `cid` MUST fail closed to canonical JSON!
        let cid0 = &emitted_ids[0];
        let t2_edited = format!(
            "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[\
             {{\"role\":\"user\",\"content\":\"search\"}},\
             {{\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{{\"id\":\"{cid0}\",\"type\":\"function\",\"function\":{{\"name\":\"search_docs\",\"arguments\":\"{{\\\"limit\\\":421,\\\"score\\\":1.5,\\\"verbose\\\":true}}\"}}}}]}},\
             {{\"role\":\"tool\",\"tool_call_id\":\"{cid0}\",\"content\":\"ok\"}}\
             ],\"max_tokens\":16,\"stream\":false}}"
        );
        let t2_ed_resp = post_chat(&t2_edited);
        assert!(t2_ed_resp.starts_with("HTTP/1.1 200 OK"), "{t2_ed_resp}");
        let got_ed = seen_resolved.lock().unwrap().last().cloned().unwrap();
        assert_eq!(
            got_ed,
            vec![
                ("limit".to_string(), "421".to_string()),
                ("score".to_string(), "1.5".to_string()),
                ("verbose".to_string(), "true".to_string()),
            ],
            "client-edited tool call arguments must fail closed to canonical rendering"
        );

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn red_green_1130_http_reasoning_history_cache_restores_and_respects_opt_out() {
        use std::sync::atomic::AtomicBool;
        use std::sync::{Arc, Mutex};

        struct ReasoningCaptureBackend {
            seen_reasoning: Arc<Mutex<Vec<Vec<String>>>>,
        }
        impl ServingBackend for ReasoningCaptureBackend {
            fn backend_label(&self) -> String {
                "reasoning-capture-1130".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                unreachable!()
            }
            fn generate_prepared_stream_cancellable(
                &self,
                req: &GenerationRequest,
                _slot_id: usize,
                _cancel: Arc<AtomicBool>,
                _prepared_prompt_ids: Option<Vec<u32>>,
                on_delta: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                self.seen_reasoning
                    .lock()
                    .unwrap()
                    .push(req.message_reasoning.clone());
                let reasoning = "Step 1: inspect tool params.\nStep 2: call lookup.".to_string();
                let text = "Working on it.\n<tool_call>\n<function=lookup>\n<parameter=b>\n2\n</parameter>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>".to_string();
                on_delta(StreamDelta::Reasoning(&reasoning));
                on_delta(StreamDelta::Visible(&text));
                Ok(GenerationOutput {
                    model: req.model.clone(),
                    text,
                    reasoning_content: reasoning,
                    tool_calls_json: Vec::new(),
                    token_ids: vec![1, 2, 3],
                    step_logit_bits: vec![],
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Stop,
                    elapsed_ms: 1.0,
                    usage: OpenAiUsage::new(10, 3),
                })
            }
        }

        let seen_reasoning = Arc::new(Mutex::new(Vec::new()));
        let backend = Arc::new(ReasoningCaptureBackend {
            seen_reasoning: Arc::clone(&seen_reasoning),
        });
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
        let addr = listener.local_addr().unwrap();
        let shutdown = Arc::new(AtomicBool::new(false));
        let shutdown_srv = Arc::clone(&shutdown);
        let handle = thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                backend,
                shutdown_srv,
            );
        });

        let post_chat = |body: &str| -> String {
            send_http(
                addr,
                &format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                ),
            )
        };

        for stream_flag in [false, true] {
            let user_msg = format!("lookup task stream={stream_flag}");
            let t1_body = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"{user_msg}\"}}],\"max_tokens\":64,\"stream\":{stream_flag}}}"
            );
            let t1_resp = post_chat(&t1_body);
            assert!(t1_resp.starts_with("HTTP/1.1 200 OK"), "{t1_resp}");

            let t2_body = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[\
                 {{\"role\":\"user\",\"content\":\"{user_msg}\"}},\
                 {{\"role\":\"assistant\",\"content\":\"Working on it.\",\"tool_calls\":[{{\"id\":\"client-rewritten-id\",\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"arguments\":\"{{\\\"a\\\":1,\\\"b\\\":2}}\"}}}}]}},\
                 {{\"role\":\"tool\",\"tool_call_id\":\"client-rewritten-id\",\"content\":\"done\"}}\
                 ],\"max_tokens\":16,\"stream\":false}}"
            );
            let t2_resp = post_chat(&t2_body);
            assert!(t2_resp.starts_with("HTTP/1.1 200 OK"), "{t2_resp}");
            let got = seen_reasoning.lock().unwrap().last().cloned().unwrap();
            assert_eq!(
                got.get(1).map(String::as_str),
                Some("Step 1: inspect tool params.\nStep 2: call lookup."),
                "Turn 2 (from stream={stream_flag} Turn 1) MUST restore omitted reasoning_content (#1130)"
            );

            let t2_opt_out = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"preserve_thinking\":false,\"messages\":[\
                 {{\"role\":\"user\",\"content\":\"{user_msg}\"}},\
                 {{\"role\":\"assistant\",\"content\":\"Working on it.\",\"tool_calls\":[{{\"id\":\"client-rewritten-id\",\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"arguments\":\"{{\\\"a\\\":1,\\\"b\\\":2}}\"}}}}]}}\
                 ],\"max_tokens\":16,\"stream\":false}}"
            );
            let t2_oo_resp = post_chat(&t2_opt_out);
            assert!(t2_oo_resp.starts_with("HTTP/1.1 200 OK"), "{t2_oo_resp}");
            let got_oo = seen_reasoning.lock().unwrap().last().cloned().unwrap();
            assert!(
                got_oo.is_empty(),
                "preserve_thinking=false must leave message_reasoning empty: {got_oo:?}"
            );
        }

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn cached_tokens_usage_json_sse_parity_omission_and_concurrency_1031() {
        use std::sync::atomic::AtomicBool;
        use std::sync::Arc;

        // 1. Unit checks on `OpenAiUsage` invariants & Lean 4 SSOT finalizer
        let u_none = OpenAiUsage::new(1427, 3);
        assert_eq!(u_none.prompt_tokens_details, None);
        assert_eq!(
            u_none.to_json_object(),
            "{\"prompt_tokens\":1427,\"completion_tokens\":3,\"total_tokens\":1430}"
        );
        let u_cold = OpenAiUsage::with_cached_tokens(1427, 3, 0);
        assert_eq!(
            u_cold.to_json_object(),
            "{\"prompt_tokens\":1427,\"completion_tokens\":3,\"total_tokens\":1430,\"prompt_tokens_details\":{\"cached_tokens\":0}}"
        );
        let u_warm = OpenAiUsage::with_cached_tokens(1429, 3, 1403);
        assert_eq!(
            u_warm.to_json_object(),
            "{\"prompt_tokens\":1429,\"completion_tokens\":3,\"total_tokens\":1432,\"prompt_tokens_details\":{\"cached_tokens\":1403}}"
        );
        // Clamp safety: cached_tokens never exceeds prompt_tokens
        let u_clamped = OpenAiUsage::with_cached_tokens(100, 5, 999);
        assert_eq!(u_clamped.prompt_tokens_details.unwrap().cached_tokens, 100);
        assert_eq!(u_clamped.total_tokens, 105);

        // Lean 4 SSOT fail-closed finalizer: mismatch or overflow -> 0
        assert_eq!(
            OpenAiUsage::finalize_cached_prompt_tokens(1429, 1403, 1403),
            1403
        );
        assert_eq!(
            OpenAiUsage::finalize_cached_prompt_tokens(1429, 1403, 1402),
            0
        );
        assert_eq!(
            OpenAiUsage::finalize_cached_prompt_tokens(1400, 1403, 1403),
            0
        );
        assert_eq!(OpenAiUsage::finalize_cached_prompt_tokens(1429, 0, 0), 0);

        // 2. Live HTTP server test: non-stream JSON == SSE (include_usage=true),
        //    SSE (include_usage=false) omits usage frame & preserves order,
        //    unsupported backend omits `prompt_tokens_details`, and concurrent requests
        //    never cross-contaminate `cached_tokens`.
        struct MockCachedBackend;
        impl ServingBackend for MockCachedBackend {
            fn backend_label(&self) -> String {
                "cached-tokens-1031".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["qwen4-35b-a3b".to_string()]
            }
            fn generate(
                &self,
                _req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                unreachable!()
            }
            fn generate_prepared_stream_cancellable(
                &self,
                req: &GenerationRequest,
                _slot_id: usize,
                _cancel: Arc<AtomicBool>,
                _prepared_prompt_ids: Option<Vec<u32>>,
                on_event: &mut dyn FnMut(StreamDelta<'_>),
            ) -> Result<GenerationOutput, String> {
                // Simulate distinct latencies to stress concurrent request isolation
                if req.prompt.contains("SESSION_A") {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                }
                on_event(StreamDelta::Visible("193"));
                let usage = if req.prompt.contains("UNSUPPORTED_BACKEND") {
                    OpenAiUsage::new(100, 3)
                } else if req.prompt.contains("SESSION_A") {
                    OpenAiUsage::with_cached_tokens(1429, 3, 1403)
                } else if req.prompt.contains("SESSION_B") {
                    OpenAiUsage::with_cached_tokens(512, 3, 256)
                } else {
                    OpenAiUsage::with_cached_tokens(1400, 3, 0)
                };
                Ok(GenerationOutput {
                    model: "qwen4-35b-a3b".to_string(),
                    text: "193".to_string(),
                    reasoning_content: String::new(),
                    tool_calls_json: Vec::new(),
                    token_ids: vec![193],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::Stop,
                    usage,
                    elapsed_ms: 1.0,
                })
            }
        }

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap();
        let backend: Arc<dyn ServingBackend> = Arc::new(MockCachedBackend);
        let shutdown = Arc::new(AtomicBool::new(false));
        let sh_srv = Arc::clone(&shutdown);
        let handle = std::thread::spawn(move || {
            let _ = serve_openai_http_with_listener_and_backend(
                listener,
                "qwen4-35b-a3b".to_string(),
                backend,
                sh_srv,
            );
        });

        let post_json = |path: &str, body: &str| -> String {
            let mut s = TcpStream::connect(addr).expect("connect");
            let req = format!(
                "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            s.write_all(req.as_bytes()).unwrap();
            let mut resp = String::new();
            s.read_to_string(&mut resp).unwrap();
            resp
        };

        // 2a. Non-streaming JSON vs SSE (include_usage=true) parity on warm, cold, and unsupported
        let expected_usage_warm =
            "\"usage\":{\"prompt_tokens\":1429,\"completion_tokens\":3,\"total_tokens\":1432,\"prompt_tokens_details\":{\"cached_tokens\":1403}}";
        let expected_usage_cold =
            "\"usage\":{\"prompt_tokens\":1400,\"completion_tokens\":3,\"total_tokens\":1403,\"prompt_tokens_details\":{\"cached_tokens\":0}}";
        let expected_usage_unsup =
            "\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":3,\"total_tokens\":103}";

        for (tag, expected_usage) in [
            ("SESSION_A", expected_usage_warm),
            ("COLD_TURN", expected_usage_cold),
            ("UNSUPPORTED_BACKEND", expected_usage_unsup),
        ] {
            let body_json = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"{tag}\"}}],\"max_tokens\":8,\"stream\":false}}"
            );
            let resp_json = post_json("/v1/chat/completions", &body_json);
            assert!(resp_json.starts_with("HTTP/1.1 200 OK"), "{resp_json}");
            assert!(
                resp_json.contains(expected_usage),
                "{tag} JSON missing expected usage {expected_usage}: {resp_json}"
            );

            let body_sse = format!(
                "{{\"model\":\"qwen4-35b-a3b\",\"messages\":[{{\"role\":\"user\",\"content\":\"{tag}\"}}],\"max_tokens\":8,\"stream\":true,\"stream_options\":{{\"include_usage\":true}}}}"
            );
            let resp_sse = post_json("/v1/chat/completions", &body_sse);
            assert!(resp_sse.starts_with("HTTP/1.1 200 OK"), "{resp_sse}");
            assert!(
                resp_sse.contains(expected_usage),
                "{tag} SSE include_usage=true missing expected usage {expected_usage}: {resp_sse}"
            );
            let pos_fin = resp_sse.find("\"finish_reason\":\"stop\"").unwrap();
            let pos_usage = resp_sse.find(expected_usage).unwrap();
            let pos_done = resp_sse.find("data: [DONE]").unwrap();
            assert!(
                pos_fin < pos_usage && pos_usage < pos_done,
                "{tag} SSE frame order violated: {resp_sse}"
            );
            if tag == "UNSUPPORTED_BACKEND" {
                assert!(!resp_json.contains("prompt_tokens_details"));
                assert!(!resp_sse.contains("prompt_tokens_details"));
            }
        }

        // 2b. SSE without include_usage MUST omit usage chunk and keep finish -> [DONE] order
        let body_sse_no_usage =
            "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"SESSION_A\"}],\"max_tokens\":8,\"stream\":true}";
        let resp_no_usage = post_json("/v1/chat/completions", body_sse_no_usage);
        assert!(resp_no_usage.starts_with("HTTP/1.1 200 OK"));
        assert!(!resp_no_usage.contains("\"usage\""));
        assert!(!resp_no_usage.contains("prompt_tokens_details"));
        assert!(
            resp_no_usage.find("\"finish_reason\":\"stop\"").unwrap()
                < resp_no_usage.find("data: [DONE]").unwrap()
        );

        // 2c. Concurrent requests with different cached_tokens MUST NOT mix usage across streams
        let h_a = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let body = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"SESSION_A\"}],\"max_tokens\":8,\"stream\":true,\"stream_options\":{\"include_usage\":true}}";
            let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            s.write_all(req.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        });
        let h_b = std::thread::spawn(move || {
            let mut s = TcpStream::connect(addr).unwrap();
            let body = "{\"model\":\"qwen4-35b-a3b\",\"messages\":[{\"role\":\"user\",\"content\":\"SESSION_B\"}],\"max_tokens\":8,\"stream\":false}";
            let req = format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            s.write_all(req.as_bytes()).unwrap();
            let mut out = String::new();
            s.read_to_string(&mut out).unwrap();
            out
        });
        let resp_a = h_a.join().unwrap();
        let resp_b = h_b.join().unwrap();
        assert!(
            resp_a.contains("\"cached_tokens\":1403") && !resp_a.contains("\"cached_tokens\":256"),
            "concurrent stream A leaked B's cached_tokens: {resp_a}"
        );
        assert!(
            resp_b.contains("\"cached_tokens\":256") && !resp_b.contains("\"cached_tokens\":1403"),
            "concurrent JSON B leaked A's cached_tokens: {resp_b}"
        );

        shutdown.store(true, Ordering::Release);
        let _ = TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn red_green_1171_disconnect_behind_unread_bytes_and_live_pipelining() {
        use std::net::Shutdown;

        // 1. Differential parity of Lean 4 SSOT `is_peer_disconnected_probe_1171_ir`
        assert!(crate::generated_low_ir::is_peer_disconnected_probe_1171_ir(
            false, false, true, true, false, false
        ));
        assert!(crate::generated_low_ir::is_peer_disconnected_probe_1171_ir(
            false, false, true, false, true, false
        ));
        assert!(crate::generated_low_ir::is_peer_disconnected_probe_1171_ir(
            false, false, true, false, false, true
        ));
        assert!(
            !crate::generated_low_ir::is_peer_disconnected_probe_1171_ir(
                false, false, true, false, false, false
            )
        );

        // 2. Real TCP loopback socket with unread "trailing" bytes:
        //    - while client stays connected (pipelined data): MUST return false
        //    - after client calls shutdown(Write) / FIN: MUST return true, DisconnectMonitor
        //      sets cancel=true, AND "trailing" remains 100% unconsumed in the receive buffer!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let mut client = TcpStream::connect(addr).unwrap();
        let (mut server, _) = listener.accept().unwrap();

        client.write_all(b"trailing").unwrap();
        client.flush().unwrap();
        thread::sleep(Duration::from_millis(20));

        assert!(
            !is_tcp_peer_disconnected(&server),
            "live pipelined client with unread bytes must NOT be flagged disconnected"
        );

        let cancel = Arc::new(AtomicBool::new(false));
        let mon = DisconnectMonitor::start(&server, Arc::clone(&cancel));
        thread::sleep(Duration::from_millis(40));
        assert!(!cancel.load(Ordering::Relaxed));

        client.shutdown(Shutdown::Write).unwrap();
        let wait_start = Instant::now();
        while !cancel.load(Ordering::Relaxed) && wait_start.elapsed() < Duration::from_secs(2) {
            thread::sleep(Duration::from_millis(20));
        }
        assert!(
            is_tcp_peer_disconnected(&server),
            "peer FIN behind unread bytes MUST be detected without consuming buffer"
        );
        assert!(
            cancel.load(Ordering::Relaxed),
            "DisconnectMonitor MUST set cancel=true when peer closes behind unread bytes"
        );
        drop(mon);

        // Verify "trailing" bytes were NEVER consumed by the disconnect probe
        let mut buf = [0u8; 8];
        server.read_exact(&mut buf).unwrap();
        assert_eq!(&buf, b"trailing", "unread bytes must remain intact");
    }

    #[test]
    fn red_green_1171_slowloris_header_and_body_drip_returns_408_without_slot_exhaustion() {
        // 1. Differential parity of Lean 4 SSOT `http_ingress_budget_exceeded_1171_ir`
        assert!(
            !crate::generated_low_ir::http_ingress_budget_exceeded_1171_ir(
                500, 10, 60_000, 2_000, 1024
            )
        );
        assert!(
            crate::generated_low_ir::http_ingress_budget_exceeded_1171_ir(
                2_500, 100, 60_000, 2_000, 1024
            )
        );
        assert!(
            !crate::generated_low_ir::http_ingress_budget_exceeded_1171_ir(
                2_500, 4_096, 60_000, 2_000, 1024
            )
        );
        assert!(
            crate::generated_low_ir::http_ingress_budget_exceeded_1171_ir(
                60_000, 999_999, 60_000, 2_000, 1024
            )
        );

        let test_limits = HttpIngressLimits1171 {
            max_header_ms: 140,
            max_body_ms: 500,
            body_grace_ms: 80,
            min_body_rate_bps: 1024,
        };

        let mk_vram_ctrl = || {
            let mib = 1024 * 1024;
            let pool = crate::elastic_slot_pool::ElasticSlotPool::new(
                16 * 1024 * mib,
                10 * 1024 * mib,
                512 * mib,
                2 * 1024 * mib,
                64 * mib,
                12,
            )
            .expect("default elastic slot pool invariants");
            crate::elastic_slot_pool::BPauseController::new(pool)
        };

        // 2. Slowloris header drip -> 408 Request Timeout & 0 slots leased
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let leases = Arc::new(SlotLeaseManager::new());
            let leases_srv = Arc::clone(&leases);
            let srv = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let vram_ctrl = mk_vram_ctrl();
                let salt = SaltAdmissionController::new(AdmissionPolicy::Off, 1024);
                let wc = std::sync::Mutex::new(WrittenToolCallCache::default());
                let rc = std::sync::Mutex::new(ReasoningHistoryCache::default());
                let seq = AtomicU64::new(1);
                let backend = SyntheticServingBackend;
                handle_http_connection_with_limits(
                    stream,
                    &leases_srv,
                    &vram_ctrl,
                    &salt,
                    &wc,
                    &rc,
                    &seq,
                    "qwen4-35b-a3b",
                    &backend,
                    test_limits,
                );
            });
            let mut client = TcpStream::connect(addr).unwrap();
            let _ = client.set_read_timeout(Some(Duration::from_secs(2)));
            client
                .write_all(b"POST /v1/chat/completions HTTP/1.1\r\n")
                .unwrap();
            for _ in 0..8 {
                thread::sleep(Duration::from_millis(35));
                if client.write_all(b"X-Slow: a\r\n").is_err() {
                    break;
                }
            }
            let mut resp = String::new();
            let _ = client.read_to_string(&mut resp);
            srv.join().unwrap();
            assert!(
                resp.starts_with("HTTP/1.1 408 Request Timeout"),
                "expected 408 on slowloris header drip, got: {resp}"
            );
            assert_eq!(leases.active_count(), 0);
        }

        // 3. Slowloris body drip (1 byte every 35 ms -> ~28 B/s << 1024 B/s after 80 ms grace)
        //    -> 408 Request Timeout & 0 slots leased!
        {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let leases = Arc::new(SlotLeaseManager::new());
            let leases_srv = Arc::clone(&leases);
            let srv = thread::spawn(move || {
                let (stream, _) = listener.accept().unwrap();
                let vram_ctrl = mk_vram_ctrl();
                let salt = SaltAdmissionController::new(AdmissionPolicy::Off, 1024);
                let wc = std::sync::Mutex::new(WrittenToolCallCache::default());
                let rc = std::sync::Mutex::new(ReasoningHistoryCache::default());
                let seq = AtomicU64::new(1);
                let backend = SyntheticServingBackend;
                handle_http_connection_with_limits(
                    stream,
                    &leases_srv,
                    &vram_ctrl,
                    &salt,
                    &wc,
                    &rc,
                    &seq,
                    "qwen4-35b-a3b",
                    &backend,
                    test_limits,
                );
            });
            let mut client = TcpStream::connect(addr).unwrap();
            let _ = client.set_read_timeout(Some(Duration::from_secs(2)));
            client
                .write_all(
                    b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 4096\r\n\r\n",
                )
                .unwrap();
            for _ in 0..10 {
                thread::sleep(Duration::from_millis(35));
                if client.write_all(b"{").is_err() {
                    break;
                }
            }
            let mut resp = String::new();
            let _ = client.read_to_string(&mut resp);
            srv.join().unwrap();
            assert!(
                resp.starts_with("HTTP/1.1 408 Request Timeout"),
                "expected 408 on slowloris body drip, got: {resp}"
            );
            assert_eq!(leases.active_count(), 0);
        }
    }

    #[test]
    fn red_green_1172_qwen4_unclosed_think_trailing_tool_call_recovery_and_negatives() {
        use std::sync::Mutex;

        // 1. Positive case: `</think>` omitted (`out.text == ""`), reasoning ends with complete
        //    `<tool_call><function=...>...</function></tool_call>` -> MUST recover OpenAI `tool_calls`.
        let wc = Mutex::new(WrittenToolCallCache::default());
        let out_recover = GenerationOutput {
            model: "qwen4-35b-a3b".to_string(),
            text: String::new(),
            reasoning_content: "Let me inspect the workspace first:\n<tool_call>\n<function=read_file>\n<parameter=path>\nCargo.toml\n</parameter>\n</function>\n</tool_call>\n".to_string(),
            tool_calls_json: Vec::new(),
            token_ids: vec![1, 2, 3],
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: 1,
            finish_reason: FinishReason::Stop,
            usage: OpenAiUsage::new(10, 3),
            elapsed_ms: 1.0,
        };
        let tc_nonstream =
            record_and_format_openai_tool_calls(&wc, "chatcmpl-1172", &out_recover, false);
        assert!(
            tc_nonstream.contains("\"name\":\"read_file\"")
                && tc_nonstream.contains("Cargo.toml")
                && tc_nonstream.contains("\"id\":\"chatcmpl-1172-tc0\""),
            "unclosed <think> trailing <tool_call> MUST recover OpenAI tool_calls: {tc_nonstream}"
        );
        let tc_stream =
            record_and_format_openai_tool_calls(&wc, "chatcmpl-1172s", &out_recover, true);
        assert!(
            tc_stream.contains("\"index\":0") && tc_stream.contains("\"name\":\"read_file\""),
            "streaming path MUST also recover OpenAI tool_calls: {tc_stream}"
        );

        // 2. Negative case A: unclosed `<tool_call>` inside reasoning MUST NOT extract.
        let out_unclosed = GenerationOutput {
            reasoning_content:
                "Thinking... <tool_call><function=read_file><parameter=path>Cargo.toml".to_string(),
            ..out_recover.clone()
        };
        assert!(
            record_and_format_openai_tool_calls(&wc, "chatcmpl-neg1", &out_unclosed, false)
                .is_empty(),
            "unclosed <tool_call> must never be extracted"
        );

        // 3. Negative case B: prose-only mention without `<function=...>` MUST NOT extract.
        let out_prose = GenerationOutput {
            reasoning_content: "I could emit <tool_call>read_file</tool_call>".to_string(),
            ..out_recover.clone()
        };
        assert!(
            record_and_format_openai_tool_calls(&wc, "chatcmpl-neg2", &out_prose, false).is_empty(),
            "prose-only <tool_call> mention without <function=...> must never be extracted"
        );

        // 4. Negative case C: complete example followed by further reasoning prose MUST NOT extract.
        let out_mid_example = GenerationOutput {
            reasoning_content: "Example: <tool_call><function=foo></function></tool_call> but I should not call it yet.".to_string(),
            ..out_recover.clone()
        };
        assert!(
            record_and_format_openai_tool_calls(&wc, "chatcmpl-neg3", &out_mid_example, false)
                .is_empty(),
            "mid-reasoning example followed by prose must never be extracted"
        );

        // 5. Negative case D: normal visible reply (`out.text` non-blank, no `<tool_call>`) MUST NOT extract from reasoning.
        let out_visible_reply = GenerationOutput {
            text: "The answer is 42.".to_string(),
            ..out_recover.clone()
        };
        assert!(
            record_and_format_openai_tool_calls(&wc, "chatcmpl-neg4", &out_visible_reply, false)
                .is_empty(),
            "non-blank out.text without <tool_call> must never pull tool calls from reasoning"
        );

        // 6. Inkling-2-Mini JSON tool calls via `out.tool_calls_json` format cleanly into OpenAI `tool_calls`.
        let out_inkling = GenerationOutput {
            model: "inkling-2-mini".to_string(),
            text: String::new(),
            reasoning_content: "checking weather".to_string(),
            tool_calls_json: vec![
                r#"{"name":"get_weather","arguments":{"city":"Tokyo","unit":"c"}}"#.to_string(),
            ],
            ..out_recover
        };
        let tc_inkling =
            record_and_format_openai_tool_calls(&wc, "chatcmpl-ink1", &out_inkling, false);
        assert!(
            tc_inkling.contains("\"name\":\"get_weather\"")
                && tc_inkling.contains("Tokyo")
                && tc_inkling.contains("\"id\":\"chatcmpl-ink1-tc0\""),
            "Inkling JSON tool_calls must format into OpenAI tool_calls: {tc_inkling}"
        );
    }

    /// Real Red->Green Gate 5 test for Issue `#1483` (`basalt#4522/PR#4616`, `Strata#11587/#11596`):
    /// Unoffered tool names must be rejected across Qwen4 XML, Inkling-2/NemoChonk JSON, and Dory2 XML,
    /// and when all parsed calls are unoffered, HTTP returns `tool_calls` absent + `finish_reason: "stop"`.
    #[test]
    fn red_green_1483_unoffered_tool_name_rejected_across_models() {
        let wc = std::sync::Mutex::new(WrittenToolCallCache::default());
        let declared_ps = vec![OpenAiToolDef {
            name: "powershell".to_string(),
            description: "Run PowerShell".to_string(),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }];
        let declared_time = vec![OpenAiToolDef {
            name: "time".to_string(),
            description: "Get current time".to_string(),
            parameters_json: r#"{"type":"object"}"#.to_string(),
        }];

        // 1. Qwen4 XML typo/hallucinated tool name (`powersshell` when only `powershell` offered)
        let out_qwen_bad = GenerationOutput {
            model: "qwen4-35b-a3b".to_string(),
            text: "<tool_call><function=powersshell><parameter=cmd>ls</parameter></function></tool_call>".to_string(),
            reasoning_content: String::new(),
            tool_calls_json: Vec::new(),
            token_ids: vec![1, 2],
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: 1,
            finish_reason: FinishReason::ToolCalls,
            usage: OpenAiUsage::new(10, 2),
            elapsed_ms: 1.0,
        };
        assert!(
            record_and_format_openai_tool_calls_for_tools(
                &wc,
                "chatcmpl-1483-qbad",
                &out_qwen_bad,
                false,
                Some(&declared_ps),
            )
            .is_empty(),
            "#1483: Qwen4 unoffered tool name `powersshell` must be rejected"
        );
        let out_qwen_mixed = GenerationOutput {
            text: "<tool_call><function=powersshell><parameter=cmd>ls</parameter></function></tool_call>\n<tool_call><function=powershell><parameter=cmd>pwd</parameter></function></tool_call>".to_string(),
            ..out_qwen_bad.clone()
        };
        let tc_qwen_mixed = record_and_format_openai_tool_calls_for_tools(
            &wc,
            "chatcmpl-1483-qmix",
            &out_qwen_mixed,
            false,
            Some(&declared_ps),
        );
        assert!(
            tc_qwen_mixed.contains("\"name\":\"powershell\"")
                && !tc_qwen_mixed.contains("powersshell"),
            "#1483: Qwen4 must keep offered `powershell` and drop unoffered `powersshell`: {tc_qwen_mixed}"
        );

        // 2. Inkling-2 / NemoChonk JSON path (`ghost` rejected when only `time` offered; empty tools rejects all)
        let out_json_bad = GenerationOutput {
            model: "inkling-2-mini".to_string(),
            text: String::new(),
            reasoning_content: String::new(),
            tool_calls_json: vec![r#"{"name":"ghost","arguments":{}}"#.to_string()],
            ..out_qwen_bad.clone()
        };
        assert!(
            record_and_format_openai_tool_calls_for_tools(
                &wc,
                "chatcmpl-1483-jbad",
                &out_json_bad,
                false,
                Some(&declared_time),
            )
            .is_empty(),
            "#1483: unoffered JSON tool `ghost` must be rejected"
        );
        assert!(
            record_and_format_openai_tool_calls_for_tools(
                &wc,
                "chatcmpl-1483-jnone",
                &out_json_bad,
                false,
                Some(&[]),
            )
            .is_empty(),
            "#1483: empty req.tools must reject all tool calls"
        );
        let out_json_mix = GenerationOutput {
            tool_calls_json: vec![
                r#"{"name":"ghost","arguments":{}}"#.to_string(),
                r#"{"name":"time","arguments":{"tz":"UTC"}}"#.to_string(),
            ],
            ..out_json_bad
        };
        let tc_json_mix = record_and_format_openai_tool_calls_for_tools(
            &wc,
            "chatcmpl-1483-jmix",
            &out_json_mix,
            true,
            Some(&declared_time),
        );
        assert!(
            tc_json_mix.contains("\"name\":\"time\"") && !tc_json_mix.contains("ghost"),
            "#1483: JSON path must keep offered `time` and drop `ghost`: {tc_json_mix}"
        );

        // 3. Dory2 XML parser (`ghost` rejected & preserved in visible text; `time` extracted)
        let dory_sample = "Hi <tool_call><function=ghost><parameter=x>1</parameter></function></tool_call> <tool_call><function=time><parameter=tz>UTC</parameter></function></tool_call>";
        let (vis_dory, calls_dory) =
            crate::dory2_gpu::parse_dory2_xml_tool_calls_for_tools(dory_sample, &declared_time);
        assert_eq!(
            calls_dory.len(),
            1,
            "#1483: Dory2 must accept only offered `time`"
        );
        assert!(calls_dory[0].contains("\"name\":\"time\""));
        assert!(
            vis_dory.contains("<function=ghost>"),
            "#1483: Dory2 rejected unoffered block should stay in visible text fail-closed: {vis_dory}"
        );
        let (_, calls_dory_empty) =
            crate::dory2_gpu::parse_dory2_xml_tool_calls_for_tools(dory_sample, &[]);
        assert!(
            calls_dory_empty.is_empty(),
            "#1483: Dory2 with empty tools must accept 0 calls"
        );

        // 4. Reconcile finish_reason: unoffered-only yields 0 valid calls -> Stop (never ToolCalls)
        assert_eq!(
            reconcile_http_finish_reason(FinishReason::ToolCalls, 0, false),
            FinishReason::Stop
        );
    }

    /// Real Red->Green Gate 5 test for Issue `#1389` (`basalt#4132` self-audit):
    /// Verifies that the HTTP layer NEVER emits `"finish_reason":"tool_calls"` when
    /// `record_and_format_openai_tool_calls` yields an empty `tool_calls` payload (e.g.
    /// malformed/truncated JSON arguments) in BOTH non-streaming JSON and SSE streaming modes.
    #[test]
    fn red_green_1389_http_finish_reason_tool_calls_reconcile() {
        use std::io::{Read, Write};
        use std::net::TcpStream;

        // 1. Lean 4 SSOT reconciliation truth table
        assert_eq!(
            reconcile_http_finish_reason(FinishReason::ToolCalls, 1, false),
            FinishReason::ToolCalls
        );
        assert_eq!(
            reconcile_http_finish_reason(FinishReason::ToolCalls, 0, false),
            FinishReason::Stop
        );
        assert_eq!(
            reconcile_http_finish_reason(FinishReason::ToolCalls, 0, true),
            FinishReason::Length
        );
        assert_eq!(
            reconcile_http_finish_reason(FinishReason::Stop, 0, true),
            FinishReason::Stop
        );
        assert_eq!(
            reconcile_http_finish_reason(FinishReason::Length, 0, false),
            FinishReason::Length
        );

        // 2. Real TCP round-trip (non-streaming + SSE streaming) against a backend that returns
        //    FinishReason::ToolCalls alongside a truncated JSON tool call payload.
        struct BrokenToolCallBackend;
        impl ServingBackend for BrokenToolCallBackend {
            fn backend_label(&self) -> String {
                "broken-tool-call-1389-mock".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["nemochonk-nano-95b-a7b-preview".to_string()]
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                _slot_id: usize,
                _on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                Ok(GenerationOutput {
                    model: "nemochonk-nano-95b-a7b-preview".to_string(),
                    text: String::new(),
                    reasoning_content: String::new(),
                    tool_calls_json: vec![
                        r#"{"name":"get_weather","arguments":"{\"city\":\"Tok"}"#.to_string(),
                    ],
                    token_ids: vec![1; req.max_tokens.min(4)],
                    step_logit_bits: Vec::new(),
                    prefill_chunks_executed: 1,
                    finish_reason: FinishReason::ToolCalls,
                    usage: OpenAiUsage::new(10, req.max_tokens.min(4)),
                    elapsed_ms: 1.0,
                })
            }
        }

        let backend: Arc<dyn ServingBackend> = Arc::new(BrokenToolCallBackend);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind 1389");
        let addr = listener.local_addr().expect("addr 1389");
        let leases = Arc::new(SlotLeaseManager::new());
        let mib = 1024 * 1024;
        let pool = crate::elastic_slot_pool::ElasticSlotPool::new(
            16 * 1024 * mib,
            10 * 1024 * mib,
            512 * mib,
            2 * 1024 * mib,
            64 * mib,
            12,
        )
        .expect("elastic slot pool");
        let vram_ctrl = Arc::new(crate::elastic_slot_pool::BPauseController::new(pool));
        let salt = Arc::new(SaltAdmissionController::new(AdmissionPolicy::Off, 1024));
        let req_seq = Arc::new(AtomicU64::new(1));
        let written_calls = Arc::new(std::sync::Mutex::new(WrittenToolCallCache::default()));
        let reasoning_cache = Arc::new(std::sync::Mutex::new(ReasoningHistoryCache::default()));
        let b_srv = Arc::clone(&backend);
        let l_srv = Arc::clone(&leases);
        let v_srv = Arc::clone(&vram_ctrl);
        let s_srv = Arc::clone(&salt);
        let q_srv = Arc::clone(&req_seq);
        let w_srv = Arc::clone(&written_calls);
        let r_srv = Arc::clone(&reasoning_cache);
        let srv = std::thread::spawn(move || {
            for _ in 0..2 {
                if let Ok((stream, _)) = listener.accept() {
                    handle_http_connection(
                        stream,
                        &l_srv,
                        &v_srv,
                        &s_srv,
                        &w_srv,
                        &r_srv,
                        &q_srv,
                        "nemochonk-nano-95b-a7b-preview",
                        b_srv.as_ref(),
                    );
                }
            }
        });

        // Non-streaming: max_tokens=4 reached -> must demote to "length" (never "tool_calls" with omitted tool_calls)
        let body_sync = r#"{"model":"nemochonk-nano-95b-a7b-preview","messages":[{"role":"user","content":"weather"}],"max_tokens":4,"stream":false}"#;
        let mut s1 = TcpStream::connect(addr).expect("connect sync");
        let req1 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_sync.len(),
            body_sync
        );
        s1.write_all(req1.as_bytes()).expect("write sync");
        let mut resp1 = String::new();
        s1.read_to_string(&mut resp1).expect("read sync");
        assert!(
            !resp1.contains("\"tool_calls\""),
            "malformed tool_calls must not emit tool_calls array: {resp1}"
        );
        assert!(
            !resp1.contains("\"finish_reason\":\"tool_calls\""),
            "HTTP non-stream MUST NEVER emit finish_reason=tool_calls when tool_calls is absent: {resp1}"
        );
        assert!(
            resp1.contains("\"finish_reason\":\"length\""),
            "truncated max_tokens malformed tool call must demote to length: {resp1}"
        );

        // Streaming SSE: completion_tokens=4 < max_tokens=16 -> must demote to "stop"
        let body_sse = r#"{"model":"nemochonk-nano-95b-a7b-preview","messages":[{"role":"user","content":"weather"}],"max_tokens":16,"stream":true}"#;
        let mut s2 = TcpStream::connect(addr).expect("connect sse");
        let req2 = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body_sse.len(),
            body_sse
        );
        s2.write_all(req2.as_bytes()).expect("write sse");
        let mut resp2 = String::new();
        s2.read_to_string(&mut resp2).expect("read sse");
        assert!(
            !resp2.contains("\"finish_reason\":\"tool_calls\""),
            "HTTP SSE MUST NEVER emit finish_reason=tool_calls when no tool_calls chunk was emitted: {resp2}"
        );
        assert!(
            resp2.contains("\"finish_reason\":\"stop\""),
            "non-truncated malformed tool call must demote to stop: {resp2}"
        );

        srv.join().expect("join 1389 server");
    }

    /// Real Red->Green test for Issue `#1352`:
    /// 1. Un-wired backends (`supports_response_format_grammar() == false`) MUST reject valid
    ///    `response_format` with HTTP 400 (`unsupported_response_format`) instead of silently
    ///    returning HTTP 200 unconstrained text.
    /// 2. Grammar-enabled backends (`supports_response_format_grammar() == true`) admit it.
    /// 3. `structured_turns_with_tools` injects OpenAI `req.tools` declarations into the system
    ///    turn when active and stays a 0-ULP no-op when `tools` is empty or `tool_choice == none`.
    #[test]
    fn red_green_1352_serving_parity_fail_closed_rf_and_tools() {
        use super::{
            format_openai_tools_system_block, OpenAiToolDef, SyntheticServingBackend, ToolChoice,
        };
        use crate::generated_low_ir::{
            serving_response_format_admit_1352_ir, serving_tools_inject_active_1352_ir,
        };

        assert!(!serving_response_format_admit_1352_ir(true, false));
        assert!(serving_response_format_admit_1352_ir(true, true));
        assert!(serving_response_format_admit_1352_ir(false, false));
        assert!(serving_response_format_admit_1352_ir(false, true));

        // Real TCP round-trip against a backend inheriting the default `supports_response_format_grammar() == false`
        // (matching all 5 un-wired GPU backends) MUST fail closed with HTTP 400 `unsupported_response_format`!
        struct NoGrammarBackend;
        impl ServingBackend for NoGrammarBackend {
            fn backend_label(&self) -> String {
                "no-grammar-gpu-mock".to_string()
            }
            fn model_ids(&self) -> Vec<String> {
                vec!["inkling-2-mini".to_string()]
            }
            fn generate(
                &self,
                req: &GenerationRequest,
                slot_id: usize,
                on_delta: &mut dyn FnMut(&str),
            ) -> Result<GenerationOutput, String> {
                SyntheticServingBackend.generate(req, slot_id, on_delta)
            }
        }
        assert!(!NoGrammarBackend.supports_response_format_grammar());
        let backend: Arc<dyn ServingBackend> = Arc::new(NoGrammarBackend);
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().expect("local_addr");
        let leases = Arc::new(SlotLeaseManager::new());
        let mib = 1024 * 1024;
        let pool = crate::elastic_slot_pool::ElasticSlotPool::new(
            16 * 1024 * mib,
            10 * 1024 * mib,
            512 * mib,
            2 * 1024 * mib,
            64 * mib,
            12,
        )
        .expect("elastic slot pool");
        let vram_ctrl = Arc::new(crate::elastic_slot_pool::BPauseController::new(pool));
        let salt = Arc::new(SaltAdmissionController::new(AdmissionPolicy::Off, 1024));
        let req_seq = Arc::new(AtomicU64::new(1));
        let written_calls = Arc::new(std::sync::Mutex::new(WrittenToolCallCache::default()));
        let reasoning_cache = Arc::new(std::sync::Mutex::new(ReasoningHistoryCache::default()));
        let b_srv = Arc::clone(&backend);
        let l_srv = Arc::clone(&leases);
        let v_srv = Arc::clone(&vram_ctrl);
        let s_srv = Arc::clone(&salt);
        let q_srv = Arc::clone(&req_seq);
        let w_srv = Arc::clone(&written_calls);
        let r_srv = Arc::clone(&reasoning_cache);
        let srv = std::thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handle_http_connection(
                    stream,
                    &l_srv,
                    &v_srv,
                    &s_srv,
                    &w_srv,
                    &r_srv,
                    &q_srv,
                    "inkling-2-mini",
                    b_srv.as_ref(),
                );
            }
        });
        let body = r#"{"model":"inkling-2-mini","messages":[{"role":"user","content":"hi"}],"max_tokens":8,"response_format":{"type":"json_object"}}"#;
        let raw_req = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            body.len(),
            body
        );
        let mut client = std::net::TcpStream::connect(addr).expect("connect");
        client.write_all(raw_req.as_bytes()).expect("write");
        let mut resp = String::new();
        client.read_to_string(&mut resp).expect("read");
        srv.join().expect("server thread");
        assert!(
            resp.starts_with("HTTP/1.1 400 Bad Request")
                && resp.contains("unsupported_response_format"),
            "non-grammar backend must fail closed with HTTP 400 unsupported_response_format, got:\n{resp}"
        );

        // OpenAI `req.tools` injection helper checks
        let tools = vec![OpenAiToolDef {
            name: "lookup_gpu".to_string(),
            description: "Look up GPU telemetry".to_string(),
            parameters_json: r#"{"type":"object","properties":{"gpu":{"type":"integer"}}}"#
                .to_string(),
        }];
        assert!(serving_tools_inject_active_1352_ir(true, false));
        assert!(!serving_tools_inject_active_1352_ir(true, true));
        assert!(!serving_tools_inject_active_1352_ir(false, false));
        // Issue `#1443`: `tool_choice: "none"` preserves the exact `<tools>` prompt block as `Auto`
        // for multi-turn KV/prefix reuse (tool execution is suppressed at extraction/logit layer).
        let blk_none = format_openai_tools_system_block(&tools, Some(&ToolChoice::None))
            .expect("tools block preserved under tool_choice=none (#1443)");
        let blk =
            format_openai_tools_system_block(&tools, Some(&ToolChoice::Auto)).expect("tools block");
        assert_eq!(blk_none, blk);
        assert!(blk.contains("<tools>") && blk.contains("lookup_gpu"));
        assert!(format_openai_tools_system_block(&[], Some(&ToolChoice::None)).is_none());

        let req = GenerationRequest {
            model: "qwen4-35b-a3b".to_string(),
            prompt: String::new(),
            messages: vec![("user".to_string(), "check gpu 0".to_string())],
            message_tool_calls: Vec::new(),
            message_tool_call_ids: Vec::new(),
            message_reasoning: Vec::new(),
            tools,
            max_tokens: 16,
            stream: false,
            reasoning_effort: None,
            include_usage: false,
            continuous_usage_stats: false,
            reasoning_budget_tokens: None,
            tool_choice: Some(ToolChoice::Required),
            response_format: None,
            temperature: 0.0,
            top_p: 1.0,
            seed: 42,
            script_filter: None,
            num_loops: None,
            cache_salt: None,
        };
        let mut sys_buf = String::new();
        let turns = req.structured_turns_with_tools(&mut sys_buf);
        assert_eq!(turns.len(), 2);
        assert_eq!(turns[0].role, "system");
        assert!(turns[0].content.contains("lookup_gpu"));
        assert!(turns[0].content.contains("MUST call at least one"));
    }

    #[test]
    fn http_record_and_format_tool_calls_preserves_ref_allof_strings_and_turn2_cache_1669() {
        let tools = vec![OpenAiToolDef {
            name: "set_release".to_string(),
            description: "Set release metadata".to_string(),
            parameters_json: r##"{
                "type": "object",
                "properties": {
                    "version": {"$ref": "#/$defs/Ver"},
                    "zip": {"allOf": [{"$ref": "#/$defs/Zip"}]},
                    "code": {"anyOf": [{"$ref": "#/$defs/Code"}, {"type": "null"}]},
                    "flag": {"type": "string"},
                    "retries": {"$ref": "#/$defs/Count"}
                },
                "$defs": {
                    "Ver": {"type": "string"},
                    "Zip": {"type": "string"},
                    "Code": {"type": "string"},
                    "Count": {"type": ["integer", "null"]}
                }
            }"##
            .to_string(),
        }];
        let out = GenerationOutput {
            model: "qwen4-35b-a3b".to_string(),
            text: "<tool_call><function=set_release>\
                <parameter=version>3.10</parameter>\
                <parameter=zip>00123</parameter>\
                <parameter=code>200</parameter>\
                <parameter=flag>true</parameter>\
                <parameter=retries>3</parameter>\
                </function></tool_call>"
                .to_string(),
            reasoning_content: String::new(),
            tool_calls_json: Vec::new(),
            token_ids: Vec::new(),
            step_logit_bits: Vec::new(),
            prefill_chunks_executed: 1,
            finish_reason: FinishReason::Stop,
            usage: OpenAiUsage::new(16, 16),
            elapsed_ms: 1.0,
        };
        let wc = std::sync::Mutex::new(WrittenToolCallCache::new(16));
        let formatted = record_and_format_openai_tool_calls_for_tools(
            &wc,
            "req1669",
            &out,
            false,
            Some(&tools),
        );
        let expected_args = r#"{\"version\":\"3.10\",\"zip\":\"00123\",\"code\":\"200\",\"flag\":\"true\",\"retries\":3}"#;
        assert!(
            formatted.contains(expected_args),
            "HTTP tool_calls MUST preserve string-typed $ref/allOf/anyOf params verbatim: {formatted}"
        );

        // Turn 2 client echo MUST hit `WrittenToolCallCache` (`0-ULP` Turn-1 prefix reuse)!
        let turn2_body = format!(
            r#"{{
                "model": "qwen4-35b-a3b",
                "messages": [
                    {{"role": "user", "content": "set release"}},
                    {{
                        "role": "assistant",
                        "content": null,
                        "tool_calls": [{formatted}]
                    }},
                    {{"role": "tool", "tool_call_id": "req1669-tc0", "content": "done"}}
                ],
                "max_tokens": 16
            }}"#
        );
        let mut req2 =
            super::parse_openai_generation_request(&turn2_body, "qwen4-35b-a3b").unwrap();
        assert_eq!(wc.lock().unwrap().apply_to_request(&mut req2), 1);
        let tc = &req2.message_tool_calls[1][0];
        assert_eq!(tc.resolved_param_text("version", ""), "3.10");
        assert_eq!(tc.resolved_param_text("zip", ""), "00123");
    }
}
