use crate::service::{
    ChatCompletionRequest, ChatCompletionResponse, CoreInferenceService, next_completion_id,
};
use serde::Serialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = 1024 * 1024;
const SSE_HEARTBEAT_INTERVAL: Duration = Duration::from_secs(15);

/// Handle for an HTTP server permanently constrained to a loopback address.
pub struct ServeHandle {
    addr: SocketAddr,
    cancel: Arc<AtomicBool>,
    worker: Option<JoinHandle<()>>,
}

impl ServeHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn is_running(&self) -> bool {
        !self.cancel.load(Ordering::SeqCst)
    }

    /// Stop accepting requests and wait for the active request to observe cancellation.
    pub fn shutdown(mut self) {
        self.cancel.store(true, Ordering::SeqCst);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }

    /// Wait until a loopback `/shutdown` request or listener failure stops the service.
    pub fn wait(mut self) {
        while self.is_running() {
            thread::sleep(Duration::from_millis(50));
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Drop for ServeHandle {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::SeqCst);
    }
}

/// Start the native Q-Core API. Non-loopback binds are rejected, including wildcard binds.
pub fn start_loopback_server(
    service: Arc<Mutex<CoreInferenceService>>,
    bind_addr: SocketAddr,
) -> Result<ServeHandle, String> {
    validate_loopback_bind(bind_addr)?;
    let listener = TcpListener::bind(bind_addr)
        .map_err(|err| format!("cannot bind loopback QML Serve listener: {err}"))?;
    listener
        .set_nonblocking(true)
        .map_err(|err| format!("cannot configure QML Serve listener: {err}"))?;
    let addr = listener
        .local_addr()
        .map_err(|err| format!("cannot determine QML Serve address: {err}"))?;
    if !addr.ip().is_loopback() {
        return Err("operating system returned a non-loopback bind address".into());
    }
    let cancel = Arc::new(AtomicBool::new(false));
    let worker_cancel = Arc::clone(&cancel);
    let worker = thread::Builder::new()
        .name("qml-serve-loopback".into())
        .spawn(move || {
            while !worker_cancel.load(Ordering::SeqCst) {
                match listener.accept() {
                    Ok((stream, peer)) => {
                        if !peer.ip().is_loopback() {
                            continue;
                        }
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                        let _ = stream.set_write_timeout(Some(Duration::from_secs(120)));
                        let _ = handle_connection(stream, addr, &service, &worker_cancel);
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(20));
                    }
                    Err(_) => break,
                }
            }
            worker_cancel.store(true, Ordering::SeqCst);
        })
        .map_err(|err| format!("cannot start QML Serve worker: {err}"))?;
    Ok(ServeHandle {
        addr,
        cancel,
        worker: Some(worker),
    })
}

pub fn validate_loopback_bind(bind_addr: SocketAddr) -> Result<(), String> {
    if bind_addr.ip().is_loopback() {
        Ok(())
    } else {
        Err("QML Serve only accepts an explicit loopback bind address".into())
    }
}

#[derive(Debug)]
struct HttpRequest {
    method: String,
    path: String,
    host: String,
    content_type: Option<String>,
    body: Vec<u8>,
}

#[derive(Debug)]
struct HttpError {
    status: u16,
    message: String,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self {
            status,
            message: message.into(),
        }
    }
}

fn handle_connection(
    mut stream: TcpStream,
    local_addr: SocketAddr,
    service: &Mutex<CoreInferenceService>,
    cancel: &AtomicBool,
) -> io::Result<()> {
    let request = match read_request(&mut stream) {
        Ok(request) => request,
        Err(error) => return write_json_error(&mut stream, error.status, &error.message),
    };
    if !request_host_is_local(&request.host, local_addr.port()) {
        return write_json_error(
            &mut stream,
            403,
            "Host header is not an admitted loopback host",
        );
    }
    let service = match service.lock() {
        Ok(service) => service,
        Err(_) => return write_json_error(&mut stream, 500, "inference service lock is poisoned"),
    };
    match (request.method.as_str(), request.path.as_str()) {
        ("GET", "/health") => write_json(
            &mut stream,
            200,
            &json!({"status":"ok", "model":service.model_id()}),
        ),
        ("GET", "/v1/models") => write_json(
            &mut stream,
            200,
            &json!({"object":"list", "data":[{"id":service.model_id(), "object":"model", "owned_by":"local"}]}),
        ),
        ("POST", "/shutdown") if request.body.is_empty() => {
            cancel.store(true, Ordering::SeqCst);
            write_json(&mut stream, 202, &json!({"status":"shutting_down"}))
        }
        ("POST", "/shutdown") => {
            write_json_error(&mut stream, 400, "shutdown request body must be empty")
        }
        ("POST", "/v1/chat/completions") => {
            if !request
                .content_type
                .as_deref()
                .is_some_and(is_json_content_type)
            {
                return write_json_error(&mut stream, 415, "Content-Type must be application/json");
            }
            let chat_request: ChatCompletionRequest = match serde_json::from_slice(&request.body) {
                Ok(request) => request,
                Err(error) => {
                    return write_json_error(
                        &mut stream,
                        400,
                        &format!("invalid chat request JSON: {error}"),
                    );
                }
            };
            let wants_stream = chat_request.stream.unwrap_or(false);
            if wants_stream {
                handle_streaming_chat(&mut stream, &service, chat_request, cancel)
            } else {
                match service.generate_chat(&chat_request, |_| !cancel.load(Ordering::SeqCst)) {
                    Ok(response) => write_json(&mut stream, 200, &response),
                    Err(error) => write_json_error(&mut stream, 400, &error),
                }
            }
        }
        ("GET", _) | ("POST", _) => write_json_error(&mut stream, 404, "route not found"),
        _ => write_json_error(&mut stream, 405, "method not allowed"),
    }
}

fn is_json_content_type(value: &str) -> bool {
    value
        .split(';')
        .next()
        .is_some_and(|media_type| media_type.trim().eq_ignore_ascii_case("application/json"))
}

fn handle_streaming_chat(
    stream: &mut TcpStream,
    service: &CoreInferenceService,
    request: ChatCompletionRequest,
    cancel: &AtomicBool,
) -> io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n"
    )?;
    stream.flush()?;

    enum StreamEvent {
        Text(String),
        Finished(Result<ChatCompletionResponse, String>),
    }

    let (sender, receiver) = mpsc::sync_channel::<StreamEvent>(8);
    let request_cancel = AtomicBool::new(false);
    let id = next_completion_id();
    let model_id = service.model_id().to_owned();
    let result = thread::scope(
        |scope| -> io::Result<Result<ChatCompletionResponse, String>> {
            let worker_cancel = &request_cancel;
            let worker_shutdown = cancel;
            let worker_id = id.clone();
            let worker = scope.spawn(move || {
                let result = service.generate_chat_with_id(&request, worker_id, |chunk| {
                    if worker_shutdown.load(Ordering::SeqCst)
                        || worker_cancel.load(Ordering::SeqCst)
                    {
                        return false;
                    }
                    sender.send(StreamEvent::Text(chunk.to_owned())).is_ok()
                });
                let _ = sender.send(StreamEvent::Finished(result));
            });

            let mut response = None;
            let mut stream_error = None;
            loop {
                match receiver.recv_timeout(SSE_HEARTBEAT_INTERVAL) {
                    Ok(StreamEvent::Text(chunk)) => {
                        if stream_error.is_none() {
                            let payload = json!({
                                "id": id,
                                "object": "chat.completion.chunk",
                                "model": model_id,
                                "choices": [{"index":0, "delta":{"content":chunk}, "finish_reason":null}]
                            });
                            if let Err(error) = write_sse(stream, &payload) {
                                stream_error = Some(error);
                                request_cancel.store(true, Ordering::SeqCst);
                            }
                        }
                    }
                    Ok(StreamEvent::Finished(result)) => {
                        response = Some(result);
                        break;
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        if stream_error.is_none()
                            && let Err(error) = stream
                                .write_all(b": qml-keep-alive\n\n")
                                .and_then(|()| stream.flush())
                        {
                            stream_error = Some(error);
                            request_cancel.store(true, Ordering::SeqCst);
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }

            worker
                .join()
                .map_err(|_| io::Error::other("Q-Core streaming worker panicked"))?;
            if let Some(error) = stream_error {
                return Err(error);
            }
            response.ok_or_else(|| {
                io::Error::other("Q-Core streaming worker exited without a final response")
            })
        },
    )?;
    match result {
        Ok(response) => {
            let finish_reason = response
                .choices
                .first()
                .map(|choice| choice.finish_reason)
                .unwrap_or("stop");
            let final_chunk = json!({
                "id": response.id,
                "object": "chat.completion.chunk",
                "model": response.model,
                "choices": [{"index":0, "delta":{}, "finish_reason":finish_reason}],
                "qml_metrics": response.qml_metrics
            });
            write_sse(stream, &final_chunk)?;
            stream.write_all(b"data: [DONE]\n\n")?;
            stream.flush()
        }
        Err(error) => {
            write_sse(
                stream,
                &json!({"error":{"message":error,"type":"qml_error"}}),
            )?;
            stream.write_all(b"data: [DONE]\n\n")?;
            stream.flush()
        }
    }
}

fn read_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpError> {
    let mut reader = BufReader::new(stream);
    let request_line = read_bounded_line(&mut reader, 4096)
        .map_err(|_| HttpError::new(414, "request line is too long"))?
        .ok_or_else(|| HttpError::new(400, "request ended before request line"))?;
    let mut pieces = request_line.split_ascii_whitespace();
    let method = pieces.next().unwrap_or_default().to_owned();
    let path = pieces.next().unwrap_or_default().to_owned();
    let version = pieces.next().unwrap_or_default();
    if pieces.next().is_some()
        || method.is_empty()
        || !path.starts_with('/')
        || version != "HTTP/1.1"
    {
        return Err(HttpError::new(400, "malformed HTTP/1.1 request line"));
    }
    if path.len() > 2048 {
        return Err(HttpError::new(414, "request path is too long"));
    }
    let mut header_bytes = request_line.len();
    let mut host = None;
    let mut content_type = None;
    let mut content_length = None;
    let mut has_transfer_encoding = false;
    loop {
        let remaining = MAX_HEADER_BYTES.saturating_sub(header_bytes);
        let line = read_bounded_line(&mut reader, remaining)
            .map_err(|_| HttpError::new(431, "request headers exceed the size limit"))?;
        let Some(line) = line else {
            return Err(HttpError::new(
                400,
                "request ended before headers completed",
            ));
        };
        let count = line.len();
        header_bytes = header_bytes.saturating_add(count);
        if header_bytes > MAX_HEADER_BYTES {
            return Err(HttpError::new(431, "request headers exceed the size limit"));
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        let Some((name, value)) = line.split_once(':') else {
            return Err(HttpError::new(400, "malformed HTTP header"));
        };
        let value = value.trim();
        match name.trim().to_ascii_lowercase().as_str() {
            "host" if host.is_none() => host = Some(value.to_owned()),
            "content-type" if content_type.is_none() => content_type = Some(value.to_owned()),
            "content-length" if content_length.is_none() => {
                content_length = Some(
                    value
                        .parse::<usize>()
                        .map_err(|_| HttpError::new(400, "invalid Content-Length"))?,
                );
            }
            "transfer-encoding" => has_transfer_encoding = true,
            "host" | "content-length" | "content-type" => {
                return Err(HttpError::new(
                    400,
                    "duplicate security-sensitive HTTP header",
                ));
            }
            _ => {}
        }
    }
    if has_transfer_encoding {
        return Err(HttpError::new(400, "Transfer-Encoding is not supported"));
    }
    let body_len = content_length.unwrap_or(0);
    if body_len > MAX_REQUEST_BODY_BYTES {
        return Err(HttpError::new(413, "request body exceeds the 1 MiB limit"));
    }
    if method == "POST" && content_length.is_none() {
        return Err(HttpError::new(411, "POST requires Content-Length"));
    }
    let mut body = vec![0; body_len];
    reader
        .read_exact(&mut body)
        .map_err(|err| HttpError::new(400, format!("incomplete request body: {err}")))?;
    Ok(HttpRequest {
        method,
        path,
        host: host.ok_or_else(|| HttpError::new(400, "Host header is required"))?,
        content_type,
        body,
    })
}

/// Read one UTF-8 line while enforcing the byte limit before extending the buffer.
fn read_bounded_line<R: BufRead>(reader: &mut R, max_bytes: usize) -> io::Result<Option<String>> {
    let mut bytes = Vec::with_capacity(max_bytes.min(256));
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            return if bytes.is_empty() {
                Ok(None)
            } else {
                String::from_utf8(bytes)
                    .map(Some)
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 line"))
            };
        }
        let take = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |position| position + 1);
        if bytes.len().saturating_add(take) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "line exceeds configured byte limit",
            ));
        }
        let reached_newline = available.get(take.wrapping_sub(1)) == Some(&b'\n');
        bytes.extend_from_slice(&available[..take]);
        reader.consume(take);
        if reached_newline {
            return String::from_utf8(bytes)
                .map(Some)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF-8 line"));
        }
    }
}

fn request_host_is_local(host: &str, port: u16) -> bool {
    let host = host.trim().to_ascii_lowercase();
    let allowed = ["localhost", "127.0.0.1", "[::1]", "::1"];
    allowed
        .iter()
        .any(|candidate| host == *candidate || host == format!("{candidate}:{port}"))
}

fn write_json<T: Serialize>(stream: &mut TcpStream, status: u16, body: &T) -> io::Result<()> {
    let bytes = serde_json::to_vec(body).map_err(io::Error::other)?;
    let reason = status_reason(status);
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n",
        bytes.len()
    )?;
    stream.write_all(&bytes)?;
    stream.flush()
}

fn write_json_error(stream: &mut TcpStream, status: u16, message: &str) -> io::Result<()> {
    write_json(stream, status, &json!({"error":{"message":message}}))
}

fn write_sse(stream: &mut TcpStream, payload: &Value) -> io::Result<()> {
    let bytes = serde_json::to_vec(payload).map_err(io::Error::other)?;
    stream.write_all(b"data: ")?;
    stream.write_all(&bytes)?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        202 => "Accepted",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        431 => "Request Header Fields Too Large",
        _ => "Internal Server Error",
    }
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_REQUEST_BODY_BYTES, is_json_content_type, read_request, request_host_is_local,
        validate_loopback_bind,
    };
    use std::io::Write;
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};

    fn parse_wire_request(bytes: &[u8]) -> Result<super::HttpRequest, super::HttpError> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        client.write_all(bytes).unwrap();
        drop(client);
        read_request(&mut server)
    }

    #[test]
    fn only_local_host_headers_are_admitted() {
        assert!(request_host_is_local("127.0.0.1", 4317));
        assert!(request_host_is_local("localhost:4317", 4317));
        assert!(request_host_is_local("[::1]:4317", 4317));
        assert!(!request_host_is_local("example.com", 4317));
        assert!(!request_host_is_local("127.0.0.1:80", 4317));
        assert!(is_json_content_type("application/json; charset=utf-8"));
        assert!(is_json_content_type("Application/JSON"));
        assert!(!is_json_content_type("application/jsonp"));
        assert_eq!(MAX_REQUEST_BODY_BYTES, 1024 * 1024);
    }

    #[test]
    fn wildcard_or_public_addresses_are_rejected_before_bind() {
        let non_loopback = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 4317);
        assert!(validate_loopback_bind(non_loopback).is_err());
        assert!(validate_loopback_bind("127.0.0.1:4317".parse().unwrap()).is_ok());
        assert!(validate_loopback_bind("[::1]:4317".parse().unwrap()).is_ok());
    }

    #[test]
    fn bounded_http_parser_reads_a_complete_json_post() {
        let request = parse_wire_request(
            b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}",
        )
        .unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/v1/chat/completions");
        assert_eq!(request.body, b"{}");
        assert_eq!(request.content_type.as_deref(), Some("application/json"));
    }

    #[test]
    fn bounded_http_parser_rejects_oversized_headers_and_bodies() {
        let mut oversized_header =
            b"GET /health HTTP/1.1\r\nHost: localhost\r\nX-Padding: ".to_vec();
        oversized_header.extend(std::iter::repeat_n(b'x', 20 * 1024));
        oversized_header.extend_from_slice(b"\r\n\r\n");
        let error = parse_wire_request(&oversized_header).unwrap_err();
        assert_eq!(error.status, 431);

        let oversized_body = format!(
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            MAX_REQUEST_BODY_BYTES + 1
        );
        let error = parse_wire_request(oversized_body.as_bytes()).unwrap_err();
        assert_eq!(error.status, 413);
    }
}
