use qml_runtime::QCoreBackend;
use qml_serve::{CoreInferenceService, start_loopback_server};
use serde_json::json;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// Real QMR-200 load + local HTTP/SSE chat. Run only after a RAM/VRAM preflight:
/// `cargo test -p qml-serve --test qmr200_http_e2e -- --ignored --nocapture`.
#[test]
#[ignore = "loads the local multi-gigabyte QMR-200 artifact and performs real CPU inference"]
fn local_qmr200_loads_serves_and_streams_a_chat_turn() {
    let qmf = required_path("QML_QMR200_QMF");
    let config = required_path("QML_QMR200_CONFIG");
    let tokenizer = required_path("QML_QMR200_TOKENIZER");
    for path in [&qmf, &config, &tokenizer] {
        assert!(
            path.is_file(),
            "required real-model input is missing: {}",
            path.display()
        );
    }

    let load_started = std::time::Instant::now();
    let service = CoreInferenceService::load(
        "qmr200-local-e2e",
        &qmf,
        &config,
        &tokenizer,
        QCoreBackend::Cpu,
    )
    .unwrap_or_else(|error| panic!("real QMR-200 Q-Core load failed: {error}"));
    eprintln!(
        "Q-Core load seconds: {:.3}; backend: {}",
        load_started.elapsed().as_secs_f64(),
        service.backend().backend
    );

    let service = Arc::new(Mutex::new(service));
    let server = start_loopback_server(service, SocketAddr::from(([127, 0, 0, 1], 0)))
        .expect("loopback-only QML Serve should bind");
    let address = server.local_addr();

    let health_request = format!(
        "GET /health HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n",
        address.port()
    );
    let health = send_http(address, health_request.as_bytes())
        .expect("health route should return a response");
    assert!(
        health.starts_with("HTTP/1.1 200 OK"),
        "unexpected health response: {health}"
    );
    assert!(
        health.contains("qmr200-local-e2e"),
        "health response did not identify the loaded model"
    );
    eprintln!("Unedited QML Serve health response follows:\n{health}");

    let request_body = serde_json::to_vec(&json!({
        "model": "qmr200-local-e2e",
        "messages": [{"role":"user", "content":"Reply with a short greeting."}],
        "max_tokens": 8,
        "temperature": 0.0,
        "stream": true
    }))
    .unwrap();
    let headers = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        address.port(),
        request_body.len()
    );
    let mut request = headers.into_bytes();
    request.extend_from_slice(&request_body);
    let chat_started = std::time::Instant::now();
    let response = send_http(address, &request).expect("streaming chat should return a response");
    eprintln!(
        "HTTP chat elapsed seconds: {:.3}",
        chat_started.elapsed().as_secs_f64()
    );
    eprintln!("Unedited QMR-200 HTTP/SSE response follows:\n{response}");
    assert!(
        response.starts_with("HTTP/1.1 200 OK"),
        "unexpected chat response: {response}"
    );
    let (headers, body) = response
        .split_once("\r\n\r\n")
        .expect("HTTP body separator");
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("content-type: text/event-stream")
    );
    assert!(
        body.contains("data: [DONE]"),
        "SSE completion marker was missing: {body}"
    );
    assert!(
        body.contains("chat.completion.chunk"),
        "expected OpenAI-style streamed chunks: {body}"
    );
    assert!(
        body.contains("qml_metrics"),
        "measured Q-Core metrics were not included: {body}"
    );
    server.shutdown();
}

fn required_path(name: &str) -> PathBuf {
    PathBuf::from(
        std::env::var_os(name)
            .unwrap_or_else(|| panic!("set {name} to the existing local artifact path")),
    )
}

fn send_http(address: SocketAddr, request: &[u8]) -> std::io::Result<String> {
    let mut stream =
        TcpStream::connect_timeout(&address, Duration::from_secs(5)).map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!("TCP connect to {address} failed: {error}"),
            )
        })?;
    stream
        .set_read_timeout(Some(Duration::from_secs(600)))
        .map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!("setting response read timeout failed: {error}"),
            )
        })?;
    stream.write_all(request).map_err(|error| {
        std::io::Error::new(
            error.kind(),
            format!("writing HTTP request to {address} failed: {error}"),
        )
    })?;
    stream
        .shutdown(std::net::Shutdown::Write)
        .map_err(|error| {
            std::io::Error::new(
                error.kind(),
                format!("closing HTTP request body failed: {error}"),
            )
        })?;
    let mut response = Vec::new();
    if let Err(error) = stream.read_to_end(&mut response) {
        let partial = String::from_utf8_lossy(&response);
        return Err(std::io::Error::new(
            error.kind(),
            format!(
                "reading HTTP response from {address} failed after {} bytes: {error}; partial response follows:\n{partial}",
                response.len()
            ),
        ));
    }
    Ok(String::from_utf8_lossy(&response).into_owned())
}
