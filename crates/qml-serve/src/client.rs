use crate::http::{DaemonStatusSnapshot, LoadedModelSnapshot};
use crate::service::ChatCompletionRequest;
use reqwest::blocking::{Client, Response};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const MAX_SSE_LINE_BYTES: usize = 1024 * 1024;
const MAX_SSE_RESPONSE_BYTES: usize = 8 * 1024 * 1024;
const MAX_CLIENT_REQUEST_BYTES: usize = 2 * 1024 * 1024;
const MAX_HEALTH_RESPONSE_BYTES: usize = 128 * 1024;

/// Local HTTP client for an explicit loopback QML Serve endpoint.
pub struct QmlServeClient {
    client: Client,
    base_url: String,
    management_token: Option<String>,
}

/// Streamed assistant content and the unmodified native metrics object.
#[derive(Debug, Clone)]
pub struct QmlServeChatResult {
    pub content: String,
    pub metrics: Value,
}

impl QmlServeClient {
    pub fn new(address: SocketAddr) -> Result<Self, String> {
        Self::with_token(address, None)
    }

    pub fn with_token(
        address: SocketAddr,
        management_token: Option<String>,
    ) -> Result<Self, String> {
        if !address.ip().is_loopback() || address.port() == 0 {
            return Err("QML Serve client only accepts an explicit loopback address".into());
        }
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(3))
            .timeout(None)
            .no_proxy()
            .pool_max_idle_per_host(0)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|err| format!("cannot construct local QML Serve client: {err}"))?;
        Ok(Self {
            client,
            base_url: format!("http://{address}"),
            management_token,
        })
    }

    pub fn status(&self) -> Result<DaemonStatusSnapshot, String> {
        let response = self
            .client
            .get(format!("{}/status", self.base_url))
            .timeout(Duration::from_millis(1200))
            .send()
            .map_err(|err| format!("QML Serve status request failed: {err}"))?;
        if !response.status().is_success() {
            return Err(format!(
                "QML Serve status returned HTTP {}",
                response.status()
            ));
        }
        let mut bytes = Vec::new();
        response
            .take((MAX_HEALTH_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|err| format!("could not read QML Serve status response: {err}"))?;
        if bytes.len() > MAX_HEALTH_RESPONSE_BYTES {
            return Err("QML Serve status response exceeds client limit".into());
        }
        serde_json::from_slice(&bytes)
            .map_err(|err| format!("QML Serve returned invalid status JSON: {err}"))
    }

    pub fn health(&self) -> Result<String, String> {
        let response = self
            .client
            .get(format!("{}/health", self.base_url))
            .timeout(Duration::from_millis(750))
            .send()
            .map_err(|err| format!("QML Serve health request failed: {err}"))?;
        let status = response.status();
        if !status.is_success() {
            return Err(format!("QML Serve health returned HTTP {status}"));
        }
        let mut bytes = Vec::new();
        response
            .take((MAX_HEALTH_RESPONSE_BYTES + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|err| format!("could not read QML Serve health response: {err}"))?;
        if bytes.len() > MAX_HEALTH_RESPONSE_BYTES {
            return Err("QML Serve health response exceeds the client limit".into());
        }
        let body: Value = serde_json::from_slice(&bytes)
            .map_err(|err| format!("QML Serve returned invalid health JSON: {err}"))?;
        body.get("model")
            .and_then(Value::as_str)
            .map(str::to_owned)
            .ok_or_else(|| "QML Serve health response did not identify a model".into())
    }

    /// Request a graceful stop. Protected by management token when configured.
    pub fn shutdown(&self) -> Result<(), String> {
        let mut req = self
            .client
            .post(format!("{}/shutdown", self.base_url))
            .body(Vec::new())
            .timeout(Duration::from_secs(2));
        if let Some(tok) = &self.management_token {
            req = req.header("X-QML-Token", tok);
        }
        let response = req
            .send()
            .map_err(|err| format!("QML Serve shutdown request failed: {err}"))?;
        if response.status().is_success() {
            Ok(())
        } else {
            Err(format!(
                "QML Serve shutdown returned HTTP {}",
                response.status()
            ))
        }
    }

    /// Cancel an active generation immediately on the loopback daemon.
    pub fn cancel_active(&self) -> Result<bool, String> {
        let mut req = self
            .client
            .post(format!("{}/cancel", self.base_url))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body("{}")
            .timeout(Duration::from_secs(2));
        if let Some(tok) = &self.management_token {
            req = req.header("X-QML-Token", tok);
        }
        let response = req
            .send()
            .map_err(|err| format!("QML Serve cancel request failed: {err}"))?;
        if !response.status().is_success() {
            return Err(format!(
                "QML Serve cancel returned HTTP {}",
                response.status()
            ));
        }
        let val: Value = read_json_bounded(response, MAX_HEALTH_RESPONSE_BYTES)?;
        Ok(val
            .get("cancelled")
            .and_then(Value::as_bool)
            .unwrap_or(false))
    }

    /// Ask the daemon to load a registered Q-Hub model.
    pub fn load_model(
        &self,
        model_id: &str,
        backend: Option<&str>,
        kv_cache: Option<&str>,
    ) -> Result<LoadedModelSnapshot, String> {
        let body = serde_json::to_vec(&json!({
            "model": model_id,
            "backend": backend,
            "kv_cache": kv_cache,
        }))
        .map_err(|e| e.to_string())?;
        let mut req = self
            .client
            .post(format!("{}/api/load", self.base_url))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body);
        if let Some(tok) = &self.management_token {
            req = req.header("X-QML-Token", tok);
        }
        let response = req
            .send()
            .map_err(|err| format!("QML Serve load request failed: {err}"))?;
        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().unwrap_or_default();
            return Err(format!("QML Serve load returned HTTP {status}: {text}"));
        }
        read_json_bounded(response, MAX_HEALTH_RESPONSE_BYTES)
    }

    /// Ask the daemon to unload the currently loaded model (or a specific model ID).
    pub fn unload_model(&self, model: Option<&str>) -> Result<bool, String> {
        let body = match model {
            Some(m) => serde_json::to_vec(&json!({"model": m})).map_err(|e| e.to_string())?,
            None => b"{}".to_vec(),
        };
        let mut req = self
            .client
            .post(format!("{}/api/unload", self.base_url))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .timeout(Duration::from_secs(5));
        if let Some(tok) = &self.management_token {
            req = req.header("X-QML-Token", tok);
        }
        let response = req
            .send()
            .map_err(|err| format!("QML Serve unload request failed: {err}"))?;
        if !response.status().is_success() {
            return Err(format!(
                "QML Serve unload returned HTTP {}",
                response.status()
            ));
        }
        let val: Value = read_json_bounded(response, MAX_HEALTH_RESPONSE_BYTES)?;
        Ok(val
            .get("unloaded")
            .and_then(Value::as_bool)
            .unwrap_or(false))
    }

    pub fn ollama_ps(&self) -> Result<Value, String> {
        let response = self
            .client
            .get(format!("{}/api/ps", self.base_url))
            .timeout(Duration::from_secs(2))
            .send()
            .map_err(|err| format!("QML Serve /api/ps failed: {err}"))?;
        if !response.status().is_success() {
            return Err(format!(
                "QML Serve /api/ps returned HTTP {}",
                response.status()
            ));
        }
        read_json_bounded(response, MAX_HEALTH_RESPONSE_BYTES)
    }

    /// Stream one chat request and stop reading promptly when the caller cancels.
    pub fn stream_chat<F>(
        &self,
        request: &ChatCompletionRequest,
        cancel: &AtomicBool,
        mut on_text: F,
    ) -> Result<QmlServeChatResult, String>
    where
        F: FnMut(&str) -> bool,
    {
        let mut request = request.clone();
        request.stream = Some(true);
        let body = serde_json::to_vec(&request)
            .map_err(|err| format!("could not serialize QML Serve chat request: {err}"))?;
        if body.len() > MAX_CLIENT_REQUEST_BYTES {
            return Err("QML Serve chat request exceeds the 1 MiB client limit".into());
        }
        let response = self
            .client
            .post(format!("{}/v1/chat/completions", self.base_url))
            .header(reqwest::header::CONTENT_TYPE, "application/json")
            .body(body)
            .send()
            .map_err(|err| format!("QML Serve chat request failed: {err}"))?;
        read_sse_response(response, cancel, &mut on_text)
    }
}

fn read_json_bounded<T: serde::de::DeserializeOwned>(
    response: Response,
    limit: usize,
) -> Result<T, String> {
    let mut bytes = Vec::new();
    response
        .take((limit + 1) as u64)
        .read_to_end(&mut bytes)
        .map_err(|err| format!("could not read QML Serve JSON response: {err}"))?;
    if bytes.len() > limit {
        return Err("QML Serve JSON response exceeded client limit".into());
    }
    serde_json::from_slice(&bytes).map_err(|err| format!("QML Serve returned invalid JSON: {err}"))
}

fn read_sse_response<F>(
    response: Response,
    cancel: &AtomicBool,
    on_text: &mut F,
) -> Result<QmlServeChatResult, String>
where
    F: FnMut(&str) -> bool,
{
    let status = response.status();
    if !status.is_success() {
        let body = response
            .text()
            .unwrap_or_else(|_| "<unreadable body>".into());
        return Err(format!("QML Serve chat returned HTTP {status}: {body}"));
    }
    let content_type = response
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default();
    if !content_type
        .to_ascii_lowercase()
        .starts_with("text/event-stream")
    {
        return Err("QML Serve chat response is not an SSE stream".into());
    }

    let mut reader = BufReader::new(response);
    let mut line = Vec::new();
    let mut total_bytes = 0usize;
    let mut content = String::new();
    let mut metrics = None;
    let mut done = false;
    loop {
        if cancel.load(Ordering::SeqCst) {
            return Err("generation cancelled by user".into());
        }
        let count = read_bounded_line(&mut reader, &mut line)?;
        if count == 0 {
            break;
        }
        total_bytes = total_bytes
            .checked_add(count)
            .ok_or_else(|| "SSE response size overflow".to_owned())?;
        if total_bytes > MAX_SSE_RESPONSE_BYTES {
            return Err("QML Serve SSE response exceeds the 8 MiB client limit".into());
        }
        let text = std::str::from_utf8(&line)
            .map_err(|err| format!("QML Serve returned non-UTF-8 SSE: {err}"))?;
        let text = text.trim_end_matches(['\r', '\n']);
        if text.is_empty() || text.starts_with(':') {
            continue;
        }
        let Some(data) = text.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim_start();
        if data == "[DONE]" {
            done = true;
            break;
        }
        let payload: Value = serde_json::from_str(data)
            .map_err(|err| format!("QML Serve emitted invalid SSE JSON: {err}"))?;
        if let Some(chunk) = payload
            .pointer("/choices/0/delta/content")
            .and_then(Value::as_str)
        {
            content.push_str(chunk);
            if !on_text(chunk) {
                return Err("generation cancelled by user".into());
            }
        }
        if let Some(value) = payload.get("qml_metrics") {
            metrics = Some(value.clone());
        }
        if let Some(error) = payload.pointer("/error/message").and_then(Value::as_str) {
            return Err(format!("QML Serve generation failed: {error}"));
        }
    }
    if cancel.load(Ordering::SeqCst) {
        return Err("generation cancelled by user".into());
    }
    if !done {
        return Err("QML Serve SSE stream ended without the [DONE] marker".into());
    }
    let metrics =
        metrics.ok_or_else(|| "QML Serve final SSE chunk omitted qml_metrics".to_owned())?;
    Ok(QmlServeChatResult { content, metrics })
}

fn read_bounded_line<R: BufRead>(reader: &mut R, line: &mut Vec<u8>) -> Result<usize, String> {
    line.clear();
    loop {
        let available = reader
            .fill_buf()
            .map_err(|err| format!("could not read QML Serve SSE: {err}"))?;
        if available.is_empty() {
            return Ok(line.len());
        }
        let take = available
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(available.len(), |position| position + 1);
        if line.len().saturating_add(take) > MAX_SSE_LINE_BYTES {
            return Err("QML Serve SSE line exceeds the 1 MiB client limit".into());
        }
        let reached_newline = available.get(take - 1) == Some(&b'\n');
        line.extend_from_slice(&available[..take]);
        reader.consume(take);
        if reached_newline {
            return Ok(line.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::QmlServeClient;
    use crate::service::{ChatCompletionRequest, ChatMessage};
    use std::io::{Read, Write};
    use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
    use std::sync::atomic::AtomicBool;
    use std::thread;

    fn loopback_listener() -> TcpListener {
        TcpListener::bind("127.0.0.1:0").unwrap()
    }

    fn read_http_request(stream: &mut TcpStream) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut temp = [0u8; 4096];
        let header_end;
        loop {
            let count = stream.read(&mut temp).unwrap();
            assert_ne!(count, 0);
            bytes.extend_from_slice(&temp[..count]);
            if let Some(offset) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                header_end = offset + 4;
                break;
            }
        }
        let headers = String::from_utf8_lossy(&bytes[..header_end]);
        let length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .unwrap_or(0);
        while bytes.len() < header_end + length {
            let count = stream.read(&mut temp).unwrap();
            assert_ne!(count, 0);
            bytes.extend_from_slice(&temp[..count]);
        }
        bytes.truncate(header_end + length);
        bytes
    }

    #[test]
    fn client_refuses_non_loopback_targets() {
        let address = SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 4317);
        assert!(QmlServeClient::new(address).is_err());
    }

    #[test]
    fn client_streams_chat_and_retains_final_metrics() {
        let listener = loopback_listener();
        let address = listener.local_addr().unwrap();
        let body = concat!(
            ": qml-keep-alive\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"qml_metrics\":{\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n"
        );
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            read_http_request(&mut stream);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let client = QmlServeClient::new(address).unwrap();
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("user", "hi")],
            max_tokens: Some(2),
            temperature: Some(0.0),
            seed: Some(0),
            stream: Some(true),
            ..ChatCompletionRequest::default()
        };
        let mut received = String::new();
        let result = client
            .stream_chat(&request, &AtomicBool::new(false), |chunk| {
                received.push_str(chunk);
                true
            })
            .unwrap();
        server.join().unwrap();
        assert_eq!(received, "hello");
        assert_eq!(result.content, "hello");
        assert_eq!(result.metrics["completion_tokens"], 1);
    }

    #[test]
    fn sse_parser_rejects_missing_done_marker() {
        let listener = loopback_listener();
        let address = listener.local_addr().unwrap();
        let body = ": heartbeat\n";
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            read_http_request(&mut stream);
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let client = QmlServeClient::new(address).unwrap();
        let request = ChatCompletionRequest {
            messages: vec![ChatMessage::new("user", "hi")],
            max_tokens: Some(2),
            temperature: Some(0.0),
            seed: Some(0),
            stream: Some(true),
            ..ChatCompletionRequest::default()
        };
        let error = client
            .stream_chat(&request, &AtomicBool::new(false), |_| true)
            .unwrap_err();
        server.join().unwrap();
        assert!(error.contains("[DONE]"));
    }

    #[test]
    fn health_and_graceful_shutdown_use_bounded_loopback_http_requests() {
        let listener = loopback_listener();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let request = read_http_request(&mut stream);
                if request.starts_with(b"GET /health HTTP/1.1") {
                    let body = br#"{"status":"ok","model":"unit-test-model"}"#;
                    write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    stream.write_all(body).unwrap();
                } else {
                    assert!(request.starts_with(b"POST /shutdown HTTP/1.1"));
                    assert!(
                        request
                            .windows(b"Content-Length: 0".len())
                            .any(|window| window.eq_ignore_ascii_case(b"Content-Length: 0"))
                    );
                    let body = br#"{"status":"shutting_down"}"#;
                    write!(
                        stream,
                        "HTTP/1.1 202 Accepted\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    )
                    .unwrap();
                    stream.write_all(body).unwrap();
                }
            }
        });
        let client = QmlServeClient::new(address).unwrap();
        assert_eq!(client.health().unwrap(), "unit-test-model");
        client.shutdown().unwrap();
        server.join().unwrap();
    }
}
