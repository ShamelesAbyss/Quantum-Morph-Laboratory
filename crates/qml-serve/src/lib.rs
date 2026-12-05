#![forbid(unsafe_code)]

//! QML Serve: Concurrent Loopback Model Serving Daemon, OpenAI/Ollama APIs,
//! Shared Q-Hub Model Registry, and Resumable Hugging Face Importer.

pub mod client;
pub mod http;
pub mod hub;
pub mod registry;
pub mod service;

pub use client::{QmlServeChatResult, QmlServeClient};
pub use http::{
    DEFAULT_SERVE_PORT, DaemonDiscoveryInfo, DaemonOptions, DaemonStatusSnapshot,
    LoadedModelSnapshot, ServeHandle, read_daemon_discovery, read_daemon_token, start_daemon,
    start_loopback_server,
};
pub use hub::{
    CheckpointCompatibilityReport, DownloadProgress, DownloadedCheckpoint, DownloadedModelBundle,
    HubFile, HubModelInfo, HubModelSummary, HuggingFaceClient, LfsMetadata,
};
pub use registry::{
    BUNDLE_MANIFEST_FILENAME, BUNDLE_SCHEMA_VERSION, ModelRegistry, QHubConfig, QmfBundleManifest,
    RegisteredModel, default_app_data_dir, sha256_file_streaming, write_bundle_manifest,
};
pub use service::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, ChatMetrics, CoreInferenceService,
    TextCompletionRequest, TextCompletionResponse, ToolCall, ToolCallFunction, ToolDefinition,
    ToolFunctionSpec, count_chat_prompt_tokens, extract_validated_tool_calls,
};
