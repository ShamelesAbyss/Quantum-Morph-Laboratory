#![forbid(unsafe_code)]

//! QML Serve: local model acquisition and Q-Core inference services.

pub mod client;
pub mod http;
pub mod hub;
pub mod service;

pub use client::{QmlServeChatResult, QmlServeClient};
pub use http::{ServeHandle, start_loopback_server};
pub use hub::{
    DownloadProgress, DownloadedModelBundle, HubFile, HubModelInfo, HubModelSummary,
    HuggingFaceClient, LfsMetadata,
};
pub use service::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, CoreInferenceService,
    count_chat_prompt_tokens,
};
