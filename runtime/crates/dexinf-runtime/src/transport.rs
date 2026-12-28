//! Owned work and optional transport hooks supplied by a model adapter.
use dexinf_core::{ActionChunk, Capabilities, InferenceRequest};

pub enum WorkRequest {
    Encoded(InferenceRequest),
    Prepared(crate::robotwin_wire::PreparedRequest),
    Multipart {
        fields: Vec<crate::robotwin_wire::Field>,
        session_id: Option<String>,
    },
}

pub struct MultipartWork {
    pub requests: Vec<WorkRequest>,
    pub batched: bool,
}

/// Hooks operate on owned CPU values; they never access the native session.
#[derive(Clone, Copy)]
pub struct MultipartAdapter {
    pub prepare:
        fn(Vec<crate::robotwin_wire::Field>, &Capabilities) -> anyhow::Result<MultipartWork>,
    /// Serialize model wire structs directly to retain their f32 decimal format.
    pub respond: fn(Vec<ActionChunk>, bool, &Capabilities) -> anyhow::Result<Vec<u8>>,
}
