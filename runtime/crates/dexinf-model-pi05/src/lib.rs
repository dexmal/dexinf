//! PI0.5 policy, tokenization and native model bindings.
//! Model execution uses LibTorch/CUDA on the owning runtime thread.
#[cfg(feature = "policy-runtime")]
mod jpeg;
#[cfg(feature = "model-runtime")]
pub mod model;
#[cfg(feature = "policy-runtime")]
pub mod policy;
#[cfg(feature = "tokenizer-runtime")]
pub mod tokenizer;
#[cfg(feature = "libtorch-runtime")]
pub mod vision;

#[cfg(feature = "paired-noise")]
pub mod noise;

pub mod config;
