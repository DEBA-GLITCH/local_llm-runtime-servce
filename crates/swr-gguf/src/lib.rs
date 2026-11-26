//! Bounds-checked reader for GGUF v2/v3 metadata.
//!
//! Model files are untrusted input. Every length and count is checked against a
//! fixed limit before anything is allocated, every read is bounds-checked, and
//! malformed input becomes a [`GgufError`] instead of a panic. Tensor data is
//! not read; only the header, metadata, and tensor descriptors are parsed.

pub mod error;
pub mod meta;
pub mod parser;
pub mod test_support;

pub use error::GgufError;
pub use meta::ModelMeta;
pub use parser::{parse_bytes, parse_file, GgufFile, GgufValue, TensorInfo};

/// Largest string we will allocate while parsing metadata (1 MiB).
pub const MAX_STRING_LEN: u64 = 1_048_576;
/// Largest number of key/value pairs we will accept.
pub const MAX_KV_COUNT: u64 = 1_000_000;
/// Largest number of tensor descriptors we will accept.
pub const MAX_TENSOR_COUNT: u64 = 1_000_000;
/// Largest number of dimensions on one tensor.
pub const MAX_DIMS: u32 = 8;
/// Largest number of elements in one metadata array.
pub const MAX_ARRAY_COUNT: u64 = 1_000_000;
/// Deepest metadata array nesting we will follow.
pub const MAX_ARRAY_DEPTH: u32 = 4;
/// Total bytes of strings and array elements we will allocate (64 MiB).
pub const MAX_METADATA_BYTES: u64 = 64 * 1024 * 1024;
