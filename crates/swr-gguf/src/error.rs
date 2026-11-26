//! Errors returned by the GGUF parser.

use thiserror::Error;

/// A malformed or unsupported GGUF file.
#[derive(Debug, Error)]
pub enum GgufError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("truncated file: a read ran past the end of the input")]
    Truncated,

    #[error("bad magic: expected GGUF, got {0:?}")]
    BadMagic([u8; 4]),

    #[error("unsupported GGUF version {0}; v0 supports versions 2 and 3")]
    UnsupportedVersion(u32),

    #[error("oversized string: {len} bytes (max {max})")]
    OversizedString { len: u64, max: u64 },

    #[error("oversized {kind}: {count} (max {max})")]
    OversizedCount {
        kind: &'static str,
        count: u64,
        max: u64,
    },

    #[error("metadata budget exceeded (max {max} bytes); file is likely malformed")]
    MetadataBudgetExceeded { max: u64 },

    #[error("invalid UTF-8 in {what}")]
    InvalidUtf8 { what: &'static str },

    #[error("unknown metadata value type {0}")]
    UnknownValueType(u32),

    #[error("metadata arrays nested deeper than {max}")]
    ArrayTooDeep { max: u32 },

    #[error("integer {0} does not fit in usize on this platform")]
    IntegerOverflow(u64),
}
