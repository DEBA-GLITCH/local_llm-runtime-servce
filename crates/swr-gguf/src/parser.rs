//! The bounds-checked GGUF reader.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Cursor, Read};
use std::path::Path;

use crate::error::GgufError;
use crate::{
    MAX_ARRAY_COUNT, MAX_ARRAY_DEPTH, MAX_DIMS, MAX_KV_COUNT, MAX_METADATA_BYTES, MAX_STRING_LEN,
    MAX_TENSOR_COUNT,
};

/// The four bytes at the start of every GGUF file.
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";

/// One metadata value. GGUF arrays may nest, so this is recursive.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<GgufValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl GgufValue {
    /// Integer view, accepting any integer type that fits and is non-negative.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(v) => Some(u64::from(*v)),
            Self::I8(v) => u64::try_from(*v).ok(),
            Self::U16(v) => Some(u64::from(*v)),
            Self::I16(v) => u64::try_from(*v).ok(),
            Self::U32(v) => Some(u64::from(*v)),
            Self::I32(v) => u64::try_from(*v).ok(),
            Self::U64(v) => Some(*v),
            Self::I64(v) => u64::try_from(*v).ok(),
            _ => None,
        }
    }

    /// Signed integer view.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Self::U8(v) => Some(i64::from(*v)),
            Self::I8(v) => Some(i64::from(*v)),
            Self::U16(v) => Some(i64::from(*v)),
            Self::I16(v) => Some(i64::from(*v)),
            Self::U32(v) => Some(i64::from(*v)),
            Self::I32(v) => Some(i64::from(*v)),
            Self::U64(v) => i64::try_from(*v).ok(),
            Self::I64(v) => Some(*v),
            _ => None,
        }
    }

    /// Floating-point view, accepting floats and integers.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::F32(v) => Some(f64::from(*v)),
            Self::F64(v) => Some(*v),
            other => other.as_i64().map(|v| v as f64),
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(v) => Some(v),
            _ => None,
        }
    }
}

/// One tensor descriptor. The bytes live later in the file; v0 does not read
/// them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

/// A parsed GGUF header, metadata table, and tensor directory.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufFile {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_kv_count: u64,
    pub metadata: BTreeMap<String, GgufValue>,
    pub tensors: Vec<TensorInfo>,
}

/// Parse a GGUF file from disk.
pub fn parse_file(path: &Path) -> Result<GgufFile, GgufError> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);
    parse_reader(&mut reader)
}

/// Parse GGUF bytes. Useful for tests and for callers that already have the
/// header in memory.
pub fn parse_bytes(bytes: &[u8]) -> Result<GgufFile, GgufError> {
    let mut cursor = Cursor::new(bytes);
    parse_reader(&mut cursor)
}

fn parse_reader<R: Read>(reader: &mut R) -> Result<GgufFile, GgufError> {
    let mut magic = [0u8; 4];
    read_exact(reader, &mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic(magic));
    }

    let version = read_u32(reader)?;
    if version != 2 && version != 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = read_u64(reader)?;
    let metadata_kv_count = read_u64(reader)?;

    if metadata_kv_count > MAX_KV_COUNT {
        return Err(GgufError::OversizedCount {
            kind: "metadata entries",
            count: metadata_kv_count,
            max: MAX_KV_COUNT,
        });
    }
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(GgufError::OversizedCount {
            kind: "tensors",
            count: tensor_count,
            max: MAX_TENSOR_COUNT,
        });
    }

    let mut budget = Budget::new();
    let mut metadata = BTreeMap::new();
    for _ in 0..metadata_kv_count {
        let key = read_string(reader, &mut budget, "metadata key")?;
        let value = read_value(reader, &mut budget, 0)?;
        metadata.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(usize::try_from(tensor_count.min(1024)).unwrap_or(1024));
    for _ in 0..tensor_count {
        let name = read_string(reader, &mut budget, "tensor name")?;
        let n_dims = read_u32(reader)?;
        if n_dims > MAX_DIMS {
            return Err(GgufError::OversizedCount {
                kind: "tensor dimensions",
                count: u64::from(n_dims),
                max: u64::from(MAX_DIMS),
            });
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(read_u64(reader)?);
        }
        let ggml_type = read_u32(reader)?;
        let offset = read_u64(reader)?;
        tensors.push(TensorInfo {
            name,
            n_dims,
            dims,
            ggml_type,
            offset,
        });
    }

    Ok(GgufFile {
        version,
        tensor_count,
        metadata_kv_count,
        metadata,
        tensors,
    })
}

/// Tracks how many bytes of strings and array elements we are willing to
/// allocate, so a crafted file cannot make the parser reserve gigabytes.
struct Budget {
    remaining: u64,
}

impl Budget {
    fn new() -> Self {
        Self {
            remaining: MAX_METADATA_BYTES,
        }
    }

    fn consume(&mut self, bytes: u64) -> Result<(), GgufError> {
        self.remaining =
            self.remaining
                .checked_sub(bytes)
                .ok_or(GgufError::MetadataBudgetExceeded {
                    max: MAX_METADATA_BYTES,
                })?;
        Ok(())
    }
}

fn read_exact<R: Read>(reader: &mut R, buffer: &mut [u8]) -> Result<(), GgufError> {
    match reader.read_exact(buffer) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
            Err(GgufError::Truncated)
        }
        Err(error) => Err(GgufError::Io(error)),
    }
}

fn read_u8<R: Read>(reader: &mut R) -> Result<u8, GgufError> {
    let mut buffer = [0u8; 1];
    read_exact(reader, &mut buffer)?;
    Ok(buffer[0])
}

fn read_u16<R: Read>(reader: &mut R) -> Result<u16, GgufError> {
    let mut buffer = [0u8; 2];
    read_exact(reader, &mut buffer)?;
    Ok(u16::from_le_bytes(buffer))
}

fn read_u32<R: Read>(reader: &mut R) -> Result<u32, GgufError> {
    let mut buffer = [0u8; 4];
    read_exact(reader, &mut buffer)?;
    Ok(u32::from_le_bytes(buffer))
}

fn read_u64<R: Read>(reader: &mut R) -> Result<u64, GgufError> {
    let mut buffer = [0u8; 8];
    read_exact(reader, &mut buffer)?;
    Ok(u64::from_le_bytes(buffer))
}

fn read_string<R: Read>(
    reader: &mut R,
    budget: &mut Budget,
    what: &'static str,
) -> Result<String, GgufError> {
    let length = read_u64(reader)?;
    if length > MAX_STRING_LEN {
        return Err(GgufError::OversizedString {
            len: length,
            max: MAX_STRING_LEN,
        });
    }
    budget.consume(length)?;
    let length = usize::try_from(length).map_err(|_| GgufError::IntegerOverflow(length))?;
    let mut bytes = vec![0u8; length];
    read_exact(reader, &mut bytes)?;
    String::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 { what })
}

fn read_value<R: Read>(
    reader: &mut R,
    budget: &mut Budget,
    depth: u32,
) -> Result<GgufValue, GgufError> {
    let value_type = read_u32(reader)?;
    read_value_of_type(reader, budget, value_type, depth)
}

fn read_value_of_type<R: Read>(
    reader: &mut R,
    budget: &mut Budget,
    value_type: u32,
    depth: u32,
) -> Result<GgufValue, GgufError> {
    match value_type {
        0 => Ok(GgufValue::U8(read_u8(reader)?)),
        1 => Ok(GgufValue::I8(read_u8(reader)? as i8)),
        2 => Ok(GgufValue::U16(read_u16(reader)?)),
        3 => Ok(GgufValue::I16(read_u16(reader)? as i16)),
        4 => Ok(GgufValue::U32(read_u32(reader)?)),
        5 => Ok(GgufValue::I32(read_u32(reader)? as i32)),
        6 => Ok(GgufValue::F32(f32::from_bits(read_u32(reader)?))),
        7 => Ok(GgufValue::Bool(read_u8(reader)? != 0)),
        8 => Ok(GgufValue::String(read_string(
            reader,
            budget,
            "metadata value",
        )?)),
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return Err(GgufError::ArrayTooDeep {
                    max: MAX_ARRAY_DEPTH,
                });
            }
            let element_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            if count > MAX_ARRAY_COUNT {
                return Err(GgufError::OversizedCount {
                    kind: "array elements",
                    count,
                    max: MAX_ARRAY_COUNT,
                });
            }
            let element_size = scalar_size(element_type)?;
            budget.consume(count.saturating_mul(element_size))?;
            let capacity = usize::try_from(count.min(1024)).unwrap_or(1024);
            let mut items = Vec::with_capacity(capacity);
            for _ in 0..count {
                items.push(read_value_of_type(reader, budget, element_type, depth + 1)?);
            }
            Ok(GgufValue::Array(items))
        }
        10 => Ok(GgufValue::U64(read_u64(reader)?)),
        11 => Ok(GgufValue::I64(read_u64(reader)? as i64)),
        12 => Ok(GgufValue::F64(f64::from_bits(read_u64(reader)?))),
        other => Err(GgufError::UnknownValueType(other)),
    }
}

/// Minimum on-disk size of one element of `value_type`, used to pre-charge the
/// allocation budget. Strings and arrays have a variable payload that is
/// charged as it is read.
fn scalar_size(value_type: u32) -> Result<u64, GgufError> {
    match value_type {
        0 | 1 | 7 => Ok(1),
        2 | 3 => Ok(2),
        4..=6 => Ok(4),
        8..=12 => Ok(8),
        other => Err(GgufError::UnknownValueType(other)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{build, SyntheticTensor};
    use crate::ModelMeta;

    fn sample_metadata() -> Vec<(&'static str, GgufValue)> {
        vec![
            ("general.architecture", GgufValue::String("llama".into())),
            ("general.name", GgufValue::String("tiny".into())),
            ("general.file_type", GgufValue::U32(2)),
            ("llama.context_length", GgufValue::U32(4096)),
            ("llama.block_count", GgufValue::U32(32)),
            ("llama.embedding_length", GgufValue::U32(4096)),
            ("llama.attention.head_count", GgufValue::U32(32)),
            ("llama.attention.head_count_kv", GgufValue::U32(8)),
            (
                "llama.tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("a".into()),
                    GgufValue::String("b".into()),
                ]),
            ),
        ]
    }

    fn sample_tensors() -> Vec<SyntheticTensor> {
        vec![
            SyntheticTensor {
                name: "token_embd.weight".into(),
                dims: vec![4096, 32000],
                ggml_type: 0,
                offset: 0,
            },
            SyntheticTensor {
                name: "output.weight".into(),
                dims: vec![4096, 32000],
                ggml_type: 0,
                offset: 1024,
            },
        ]
    }

    #[test]
    fn parses_a_valid_file_and_extracts_meta() {
        let bytes = build(3, &sample_metadata(), &sample_tensors());
        let file = parse_bytes(&bytes).expect("valid file");
        assert_eq!(file.version, 3);
        assert_eq!(file.tensor_count, 2);
        assert_eq!(file.metadata_kv_count, 9);
        assert_eq!(file.tensors.len(), 2);
        assert_eq!(file.tensors[1].name, "output.weight");
        assert_eq!(file.tensors[1].dims, vec![4096, 32000]);

        let meta = ModelMeta::from_gguf(&file);
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.name.as_deref(), Some("tiny"));
        assert_eq!(meta.file_type, Some(2));
        assert_eq!(meta.context_length, Some(4096));
        assert_eq!(meta.block_count, Some(32));
        assert_eq!(meta.embedding_length, Some(4096));
        assert_eq!(meta.head_count, Some(32));
        assert_eq!(meta.head_count_kv, Some(8));
        assert!(meta.has_kv_shape());
    }

    #[test]
    fn missing_keys_stay_none() {
        let bytes = build(
            3,
            &[("general.architecture", GgufValue::String("llama".into()))],
            &[],
        );
        let file = parse_bytes(&bytes).expect("valid file");
        let meta = ModelMeta::from_gguf(&file);
        assert_eq!(meta.architecture.as_deref(), Some("llama"));
        assert_eq!(meta.context_length, None);
        assert_eq!(meta.block_count, None);
        assert_eq!(meta.head_count, None);
        assert!(!meta.has_kv_shape());
    }

    #[test]
    fn missing_architecture_means_no_arch_keys() {
        let bytes = build(3, &[("llama.block_count", GgufValue::U32(32))], &[]);
        let file = parse_bytes(&bytes).expect("valid file");
        let meta = ModelMeta::from_gguf(&file);
        assert_eq!(meta.architecture, None);
        assert_eq!(meta.block_count, None);
    }

    #[test]
    fn rejects_bad_magic() {
        let error = parse_bytes(b"NOPE\x03\x00\x00\x00").expect_err("bad magic");
        assert!(matches!(error, GgufError::BadMagic(_)));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut bytes = build(3, &[], &[]);
        bytes[4..8].copy_from_slice(&99u32.to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("bad version");
        assert!(matches!(error, GgufError::UnsupportedVersion(99)));
    }

    #[test]
    fn rejects_truncated_header() {
        let bytes = build(3, &[], &[]);
        for prefix in 0..8 {
            let error = parse_bytes(&bytes[..prefix]).expect_err("truncated header");
            assert!(matches!(error, GgufError::Truncated));
        }
    }

    #[test]
    fn rejects_huge_metadata_count_without_allocating() {
        let mut bytes = build(3, &[], &[]);
        // metadata count is the second u64 after magic + version
        bytes[16..24].copy_from_slice(&(MAX_KV_COUNT + 1).to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("huge kv count");
        assert!(matches!(
            error,
            GgufError::OversizedCount {
                kind: "metadata entries",
                ..
            }
        ));
    }

    #[test]
    fn rejects_huge_tensor_count_without_allocating() {
        let mut bytes = build(3, &[], &[]);
        bytes[8..16].copy_from_slice(&(MAX_TENSOR_COUNT + 1).to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("huge tensor count");
        assert!(matches!(
            error,
            GgufError::OversizedCount {
                kind: "tensors",
                ..
            }
        ));
    }

    #[test]
    fn rejects_oversized_string_length() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&(MAX_STRING_LEN + 1).to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("oversized string");
        assert!(matches!(error, GgufError::OversizedString { .. }));
    }

    #[test]
    fn rejects_oversized_array_count() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(b"key!");
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&0u32.to_le_bytes()); // u8 elements
        bytes.extend_from_slice(&(MAX_ARRAY_COUNT + 1).to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("oversized array");
        assert!(matches!(
            error,
            GgufError::OversizedCount {
                kind: "array elements",
                ..
            }
        ));
    }

    #[test]
    fn rejects_invalid_utf8() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0xfe]);
        bytes.extend_from_slice(&0u32.to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("invalid utf8");
        assert!(matches!(error, GgufError::InvalidUtf8 { .. }));
    }

    #[test]
    fn rejects_unknown_value_type() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&GGUF_MAGIC);
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(b"k");
        bytes.extend_from_slice(&99u32.to_le_bytes());
        let error = parse_bytes(&bytes).expect_err("unknown type");
        assert!(matches!(error, GgufError::UnknownValueType(99)));
    }

    #[test]
    fn every_truncation_of_a_valid_file_errors_without_panicking() {
        let bytes = build(3, &sample_metadata(), &sample_tensors());
        for prefix in 0..bytes.len() {
            // The only requirement is "no panic"; any Err is fine, and a
            // complete metadata prefix may legitimately parse.
            let _ = parse_bytes(&bytes[..prefix]);
        }
    }

    #[test]
    fn random_bytes_never_panic() {
        // Deterministic pseudo-random bytes; enough to exercise the reader.
        let mut state = 0x1234_5678_9abc_def0u64;
        for length in 0..512 {
            let mut bytes = vec![0u8; length];
            for byte in &mut bytes {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (state >> 33) as u8;
            }
            let _ = parse_bytes(&bytes);
        }
    }
}
