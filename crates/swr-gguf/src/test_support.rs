//! Write synthetic GGUF files so tests never need a real model.
//!
//! The writer emits a valid header, metadata table, and tensor directory. It
//! deliberately does not append tensor data: the parser only reads descriptors.

use std::io::{self, Write};
use std::path::Path;

use crate::meta::ModelMeta;
use crate::parser::{GgufValue, GGUF_MAGIC};

/// A tensor descriptor to write into a synthetic file.
#[derive(Debug, Clone)]
pub struct SyntheticTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

/// Build a complete GGUF byte buffer.
#[must_use]
pub fn build(version: u32, metadata: &[(&str, GgufValue)], tensors: &[SyntheticTensor]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&GGUF_MAGIC);
    push_u32(&mut out, version);
    push_u64(&mut out, tensors.len() as u64);
    push_u64(&mut out, metadata.len() as u64);

    for (key, value) in metadata {
        write_string(&mut out, key);
        write_value(&mut out, value);
    }

    for tensor in tensors {
        write_string(&mut out, &tensor.name);
        push_u32(&mut out, tensor.dims.len() as u32);
        for dim in &tensor.dims {
            push_u64(&mut out, *dim);
        }
        push_u32(&mut out, tensor.ggml_type);
        push_u64(&mut out, tensor.offset);
    }

    out
}

/// Write a synthetic GGUF file to `path`.
pub fn write(
    path: &Path,
    version: u32,
    metadata: &[(&str, GgufValue)],
    tensors: &[SyntheticTensor],
) -> io::Result<()> {
    let bytes = build(version, metadata, tensors);
    let mut file = std::fs::File::create(path)?;
    file.write_all(&bytes)?;
    file.flush()
}

/// Write a synthetic model with the metadata keys the runtime understands.
pub fn write_synthetic_model(path: &Path, meta: &ModelMeta, tensor_count: usize) -> io::Result<()> {
    let mut metadata: Vec<(String, GgufValue)> = Vec::new();
    if let Some(architecture) = &meta.architecture {
        metadata.push((
            "general.architecture".into(),
            GgufValue::String(architecture.clone()),
        ));
    }
    if let Some(name) = &meta.name {
        metadata.push(("general.name".into(), GgufValue::String(name.clone())));
    }
    if let Some(file_type) = meta.file_type {
        metadata.push(("general.file_type".into(), GgufValue::U32(file_type)));
    }
    if let Some(architecture) = &meta.architecture {
        let pairs = [
            ("context_length", meta.context_length),
            ("block_count", meta.block_count),
            ("embedding_length", meta.embedding_length),
            ("attention.head_count", meta.head_count),
            ("attention.head_count_kv", meta.head_count_kv),
        ];
        for (suffix, value) in pairs {
            if let Some(value) = value {
                metadata.push((
                    format!("{architecture}.{suffix}"),
                    GgufValue::U32(value as u32),
                ));
            }
        }
    }

    let tensors: Vec<SyntheticTensor> = (0..tensor_count)
        .map(|index| SyntheticTensor {
            name: format!("tensor.{index}"),
            dims: vec![4, 4],
            ggml_type: 0,
            offset: index as u64 * 16,
        })
        .collect();

    let borrowed: Vec<(&str, GgufValue)> = metadata
        .iter()
        .map(|(key, value)| (key.as_str(), value.clone()))
        .collect();
    write(path, 3, &borrowed, &tensors)
}

fn push_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn push_u64(out: &mut Vec<u8>, value: u64) {
    out.extend_from_slice(&value.to_le_bytes());
}

fn write_string(out: &mut Vec<u8>, value: &str) {
    push_u64(out, value.len() as u64);
    out.extend_from_slice(value.as_bytes());
}

fn type_id(value: &GgufValue) -> u32 {
    match value {
        GgufValue::U8(_) => 0,
        GgufValue::I8(_) => 1,
        GgufValue::U16(_) => 2,
        GgufValue::I16(_) => 3,
        GgufValue::U32(_) => 4,
        GgufValue::I32(_) => 5,
        GgufValue::F32(_) => 6,
        GgufValue::Bool(_) => 7,
        GgufValue::String(_) => 8,
        GgufValue::Array(_) => 9,
        GgufValue::U64(_) => 10,
        GgufValue::I64(_) => 11,
        GgufValue::F64(_) => 12,
    }
}

fn write_value(out: &mut Vec<u8>, value: &GgufValue) {
    push_u32(out, type_id(value));
    write_payload(out, value);
}

fn write_payload(out: &mut Vec<u8>, value: &GgufValue) {
    match value {
        GgufValue::U8(v) => out.push(*v),
        GgufValue::I8(v) => out.push(*v as u8),
        GgufValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::F32(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
        GgufValue::Bool(v) => out.push(u8::from(*v)),
        GgufValue::String(v) => write_string(out, v),
        GgufValue::Array(items) => {
            let element_type = items.first().map_or(0, type_id);
            push_u32(out, element_type);
            push_u64(out, items.len() as u64);
            for item in items {
                write_payload(out, item);
            }
        }
        GgufValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        GgufValue::F64(v) => out.extend_from_slice(&v.to_bits().to_le_bytes()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_bytes;

    #[test]
    fn writer_output_parses() {
        let metadata = [
            ("general.architecture", GgufValue::String("llama".into())),
            ("general.file_type", GgufValue::U32(15)),
            (
                "llama.tokenizer.ggml.tokens",
                GgufValue::Array(vec![
                    GgufValue::String("a".into()),
                    GgufValue::String("b".into()),
                ]),
            ),
        ];
        let tensors = [SyntheticTensor {
            name: "w".into(),
            dims: vec![2, 3],
            ggml_type: 0,
            offset: 0,
        }];
        let file = parse_bytes(&build(3, &metadata, &tensors)).expect("parse");
        assert_eq!(file.metadata.len(), 3);
        assert_eq!(file.tensors[0].dims, vec![2, 3]);
    }
}
