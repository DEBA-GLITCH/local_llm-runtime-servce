//! Import models that Ollama has already downloaded.
//!
//! Ollama stores weights in extension-less blobs (`blobs/sha256-<hex>`) and
//! records which blob belongs to which model in a JSON manifest under
//! `manifests/`. This module resolves a reference such as `llama3.1:8b` to the
//! GGUF blob that holds the weights, so the registry can reference it directly
//! without copying gigabytes of data.

use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

/// Manifest layer type that holds the GGUF weights.
const MODEL_MEDIA_TYPE: &str = "application/vnd.ollama.image.model";

/// Maximum directory depth to walk while looking for a manifest.
const MAX_MANIFEST_DEPTH: usize = 8;

/// Errors from resolving an Ollama model reference.
#[derive(Debug, Error)]
pub enum OllamaError {
    #[error("no Ollama model store found (looked in: {0}); set OLLAMA_MODELS or pass --store")]
    NoStore(String),

    #[error("Ollama model '{reference}' not found in {stores}{available}")]
    NotFound {
        reference: String,
        stores: String,
        available: String,
    },

    #[error("could not read Ollama manifest {path}: {source}")]
    ManifestIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("could not parse Ollama manifest {path}: {source}")]
    ManifestJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },

    #[error(
        "Ollama manifest {path} has no GGUF weights layer \
         (application/vnd.ollama.image.model)"
    )]
    NoModelLayer { path: PathBuf },

    #[error("Ollama manifest {path} has an invalid blob digest '{digest}'")]
    InvalidDigest { path: PathBuf, digest: String },

    #[error(
        "Ollama blob for '{reference}' is missing: {path} \
         (the manifest is stale; re-pull it with `ollama pull {reference}`)"
    )]
    MissingBlob { reference: String, path: PathBuf },
}

/// An Ollama model resolved to the blob that holds its GGUF weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OllamaModel {
    /// Normalised reference, e.g. `dolphin-mistral:latest`.
    pub reference: String,
    /// Blob holding the weights.
    pub path: PathBuf,
    /// Blob size in bytes.
    pub size: u64,
    /// Store root the blob belongs to.
    pub store: PathBuf,
}

/// Ollama store roots to search, in priority order.
///
/// `$OLLAMA_MODELS` wins, then the system service layout used by the Debian
/// package, then the per-user defaults. Paths that do not exist are still
/// returned so the "not found" error can list what was searched.
#[must_use]
pub fn default_stores() -> Vec<PathBuf> {
    stores_from_env(std::env::var_os("OLLAMA_MODELS"), std::env::var_os("HOME"))
}

/// Resolve a reference against the default stores.
pub fn resolve(reference: &str) -> Result<OllamaModel, OllamaError> {
    resolve_in(&default_stores(), reference)
}

/// Resolve `reference` (`name` or `name:tag`) against explicit store roots.
///
/// A store is a directory that contains `blobs/` and `manifests/`; a root that
/// contains `models/blobs/` is also accepted.
pub fn resolve_in(stores: &[PathBuf], reference: &str) -> Result<OllamaModel, OllamaError> {
    let (name, tag) = split_reference(reference);
    if name.is_empty() {
        return Err(OllamaError::NotFound {
            reference: reference.to_string(),
            stores: join_paths(stores.iter().map(PathBuf::as_path)),
            available: String::new(),
        });
    }
    let normalised = format!("{name}:{tag}");

    let usable: Vec<&PathBuf> = stores
        .iter()
        .filter(|store| store.join("blobs").is_dir())
        .collect();
    if usable.is_empty() {
        return Err(OllamaError::NoStore(join_paths(
            stores.iter().map(PathBuf::as_path),
        )));
    }

    let mut first_problem = None;
    for store in &usable {
        let Some(manifest) = find_manifest(store, name, tag) else {
            continue;
        };
        match resolve_manifest(store, &manifest, &normalised) {
            Ok(model) => return Ok(model),
            Err(error) => {
                first_problem.get_or_insert(error);
            }
        }
    }
    if let Some(error) = first_problem {
        return Err(error);
    }

    Err(OllamaError::NotFound {
        reference: normalised,
        stores: join_paths(usable.iter().map(|store| store.as_path())),
        available: available_hint(&usable),
    })
}

/// List `name:tag` references found in `store`, sorted and deduplicated.
#[must_use]
pub fn list_models(store: &Path) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for manifest in collect_manifests(store) {
        if let Some(name) = reference_from_manifest(&manifest) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    names.sort();
    names
}

fn stores_from_env(ollama_models: Option<OsString>, home: Option<OsString>) -> Vec<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(dir) = ollama_models.filter(|value| !value.is_empty()) {
        candidates.push(PathBuf::from(dir));
    }
    candidates.push(PathBuf::from("/var/lib/ollama"));
    if let Some(home) = home.filter(|value| !value.is_empty()) {
        let home = PathBuf::from(home);
        candidates.push(home.join(".ollama").join("models"));
        candidates.push(
            home.join(".local")
                .join("share")
                .join("ollama")
                .join("models"),
        );
    }

    let mut stores: Vec<PathBuf> = Vec::new();
    for candidate in candidates {
        let store = normalize_store(candidate);
        if !stores.contains(&store) {
            stores.push(store);
        }
    }
    stores
}

/// Accept both `<root>/blobs` and `<root>/models/blobs` layouts.
fn normalize_store(root: PathBuf) -> PathBuf {
    if root.join("blobs").is_dir() {
        root
    } else if root.join("models").join("blobs").is_dir() {
        root.join("models")
    } else {
        root
    }
}

/// Split `name[:tag]` without mistaking a registry port (`host:5000/...`) for a tag.
fn split_reference(reference: &str) -> (&str, &str) {
    match reference.rsplit_once(':') {
        Some((name, tag)) if !tag.is_empty() && !tag.contains('/') => (name, tag),
        _ => (reference, "latest"),
    }
}

fn find_manifest(store: &Path, name: &str, tag: &str) -> Option<PathBuf> {
    let suffix: PathBuf = name.split('/').chain(std::iter::once(tag)).collect();
    collect_manifests(store)
        .into_iter()
        .find(|path| path.ends_with(&suffix))
}

fn collect_manifests(store: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for directory in ["manifests", "manifests-v2"] {
        walk_files(&store.join(directory), 0, &mut out);
    }
    // `read_dir` order is filesystem-dependent; keep resolution deterministic.
    out.sort();
    out
}

fn walk_files(directory: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth > MAX_MANIFEST_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => walk_files(&path, depth + 1, out),
            Ok(kind) if kind.is_file() => out.push(path),
            _ => {}
        }
    }
}

fn resolve_manifest(
    store: &Path,
    manifest: &Path,
    reference: &str,
) -> Result<OllamaModel, OllamaError> {
    let bytes = fs::read(manifest).map_err(|source| OllamaError::ManifestIo {
        path: manifest.to_path_buf(),
        source,
    })?;
    let parsed: Manifest =
        serde_json::from_slice(&bytes).map_err(|source| OllamaError::ManifestJson {
            path: manifest.to_path_buf(),
            source,
        })?;
    let layer = parsed
        .layers
        .iter()
        .find(|layer| layer.media_type == MODEL_MEDIA_TYPE)
        .ok_or_else(|| OllamaError::NoModelLayer {
            path: manifest.to_path_buf(),
        })?;
    let file_name = blob_file_name(&layer.digest).ok_or_else(|| OllamaError::InvalidDigest {
        path: manifest.to_path_buf(),
        digest: layer.digest.clone(),
    })?;
    let path = store.join("blobs").join(file_name);
    let metadata = fs::metadata(&path).map_err(|_| OllamaError::MissingBlob {
        reference: reference.to_string(),
        path: path.clone(),
    })?;
    Ok(OllamaModel {
        reference: reference.to_string(),
        path,
        size: metadata.len(),
        store: store.to_path_buf(),
    })
}

/// Turn `sha256:<hex>` into the blob file name `sha256-<hex>`.
///
/// Rejects anything that could escape the blob directory.
fn blob_file_name(digest: &str) -> Option<String> {
    let (algorithm, hex) = digest.split_once(':')?;
    if algorithm != "sha256" && algorithm != "sha512" {
        return None;
    }
    if !(32..=128).contains(&hex.len()) || !hex.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(format!("{algorithm}-{hex}"))
}

fn reference_from_manifest(manifest: &Path) -> Option<String> {
    let tag = manifest.file_name()?.to_str()?;
    let name = manifest.parent()?.file_name()?.to_str()?;
    Some(format!("{name}:{tag}"))
}

fn available_hint(stores: &[&PathBuf]) -> String {
    let mut names: Vec<String> = Vec::new();
    for store in stores {
        for name in list_models(store) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    if names.is_empty() {
        String::new()
    } else {
        names.sort();
        format!(" (available: {})", names.join(", "))
    }
}

fn join_paths<'a>(paths: impl Iterator<Item = &'a Path>) -> String {
    paths
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>()
        .join(", ")
}

#[derive(Debug, Deserialize)]
struct Manifest {
    #[serde(default)]
    layers: Vec<Layer>,
}

#[derive(Debug, Deserialize)]
struct Layer {
    #[serde(rename = "mediaType")]
    media_type: String,
    digest: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    const DIGEST: &str = "sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const HEX: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn write_store(root: &Path, name: &str, tag: &str, digest: &str, blob: &[u8]) {
        let manifest = root
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join(name)
            .join(tag);
        fs::create_dir_all(manifest.parent().expect("manifest parent")).expect("mkdir");
        fs::write(
            &manifest,
            format!(
                r#"{{"schemaVersion":2,"layers":[{{"mediaType":"{MODEL_MEDIA_TYPE}","digest":"{digest}","size":{}}}]}}"#,
                blob.len()
            ),
        )
        .expect("write manifest");

        let blobs = root.join("blobs");
        fs::create_dir_all(&blobs).expect("mkdir blobs");
        fs::write(blobs.join(blob_file_name(digest).expect("digest")), blob).expect("write blob");
    }

    #[test]
    fn resolves_a_library_model() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        write_store(store, "tiny", "latest", DIGEST, b"GGUF-payload");

        let model = resolve_in(&[store.to_path_buf()], "tiny:latest").expect("resolve");
        assert_eq!(model.reference, "tiny:latest");
        assert_eq!(
            model.path,
            store.join("blobs").join(format!("sha256-{HEX}"))
        );
        assert_eq!(model.size, 12);
        assert_eq!(model.store, store);
    }

    #[test]
    fn defaults_to_the_latest_tag() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        write_store(store, "tiny", "latest", DIGEST, b"GGUF-payload");

        let model = resolve_in(&[store.to_path_buf()], "tiny").expect("resolve");
        assert_eq!(model.reference, "tiny:latest");
    }

    #[test]
    fn resolves_qualified_references() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        let manifest = store
            .join("manifests")
            .join("hf.co")
            .join("user")
            .join("repo")
            .join("q4_k_m");
        fs::create_dir_all(manifest.parent().expect("parent")).expect("mkdir");
        fs::write(
            &manifest,
            format!(r#"{{"layers":[{{"mediaType":"{MODEL_MEDIA_TYPE}","digest":"{DIGEST}"}}]}}"#),
        )
        .expect("write manifest");
        fs::create_dir_all(store.join("blobs")).expect("mkdir blobs");
        fs::write(
            store.join("blobs").join(format!("sha256-{HEX}")),
            b"GGUF-payload",
        )
        .expect("write blob");

        let model = resolve_in(&[store.to_path_buf()], "hf.co/user/repo:q4_k_m").expect("resolve");
        assert_eq!(model.reference, "hf.co/user/repo:q4_k_m");
    }

    #[test]
    fn missing_model_lists_what_is_available() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        write_store(store, "tiny", "latest", DIGEST, b"GGUF-payload");

        let error = resolve_in(&[store.to_path_buf()], "nope").expect_err("missing");
        let message = error.to_string();
        assert!(message.contains("nope:latest"), "message: {message}");
        assert!(message.contains("tiny:latest"), "message: {message}");
    }

    #[test]
    fn missing_blob_is_reported() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        let manifest = store
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("tiny")
            .join("latest");
        fs::create_dir_all(manifest.parent().expect("parent")).expect("mkdir");
        fs::write(
            &manifest,
            format!(r#"{{"layers":[{{"mediaType":"{MODEL_MEDIA_TYPE}","digest":"{DIGEST}"}}]}}"#),
        )
        .expect("write manifest");
        fs::create_dir_all(store.join("blobs")).expect("mkdir blobs");

        let error = resolve_in(&[store.to_path_buf()], "tiny").expect_err("missing blob");
        assert!(
            matches!(error, OllamaError::MissingBlob { .. }),
            "unexpected: {error}"
        );
    }

    #[test]
    fn manifest_without_weights_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        let manifest = store
            .join("manifests")
            .join("registry.ollama.ai")
            .join("library")
            .join("tiny")
            .join("latest");
        fs::create_dir_all(manifest.parent().expect("parent")).expect("mkdir");
        fs::write(
            &manifest,
            r#"{"layers":[{"mediaType":"application/vnd.ollama.image.license","digest":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}"#,
        )
        .expect("write manifest");
        fs::create_dir_all(store.join("blobs")).expect("mkdir blobs");

        let error = resolve_in(&[store.to_path_buf()], "tiny").expect_err("no weights");
        assert!(
            matches!(error, OllamaError::NoModelLayer { .. }),
            "unexpected: {error}"
        );
    }

    #[test]
    fn path_traversal_digests_are_rejected() {
        assert!(blob_file_name("sha256:../../etc/passwd").is_none());
        assert!(blob_file_name("sha256:abc").is_none());
        assert!(blob_file_name("md5:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").is_none());
        assert!(blob_file_name(DIGEST).is_some());
    }

    #[test]
    fn no_store_lists_the_candidates() {
        let error =
            resolve_in(&[PathBuf::from("/nonexistent/ollama")], "tiny").expect_err("no store");
        let message = error.to_string();
        assert!(
            message.contains("/nonexistent/ollama"),
            "message: {message}"
        );
    }

    #[test]
    fn store_discovery_prefers_ollama_models_env() {
        let stores = stores_from_env(
            Some(OsString::from("/custom/ollama")),
            Some(OsString::from("/home/u")),
        );
        assert_eq!(stores[0], PathBuf::from("/custom/ollama"));
        assert!(stores.contains(&PathBuf::from("/var/lib/ollama")));
        assert!(stores.contains(&PathBuf::from("/home/u/.ollama/models")));
    }

    #[test]
    fn split_reference_keeps_registry_ports_in_the_name() {
        assert_eq!(split_reference("llama3"), ("llama3", "latest"));
        assert_eq!(split_reference("llama3:8b"), ("llama3", "8b"));
        assert_eq!(
            split_reference("localhost:5000/team/model"),
            ("localhost:5000/team/model", "latest")
        );
        assert_eq!(
            split_reference("localhost:5000/team/model:v1"),
            ("localhost:5000/team/model", "v1")
        );
    }

    #[test]
    fn list_models_reports_name_and_tag() {
        let dir = tempfile::tempdir().expect("tempdir");
        let store = dir.path();
        write_store(store, "tiny", "latest", DIGEST, b"GGUF-payload");
        assert_eq!(list_models(store), vec!["tiny:latest".to_string()]);
    }
}
