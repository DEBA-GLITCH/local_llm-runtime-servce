//! Registry load/save and model operations.

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use swr_gguf::{parse_file, ModelMeta};
use thiserror::Error;

use crate::home::{default_home, registry_path};
use crate::slug::slugify;

/// Current registry format. Bumped only for breaking changes.
pub const SCHEMA_VERSION: u32 = 1;

/// Errors from registry operations.
#[derive(Debug, Error)]
pub enum RegistryError {
    #[error("registry io error: {0}")]
    Io(#[from] std::io::Error),

    #[error("registry json error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("unsupported registry schema_version {found} (expected {SCHEMA_VERSION})")]
    SchemaVersion { found: u32 },

    #[error("model not found: {0}")]
    NotFound(String),

    #[error("a model named '{0}' already exists; choose another --name or remove it first")]
    Duplicate(String),

    #[error("model file does not exist: {0}")]
    MissingFile(PathBuf),

    #[error("model '{name}' changed since it was added: {reason}; re-add it with `model add`")]
    Stale { name: String, reason: String },

    #[error("GGUF parse failed for {path}: {source}")]
    Gguf {
        path: PathBuf,
        #[source]
        source: swr_gguf::GgufError,
    },

    #[error("invalid model name: {0}")]
    InvalidName(String),
}

/// One registered model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelEntry {
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    /// Seconds since the Unix epoch.
    pub mtime: u64,
    pub sha256: Option<String>,
    pub metadata: ModelMeta,
    /// Seconds since the Unix epoch.
    pub added_at: u64,
    pub copied: bool,
}

/// On-disk registry document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistryData {
    pub schema_version: u32,
    pub models: Vec<ModelEntry>,
}

impl Default for RegistryData {
    fn default() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            models: Vec::new(),
        }
    }
}

/// An open registry rooted at a directory.
#[derive(Debug, Clone)]
pub struct Registry {
    home: PathBuf,
    data: RegistryData,
}

impl Registry {
    /// Open the registry at `$SWATANTRA_HOME` (or the XDG default).
    pub fn open_default() -> Result<Self, RegistryError> {
        Self::open(default_home())
    }

    /// Open (or create) a registry rooted at `home`.
    pub fn open(home: impl Into<PathBuf>) -> Result<Self, RegistryError> {
        let home = home.into();
        fs::create_dir_all(&home)?;
        let path = registry_path(&home);
        let data = if path.exists() {
            let bytes = fs::read(&path)?;
            let data: RegistryData = serde_json::from_slice(&bytes)?;
            if data.schema_version != SCHEMA_VERSION {
                return Err(RegistryError::SchemaVersion {
                    found: data.schema_version,
                });
            }
            data
        } else {
            RegistryData::default()
        };
        Ok(Self { home, data })
    }

    #[must_use]
    pub fn home(&self) -> &Path {
        &self.home
    }

    #[must_use]
    pub fn data(&self) -> &RegistryData {
        &self.data
    }

    #[must_use]
    pub fn list(&self) -> &[ModelEntry] {
        &self.data.models
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ModelEntry> {
        self.data.models.iter().find(|entry| entry.name == name)
    }

    /// Look up a model or return a helpful error.
    pub fn inspect(&self, name: &str) -> Result<&ModelEntry, RegistryError> {
        self.get(name)
            .ok_or_else(|| RegistryError::NotFound(name.to_string()))
    }

    /// Add a model by reference (default) or by copy.
    ///
    /// Parses the GGUF header before writing anything, so an invalid file never
    /// enters the registry.
    pub fn add(
        &mut self,
        path: impl AsRef<Path>,
        name: Option<&str>,
        copy: bool,
        hash: bool,
    ) -> Result<ModelEntry, RegistryError> {
        self.add_with_file_name(path, name, copy, hash, None)
    }

    /// Like [`Registry::add`], but a copied file is stored as
    /// `<home>/models/<file_name>` instead of keeping the source file name.
    ///
    /// Used by `model add-ollama`, whose source blobs are named `sha256-<hex>`.
    pub fn add_with_file_name(
        &mut self,
        path: impl AsRef<Path>,
        name: Option<&str>,
        copy: bool,
        hash: bool,
        copy_file_name: Option<&str>,
    ) -> Result<ModelEntry, RegistryError> {
        let source = path.as_ref();
        if !source.is_file() {
            return Err(RegistryError::MissingFile(source.to_path_buf()));
        }

        let parsed = parse_file(source).map_err(|source_error| RegistryError::Gguf {
            path: source.to_path_buf(),
            source: source_error,
        })?;
        let metadata = ModelMeta::from_gguf(&parsed);

        let raw_name = name
            .map(str::to_owned)
            .or_else(|| {
                source
                    .file_stem()
                    .map(|stem| stem.to_string_lossy().into_owned())
            })
            .unwrap_or_else(|| "model".to_string());
        let slug = slugify(&raw_name);
        if slug.is_empty() {
            return Err(RegistryError::InvalidName(raw_name));
        }
        if self.get(&slug).is_some() {
            return Err(RegistryError::Duplicate(slug));
        }

        let final_path = if copy {
            let models_dir = self.home.join("models");
            fs::create_dir_all(&models_dir)?;
            let file_name = copy_file_name.map(str::to_owned).unwrap_or_else(|| {
                source
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("{slug}.gguf"))
            });
            let destination = models_dir.join(file_name);
            if destination != source {
                fs::copy(source, &destination)?;
            }
            destination
        } else {
            source
                .canonicalize()
                .unwrap_or_else(|_| source.to_path_buf())
        };

        let (size, mtime) = file_fingerprint(&final_path)?;
        let sha256 = if hash {
            Some(sha256_file(&final_path)?)
        } else {
            None
        };

        let entry = ModelEntry {
            name: slug,
            path: final_path,
            size,
            mtime,
            sha256,
            metadata,
            added_at: now_secs(),
            copied: copy,
        };
        self.data.models.push(entry.clone());
        self.save()?;
        Ok(entry)
    }

    /// Remove a model from the registry. Copied files are deleted; referenced
    /// files are left alone.
    pub fn remove(&mut self, name: &str) -> Result<ModelEntry, RegistryError> {
        let index = self
            .data
            .models
            .iter()
            .position(|entry| entry.name == name)
            .ok_or_else(|| RegistryError::NotFound(name.to_string()))?;
        let entry = self.data.models.remove(index);
        self.save()?;
        if entry.copied {
            if let Err(error) = fs::remove_file(&entry.path) {
                if error.kind() != std::io::ErrorKind::NotFound {
                    return Err(RegistryError::Io(error));
                }
            }
        }
        Ok(entry)
    }

    /// Re-validate a model before loading: the file must exist and its size and
    /// mtime must match what was recorded.
    pub fn validate(&self, name: &str) -> Result<PathBuf, RegistryError> {
        let entry = self.inspect(name)?;
        if !entry.path.is_file() {
            return Err(RegistryError::MissingFile(entry.path.clone()));
        }
        let (size, mtime) = file_fingerprint(&entry.path)?;
        if size != entry.size {
            return Err(RegistryError::Stale {
                name: name.to_string(),
                reason: format!("size is now {size} bytes, recorded {}", entry.size),
            });
        }
        if mtime != entry.mtime {
            return Err(RegistryError::Stale {
                name: name.to_string(),
                reason: format!("mtime is now {mtime}, recorded {}", entry.mtime),
            });
        }
        Ok(entry.path.clone())
    }

    /// Write the registry atomically (temp file + rename).
    pub fn save(&self) -> Result<(), RegistryError> {
        let path = registry_path(&self.home);
        let temporary = path.with_extension("json.tmp");
        let bytes = serde_json::to_vec_pretty(&self.data)?;
        {
            let mut file = File::create(&temporary)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
        }
        fs::rename(&temporary, &path)?;
        Ok(())
    }
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn file_fingerprint(path: &Path) -> Result<(u64, u64), RegistryError> {
    let metadata = fs::metadata(path)?;
    let mtime = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_secs())
        .unwrap_or(0);
    Ok((metadata.len(), mtime))
}

fn sha256_file(path: &Path) -> Result<String, RegistryError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use swr_gguf::test_support::write_synthetic_model;

    fn fixture(dir: &Path) -> PathBuf {
        let path = dir.join("tiny.gguf");
        write_synthetic_model(
            &path,
            &ModelMeta {
                architecture: Some("llama".into()),
                name: Some("tiny".into()),
                file_type: Some(2),
                context_length: Some(2048),
                block_count: Some(16),
                embedding_length: Some(2048),
                head_count: Some(16),
                head_count_kv: Some(4),
            },
            2,
        )
        .expect("write fixture");
        path
    }

    #[test]
    fn add_list_inspect_remove() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = fixture(dir.path());
        let home = dir.path().join("home");

        let mut registry = Registry::open(&home).expect("open");
        assert!(registry.list().is_empty());

        let entry = registry
            .add(&model, Some("Tiny Model"), false, true)
            .expect("add");
        assert_eq!(entry.name, "tiny-model");
        assert_eq!(entry.metadata.block_count, Some(16));
        assert!(entry.sha256.is_some());
        assert_eq!(entry.sha256.as_deref().map(str::len), Some(64));
        assert!(!entry.copied);

        assert_eq!(registry.list().len(), 1);
        assert_eq!(
            registry.inspect("tiny-model").expect("inspect").name,
            "tiny-model"
        );

        // The registry file is real JSON with schema_version 1.
        let raw = fs::read_to_string(registry_path(&home)).expect("read registry");
        let parsed: RegistryData = serde_json::from_str(&raw).expect("parse registry");
        assert_eq!(parsed.schema_version, SCHEMA_VERSION);

        let removed = registry.remove("tiny-model").expect("remove");
        assert_eq!(removed.name, "tiny-model");
        assert!(registry.list().is_empty());
        // Referenced files are not deleted.
        assert!(model.exists());
    }

    #[test]
    fn duplicate_names_are_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = fixture(dir.path());
        let mut registry = Registry::open(dir.path().join("home")).expect("open");
        registry
            .add(&model, Some("dup"), false, false)
            .expect("first");
        let error = registry
            .add(&model, Some("dup"), false, false)
            .expect_err("second");
        assert!(matches!(error, RegistryError::Duplicate(_)));
    }

    #[test]
    fn missing_file_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut registry = Registry::open(dir.path().join("home")).expect("open");
        let error = registry
            .add(dir.path().join("nope.gguf"), None, false, false)
            .expect_err("missing");
        assert!(matches!(error, RegistryError::MissingFile(_)));
    }

    #[test]
    fn invalid_gguf_is_rejected_before_saving() {
        let dir = tempfile::tempdir().expect("tempdir");
        let bad = dir.path().join("bad.gguf");
        fs::write(&bad, b"not a gguf").expect("write");
        let mut registry = Registry::open(dir.path().join("home")).expect("open");
        let error = registry
            .add(&bad, None, false, false)
            .expect_err("bad gguf");
        assert!(matches!(error, RegistryError::Gguf { .. }));
        assert!(registry.list().is_empty());
    }

    #[test]
    fn validate_detects_a_changed_file() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = fixture(dir.path());
        let mut registry = Registry::open(dir.path().join("home")).expect("open");
        registry
            .add(&model, Some("tiny"), false, false)
            .expect("add");
        registry.validate("tiny").expect("unchanged");

        // Append bytes so the size differs even if mtime resolution is coarse.
        let mut bytes = fs::read(&model).expect("read");
        bytes.extend_from_slice(&[0u8; 8]);
        fs::write(&model, bytes).expect("write");
        let error = registry.validate("tiny").expect_err("changed");
        assert!(matches!(error, RegistryError::Stale { .. }));
    }

    #[test]
    fn copy_stores_the_file_under_home_and_survives_removing_the_original() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = fixture(dir.path());
        let home = dir.path().join("home");
        let mut registry = Registry::open(&home).expect("open");
        let entry = registry
            .add(&model, Some("copied"), true, false)
            .expect("add");
        assert!(entry.copied);
        assert!(entry.path.starts_with(home.join("models")));
        assert!(entry.path.exists());

        fs::remove_file(&model).expect("remove original");
        registry.validate("copied").expect("copy still valid");

        registry.remove("copied").expect("remove");
        assert!(
            !entry.path.exists(),
            "copied file is deleted with the entry"
        );
    }

    #[test]
    fn add_with_file_name_controls_the_copied_file_name() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = fixture(dir.path());
        let home = dir.path().join("home");
        let mut registry = Registry::open(&home).expect("open");
        let entry = registry
            .add_with_file_name(&model, Some("named"), true, false, Some("named.gguf"))
            .expect("add");
        assert_eq!(entry.name, "named");
        assert_eq!(entry.path, home.join("models").join("named.gguf"));
        assert!(entry.copied);
        assert!(entry.path.exists());
    }

    #[test]
    fn schema_version_mismatch_is_rejected() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        fs::create_dir_all(&home).expect("mkdir");
        fs::write(
            registry_path(&home),
            r#"{"schema_version": 99, "models": []}"#,
        )
        .expect("write");
        let error = Registry::open(&home).expect_err("bad schema");
        assert!(matches!(error, RegistryError::SchemaVersion { found: 99 }));
    }

    #[test]
    fn default_name_comes_from_the_file_stem() {
        let dir = tempfile::tempdir().expect("tempdir");
        let model = dir.path().join("My_Model.v1.gguf");
        write_synthetic_model(&model, &ModelMeta::default(), 0).expect("write");
        let mut registry = Registry::open(dir.path().join("home")).expect("open");
        let entry = registry.add(&model, None, false, false).expect("add");
        assert_eq!(entry.name, "my-model-v1");
    }
}
