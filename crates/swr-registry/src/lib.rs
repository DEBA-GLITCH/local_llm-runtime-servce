//! The model store.
//!
//! `$SWATANTRA_HOME/registry.json` (default: the XDG data dir) holds one entry
//! per model. By default an entry is a reference: the original path, size,
//! mtime, parsed GGUF metadata, and an optional SHA-256. `model add --copy`
//! copies the file under `$SWATANTRA_HOME/models/` instead.

pub mod home;
pub mod ollama;
pub mod registry;
pub mod slug;

pub use home::{default_home, registry_path};
pub use ollama::{OllamaError, OllamaModel};
pub use registry::{ModelEntry, Registry, RegistryData, RegistryError, SCHEMA_VERSION};
pub use slug::slugify;
