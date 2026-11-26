//! Where the registry lives.

use std::path::PathBuf;

/// `$SWATANTRA_HOME`, else `$XDG_DATA_HOME/swatantra`, else
/// `$HOME/.local/share/swatantra`, else `./.swatantra`.
#[must_use]
pub fn default_home() -> PathBuf {
    if let Some(home) = std::env::var_os("SWATANTRA_HOME") {
        if !home.is_empty() {
            return PathBuf::from(home);
        }
    }
    if let Some(data) = std::env::var_os("XDG_DATA_HOME") {
        if !data.is_empty() {
            return PathBuf::from(data).join("swatantra");
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        if !home.is_empty() {
            return PathBuf::from(home)
                .join(".local")
                .join("share")
                .join("swatantra");
        }
    }
    PathBuf::from(".swatantra")
}

/// `$SWATANTRA_HOME/registry.json`.
#[must_use]
pub fn registry_path(home: &std::path::Path) -> PathBuf {
    home.join("registry.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_path_is_under_home() {
        let path = registry_path(std::path::Path::new("/tmp/x"));
        assert_eq!(path, PathBuf::from("/tmp/x/registry.json"));
    }
}
