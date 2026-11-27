# Changelog

Newest first. User-visible changes only.

## Unreleased

- `swatantra model add-ollama <name[:tag]>` registers a model that Ollama has
  already downloaded, by resolving its manifest to the weights blob. Searches
  `$OLLAMA_MODELS`, `/var/lib/ollama`, `~/.ollama/models`, and
  `~/.local/share/ollama/models`; `--store` overrides. Supports `--copy` and
  `--hash`. Missing models list what the store actually contains.
- `model add --copy` can now choose the stored file name (used by
  `add-ollama`, which would otherwise store `sha256-<hex>` names).
