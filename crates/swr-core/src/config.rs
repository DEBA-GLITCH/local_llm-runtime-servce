//! Runtime configuration that is not hardware- or model-specific.

use serde::{Deserialize, Serialize};

/// Default loopback host. v0 never binds a public interface unless asked.
pub const DEFAULT_HOST: &str = "127.0.0.1";
/// Default HTTP port.
pub const DEFAULT_PORT: u16 = 11500;
/// Default context size when the planner has no better answer.
pub const DEFAULT_CTX: u32 = 4096;
/// Default number of queued (waiting) requests before 429.
pub const DEFAULT_MAX_QUEUE: usize = 8;

/// Small, serializable server/runtime configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Config {
    pub host: String,
    pub port: u16,
    pub max_queue: usize,
    pub default_ctx: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            host: DEFAULT_HOST.to_string(),
            port: DEFAULT_PORT,
            max_queue: DEFAULT_MAX_QUEUE,
            default_ctx: DEFAULT_CTX,
        }
    }
}
