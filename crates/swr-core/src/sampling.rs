//! Sampling parameters with OpenAI-compatible defaults.

use serde::{Deserialize, Serialize};

use crate::error::{Result, SwatantraError};

fn default_temperature() -> f32 {
    0.8
}

fn default_top_p() -> f32 {
    0.95
}

fn default_top_k() -> i32 {
    40
}

fn default_max_tokens() -> u32 {
    256
}

fn default_repetition_penalty() -> f32 {
    1.0
}

fn default_min_p() -> f32 {
    0.0
}

/// Parameters that control token selection.
///
/// v0 exposes temperature, top_p, top_k, max_tokens, stop, and seed through the
/// HTTP API. `top_k`, `repetition_penalty`, and `min_p` are available to the
/// CLI and are accepted by the worker protocol.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplingParams {
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default = "default_top_k")]
    pub top_k: i32,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
    #[serde(default = "default_min_p")]
    pub min_p: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: default_top_k(),
            max_tokens: default_max_tokens(),
            stop: Vec::new(),
            seed: None,
            repetition_penalty: default_repetition_penalty(),
            min_p: default_min_p(),
        }
    }
}

impl SamplingParams {
    /// Reject values that llama.cpp would mis-handle. This runs before the
    /// request reaches the worker so bad input becomes a 400, not a crash.
    pub fn validate(&self) -> Result<()> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(SwatantraError::InvalidInput(
                "temperature must be a finite number >= 0".into(),
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(SwatantraError::InvalidInput(
                "top_p must be in (0, 1]".into(),
            ));
        }
        if self.top_k < 0 {
            return Err(SwatantraError::InvalidInput(
                "top_k must be >= 0 (0 disables top-k)".into(),
            ));
        }
        if self.max_tokens == 0 {
            return Err(SwatantraError::InvalidInput(
                "max_tokens must be >= 1".into(),
            ));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(SwatantraError::InvalidInput(
                "repetition_penalty must be a finite number > 0".into(),
            ));
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            return Err(SwatantraError::InvalidInput(
                "min_p must be in [0, 1]".into(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_valid() {
        SamplingParams::default().validate().unwrap();
    }

    #[test]
    fn rejects_bad_temperature() {
        let params = SamplingParams {
            temperature: -1.0,
            ..SamplingParams::default()
        };
        assert!(params.validate().is_err());
    }

    #[test]
    fn rejects_bad_top_p() {
        for top_p in [0.0, 1.5, f32::NAN] {
            let params = SamplingParams {
                top_p,
                ..SamplingParams::default()
            };
            assert!(params.validate().is_err(), "top_p={top_p} should fail");
        }
    }

    #[test]
    fn rejects_zero_max_tokens() {
        let params = SamplingParams {
            max_tokens: 0,
            ..SamplingParams::default()
        };
        assert!(params.validate().is_err());
    }
}
