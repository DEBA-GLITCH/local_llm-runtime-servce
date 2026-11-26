//! Map runtime errors to HTTP responses.

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::json;
use swr_core::{ErrorKind, SwatantraError};

/// An error that can be returned from a handler.
#[derive(Debug)]
pub struct ApiError {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
}

impl ApiError {
    #[must_use]
    pub fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            kind,
            message: message.into(),
        }
    }

    #[must_use]
    pub fn from_swatantra(error: &SwatantraError) -> Self {
        let status = match error.kind() {
            ErrorKind::InvalidRequest | ErrorKind::NotSupported => StatusCode::BAD_REQUEST,
            ErrorKind::ModelLoad => StatusCode::NOT_FOUND,
            ErrorKind::QueueFull => StatusCode::TOO_MANY_REQUESTS,
            ErrorKind::Cancelled => StatusCode::BAD_REQUEST,
            ErrorKind::Generation | ErrorKind::Protocol | ErrorKind::Internal => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        };
        let kind = match status {
            StatusCode::BAD_REQUEST => "invalid_request_error",
            StatusCode::NOT_FOUND => "model_not_found",
            StatusCode::TOO_MANY_REQUESTS => "rate_limit_error",
            _ => "server_error",
        };
        let mut message = error.to_string();
        if let Some(suggestion) = error.suggestion() {
            message.push_str("; ");
            message.push_str(&suggestion);
        }
        Self {
            status,
            kind,
            message,
        }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = json!({
            "error": {
                "message": self.message,
                "type": self.kind,
                "param": null,
                "code": null,
            }
        });
        (self.status, Json(body)).into_response()
    }
}

impl From<SwatantraError> for ApiError {
    fn from(error: SwatantraError) -> Self {
        Self::from_swatantra(&error)
    }
}
