//! Error type shared by every stage of the pipeline.

use std::fmt;

/// Errors returned by tpt-microdrama.
#[derive(Debug)]
pub enum Error {
    /// The script file is not valid YAML or does not match the schema.
    ScriptParse(serde_yaml_ng::Error),
    /// The script parsed but violates a rule (for example a bad frame rate).
    InvalidScript(String),
    /// A file could not be read or written.
    Io(std::io::Error),
    /// Audio could not be decoded, mixed, or written.
    Audio(String),
    /// A font could not be loaded or a text layout failed.
    Font(String),
    /// A LUT file could not be parsed or applied.
    Lut(String),
    /// Video encoding failed.
    Encode(String),
    /// The MP4 container could not be written.
    Mux(String),
    /// Model weights or their config do not match the expected architecture.
    Model(String),
    /// A stage needed more GPU or buffer memory than the budget allows.
    Budget {
        /// Bytes the stage asked for.
        requested: u64,
        /// Bytes still free under the ceiling.
        available: u64,
    },
    /// The requested feature is not implemented yet.
    NotImplemented(&'static str),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::ScriptParse(e) => write!(f, "script parse error: {e}"),
            Error::InvalidScript(m) => write!(f, "invalid script: {m}"),
            Error::Io(e) => write!(f, "I/O error: {e}"),
            Error::Audio(m) => write!(f, "audio error: {m}"),
            Error::Font(m) => write!(f, "font error: {m}"),
            Error::Lut(m) => write!(f, "LUT error: {m}"),
            Error::Encode(m) => write!(f, "encode error: {m}"),
            Error::Mux(m) => write!(f, "mux error: {m}"),
            Error::Model(m) => write!(f, "model error: {m}"),
            Error::Budget {
                requested,
                available,
            } => write!(
                f,
                "memory budget exceeded: requested {requested} bytes, {available} available"
            ),
            Error::NotImplemented(what) => write!(f, "not implemented yet: {what}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::ScriptParse(e) => Some(e),
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<serde_yaml_ng::Error> for Error {
    fn from(e: serde_yaml_ng::Error) -> Self {
        Error::ScriptParse(e)
    }
}

/// Convenience alias.
pub type Result<T> = std::result::Result<T, Error>;
