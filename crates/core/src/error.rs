use serde::{Deserialize, Serialize};

/// Fallible operations in this workspace return this error.
#[derive(Debug, thiserror::Error)]
pub enum MineplanningError {
    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("precedence cycle detected involving {count} nodes (sample cycle: {cycle:?})")]
    PrecedenceCycle { count: usize, cycle: Vec<u32> },

    #[error("solver error ({solver}): {message}")]
    SolverError {
        solver: &'static str,
        message: String,
    },

    #[error(
        "memory budget exceeded: required {required_bytes} bytes, budget is {budget_bytes} bytes ({hint})"
    )]
    MemoryLimitExceeded {
        required_bytes: u64,
        budget_bytes: u64,
        hint: String,
    },
}

/// Severity of one advisory finding. Input checks that must stop use `Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    Info,
}

impl Severity {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::Warning => "warning",
            Self::Info => "info",
        }
    }
}

/// One row of a [`ValidationReport`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationFinding {
    pub severity: Severity,
    pub message: String,
}

/// Accumulates every finding from one check instead of stopping at the first.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationReport {
    pub findings: Vec<ValidationFinding>,
}

impl ValidationReport {
    pub fn push_error(&mut self, message: impl Into<String>) {
        self.findings.push(ValidationFinding {
            severity: Severity::Error,
            message: message.into(),
        });
    }

    pub fn error_count(&self) -> usize {
        self.findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
            .count()
    }

    /// `Ok` when the report has no errors. Otherwise one `InvalidInput` whose
    /// text lists every error finding, in the order they were recorded.
    pub fn into_result(self) -> Result<(), MineplanningError> {
        if self.error_count() == 0 {
            return Ok(());
        }
        let text = self
            .findings
            .iter()
            .filter(|f| f.severity == Severity::Error)
            .map(|f| f.message.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        Err(MineplanningError::InvalidInput(text))
    }
}

pub fn to_json_string<T: Serialize>(value: &T) -> Result<String, MineplanningError> {
    serde_json::to_string(value).map_err(|e| MineplanningError::InvalidInput(e.to_string()))
}

pub fn from_json_str<'a, T: Deserialize<'a>>(
    text: &'a str,
    label: &str,
) -> Result<T, MineplanningError> {
    serde_json::from_str(text)
        .map_err(|e| MineplanningError::InvalidInput(format!("not a {label} JSON: {e}")))
}
