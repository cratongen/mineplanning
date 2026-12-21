use serde::{Deserialize, Serialize};

/// One column of a protocol `table`. Text and category columns arrive in later milestones.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ColumnValues {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    Bool(Vec<bool>),
}

impl ColumnValues {
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::Bool(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Column {
    pub name: String,
    pub unit: Option<String>,
    pub values: ColumnValues,
}

impl Column {
    pub fn f64(name: impl Into<String>, unit: Option<&str>, values: Vec<f64>) -> Self {
        Self {
            name: name.into(),
            unit: unit.map(Into::into),
            values: ColumnValues::F64(values),
        }
    }

    pub fn i32(name: impl Into<String>, values: Vec<i32>) -> Self {
        Self {
            name: name.into(),
            unit: None,
            values: ColumnValues::I32(values),
        }
    }

    pub fn i64(name: impl Into<String>, values: Vec<i64>) -> Self {
        Self {
            name: name.into(),
            unit: None,
            values: ColumnValues::I64(values),
        }
    }

    pub fn bool(name: impl Into<String>, values: Vec<bool>) -> Self {
        Self {
            name: name.into(),
            unit: None,
            values: ColumnValues::Bool(values),
        }
    }
}

/// Owned reserve table. The Python binding exposes it as kind `table`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Table {
    pub columns: Vec<Column>,
    pub crs: Option<String>,
    pub length_unit: Option<String>,
}

impl Table {
    pub fn new(columns: Vec<Column>) -> Self {
        Self {
            columns,
            crs: None,
            length_unit: None,
        }
    }

    pub fn rows(&self) -> usize {
        self.columns.first().map(|c| c.values.len()).unwrap_or(0)
    }

    pub fn column_names(&self) -> impl Iterator<Item = &str> {
        self.columns.iter().map(|c| c.name.as_str())
    }
}
