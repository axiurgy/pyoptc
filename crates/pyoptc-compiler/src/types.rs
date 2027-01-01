//! Core types and diagnostic reporting for pyoptc.

use std::fmt;

/// Unboxed native types supported by pyoptc v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PyType {
    Int,      // i64
    Float,    // f64
    Bool,     // i8 (0 or 1)
    BufInt,   // contiguous *mut i64 + i64 length (zero-copy NumPy/list[int] buffer)
    BufFloat, // contiguous *mut f64 + i64 length (zero-copy NumPy/list[float] buffer)
    Void,     // None / no return value
}

impl PyType {
    pub fn is_numeric(self) -> bool {
        matches!(self, PyType::Int | PyType::Float | PyType::Bool)
    }

    pub fn is_buffer(self) -> bool {
        matches!(self, PyType::BufInt | PyType::BufFloat)
    }

    pub fn element_type(self) -> Option<PyType> {
        match self {
            PyType::BufInt => Some(PyType::Int),
            PyType::BufFloat => Some(PyType::Float),
            _ => None,
        }
    }

    pub fn abi_name(self) -> &'static str {
        match self {
            PyType::Int => "i64",
            PyType::Float => "f64",
            PyType::Bool => "bool",
            PyType::BufInt => "buf_i64",
            PyType::BufFloat => "buf_f64",
            PyType::Void => "void",
        }
    }
}

impl fmt::Display for PyType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.abi_name())
    }
}

#[derive(Debug, Clone)]
pub struct Param {
    pub name: String,
    pub ty: PyType,
}

#[derive(Debug, Clone)]
pub struct FnSig {
    pub name: String,
    pub params: Vec<Param>,
    pub ret: PyType,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagLevel {
    Error,
    Warning,
}

#[derive(Debug, Clone)]
pub struct Diagnostic {
    pub level: DiagLevel,
    pub code: &'static str,
    pub line: usize,
    pub col: usize,
    pub message: String,
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let lvl = match self.level {
            DiagLevel::Error => "error",
            DiagLevel::Warning => "warning",
        };
        write!(
            f,
            "{}[{}]: line {}:{}: {}",
            lvl, self.code, self.line, self.col, self.message
        )
    }
}

/// Convert a byte offset into 1-based (line, col).
/// Safely clamps to a UTF-8 character boundary so multi-byte characters never panic.
pub fn offset_to_line_col(source: &str, byte_offset: usize) -> (usize, usize) {
    let mut clamped = byte_offset.min(source.len());
    while clamped > 0 && !source.is_char_boundary(clamped) {
        clamped -= 1;
    }
    let prefix = &source[..clamped];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let col = match prefix.rfind('\n') {
        Some(pos) => clamped - pos,
        None => clamped + 1,
    };
    (line, col)
}
