//! pyoptc: Cross-platform Rust + Cranelift native compiler for static Python.

pub mod codegen;
pub mod ffi;
pub mod frontend;
pub mod types;

pub use codegen::CompiledEngine;
pub use pyoptc_rt::{
    pyopt_rt_clear_error, pyopt_rt_take_error, RT_ERR_INDEX, RT_ERR_NONE, RT_ERR_OVERFLOW,
    RT_ERR_RANGE_STEP, RT_ERR_RECURSION, RT_ERR_VALUE, RT_ERR_ZERO_DIV,
};
pub use types::{DiagLevel, Diagnostic, FnSig, Param, PyType};

/// Parse, type-check, and validate full function bodies without keeping JIT memory.
pub fn check_source(source: &str, filename: &str) -> Result<Vec<FnSig>, Vec<Diagnostic>> {
    let parsed = frontend::parse_python_module(source, filename)?;
    let sigs: Vec<FnSig> = parsed.functions.iter().map(|(sig, _)| sig.clone()).collect();
    // Run full lowering/validation so body errors and boxing diagnostics are caught.
    let _ = codegen::compile_module(parsed, source)?;
    Ok(sigs)
}

/// Parse, type-check, and compile Python source directly to native machine code via Cranelift JIT.
pub fn compile_source(source: &str, filename: &str) -> Result<CompiledEngine, Vec<Diagnostic>> {
    let parsed = frontend::parse_python_module(source, filename)?;
    codegen::compile_module(parsed, source)
}
