//! Python 3 frontend powered by `rustpython-parser`.
//! Validates the v1 static subset and extracts typed function signatures.

use std::collections::HashSet;

use rustpython_parser::ast::{self, Expr, Mod, Ranged, Stmt, StmtFunctionDef};
use rustpython_parser::{parse, Mode};

use crate::types::{offset_to_line_col, DiagLevel, Diagnostic, FnSig, Param, PyType};

pub struct ParsedModule {
    pub functions: Vec<(FnSig, StmtFunctionDef)>,
    pub diagnostics: Vec<Diagnostic>,
}

/// Parse Python source and extract all compilable top-level function definitions.
pub fn parse_python_module(source: &str, filename: &str) -> Result<ParsedModule, Vec<Diagnostic>> {
    let ast_mod = parse(source, Mode::Module, filename).map_err(|err| {
        let (line, col) = offset_to_line_col(source, err.offset.to_usize());
        vec![Diagnostic {
            level: DiagLevel::Error,
            code: "PYOPT-PARSE01",
            line,
            col,
            message: format!("syntax error: {}", err.error),
        }]
    })?;

    let body = match ast_mod {
        Mod::Module(m) => m.body,
        _ => {
            return Err(vec![Diagnostic {
                level: DiagLevel::Error,
                code: "PYOPT-PARSE02",
                line: 1,
                col: 1,
                message: "expected a Python module".to_string(),
            }]);
        }
    };

    let mut functions = Vec::new();
    let mut seen_fn_names = HashSet::new();
    let mut diagnostics = Vec::new();

    for stmt in body {
        match stmt {
            Stmt::FunctionDef(func) => match extract_fn_sig(&func, source) {
                Ok(sig) => {
                    if !seen_fn_names.insert(sig.name.clone()) {
                        let (line, col) =
                            offset_to_line_col(source, func.range.start().to_usize());
                        diagnostics.push(Diagnostic {
                            level: DiagLevel::Error,
                            code: "PYOPT-SIG04",
                            line,
                            col,
                            message: format!("duplicate function definition `{}` in module", sig.name),
                        });
                    } else {
                        functions.push((sig, func));
                    }
                }
                Err(diag) => diagnostics.push(diag),
            },
            // Allow imports, docstrings, and top-level assignments to be skipped cleanly
            // when checking/compiling decorated modules.
            Stmt::Import(_) | Stmt::ImportFrom(_) | Stmt::Expr(_) | Stmt::Pass(_) => {}
            other => {
                let (line, col) = offset_to_line_col(source, other.range().start().to_usize());
                diagnostics.push(Diagnostic {
                    level: DiagLevel::Warning,
                    code: "PYOPT-TOP01",
                    line,
                    col,
                    message: "top-level non-function statement ignored by v1 native compiler"
                        .to_string(),
                });
            }
        }
    }

    let has_errors = diagnostics.iter().any(|d| d.level == DiagLevel::Error);
    if has_errors {
        return Err(diagnostics);
    }

    Ok(ParsedModule {
        functions,
        diagnostics,
    })
}

fn extract_fn_sig(func: &StmtFunctionDef, source: &str) -> Result<FnSig, Diagnostic> {
    let (fn_line, fn_col) = offset_to_line_col(source, func.range.start().to_usize());
    if !func.args.posonlyargs.is_empty()
        || !func.args.kwonlyargs.is_empty()
        || func.args.vararg.is_some()
        || func.args.kwarg.is_some()
    {
        return Err(Diagnostic {
            level: DiagLevel::Error,
            code: "PYOPT-SIG01",
            line: fn_line,
            col: fn_col,
            message: format!(
                "function `{}` uses unsupported parameter syntax (positional-only, keyword-only, *args, or **kwargs)",
                func.name
            ),
        });
    }

    let mut params = Vec::new();
    let mut seen_params = HashSet::new();

    for arg in &func.args.args {
        let (line, col) = offset_to_line_col(source, arg.def.range.start().to_usize());
        if arg.default.is_some() {
            return Err(Diagnostic {
                level: DiagLevel::Error,
                code: "PYOPT-SIG01",
                line,
                col,
                message: format!(
                    "parameter `{}` in `{}` has a default value; default arguments are not supported in v1",
                    arg.def.arg, func.name
                ),
            });
        }
        let name = arg.def.arg.to_string();
        if !seen_params.insert(name.clone()) {
            return Err(Diagnostic {
                level: DiagLevel::Error,
                code: "PYOPT-SIG03",
                line,
                col,
                message: format!("duplicate parameter name `{}` in `{}`", name, func.name),
            });
        }
        let ty = match &arg.def.annotation {
            Some(ann) => parse_type_annotation(ann, source)?,
            None => PyType::Int, // Default unannotated scalar parameter to i64 in v1
        };
        if ty == PyType::Void {
            return Err(Diagnostic {
                level: DiagLevel::Error,
                code: "PYOPT-SIG02",
                line,
                col,
                message: format!(
                    "parameter `{}` cannot have type `None`; only return types may be `None`",
                    name
                ),
            });
        }
        params.push(Param { name, ty });
    }

    let ret = match &func.returns {
        Some(ret_ann) => parse_type_annotation(ret_ann, source)?,
        None => PyType::Int,
    };
    if ret.is_buffer() {
        let (ret_line, ret_col) = func
            .returns
            .as_ref()
            .map(|r| offset_to_line_col(source, r.range().start().to_usize()))
            .unwrap_or((fn_line, fn_col));
        return Err(Diagnostic {
            level: DiagLevel::Error,
            code: "PYOPT-SIG05",
            line: ret_line,
            col: ret_col,
            message: format!(
                "function `{}` cannot return buffer type `{}`; mutate an input buffer in place in v1",
                func.name, ret
            ),
        });
    }

    Ok(FnSig {
        name: func.name.to_string(),
        params,
        ret,
    })
}

pub fn parse_type_annotation(expr: &Expr, source: &str) -> Result<PyType, Diagnostic> {
    let (line, col) = offset_to_line_col(source, expr.range().start().to_usize());
    match expr {
        Expr::Name(n) => match n.id.as_str() {
            "int" | "i64" => Ok(PyType::Int),
            "float" | "f64" => Ok(PyType::Float),
            "bool" => Ok(PyType::Bool),
            "None" => Ok(PyType::Void),
            other => Err(Diagnostic {
                level: DiagLevel::Error,
                code: "PYOPT-TYPE01",
                line,
                col,
                message: format!(
                    "unsupported type annotation `{}`; v1 supports int, float, bool, None, list[int], list[float]",
                    other
                ),
            }),
        },
        Expr::Constant(c) if matches!(c.value, ast::Constant::None) => Ok(PyType::Void),
        Expr::Subscript(sub) => {
            let container = match sub.value.as_ref() {
                Expr::Name(n) => n.id.as_str(),
                _ => "",
            };
            let elem = match sub.slice.as_ref() {
                Expr::Name(n) => n.id.as_str(),
                _ => "",
            };
            match (container, elem) {
                ("list" | "Buffer" | "NDArray", "int" | "i64" | "int64") => Ok(PyType::BufInt),
                ("list" | "Buffer" | "NDArray", "float" | "f64" | "float64") => {
                    Ok(PyType::BufFloat)
                }
                _ => Err(Diagnostic {
                    level: DiagLevel::Error,
                    code: "PYOPT-BOX01",
                    line,
                    col,
                    message: format!(
                        "unsupported generic container `{}[{}]`; v1 requires homogeneous list[int] or list[float] for unboxed layout",
                        container, elem
                    ),
                }),
            }
        }
        _ => Err(Diagnostic {
            level: DiagLevel::Error,
            code: "PYOPT-TYPE02",
            line,
            col,
            message: "unsupported complex type annotation in v1 static subset".to_string(),
        }),
    }
}
