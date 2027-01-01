//! `pyopt` CLI - check and run static Python functions natively via Cranelift.

use std::env;
use std::fs;
use std::mem;
use std::process;

use pyoptc_compiler::{
    check_source, compile_source, pyopt_rt_clear_error, pyopt_rt_take_error, PyType, RT_ERR_INDEX,
    RT_ERR_NONE, RT_ERR_OVERFLOW, RT_ERR_RANGE_STEP, RT_ERR_RECURSION, RT_ERR_VALUE,
    RT_ERR_ZERO_DIV,
};

fn parse_i64_arg(arg: &str, idx: usize) -> i64 {
    match arg.parse::<i64>() {
        Ok(v) => v,
        Err(_) => {
            eprintln!("error: argument {} (`{}`) is not a valid 64-bit integer", idx + 1, arg);
            process::exit(2);
        }
    }
}

fn parse_f64_arg(arg: &str, idx: usize) -> f64 {
    match arg.parse::<f64>() {
        Ok(v) if v.is_finite() => v,
        _ => {
            eprintln!("error: argument {} (`{}`) is not a valid finite float", idx + 1, arg);
            process::exit(2);
        }
    }
}

fn check_rt_trap() {
    let err = pyopt_rt_take_error();
    if err != RT_ERR_NONE {
        let msg = match err {
            RT_ERR_INDEX => "IndexError: buffer index out of range",
            RT_ERR_ZERO_DIV => "ZeroDivisionError: integer division or modulo by zero",
            RT_ERR_OVERFLOW => "OverflowError: integer overflow (result out of 64-bit signed range)",
            RT_ERR_RANGE_STEP => "ValueError: range() arg 3 must not be zero",
            RT_ERR_RECURSION => "RecursionError: maximum recursion depth exceeded",
            RT_ERR_VALUE => "ValueError: invalid value for native operation",
            _ => "RuntimeError: native trap",
        };
        eprintln!("error: {}", msg);
        process::exit(1);
    }
}

fn usage() {
    println!("pyoptc - Python Optimizing Compiler (v0.1.1)");
    println!("Compile typed Python functions to native machine code via Rust + Cranelift.");
    println!();
    println!("Usage:");
    println!("  pyoptc check <file.py>                        Validate static-subset compatibility");
    println!("  pyoptc run <file.py> <func> [args...]         Compile and run a scalar function");
    println!("  pyoptc -h | --help                            Show this help message");
    println!();
    println!("Python zero-edit & decorator usage:");
    println!("  python -m pyoptc main.py                      Auto-compile main.py + imports");
    println!("  PYOPTC_AUTO=1 python main.py                  Opt-in hook for imported modules");
    println!("  @pyoptc.compile                               Strict native decorator in Python");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && (args[1] == "-h" || args[1] == "--help") {
        usage();
        process::exit(0);
    }
    if args.len() < 3 {
        usage();
        process::exit(2);
    }

    let cmd = args[1].as_str();
    let file_path = &args[2];
    let source = match fs::read_to_string(file_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: failed to read `{}`: {}", file_path, e);
            process::exit(1);
        }
    };

    match cmd {
        "check" => match check_source(&source, file_path) {
            Ok(sigs) => {
                println!("OK: {} function(s) verified for native compilation:", sigs.len());
                for sig in sigs {
                    let params: Vec<String> = sig
                        .params
                        .iter()
                        .map(|p| format!("{}: {}", p.name, p.ty))
                        .collect();
                    println!("  def {}({}) -> {}", sig.name, params.join(", "), sig.ret);
                }
            }
            Err(diags) => {
                for d in diags {
                    eprintln!("{}", d);
                }
                process::exit(1);
            }
        },
        "run" => {
            if args.len() < 4 {
                usage();
                process::exit(2);
            }
            let func_name = &args[3];
            let call_args = &args[4..];

            let engine = match compile_source(&source, file_path) {
                Ok(e) => e,
                Err(diags) => {
                    for d in diags {
                        eprintln!("{}", d);
                    }
                    process::exit(1);
                }
            };

            let sig = match engine.get_sig(func_name) {
                Some(s) => s.clone(),
                None => {
                    eprintln!("error: function `{}` not found", func_name);
                    process::exit(1);
                }
            };

            if sig.params.len() != call_args.len() {
                eprintln!(
                    "error: `{}` expects {} argument(s), got {}",
                    func_name,
                    sig.params.len(),
                    call_args.len()
                );
                process::exit(1);
            }

            let ptr = match engine.get_fn_ptr(func_name) {
                Some(p) => p,
                None => {
                    eprintln!("error: compiled function pointer for `{}` missing", func_name);
                    process::exit(1);
                }
            };

            // Dispatch common scalar arities directly from CLI.
            pyopt_rt_clear_error();
            match (sig.params.as_slice(), sig.ret) {
                ([], PyType::Int) => {
                    let f: extern "C" fn() -> i64 = unsafe { mem::transmute(ptr) };
                    let out = f();
                    check_rt_trap();
                    println!("{}", out);
                }
                ([p0], PyType::Int) if p0.ty == PyType::Int => {
                    let a0 = parse_i64_arg(&call_args[0], 0);
                    let f: extern "C" fn(i64) -> i64 = unsafe { mem::transmute(ptr) };
                    let out = f(a0);
                    check_rt_trap();
                    println!("{}", out);
                }
                ([p0, p1], PyType::Int) if p0.ty == PyType::Int && p1.ty == PyType::Int => {
                    let a0 = parse_i64_arg(&call_args[0], 0);
                    let a1 = parse_i64_arg(&call_args[1], 1);
                    let f: extern "C" fn(i64, i64) -> i64 = unsafe { mem::transmute(ptr) };
                    let out = f(a0, a1);
                    check_rt_trap();
                    println!("{}", out);
                }
                ([p0], PyType::Float) if p0.ty == PyType::Float => {
                    let a0 = parse_f64_arg(&call_args[0], 0);
                    let f: extern "C" fn(f64) -> f64 = unsafe { mem::transmute(ptr) };
                    let out = f(a0);
                    check_rt_trap();
                    println!("{}", out);
                }
                ([p0, p1], PyType::Float) if p0.ty == PyType::Float && p1.ty == PyType::Float => {
                    let a0 = parse_f64_arg(&call_args[0], 0);
                    let a1 = parse_f64_arg(&call_args[1], 1);
                    let f: extern "C" fn(f64, f64) -> f64 = unsafe { mem::transmute(ptr) };
                    let out = f(a0, a1);
                    check_rt_trap();
                    println!("{}", out);
                }
                _ => {
                    eprintln!(
                        "error: CLI runner supports 0-2 scalar args directly; use Python `import pyoptc` for buffers/general signatures"
                    );
                    process::exit(1);
                }
            }
        }
        _ => {
            usage();
            process::exit(2);
        }
    }
}
