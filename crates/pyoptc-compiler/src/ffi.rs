//! Cross-platform C ABI for loading pyoptc from Python (Linux .so, Windows .dll, macOS .dylib).

use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;

use crate::{check_source, compile_source, CompiledEngine};

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_last_error(msg: &str) {
    let sanitized = msg.replace('\0', " ");
    let cstr = CString::new(sanitized).unwrap_or_else(|_| CString::new("unknown error").unwrap());
    LAST_ERROR.with(|slot| *slot.borrow_mut() = cstr);
}

fn panic_payload_to_string(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        format!("internal compiler panic: {}", s)
    } else if let Some(s) = payload.downcast_ref::<String>() {
        format!("internal compiler panic: {}", s)
    } else {
        "internal compiler panic".to_string()
    }
}

/// Returns pointer to null-terminated UTF-8 string describing the last error on this thread.
#[no_mangle]
pub extern "C" fn pyopt_last_error() -> *const c_char {
    catch_unwind(AssertUnwindSafe(|| {
        LAST_ERROR.with(|slot| slot.borrow().as_ptr())
    }))
    .unwrap_or(ptr::null())
}

/// Reads and clears the thread-local native runtime trap code (0 = OK).
#[no_mangle]
pub extern "C" fn pyopt_take_rt_error() -> i32 {
    catch_unwind(AssertUnwindSafe(|| pyoptc_rt::pyopt_rt_take_error())).unwrap_or(0)
}

/// Clears any pending thread-local native runtime trap code.
#[no_mangle]
pub extern "C" fn pyopt_clear_rt_error() {
    let _ = catch_unwind(AssertUnwindSafe(|| pyoptc_rt::pyopt_rt_clear_error()));
}

/// Compiles Python source into native machine code via Cranelift JIT.
/// Returns an opaque handle to `CompiledEngine`, or null on error (call `pyopt_last_error`).
///
/// # Safety
/// `source` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn pyopt_compile_source(source: *const c_char) -> *mut CompiledEngine {
    match catch_unwind(AssertUnwindSafe(|| {
        if source.is_null() {
            set_last_error("source pointer was null");
            return ptr::null_mut();
        }
        let src_str = match CStr::from_ptr(source).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 source: {}", e));
                return ptr::null_mut();
            }
        };

        match compile_source(src_str, "<pyoptc>") {
            Ok(engine) => Box::into_raw(Box::new(engine)),
            Err(diags) => {
                let joined = diags
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("\n");
                set_last_error(&joined);
                ptr::null_mut()
            }
        }
    })) {
        Ok(ptr) => ptr,
        Err(payload) => {
            set_last_error(&panic_payload_to_string(payload));
            ptr::null_mut()
        }
    }
}

/// Checks Python source for v1 static subset compatibility without compiling.
/// Returns 0 if OK, non-zero if errors occurred (details in `pyopt_last_error`).
///
/// # Safety
/// `source` must be either null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn pyopt_check_source(source: *const c_char) -> i32 {
    match catch_unwind(AssertUnwindSafe(|| {
        if source.is_null() {
            set_last_error("source pointer was null");
            return -1;
        }
        let src_str = match CStr::from_ptr(source).to_str() {
            Ok(s) => s,
            Err(e) => {
                set_last_error(&format!("invalid UTF-8 source: {}", e));
                return -1;
            }
        };
        match check_source(src_str, "<check>") {
            Ok(_) => 0,
            Err(diags) => {
                let joined = diags
                    .iter()
                    .map(|d| d.to_string())
                    .collect::<Vec<_>>()
                    .join("\n");
                set_last_error(&joined);
                1
            }
        }
    })) {
        Ok(rc) => rc,
        Err(payload) => {
            set_last_error(&panic_payload_to_string(payload));
            -1
        }
    }
}

/// Looks up a compiled native function pointer by name.
/// Returns null if not found.
///
/// # Safety
/// `engine` must be null or a valid pointer returned by `pyopt_compile_source` that has not
/// been freed. `name` must be null or a valid pointer to a NUL-terminated C string.
#[no_mangle]
pub unsafe extern "C" fn pyopt_get_fn_ptr(
    engine: *const CompiledEngine,
    name: *const c_char,
) -> *const c_void {
    match catch_unwind(AssertUnwindSafe(|| {
        if engine.is_null() || name.is_null() {
            set_last_error("null engine or function name");
            return ptr::null();
        }
        let fn_name = match CStr::from_ptr(name).to_str() {
            Ok(s) => s,
            Err(_) => {
                set_last_error("invalid UTF-8 function name");
                return ptr::null();
            }
        };
        match (*engine).get_fn_ptr(fn_name) {
            Some(ptr) => ptr as *const c_void,
            None => {
                set_last_error(&format!("function `{}` not found in compiled module", fn_name));
                ptr::null()
            }
        }
    })) {
        Ok(ptr) => ptr,
        Err(payload) => {
            set_last_error(&panic_payload_to_string(payload));
            ptr::null()
        }
    }
}

/// Frees a `CompiledEngine` and its JIT code memory.
///
/// # Safety
/// `engine` must be null or a valid pointer previously returned by `pyopt_compile_source`,
/// and must not be freed more than once or dereferenced after this call.
#[no_mangle]
pub unsafe extern "C" fn pyopt_engine_free(engine: *mut CompiledEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            drop(Box::from_raw(engine));
        }
    }));
}
