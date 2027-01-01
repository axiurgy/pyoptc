//! Minimal cross-platform native runtime helpers for pyoptc.
//! Preserves exact Python arithmetic semantics (floor division, Euclidean modulo)
//! and tracks thread-local runtime trap codes (OOB, ZeroDivisionError, OverflowError, ValueError).

use std::cell::Cell;

pub const RT_ERR_NONE: i32 = 0;
pub const RT_ERR_INDEX: i32 = 1;
pub const RT_ERR_ZERO_DIV: i32 = 2;
pub const RT_ERR_OVERFLOW: i32 = 3;
pub const RT_ERR_RANGE_STEP: i32 = 4;
pub const RT_ERR_RECURSION: i32 = 5;
pub const RT_ERR_VALUE: i32 = 6;

pub const MAX_CALL_DEPTH: u32 = 1000;

thread_local! {
    static RT_ERROR: Cell<i32> = const { Cell::new(RT_ERR_NONE) };
    static CALL_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// Record a thread-local runtime error code (first error wins until cleared).
#[no_mangle]
pub extern "C" fn pyopt_rt_set_error(code: i32) {
    RT_ERROR.with(|slot| {
        if slot.get() == RT_ERR_NONE {
            slot.set(code);
        }
    });
}

/// Read and clear the thread-local runtime error code.
#[no_mangle]
pub extern "C" fn pyopt_rt_take_error() -> i32 {
    RT_ERROR.with(|slot| slot.replace(RT_ERR_NONE))
}

/// Non-destructively check whether a thread-local runtime error is pending (1 = error, 0 = none).
#[no_mangle]
pub extern "C" fn pyopt_rt_has_error() -> i8 {
    RT_ERROR.with(|slot| if slot.get() != RT_ERR_NONE { 1 } else { 0 })
}

/// Clear any pending thread-local runtime error code and reset call depth for a new entry.
#[no_mangle]
pub extern "C" fn pyopt_rt_clear_error() {
    RT_ERROR.with(|slot| slot.set(RT_ERR_NONE));
    CALL_DEPTH.with(|slot| slot.set(0));
}

/// Increment native recursion depth before a compiled call.
/// Returns 1 and sets `RT_ERR_RECURSION` if `MAX_CALL_DEPTH` is exceeded; 0 otherwise.
#[no_mangle]
pub extern "C" fn pyopt_rt_enter_call() -> i8 {
    CALL_DEPTH.with(|slot| {
        let next = slot.get().saturating_add(1);
        if next > MAX_CALL_DEPTH {
            pyopt_rt_set_error(RT_ERR_RECURSION);
            1
        } else {
            slot.set(next);
            0
        }
    })
}

/// Decrement native recursion depth immediately after a compiled call returns.
#[no_mangle]
pub extern "C" fn pyopt_rt_leave_call() {
    CALL_DEPTH.with(|slot| {
        slot.set(slot.get().saturating_sub(1));
    });
}

/// Python-exact floor division for i64 (`a // b`).
/// Sets thread-local error code on division by zero or i64::MIN // -1 overflow.
#[no_mangle]
pub extern "C" fn pyopt_floordiv_i64(a: i64, b: i64) -> i64 {
    if b == 0 {
        pyopt_rt_set_error(RT_ERR_ZERO_DIV);
        return 0;
    }
    if a == i64::MIN && b == -1 {
        pyopt_rt_set_error(RT_ERR_OVERFLOW);
        return 0;
    }
    let q = a.wrapping_div(b);
    let r = a.wrapping_rem(b);
    if (r != 0) && ((r < 0) != (b < 0)) {
        q.wrapping_sub(1)
    } else {
        q
    }
}

/// Python-exact modulo for i64 (`a % b`), where result has the sign of `b`.
/// Sets thread-local error code on modulo by zero or i64::MIN % -1 overflow.
#[no_mangle]
pub extern "C" fn pyopt_mod_i64(a: i64, b: i64) -> i64 {
    if b == 0 {
        pyopt_rt_set_error(RT_ERR_ZERO_DIV);
        return 0;
    }
    if a == i64::MIN && b == -1 {
        pyopt_rt_set_error(RT_ERR_OVERFLOW);
        return 0;
    }
    let r = a.wrapping_rem(b);
    if (r != 0) && ((r < 0) != (b < 0)) {
        r.wrapping_add(b)
    } else {
        r
    }
}

/// Python-exact integer power for non-negative exponents (`base ** exp`).
/// Traps with `RT_ERR_ZERO_DIV` on `0 ** neg` and `RT_ERR_VALUE` on other negative exponents.
#[no_mangle]
pub extern "C" fn pyopt_pow_i64(mut base: i64, mut exp: i64) -> i64 {
    if exp < 0 {
        if base == 0 {
            pyopt_rt_set_error(RT_ERR_ZERO_DIV);
        } else {
            pyopt_rt_set_error(RT_ERR_VALUE);
        }
        return 0;
    }
    let mut acc: i64 = 1;
    while exp > 0 {
        if (exp & 1) != 0 {
            acc = acc.wrapping_mul(base);
        }
        exp >>= 1;
        if exp > 0 {
            base = base.wrapping_mul(base);
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_floordiv_and_mod_negative() {
        // Python: -7 // 2 == -4, -7 % 2 == 1
        assert_eq!(pyopt_floordiv_i64(-7, 2), -4);
        assert_eq!(pyopt_mod_i64(-7, 2), 1);
        // Python: 7 // -2 == -4, 7 % -2 == -1
        assert_eq!(pyopt_floordiv_i64(7, -2), -4);
        assert_eq!(pyopt_mod_i64(7, -2), -1);
        // Python: -7 // -2 == 3, -7 % -2 == -1
        assert_eq!(pyopt_floordiv_i64(-7, -2), 3);
        assert_eq!(pyopt_mod_i64(-7, -2), -1);
        // Python: -6 // 2 == -3, -6 % 2 == 0
        assert_eq!(pyopt_floordiv_i64(-6, 2), -3);
        assert_eq!(pyopt_mod_i64(-6, 2), 0);
    }

    #[test]
    fn python_pow_basic() {
        pyopt_rt_clear_error();
        assert_eq!(pyopt_pow_i64(2, 10), 1024);
        assert_eq!(pyopt_pow_i64(3, 0), 1);
        assert_eq!(pyopt_pow_i64(-2, 3), -8);
        assert_eq!(pyopt_rt_take_error(), RT_ERR_NONE);

        assert_eq!(pyopt_pow_i64(2, -1), 0);
        assert_eq!(pyopt_rt_take_error(), RT_ERR_VALUE);

        assert_eq!(pyopt_pow_i64(0, -1), 0);
        assert_eq!(pyopt_rt_take_error(), RT_ERR_ZERO_DIV);
    }
}
