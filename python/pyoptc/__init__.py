"""pyoptc - Python Optimizing Compiler.

Cross-platform Rust + Cranelift native compilation layer for the Python ecosystem.
Works on Linux (.so), Windows (.dll), and macOS (.dylib) across Python 3.9-3.14+
via C ABI (`ctypes.CFUNCTYPE`), releasing the CPython GIL automatically and
passing contiguous NumPy / array.array buffers zero-copy into native code.
"""

from __future__ import annotations

import array
import ast
import ctypes
import inspect
import numbers
import operator
import os
import platform
import textwrap
import threading
from pathlib import Path
from typing import Any, Callable, get_args, get_origin, get_type_hints

_I64_MIN = -(1 << 63)
_I64_MAX = (1 << 63) - 1

_RT_ERR_INDEX = 1
_RT_ERR_ZERO_DIV = 2
_RT_ERR_OVERFLOW = 3
_RT_ERR_RANGE_STEP = 4
_RT_ERR_RECURSION = 5
_RT_ERR_VALUE = 6

_READONLY_BUILTINS = frozenset({"len", "abs", "min", "max", "int", "float", "range"})


class PyOptcError(RuntimeError):
    """Raised when a Python function fails static-subset validation or compilation."""


def _lib_filenames() -> list[str]:
    system = platform.system()
    if system == "Windows":
        return ["pyoptc_compiler.dll", "libpyoptc_compiler.dll"]
    if system == "Darwin":
        return ["libpyoptc_compiler.dylib"]
    return ["libpyoptc_compiler.so"]


def _find_native_library() -> Path:
    env_path = os.environ.get("PYOPTC_LIB_PATH") or os.environ.get("PYOPT_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"PYOPTC_LIB_PATH does not exist: {p}")

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    search_dirs = [
        here,
        repo_root / "target" / "release",
        repo_root / "target" / "debug",
    ]
    names = _lib_filenames()
    for directory in search_dirs:
        for name in names:
            candidate = directory / name
            if candidate.is_file():
                return candidate

    searched = ", ".join(str(d) for d in search_dirs)
    raise FileNotFoundError(
        f"Could not locate pyoptc native library ({names}) in: {searched}. "
        "Run `cargo build --release --workspace` first."
    )


class _NativeBackend:
    def __init__(self) -> None:
        lib_path = _find_native_library()
        self.lib_path = lib_path
        self.lib = ctypes.CDLL(str(lib_path))

        self.lib.pyopt_last_error.argtypes = []
        self.lib.pyopt_last_error.restype = ctypes.c_char_p

        self.lib.pyopt_compile_source.argtypes = [ctypes.c_char_p]
        self.lib.pyopt_compile_source.restype = ctypes.c_void_p

        self.lib.pyopt_check_source.argtypes = [ctypes.c_char_p]
        self.lib.pyopt_check_source.restype = ctypes.c_int32

        self.lib.pyopt_get_fn_ptr.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        self.lib.pyopt_get_fn_ptr.restype = ctypes.c_void_p

        self.lib.pyopt_engine_free.argtypes = [ctypes.c_void_p]
        self.lib.pyopt_engine_free.restype = None

        self.lib.pyopt_take_rt_error.argtypes = []
        self.lib.pyopt_take_rt_error.restype = ctypes.c_int32

        self.lib.pyopt_clear_rt_error.argtypes = []
        self.lib.pyopt_clear_rt_error.restype = None

    def last_error(self) -> str:
        raw = self.lib.pyopt_last_error()
        return raw.decode("utf-8", errors="replace") if raw else "unknown error"


_BACKEND: _NativeBackend | None = None


def _get_backend() -> _NativeBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _NativeBackend()
    return _BACKEND


def _extract_clean_source(fn: Callable[..., Any]) -> str:
    src = textwrap.dedent(inspect.getsource(fn))
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return "\n".join(lines[node.lineno - 1 :]) + "\n"
    except SyntaxError:
        pass
    idx = 0
    while idx < len(lines) and lines[idx].lstrip().startswith("@"):
        idx += 1
    return "\n".join(lines[idx:]) + "\n"


def _classify_annotation(ann: Any) -> str:
    if ann is inspect.Parameter.empty or ann is int:
        return "i64"
    if ann is float:
        return "f64"
    if ann is bool:
        return "bool"
    if ann is None or ann is type(None):
        return "void"
    origin = get_origin(ann)
    args = get_args(ann)
    if origin is list and len(args) == 1:
        if args[0] is int:
            return "buf_i64"
        if args[0] is float:
            return "buf_f64"
    raise PyOptcError(
        f"Unsupported annotation `{ann}` in v1; use int, float, bool, None, list[int], or list[float]"
    )


def _detect_mutated_params(src: str) -> set[str]:
    """Return parameter names written via subscript assignment/augassign or forwarded as call args."""
    mutated: set[str] = set()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return mutated
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name):
                    mutated.add(target.value.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                mutated.add(node.target.value.id)
        elif isinstance(node, ast.Call):
            callee = node.func.id if isinstance(node.func, ast.Name) else ""
            if callee not in _READONLY_BUILTINS:
                for arg in node.args:
                    if isinstance(arg, ast.Name):
                        mutated.add(arg.id)
    return mutated


def _check_i64_range(val: Any) -> int:
    iv = operator.index(val)
    if iv < _I64_MIN or iv > _I64_MAX:
        raise OverflowError(f"integer value {iv} is out of signed 64-bit range")
    return iv


def _check_f64(val: Any) -> float:
    if not isinstance(val, numbers.Real):
        raise TypeError(f"expected float or int, got {type(val).__name__}")
    return float(val)


def _is_exact_numpy_ndarray(obj: Any) -> bool:
    """Return True only for a genuine C-backed numpy.ndarray (rejects duck-typed/subclass spoofs)."""
    cls = type(obj)
    if cls.__module__.split(".", 1)[0] != "numpy":
        return False
    import numpy as np

    return cls is np.ndarray


def _marshal_buffer_i64(obj: Any, writable: bool) -> tuple[Any, int, Any, memoryview | None]:
    """Return (c_int64_p, length, keepalive, memview_lock) with PEP 3118 locking & write checks."""
    if _is_exact_numpy_ndarray(obj):
        import numpy as np

        if writable:
            if not obj.flags.writeable:
                raise ValueError(
                    "cannot pass read-only NumPy array to mutating pyoptc buffer parameter"
                )
            if obj.dtype != np.int64:
                raise TypeError(
                    f"mutating pyoptc int64 buffer parameter requires dtype int64, got {obj.dtype}"
                )
            if not obj.flags.c_contiguous:
                raise ValueError(
                    "mutating pyoptc buffer parameter requires a C-contiguous NumPy array"
                )
            arr = obj
        else:
            arr = np.ascontiguousarray(obj, dtype=np.int64)
        mv = memoryview(arr)
        ptr = ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_int64))
        return ptr, int(arr.size), arr, mv
    if type(obj) is array.array and obj.typecode == "q":
        mv = memoryview(obj)
        if writable and mv.readonly:
            mv.release()
            raise ValueError("cannot pass read-only array buffer to mutating pyoptc parameter")
        addr, count = obj.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctypes.c_int64)), count, obj, mv
    checked = [_check_i64_range(x) for x in obj]
    buf = (ctypes.c_int64 * len(checked))(*checked)
    return buf, len(checked), buf, None


def _marshal_buffer_f64(obj: Any, writable: bool) -> tuple[Any, int, Any, memoryview | None]:
    """Return (c_double_p, length, keepalive, memview_lock) with PEP 3118 locking & write checks."""
    if _is_exact_numpy_ndarray(obj):
        import numpy as np

        if writable:
            if not obj.flags.writeable:
                raise ValueError(
                    "cannot pass read-only NumPy array to mutating pyoptc buffer parameter"
                )
            if obj.dtype != np.float64:
                raise TypeError(
                    f"mutating pyoptc float64 buffer parameter requires dtype float64, got {obj.dtype}"
                )
            if not obj.flags.c_contiguous:
                raise ValueError(
                    "mutating pyoptc buffer parameter requires a C-contiguous NumPy array"
                )
            arr = obj
        else:
            arr = np.ascontiguousarray(obj, dtype=np.float64)
        mv = memoryview(arr)
        ptr = ctypes.cast(arr.ctypes.data, ctypes.POINTER(ctypes.c_double))
        return ptr, int(arr.size), arr, mv
    if type(obj) is array.array and obj.typecode == "d":
        mv = memoryview(obj)
        if writable and mv.readonly:
            mv.release()
            raise ValueError("cannot pass read-only array buffer to mutating pyoptc parameter")
        addr, count = obj.buffer_info()
        return ctypes.cast(addr, ctypes.POINTER(ctypes.c_double)), count, obj, mv
    buf = (ctypes.c_double * len(obj))(*obj)
    return buf, len(obj), buf, None


class CompiledFunction:
    """Callable wrapper around a Cranelift-compiled native Python function."""

    def __init__(
        self,
        fn: Callable[..., Any],
        engine_ptr: int,
        cfunc: Any,
        param_kinds: list[str],
        param_writable: list[bool],
        ret_kind: str,
        backend: _NativeBackend,
    ) -> None:
        self.__name__ = fn.__name__
        self.__doc__ = fn.__doc__
        self._py_fn = fn
        self._engine_ptr = engine_ptr
        self._cfunc = cfunc
        self._param_kinds = param_kinds
        self._param_writable = param_writable
        self._ret_kind = ret_kind
        self._backend = backend
        self._state_lock = threading.Lock()
        self._active_calls = 0
        self._closed = False

    def __call__(self, *args: Any) -> Any:
        if len(args) != len(self._param_kinds):
            raise TypeError(
                f"{self.__name__}() takes {len(self._param_kinds)} positional argument(s) "
                f"but {len(args)} were given"
            )
        c_args: list[Any] = []
        keepalive: list[Any] = []
        views: list[memoryview] = []
        list_writebacks: list[tuple[list[Any], Any]] = []
        effective_writable: dict[tuple[int, str], bool] = {}
        for arg, kind, writable in zip(args, self._param_kinds, self._param_writable):
            if kind in ("buf_i64", "buf_f64"):
                key = (id(arg), kind)
                effective_writable[key] = effective_writable.get(key, False) or writable

        marshaled_buffers: dict[tuple[int, str], tuple[Any, int]] = {}
        with self._state_lock:
            if self._closed or not self._engine_ptr:
                raise PyOptcError(f"compiled function `{self.__name__}` has been closed")
            self._active_calls += 1
        try:
            for arg, kind, _writable in zip(args, self._param_kinds, self._param_writable):
                if kind == "i64":
                    c_args.append(_check_i64_range(arg))
                elif kind == "f64":
                    c_args.append(_check_f64(arg))
                elif kind == "bool":
                    c_args.append(1 if arg else 0)
                elif kind in ("buf_i64", "buf_f64"):
                    key = (id(arg), kind)
                    cached = marshaled_buffers.get(key)
                    if cached is not None:
                        ptr, length = cached
                    else:
                        is_writable = effective_writable[key]
                        if kind == "buf_i64":
                            ptr, length, owner, mv = _marshal_buffer_i64(arg, is_writable)
                        else:
                            ptr, length, owner, mv = _marshal_buffer_f64(arg, is_writable)
                        marshaled_buffers[key] = (ptr, length)
                        keepalive.append(owner)
                        if mv is not None:
                            views.append(mv)
                        elif is_writable and isinstance(arg, list):
                            list_writebacks.append((arg, owner))
                    c_args.append(ptr)
                    c_args.append(length)
                else:
                    raise PyOptcError(f"Unsupported parameter kind: {kind}")

            self._backend.lib.pyopt_clear_rt_error()
            res = self._cfunc(*c_args)
            err_code = self._backend.lib.pyopt_take_rt_error()
            if err_code == 0 and list_writebacks:
                for orig_list, c_buf in list_writebacks:
                    orig_list[:] = [c_buf[i] for i in range(len(c_buf))]
        finally:
            for mv in views:
                mv.release()
            _ = keepalive
            ptr_to_free = 0
            with self._state_lock:
                self._active_calls -= 1
                if self._closed and self._active_calls == 0 and self._engine_ptr:
                    ptr_to_free = self._engine_ptr
                    self._engine_ptr = 0
            if ptr_to_free:
                self._backend.lib.pyopt_engine_free(ptr_to_free)

        if err_code != 0:
            if err_code == _RT_ERR_INDEX:
                raise IndexError("buffer index out of range")
            if err_code == _RT_ERR_ZERO_DIV:
                raise ZeroDivisionError("integer division or modulo by zero")
            if err_code == _RT_ERR_OVERFLOW:
                raise OverflowError("integer overflow (result out of 64-bit signed range)")
            if err_code == _RT_ERR_RANGE_STEP:
                raise ValueError("range() arg 3 must not be zero")
            if err_code == _RT_ERR_RECURSION:
                raise RecursionError("maximum recursion depth exceeded")
            if err_code == _RT_ERR_VALUE:
                raise ValueError("invalid value for native operation")
            raise PyOptcError(f"native runtime trap code {err_code}")

        if self._ret_kind == "bool":
            return bool(res)
        return res

    def close(self) -> None:
        """Release the underlying JIT engine once no native call is in flight."""
        lock = getattr(self, "_state_lock", None)
        backend = getattr(self, "_backend", None)
        if lock is None or backend is None:
            return
        ptr_to_free = 0
        with lock:
            self._closed = True
            if self._active_calls == 0 and self._engine_ptr:
                ptr_to_free = self._engine_ptr
                self._engine_ptr = 0
        if ptr_to_free:
            try:
                backend.lib.pyopt_engine_free(ptr_to_free)
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()


def check(source_or_fn: str | Callable[..., Any]) -> None:
    """Validate Python source or function against the pyoptc v1 static subset."""
    src = source_or_fn if isinstance(source_or_fn, str) else _extract_clean_source(source_or_fn)
    backend = _get_backend()
    rc = backend.lib.pyopt_check_source(src.encode("utf-8"))
    if rc != 0:
        raise PyOptcError(backend.last_error())


def compile(fn: Callable[..., Any]) -> CompiledFunction:
    """Decorator: compile a typed Python function to native CPU machine code via Cranelift."""
    backend = _get_backend()
    src = _extract_clean_source(fn)

    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = getattr(fn, "__annotations__", {})

    sig = inspect.signature(fn)
    mutated_params = _detect_mutated_params(src)
    param_kinds: list[str] = []
    param_writable: list[bool] = []
    for name, p in sig.parameters.items():
        if p.kind != inspect.Parameter.POSITIONAL_OR_KEYWORD:
            raise PyOptcError(
                f"Parameter `{name}` in `{fn.__name__}` uses unsupported kind `{p.kind.name}`; "
                "v1 only supports standard positional parameters"
            )
        if p.default is not inspect.Parameter.empty:
            raise PyOptcError(
                f"Parameter `{name}` in `{fn.__name__}` has a default value; "
                "default arguments are not supported in v1"
            )
        kind = _classify_annotation(hints.get(name, p.annotation))
        if kind == "void":
            raise PyOptcError(
                f"Parameter `{name}` in `{fn.__name__}` cannot be annotated as None"
            )
        param_kinds.append(kind)
        param_writable.append(name in mutated_params)
    ret_kind = _classify_annotation(hints.get("return", sig.return_annotation))
    if ret_kind in ("buf_i64", "buf_f64"):
        raise PyOptcError(
            f"Function `{fn.__name__}` cannot return buffer type `{ret_kind}`; "
            "mutate an input buffer in place in v1"
        )

    engine_ptr = backend.lib.pyopt_compile_source(src.encode("utf-8"))
    if not engine_ptr:
        raise PyOptcError(backend.last_error())

    try:
        fn_ptr = backend.lib.pyopt_get_fn_ptr(engine_ptr, fn.__name__.encode("utf-8"))
        if not fn_ptr:
            raise PyOptcError(backend.last_error())

        ctype_map = {
            "i64": ctypes.c_int64,
            "f64": ctypes.c_double,
            "bool": ctypes.c_int8,
            "void": None,
        }
        c_argtypes: list[Any] = []
        for k in param_kinds:
            if k == "buf_i64":
                c_argtypes.extend([ctypes.POINTER(ctypes.c_int64), ctypes.c_int64])
            elif k == "buf_f64":
                c_argtypes.extend([ctypes.POINTER(ctypes.c_double), ctypes.c_int64])
            else:
                c_argtypes.append(ctype_map[k])

        c_restype = ctype_map[ret_kind]
        cfunc = ctypes.CFUNCTYPE(c_restype, *c_argtypes)(fn_ptr)
    except Exception:
        backend.lib.pyopt_engine_free(engine_ptr)
        raise

    return CompiledFunction(
        fn=fn,
        engine_ptr=engine_ptr,
        cfunc=cfunc,
        param_kinds=param_kinds,
        param_writable=param_writable,
        ret_kind=ret_kind,
        backend=backend,
    )


__all__ = ["compile", "check", "CompiledFunction", "PyOptcError"]
