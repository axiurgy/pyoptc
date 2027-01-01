"""Zero-edit auto-compilation runner and opt-in import hook for pyoptc."""

from __future__ import annotations

import ast
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Callable

import pyoptc

_HOOK_LOCK = threading.Lock()
_HOOK_INSTALLED = False
_WARNED_I64 = False
_IN_FINDER = threading.local()


def _warn_i64_once() -> None:
    global _WARNED_I64
    if _WARNED_I64 or os.environ.get("PYOPTC_NO_WARN") == "1":
        return
    with _HOOK_LOCK:
        if not _WARNED_I64:
            _WARNED_I64 = True
            warnings.warn(
                "pyoptc auto-mode compiles typed `int` as native 64-bit i64 "
                "(no arbitrary-precision BigInt promotion; set PYOPTC_NO_WARN=1 to silence)",
                RuntimeWarning,
                stacklevel=3,
            )


def _is_worth_compiling_ast(fn_node: ast.FunctionDef) -> bool:
    """Only auto-compile functions containing loops or recursive calls to avoid FFI overhead."""
    for node in ast.walk(fn_node):
        if isinstance(node, (ast.For, ast.While)):
            return True
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == fn_node.name:
                return True
    return False


def _try_compile(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile `fn` if eligible and valid in v1; silently fall back to Python otherwise."""
    try:
        src = pyoptc._extract_clean_source(fn)
        tree = ast.parse(src)
        if not tree.body or not isinstance(tree.body[0], ast.FunctionDef):
            return fn
        if not _is_worth_compiling_ast(tree.body[0]):
            return fn
        compiled = pyoptc.compile(fn)
        _warn_i64_once()
        return compiled
    except Exception:
        return fn


def _is_user_module_path(origin: str | None) -> bool:
    if not origin or origin in ("built-in", "frozen"):
        return False
    if not origin.endswith(".py"):
        return False
    norm = os.path.abspath(origin).replace("\\", "/")
    if "/site-packages/" in norm or "/dist-packages/" in norm:
        return False
    stdlib_prefixes = (
        os.path.abspath(sys.prefix).replace("\\", "/") + "/lib",
        os.path.abspath(sys.base_prefix).replace("\\", "/") + "/lib",
    )
    for pref in stdlib_prefixes:
        if norm.startswith(pref):
            return False
    return True


def optimize_module_dict(ns: dict[str, Any], mod_name: str | None = None) -> int:
    """Auto-compile eligible top-level functions in `ns` in place. Returns count compiled."""
    target_mod = mod_name or ns.get("__name__")
    compiled_count = 0
    for name, obj in list(ns.items()):
        if name.startswith("__") or not callable(obj) or isinstance(obj, type):
            continue
        if isinstance(obj, pyoptc.CompiledFunction):
            continue
        if getattr(obj, "__module__", None) != target_mod:
            continue
        if not hasattr(obj, "__code__"):
            continue
        wrapped = _try_compile(obj)
        if wrapped is not obj:
            ns[name] = wrapped
            compiled_count += 1
    return compiled_count


class _PyOptcAutoLoader(importlib.abc.Loader):
    def __init__(self, inner: importlib.abc.Loader) -> None:
        self._inner = inner

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> Any:
        if hasattr(self._inner, "create_module"):
            return self._inner.create_module(spec)
        return None

    def exec_module(self, module: Any) -> None:
        if hasattr(self._inner, "exec_module"):
            self._inner.exec_module(module)
        optimize_module_dict(module.__dict__, module.__name__)


class _PyOptcAutoFinder(importlib.abc.MetaPathFinder):
    def find_spec(
        self,
        fullname: str,
        path: Any = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if getattr(_IN_FINDER, "active", False):
            return None
        if fullname == "pyoptc" or fullname.startswith("pyoptc."):
            return None
        if fullname in sys.stdlib_module_names:
            return None

        _IN_FINDER.active = True
        try:
            spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        finally:
            _IN_FINDER.active = False

        if spec is None or spec.loader is None:
            return spec
        if not _is_user_module_path(spec.origin):
            return spec
        if not isinstance(spec.loader, _PyOptcAutoLoader):
            spec.loader = _PyOptcAutoLoader(spec.loader)
        return spec


def install_import_hook() -> bool:
    """Install the pyoptc auto-compile MetaPathFinder once (idempotent)."""
    global _HOOK_INSTALLED
    with _HOOK_LOCK:
        if _HOOK_INSTALLED:
            return False
        sys.meta_path.insert(0, _PyOptcAutoFinder())
        _HOOK_INSTALLED = True
        return True


def run_script(script_path: str, script_args: list[str] | None = None) -> None:
    """Execute a Python script as __main__, auto-compiling eligible functions in it and its imports."""
    resolved = Path(script_path).resolve(strict=True)
    install_import_hook()

    source = resolved.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(resolved))

    # Inject `@__pyoptc_auto_compile` onto eligible top-level functions so they are
    # compiled before `if __name__ == "__main__":` executes, preserving line numbers.
    helper_name = "__pyoptc_auto_compile"
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and _is_worth_compiling_ast(node):
            dec = ast.Name(id=helper_name, ctx=ast.Load())
            dec.lineno = node.lineno
            dec.col_offset = node.col_offset
            node.decorator_list.append(dec)
    ast.fix_missing_locations(tree)

    code = compile(tree, str(resolved), "exec")
    script_dir = str(resolved.parent)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    sys.argv = [str(resolved), *(script_args or [])]

    ns: dict[str, Any] = {
        "__name__": "__main__",
        "__file__": str(resolved),
        "__package__": None,
        "__cached__": None,
        helper_name: _try_compile,
    }
    exec(code, ns, ns)  # noqa: S102 - intentional execution of user-specified script
