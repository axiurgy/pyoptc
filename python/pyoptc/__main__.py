"""CLI entry point for `python -m pyoptc <script.py> [args...]`."""

from __future__ import annotations

import sys
from pathlib import Path

import pyoptc
from pyoptc.auto import run_script


def _print_help(stream) -> None:
    print(
        """pyoptc - Python Optimizing Compiler (v0.1.0)
Compile typed Python hot paths to native machine code via Rust + Cranelift.

Usage:
  python -m pyoptc <script.py> [args...]   Run script & auto-compile imported modules
  python -m pyoptc --check <file.py>       Validate static-subset compatibility
  python -m pyoptc -h | --help             Show this help message

Zero-edit project acceleration:
  python -m pyoptc main.py                 Compiles main.py + all imported user modules
  pyoptc-run main.py                       Same runner via installed console script
  PYOPTC_AUTO=1 python main.py             Opt-in .pth hook for imported user modules

In-code options:
  Top of main.py:   import pyoptc.auto; pyoptc.auto.install_import_hook()
  Strict decorator: import pyoptc; @pyoptc.compile

Supported v1 types: int, float, bool, None, list[int], list[float], NumPy, array.array""",
        file=stream,
    )


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        _print_help(sys.stderr)
        return 2
    if args[0] in ("-h", "--help"):
        _print_help(sys.stdout)
        return 0

    if args[0] == "--check":
        if len(args) < 2:
            _print_help(sys.stderr)
            return 2
        src = Path(args[1]).read_text(encoding="utf-8")
        try:
            pyoptc.check(src)
        except pyoptc.PyOptcError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(f"OK: {args[1]} verified for native compilation.")
        return 0

    run_script(args[0], args[1:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
