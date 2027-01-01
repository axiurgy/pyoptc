"""Setuptools build hook that compiles and bundles the pyoptc Rust cdylib into wheels."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:  # pragma: no cover - older setuptools fallback
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


ROOT = Path(__file__).resolve().parent


def _native_lib_name() -> str:
    system = platform.system()
    if system == "Windows":
        return "pyoptc_compiler.dll"
    if system == "Darwin":
        return "libpyoptc_compiler.dylib"
    return "libpyoptc_compiler.so"


class BuildPyWithNative(_build_py):
    def run(self) -> None:
        super().run()
        lib_name = _native_lib_name()
        prebuilt = os.environ.get("PYOPTC_PREBUILT_LIB")
        if prebuilt:
            src_lib = Path(prebuilt).resolve()
        else:
            src_lib = ROOT / "target" / "release" / lib_name
            if os.environ.get("PYOPTC_SKIP_CARGO_BUILD") != "1" or not src_lib.is_file():
                subprocess.run(
                    ["cargo", "build", "--release", "-p", "pyoptc-compiler"],
                    cwd=str(ROOT),
                    check=True,
                )

        if not src_lib.is_file():
            raise FileNotFoundError(f"Expected compiled native library at: {src_lib}")

        dest_dir = Path(self.build_lib) / "pyoptc"
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_lib, dest_dir / lib_name)

        pth_path = Path(self.build_lib) / "pyoptc_auto.pth"
        pth_path.write_text(
            'import os; os.environ.get("PYOPTC_AUTO") == "1" and __import__("pyoptc.auto").auto.install_import_hook()\n',
            encoding="utf-8",
        )


class AbiAgnosticBdistWheel(_bdist_wheel):
    def finalize_options(self) -> None:
        super().finalize_options()
        # The bundled cdylib uses ctypes C ABI (no Python.h dependency), so it is
        # platform-specific but compatible across CPython 3.9 - 3.14+.
        self.root_is_pure = False

    def get_tag(self) -> tuple[str, str, str]:
        _, _, plat = super().get_tag()
        plat = os.environ.get("PYOPTC_WHEEL_PLAT") or plat
        return ("py3", "none", plat)


class BinaryDistribution(Distribution):
    """Force platlib wheel layout so auditwheel accepts the bundled native cdylib."""

    def has_ext_modules(self) -> bool:
        return True


setup(
    distclass=BinaryDistribution,
    cmdclass={
        "build_py": BuildPyWithNative,
        "bdist_wheel": AbiAgnosticBdistWheel,
    },
)
