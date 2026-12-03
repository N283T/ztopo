"""Hatch build hook: compile the ztopo shared library with Zig and ship it in the package."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class ZigBuildHook(BuildHookInterface):
    """Runs ``zig build -Doptimize=ReleaseFast`` and copies libztopo into pyztopo/."""

    PLUGIN_NAME = "zig-build"

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        """Build the shared library and add it to the wheel."""
        build_data["infer_tag"] = True
        build_data["pure_python"] = False

        python_dir = Path(self.root)
        root_dir = self._project_root(python_dir)
        package_dir = python_dir / "pyztopo"

        if sys.platform == "darwin":
            lib_name = "libztopo.dylib"
            lib_src = root_dir / "zig-out" / "lib" / lib_name
        elif sys.platform == "win32":
            lib_name = "ztopo.dll"
            lib_src = root_dir / "zig-out" / "bin" / lib_name
        else:
            lib_name = "libztopo.so"
            lib_src = root_dir / "zig-out" / "lib" / lib_name

        # Zig's cache makes this cheap when nothing changed, and it keeps the
        # library in step with the sources.
        self._build_zig(root_dir)
        if not lib_src.exists():
            msg = f"Zig build artifact not found: {lib_src}"
            raise FileNotFoundError(msg)

        lib_dst = package_dir / lib_name
        try:
            shutil.copy2(lib_src, lib_dst)
        except OSError as e:
            msg = f"Failed to copy the shared library from {lib_src} to {lib_dst}"
            raise RuntimeError(msg) from e

        force_include = build_data.setdefault("force_include", {})
        force_include[str(lib_dst)] = f"pyztopo/{lib_name}"

    def _project_root(self, python_dir: Path) -> Path:
        """Locate build.zig for both checkout (python/..) and sdist (python/) layouts."""
        for candidate in (python_dir, python_dir.parent):
            if (candidate / "build.zig").exists():
                return candidate
        msg = f"Could not locate build.zig under {python_dir} or its parent"
        raise FileNotFoundError(msg)

    def _find_zig(self) -> list[str]:
        """The Zig compiler command: ``zig`` on PATH, or the ``ziglang`` package."""
        if shutil.which("zig"):
            return ["zig"]
        try:
            subprocess.run(
                [sys.executable, "-m", "ziglang", "version"],
                capture_output=True,
                check=True,
                timeout=10,
            )
        except (subprocess.CalledProcessError, FileNotFoundError, subprocess.TimeoutExpired):
            return []
        return [sys.executable, "-m", "ziglang"]

    def _build_zig(self, root_dir: Path) -> None:
        self.app.display_info("Building the ztopo shared library with Zig...")
        zig_cmd = self._find_zig()
        if not zig_cmd:
            msg = (
                "Zig compiler not found. Install Zig 0.17.1 from "
                "https://ziglang.org/download/ and put it on PATH."
            )
            raise RuntimeError(msg)
        try:
            subprocess.run(
                [*zig_cmd, "build", "-Doptimize=ReleaseFast"],
                cwd=root_dir,
                check=True,
                capture_output=True,
                text=True,
                timeout=900,
            )
        except subprocess.CalledProcessError as e:
            msg = f"Zig build failed:\n{e.stderr}"
            self.app.display_error(msg)
            raise RuntimeError(msg) from e
        except subprocess.TimeoutExpired as e:
            msg = "Zig build timed out; build manually with 'zig build -Doptimize=ReleaseFast'"
            raise RuntimeError(msg) from e
        self.app.display_success("Zig build finished")
