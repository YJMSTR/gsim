"""Build the LLVM 23 task passes and compile individual GSIM-MT units."""

import os
from pathlib import Path
import re
import shlex
import subprocess


_PASSES = ("bitslice", "vsilent")
_UNIT = re.compile(r"(?:fork-)?(?:raw/raw|(?:normal|seed)/unit)[0-9]+")
_BODIES = re.compile(r"[A-Za-z_][A-Za-z_0-9]*(?:,[A-Za-z_][A-Za-z_0-9]*)*")


def _file(path: Path) -> Path:
    # Roots are canonical and all components below them are fixed or validated.
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"expected a regular file without symlinks: {path}")
    return path


def _new_file(path: Path) -> Path:
    if path.is_symlink() or path.exists():
        raise FileExistsError(path)
    return path


def _run(out: Path, args: list[str | Path], **metadata: str) -> subprocess.CompletedProcess[str]:
    # Do not inherit driver overrides, plugin options, or profiling settings.
    env = {"PATH": os.environ.get("PATH", os.defpath), "LC_ALL": "C",
           "HOME": str(out), "TMPDIR": str(out), **metadata}
    result = subprocess.run(args, cwd=out, env=env, capture_output=True, text=True, errors="replace")
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed ({result.returncode}) for {args[-1]}:\n"
                           f"{result.stdout}{result.stderr}")
    return result


def build_plugins(out: Path) -> None:
    """Build both pass libraries in a fresh output directory."""
    out = out.resolve(strict=True)
    sources = Path(__file__).resolve().parent / "passes"
    flags = shlex.split(_run(out, ["llvm-config-23", "--cxxflags"]).stdout)
    for name in _PASSES:
        # LLVM symbols are supplied by the loading compiler.
        _run(out, ["clang++-23", *flags, "-O3", "-fPIC", "-shared", sources / f"{name}.cpp",
                   "-o", _new_file(out / f"{name}.so")])


def _rename_seed(out: Path, primary: Path, target: Path, symbols: Path) -> None:
    sections = _run(out, ["llvm-readelf-23", "-SW", primary]).stdout
    names = re.findall(r"\]\s+(\.text\.phase_body_\S+)\s+PROGBITS", sections)
    if not names or any(not re.fullmatch(r"\.text\.phase_body_[A-Za-z0-9_.$]+", s) for s in names):
        raise ValueError(f"missing or invalid phase body sections in {primary}")
    changes = [f"--rename-section={s}={s.replace('.text.phase_body_', '.text.seed_body_')}"
               for s in names]
    _run(out, ["llvm-objcopy-23", f"--redefine-syms={symbols}", *changes, primary, target])
    primary.unlink()


def compile_unit(inputs: Path, out: Path, unit: dict) -> Path:
    """Compile one named bitcode unit; distinct units may be built concurrently."""
    name, bodies = unit["name"], unit["bodies"]
    if not isinstance(name, str) or not _UNIT.fullmatch(name):
        raise ValueError(f"invalid unit name: {name!r}")
    if not isinstance(bodies, str) or not _BODIES.fullmatch(bodies):
        raise ValueError(f"invalid body list for {name}")
    inputs = inputs.resolve(strict=True)
    out = out.resolve(strict=True)
    source = _file(inputs / "bitcode" / f"{name}.bc")
    lines = _file(inputs / "lineclasses.bin")
    plugins = [f"-fpass-plugin={_file(out / (p + '.so'))}" for p in _PASSES]
    target = out / "objects" / f"{name}.o"
    for directory in (out / "objects", target.parent):
        directory.mkdir(exist_ok=True)
        if directory.is_symlink():
            raise ValueError(f"unexpected output symlink: {directory}")
    # Only unsplit seed units share the normal phase-body symbol namespace.
    symbols = _file(inputs / "redefine-syms.map") if target.parent.name == "seed" else None
    primary = _new_file(target)
    if symbols is not None:
        primary = _new_file(target.with_suffix(".primary.o"))
    result = _run(out, ["clang++-23", "-march=native", "-O3", "-ffunction-sections",
                        *plugins, "-c", source, "-o", primary],
                  GSIM_MT_LINE_CLASSES=str(lines), GSIM_MT_BODIES=bodies)
    markers = [line for line in result.stderr.splitlines() if line.startswith("gsim-mt: ")]
    if markers != [f"gsim-mt: {p} complete" for p in _PASSES]:
        raise RuntimeError(f"unexpected LLVM pass sequence for {name}:\n{result.stderr}")
    if symbols is not None:
        _rename_seed(out, primary, target, symbols)
    return target
