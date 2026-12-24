"""GPU helpers: GLSL #include preprocessor, hot-reloading programs, GPU timers."""
from __future__ import annotations

import re
import time
from pathlib import Path

import moderngl

SHADER_DIR = Path(__file__).resolve().parent.parent / "shaders"
_INCLUDE_RE = re.compile(r'^\s*#include\s+"([^"]+)"\s*$', re.M)


def preprocess(path: Path, defines: dict | None = None, _seen: set | None = None,
               _deps: set | None = None) -> str:
    """Resolve `#include "file"` (relative to shaders/) recursively, once per file."""
    _seen = set() if _seen is None else _seen
    if _deps is not None:
        _deps.add(path)
    src = path.read_text()

    def repl(m):
        inc = (SHADER_DIR / m.group(1)).resolve()
        if inc in _seen:
            return ""
        _seen.add(inc)
        return f"// ---- begin {m.group(1)}\n{preprocess(inc, None, _seen, _deps)}\n// ---- end {m.group(1)}\n"

    src = _INCLUDE_RE.sub(repl, src)
    if defines:
        lines = src.split("\n", 1)  # keep #version first
        block = "".join(f"#define {k} {v}\n" for k, v in defines.items())
        src = lines[0] + "\n" + block + (lines[1] if len(lines) > 1 else "")
    return src


class Program:
    """A shader program that recompiles when any of its source files change.

    On a compile error the previous working program is kept and the error is stored
    in `.error` (shown in the debug UI and printed once).
    """

    def __init__(self, ctx: moderngl.Context, *, vertex=None, fragment=None, compute=None,
                 defines=None):
        self.ctx = ctx
        self.files = {"vertex": vertex, "fragment": fragment, "compute": compute}
        self.defines = defines or {}
        self.prog = None
        self.error = None
        self._deps: set[Path] = set()
        self._mtimes: dict[Path, float] = {}
        self._last_check = 0.0
        self.version = 0
        self._build(raise_on_error=True)

    def _build(self, raise_on_error=False):
        deps: set[Path] = set()
        srcs = {k: preprocess(SHADER_DIR / v, self.defines, _deps=deps)
                for k, v in self.files.items() if v}
        try:
            if "compute" in srcs:
                prog = self.ctx.compute_shader(srcs["compute"])
            else:
                prog = self.ctx.program(vertex_shader=srcs["vertex"],
                                        fragment_shader=srcs["fragment"])
        except Exception as exc:  # moderngl.Error
            self.error = str(exc)
            print(f"[shader] compile error in {list(self.files.values())}:\n{exc}")
            if raise_on_error:
                raise
            return False
        finally:
            self._deps = deps
            self._mtimes = {p: p.stat().st_mtime for p in deps}
        if self.prog is not None:
            self.prog.release()
        self.prog = prog
        self.error = None
        self.version += 1
        return True

    def poll_reload(self, interval=0.25) -> bool:
        now = time.monotonic()
        if now - self._last_check < interval:
            return False
        self._last_check = now
        try:
            changed = any(p.stat().st_mtime != m for p, m in self._mtimes.items())
        except FileNotFoundError:
            return False
        if changed:
            ok = self._build()
            if ok:
                print(f"[shader] reloaded {[v for v in self.files.values() if v]}")
            return ok
        return False

    def __getitem__(self, key):
        return self.prog[key]

    def set(self, key, value):
        """Set a uniform if the compiler kept it (unused uniforms are optimised out)."""
        u = self.prog.get(key, None)
        if u is not None:
            if hasattr(value, "to_bytes") and not isinstance(value, int):  # pyglm types
                u.write(value.to_bytes())
            else:
                u.value = value


class GpuTimers:
    """Named GPU timer queries. Values are smoothed milliseconds."""

    def __init__(self, ctx: moderngl.Context):
        self.ctx = ctx
        self.queries: dict[str, moderngl.Query] = {}
        self.ms: dict[str, float] = {}

    def scope(self, name: str):
        q = self.queries.get(name)
        if q is None:
            q = self.queries[name] = self.ctx.query(time=True)
        return _TimerScope(self, name, q)


class _TimerScope:
    def __init__(self, timers, name, q):
        self.t, self.name, self.q = timers, name, q

    def __enter__(self):
        self.q.__enter__()
        return self

    def __exit__(self, *exc):
        self.q.__exit__(*exc)
        ms = self.q.elapsed / 1e6
        prev = self.t.ms.get(self.name, ms)
        self.t.ms[self.name] = prev * 0.9 + ms * 0.1
