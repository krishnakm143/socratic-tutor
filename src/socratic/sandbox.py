"""Restricted execution of small learner-submitted Python snippets.

Defence in depth, three layers:

1. Static AST policy: no imports, no class definitions, no dunder names or
   attributes, and no access to introspection / I/O builtins (eval, exec, open,
   getattr, ...). Rejected before anything runs.
2. Isolated subprocess: ``python -I -S`` (no site-packages, no env vars, no cwd
   on sys.path) with a whitelisted ``__builtins__`` dict, CPU-time, memory and
   file-size rlimits (POSIX), and a wall-clock timeout.
3. Output contract: the child reports a single JSON line; stdout produced by
   the learner's code is captured separately and truncated.

This is appropriate for a tutoring product's grading of short exercises. It is
NOT a security boundary for hostile multi-tenant code; production deployments
should additionally run the worker inside gVisor / nsjail / Firecracker.
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass, field

MAX_CODE_CHARS = 4000
DEFAULT_TIMEOUT_S = 2.0

BANNED_NAMES = frozenset(
    {
        "eval", "exec", "compile", "open", "input", "__import__", "globals", "locals",
        "vars", "getattr", "setattr", "delattr", "hasattr", "dir", "help", "breakpoint",
        "exit", "quit", "memoryview", "type", "object", "super", "classmethod",
        "staticmethod", "property",
    }
)

_CHILD = r"""
import io, json, sys
try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
except Exception:
    pass
payload = json.loads(sys.stdin.read())
import builtins as _b
SAFE = {n: getattr(_b, n) for n in (
    'abs','all','any','bool','chr','dict','divmod','enumerate','filter','float','frozenset',
    'int','isinstance','iter','len','list','map','max','min','next','ord','pow','print',
    'range','repr','reversed','round','set','sorted','str','sum','tuple','zip','callable',
    'Exception','ValueError','TypeError','KeyError','IndexError','ZeroDivisionError',
    'StopIteration','ArithmeticError','RuntimeError','True','False','None')}
real_stdout = sys.stdout
buf = io.StringIO()
sys.stdout = buf
result = {"ok": True, "error": None, "tests": []}
ns = {"__builtins__": SAFE, "__name__": "learner"}
try:
    exec(compile(payload["code"], "<learner>", "exec"), ns)
except BaseException as exc:
    result["ok"] = False
    result["error"] = type(exc).__name__ + ": " + str(exc)[:200]
if result["ok"]:
    for expr in payload["tests"]:
        try:
            passed = bool(eval(expr, ns))
            result["tests"].append({"test": expr, "passed": passed, "error": None})
        except BaseException as exc:
            result["tests"].append({"test": expr, "passed": False,
                                    "error": type(exc).__name__ + ": " + str(exc)[:200]})
sys.stdout = real_stdout
result["stdout"] = buf.getvalue()[:2000]
real_stdout.write(json.dumps(result))
"""


class UnsafeCodeError(ValueError):
    """Raised when submitted code violates the static policy."""


@dataclass
class SandboxResult:
    ok: bool
    stdout: str = ""
    error: str | None = None
    tests: list[dict] = field(default_factory=list)
    timed_out: bool = False

    @property
    def passed(self) -> int:
        return sum(1 for t in self.tests if t["passed"])

    @property
    def total(self) -> int:
        return len(self.tests)


def check_code(code: str) -> None:
    """Static policy check. Raises UnsafeCodeError with a learner-readable reason."""
    if len(code) > MAX_CODE_CHARS:
        raise UnsafeCodeError(f"code is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCodeError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            raise UnsafeCodeError("imports are not allowed in exercises")
        if isinstance(node, ast.ClassDef):
            raise UnsafeCodeError("class definitions are not allowed in exercises")
        if isinstance(node, ast.Global | ast.Nonlocal | ast.AsyncFunctionDef | ast.Await):
            raise UnsafeCodeError(f"{type(node).__name__} is not allowed in exercises")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            raise UnsafeCodeError(f"use of {node.id!r} is not allowed")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise UnsafeCodeError(f"access to private attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise UnsafeCodeError("dunder strings are not allowed")


def run_code(code: str, tests: list[str] | None = None, timeout: float = DEFAULT_TIMEOUT_S) -> SandboxResult:
    """Run `code` (and optional boolean test expressions) in the restricted sandbox."""
    tests = tests or []
    try:
        check_code(code)
        for t in tests:  # tests are trusted (authored or validated) but still policy-checked
            check_code(t)
    except UnsafeCodeError as exc:
        return SandboxResult(ok=False, error=f"rejected: {exc}")
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-S", "-c", _CHILD],
            input=json.dumps({"code": code, "tests": tests}),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={},
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(ok=False, error=f"timed out after {timeout:.1f}s", timed_out=True)
    try:
        data = json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        err = (proc.stderr or "").strip().splitlines()[-1:] or ["no output"]
        killed = proc.returncode is not None and proc.returncode < 0
        return SandboxResult(ok=False, error=("resource limit exceeded" if killed else err[0])[:200])
    return SandboxResult(
        ok=bool(data["ok"]),
        stdout=data.get("stdout", ""),
        error=data.get("error"),
        tests=data.get("tests", []),
    )
