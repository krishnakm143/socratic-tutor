"""Restricted execution of small learner-submitted Python snippets.

Defence in depth, three layers:

1. Static AST policy: no imports, no class definitions, no dunder names or
   attributes, no frame / code / traceback introspection attributes (``gi_frame``,
   ``f_back``, ``f_globals``, ``tb_frame``, ...), and no access to introspection /
   I/O builtins (eval, exec, open, getattr, ...). Rejected before anything runs.
2. Isolated subprocess: ``python -I -S`` (no site-packages, no env vars, no cwd
   on sys.path) with a whitelisted ``__builtins__`` dict, CPU-time, memory and
   file-size rlimits (POSIX), and a wall-clock timeout.
3. Runtime audit hook (PEP 578) in the child, installed after setup and before the
   learner's code runs: every audited operation except executing the
   pre-compiled code is refused (``open``, ``os.*``, ``subprocess.*``, ``socket.*``,
   ``import``, frame access via ``object.__getattr__``, ...). This is what stops a
   frame-walking escape that slipped past the static policy, e.g.
   ``gen.gi_frame.f_back.f_globals[...]``.
4. Output contract: the child reports a single JSON line; stdout produced by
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
# Attributes that expose interpreter internals (frames, code objects, globals). With any of these a
# generator or traceback can walk up into the sandbox harness and reach real builtins.
BANNED_ATTRS = frozenset(
    {
        "gi_frame", "gi_code", "gi_yieldfrom", "gi_suspended", "cr_frame", "cr_code", "cr_await", "cr_origin",
        "ag_frame", "ag_code", "ag_await", "f_back", "f_globals", "f_locals", "f_builtins", "f_code", "f_trace",
        "f_lineno", "f_lasti", "tb_frame", "tb_next", "tb_lasti", "tb_lineno", "func_globals", "func_code",
        "co_code", "co_consts", "co_names", "mro", "with_traceback", "format_map",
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
    code_obj = compile(payload["code"], "<learner>", "exec")
    test_objs = [(t, compile(t, "<test>", "eval")) for t in payload["tests"]]
except BaseException as exc:
    code_obj, test_objs = None, []
    result["ok"] = False
    result["error"] = type(exc).__name__ + ": " + str(exc)[:200]
_dumps, _write = json.dumps, real_stdout.write

def _guard(event, args):
    # Everything is compiled already, so the only audited operation learner code needs is "exec" of
    # those code objects. Anything else (open, os.*, subprocess.*, socket.*, import, frame access via
    # object.__getattr__, ...) means an escape attempt.
    if event != "exec":
        raise RuntimeError("sandbox: blocked " + event)

sys.addaudithook(_guard)
if result["ok"]:
    try:
        exec(code_obj, ns)
    except BaseException as exc:
        result["ok"] = False
        result["error"] = type(exc).__name__ + ": " + str(exc)[:200]
if result["ok"]:
    for expr, obj in test_objs:
        try:
            passed = bool(eval(obj, ns))
            result["tests"].append({"test": expr, "passed": passed, "error": None})
        except BaseException as exc:
            result["tests"].append({"test": expr, "passed": False,
                                    "error": type(exc).__name__ + ": " + str(exc)[:200]})
sys.stdout = real_stdout
result["stdout"] = buf.getvalue()[:2000]
_write(_dumps(result))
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
    if not isinstance(code, str):
        raise UnsafeCodeError(f"code must be text, got {type(code).__name__}")
    if len(code) > MAX_CODE_CHARS:
        raise UnsafeCodeError(f"code is longer than {MAX_CODE_CHARS} characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise UnsafeCodeError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    except (ValueError, MemoryError, RecursionError) as exc:  # null bytes, lone surrogates, deep nesting
        raise UnsafeCodeError(f"code could not be parsed ({type(exc).__name__})") from exc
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
        if isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            raise UnsafeCodeError(f"access to interpreter internals ({node.attr!r}) is not allowed")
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
    return _execute(code, tests, timeout)


def _execute(code: str, tests: list[str], timeout: float) -> SandboxResult:
    """Run already-checked code in the child process. Private: callers must go through `run_code`
    (tests call it directly to prove the runtime layer holds even without the static policy)."""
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
